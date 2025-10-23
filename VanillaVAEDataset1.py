

# -*- coding: utf-8 -*-
from __future__ import annotations
"""
VanillaVAEDataset1 — FULL script (ready) with DS2-style visuals
----------------------------------------------------------------
• Visuals ONLY for TEST set (like DS2)
• Single latent-space plot (μ: z1 vs z2), color = Reconstruction MAE (original scale)
• NEW: PCA(2D) + KMeans(k) latent clustering over Train+Val+Test (DS2-style)
• Latent dimension updated to 18 ("neue latent dim")
• No architecture/training structural changes beyond what's here

Run example:
    # Adjust DATA_DIR/OUT_DIR below, then simply run this file.
"""

# ==== ORIGINAL HEADER STYLE (kept spirit) ====
import os
import json
import time
import math
import glob
import traceback
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
# --- REPLACE in VanillaDS1.py ---
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use("Agg")  # ensure non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# --- Optional: scikit-learn für PCA + KMeans (Cluster-Plot) ---
_SK_OK = True
try:
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
except Exception:
    _SK_OK = False

# ====================== USER SETUP ======================
# Adjust to your paths
DATA_DIR: str = r"C:\Users\lezens\Desktop\Masterarbeit\Abgabe\Datensets\DatenSet1Neu"
OUT_DIR:  str = r"C:\Users\lezens\Desktop\Masterarbeit\Abgabe\BigFinal\VanillaVAE\DS1"
FIELDS:   List[str] = [f"ps_{i:02d}" for i in range(1, 10)]
X_COL:    str = "X (m)"
Y_COL:    str = "Y (m)"
ROOM_W, ROOM_H = 9.0, 3.0
RES_W, RES_H   = 384, 128  # (W,H)
SEED           = 42

# Training
EPOCHS         = 100
BATCH_SIZE     = 4
LR_INIT        = 1e-3
WEIGHT_DECAY   = 0.0
ETA_MIN        = 1e-5
WARMUP_EPOCHS  = 20
GRAD_CLIP_NORM = 1.0
USE_AMP        = True

# Modell
BASE_CH        = 48
LATENT_DIM     = 9   # updated latent dim
LOGVAR_MAX     = 6.0

# Sonstiges
CACHE_DIRNAME  = "_cache_npz"
HISTORY_JSON   = "history.json"
SCALER_JSON    = "scaler.json"
BEST_CKPT      = "best.pt"
LAST_CKPT      = "last.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ====================== UTILS ======================
def ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S")

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path

def save_json(obj: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def log(msg: str) -> None:
    print(msg, flush=True)

# ====================== DATA: INTERPOLATION & CACHING ======================
def interpolate_field(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                      W: int = RES_W, H: int = RES_H,
                      x_max: float = ROOM_W, y_max: float = ROOM_H) -> np.ndarray:
    gx = np.linspace(0.0, x_max, W, dtype=np.float32)
    gy = np.linspace(0.0, y_max, H, dtype=np.float32)
    GX, GY = np.meshgrid(gx, gy)
    tri = mtri.Triangulation(x, y)
    Zi = mtri.LinearTriInterpolator(tri, z)(GX, GY)
    Zi = np.array(Zi, dtype=np.float32)
    if np.isnan(Zi).any():
        mean_val = np.nanmean(Zi)
        if not np.isfinite(mean_val):
            mean_val = 0.0
        Zi = np.nan_to_num(Zi, nan=mean_val, posinf=mean_val, neginf=mean_val)
    return Zi

def csv_to_npz_cached(csv_path: str, cache_root: str, fields: List[str]) -> str:
    ensure_dir(cache_root)
    fname = os.path.splitext(os.path.basename(csv_path))[0]
    npz_path = os.path.join(cache_root, f"{fname}__{RES_W}x{RES_H}.npz")
    if os.path.isfile(npz_path):
        return npz_path
    df = pd.read_csv(csv_path)
    if X_COL not in df.columns or Y_COL not in df.columns:
        raise ValueError(f"Spalten '{X_COL}'/'{Y_COL}' fehlen in {csv_path}.")
    x = df[X_COL].to_numpy(np.float32)
    y = df[Y_COL].to_numpy(np.float32)
    channels: List[np.ndarray] = []
    for f in fields:
        if f not in df.columns:
            raise ValueError(f"Spalte '{f}' fehlt in {csv_path}.")
        z = df[f].to_numpy(np.float32)
        Zi = interpolate_field(x, y, z, W=RES_W, H=RES_H, x_max=ROOM_W, y_max=ROOM_H)
        channels.append(Zi)
    data = np.stack(channels, axis=0).astype(np.float32)
    meta = {
        "csv": csv_path,
        "fields": fields,
        "room_w": ROOM_W,
        "room_h": ROOM_H,
        "res_w": RES_W,
        "res_h": RES_H,
        # Optional keys for coloring if available later:
        # "Re": ..., "ix": ..., "iy": ...
    }
    np.savez_compressed(npz_path, data=data, meta=json.dumps(meta))
    return npz_path

def scan_and_cache_all(data_dir: str, fields: List[str]) -> List[str]:
    csv_paths = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if len(csv_paths) == 0:
        raise FileNotFoundError(f"Keine CSVs gefunden in: {data_dir}")
    cache_root = os.path.join(data_dir, CACHE_DIRNAME)
    npz_paths: List[str] = []
    for csv in csv_paths:
        try:
            npz_paths.append(csv_to_npz_cached(csv, cache_root, fields))
        except Exception as e:
            log(f"[WARN] Überspringe {os.path.basename(csv)}: {e}")
    if len(npz_paths) == 0:
        raise RuntimeError("Kein einziger Case konnte erfolgreich gecached werden.")
    return npz_paths

# ====================== SPLIT ======================
@dataclass
class SplitSets:
    train: List[str]
    val: List[str]
    test: List[str]

def split_casewise(npz_paths: List[str], seed: int = SEED, ratios=(0.7, 0.15, 0.15)) -> SplitSets:
    rng = np.random.default_rng(seed)
    idxs = list(range(len(npz_paths)))
    rng.shuffle(idxs)
    n = len(npz_paths)
    n_tr = int(round(ratios[0] * n))
    n_va = int(round(ratios[1] * n))
    n_te = n - n_tr - n_va
    if n_te < 0:
        n_te = 0
    tr_idx = idxs[:n_tr]
    va_idx = idxs[n_tr:n_tr+n_va]
    te_idx = idxs[n_tr+n_va:]
    train = [npz_paths[i] for i in tr_idx]
    val   = [npz_paths[i] for i in va_idx]
    test  = [npz_paths[i] for i in te_idx]
    return SplitSets(train, val, test)

# ====================== SCALER ======================
@dataclass
class Scaler:
    p1: np.ndarray
    p99: np.ndarray
    use_log1p: bool = True
    def transform(self, x: np.ndarray) -> np.ndarray:
        # log1p + per-channel minmax (P1..P99)
        if self.use_log1p:
            x = np.log1p(np.clip(x, a_min=0.0, a_max=None))
        p1 = self.p1.reshape(-1,1,1); p99 = self.p99.reshape(-1,1,1)
        denom = np.maximum(1e-8, (p99 - p1))
        x_scaled = (x - p1) / denom
        return np.clip(x_scaled, 0.0, 1.0)
    def inverse_transform(self, x_scaled: np.ndarray) -> np.ndarray:
        p1 = self.p1.reshape(-1,1,1); p99 = self.p99.reshape(-1,1,1)
        denom = np.maximum(1e-8, (p99 - p1))
        x_log = x_scaled * denom + p1
        if self.use_log1p:
            return np.expm1(x_log)
        return x_log
    def to_json(self) -> Dict[str, Any]:
        return {"p1": self.p1.tolist(), "p99": self.p99.tolist(), "use_log1p": self.use_log1p}
    @staticmethod
    def from_json(d: Dict[str, Any]) -> "Scaler":
        return Scaler(p1=np.array(d["p1"], dtype=np.float32), p99=np.array(d["p99"], dtype=np.float32), use_log1p=bool(d.get("use_log1p", True)))

def fit_scaler_from_train(train_npz: List[str]) -> Scaler:
    vals_per_channel: List[np.ndarray] = []
    with np.errstate(invalid="ignore"):
        first_case = np.load(train_npz[0])["data"]; C = first_case.shape[0]
        for c in range(C):
            ch_vals: List[np.ndarray] = []
            for p in train_npz:
                data = np.load(p)["data"][c]
                if np.any(data < 0):
                    data = np.clip(data, a_min=0.0, a_max=None)
                data = np.log1p(data)
                ch_vals.append(data.reshape(-1))
            all_vals = np.concatenate(ch_vals, axis=0)
            vals_per_channel.append(all_vals)
    p1 = np.zeros(C, dtype=np.float32); p99 = np.ones(C, dtype=np.float32)
    for c in range(C):
        p1[c]  = np.percentile(vals_per_channel[c], 1.0)
        p99[c] = np.percentile(vals_per_channel[c], 99.0)
        if not np.isfinite(p99[c]) or abs(p99[c]-p1[c]) < 1e-7:
            p1[c] = float(np.nanmin(vals_per_channel[c])); p99[c] = float(np.nanmax(vals_per_channel[c]))
            if not np.isfinite(p1[c]) or not np.isfinite(p99[c]) or p99[c] <= p1[c]:
                p1[c], p99[c] = 0.0, 1.0
    return Scaler(p1=p1, p99=p99, use_log1p=True)

# ====================== DATASET ======================
class CaseDataset(Dataset):
    def __init__(self, npz_paths: List[str], scaler: Scaler) -> None:
        self.paths = npz_paths
        self.scaler = scaler
    def __len__(self) -> int:
        return len(self.paths)
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        p = self.paths[idx]
        with np.load(p) as npz:
            data = npz["data"].astype(np.float32)
            meta = json.loads(str(npz["meta"]))
        x = self.scaler.transform(data)
        t = torch.from_numpy(x)
        return t, {"path": p, "meta": meta}

# ====================== MODEL ======================
class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.pad = nn.ReflectionPad2d(1)
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, padding=0)
        self.act  = nn.LeakyReLU(0.1, inplace=True)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(self.pad(x)))

class Down(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.b1 = ConvBlock(c_in, c_out)
        self.b2 = ConvBlock(c_out, c_out)
        self.down = nn.Conv2d(c_out, c_out, kernel_size=4, stride=2, padding=1)
        self.act  = nn.LeakyReLU(0.1, inplace=True)
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.b1(x); x = self.b2(x); skip = x; x = self.act(self.down(x)); return x, skip

class Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.b1 = ConvBlock(in_ch + skip_ch, out_ch)
        self.b2 = ConvBlock(out_ch, out_ch)
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        x = torch.cat([x, skip], dim=1)
        x = self.b1(x); x = self.b2(x); return x

class MultiChannelVAE(nn.Module):
    def __init__(self, in_ch: int = 9, base: int = BASE_CH, latent_dim: int = LATENT_DIM, logvar_max: float = LOGVAR_MAX) -> None:
        super().__init__()
        self.in_ch = in_ch; self.base = base; self.latent_dim = latent_dim; self.logvar_max = float(logvar_max)
        self.d1 = Down(in_ch, base); self.d2 = Down(base, base*2); self.d3 = Down(base*2, base*4)
        self.fc_mu: Optional[nn.Linear] = None; self.fc_logvar_raw: Optional[nn.Linear] = None; self.fc_dec: Optional[nn.Linear] = None
        self.u1 = Up(base*4, base*2, base*2); self.u2 = Up(base*2, base, base)
        self.tail1 = ConvBlock(base, base//2); self.pad = nn.ReflectionPad2d(1); self.tail2 = nn.Conv2d(base//2, in_ch, kernel_size=3, padding=0)
        self._enc_ch: Optional[int] = None; self._enc_hw: Optional[Tuple[int,int]] = None; self._in_hw: Optional[Tuple[int,int]] = None
    @staticmethod
    def _pad_to_mult8(x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int,int]]:
        B,C,H,W = x.shape; ph=(8-(H%8))%8; pw=(8-(W%8))%8
        if ph or pw: x = F.pad(x,(0,pw,0,ph),mode="reflect")
        return x,(ph,pw)
    def _mat_heads(self, flat_dim: int, device: torch.device) -> None:
        if self.fc_mu is None: self.fc_mu = nn.Linear(flat_dim, self.latent_dim).to(device)
        if self.fc_logvar_raw is None: self.fc_logvar_raw = nn.Linear(flat_dim, self.latent_dim).to(device)
    def _mat_dec(self, out_flat: int, device: torch.device) -> None:
        if self.fc_dec is None or self.fc_dec.out_features != out_flat: self.fc_dec = nn.Linear(self.latent_dim, out_flat).to(device)
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        x,_ = self._pad_to_mult8(x); x,s1 = self.d1(x); x,s2 = self.d2(x); x,s3 = self.d3(x)
        B,C,H3,W3 = s3.shape; flat = torch.flatten(s3,1); self._mat_heads(flat.size(1), s3.device)
        mu = self.fc_mu(flat); logvar_raw = self.fc_logvar_raw(flat); logvar = torch.tanh(logvar_raw) * self.logvar_max
        self._enc_ch, self._enc_hw = C, (H3,W3); return mu, logvar, (s1,s2,s3)
    def reparam(self, mu: torch.Tensor, logvar: torch.Tensor, sample: bool=True) -> torch.Tensor:
        if not sample: return mu
        std = (0.5*logvar).exp(); eps = torch.randn_like(std); return mu + eps*std
    def decode(self, z: torch.Tensor, skips: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        s1,s2,s3 = skips; B = s3.size(0); C = self._enc_ch; H3,W3 = self._enc_hw
        if z.dim()==1: z = z.unsqueeze(0)
        if z.size(0)!=B: z = z.expand(B,-1)
        out_flat = C*H3*W3; self._mat_dec(out_flat, z.device)
        x = self.fc_dec(z).view(B,C,H3,W3)
        x = self.u1(x, s2); x = self.u2(x, s1); x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.tail1(x); x = self.tail2(self.pad(x)); return torch.sigmoid(x)
    def forward(self, x: torch.Tensor, sample: bool=True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._in_hw = x.shape[-2:]
        mu, logvar, skips = self.encode(x); z = self.reparam(mu, logvar, sample=sample); xhat = self.decode(z, skips)
        if xhat.shape[-2:] != self._in_hw: xhat = F.interpolate(xhat, size=self._in_hw, mode="nearest")
        return xhat, mu, logvar
    def materialize(self, in_hw: Tuple[int,int], device: torch.device) -> None:
        with torch.no_grad(): _ = self.forward(torch.zeros(1, self.in_ch, in_hw[0], in_hw[1], device=device), sample=False)

# ====================== LOSS & TRAIN LOOP ======================
def beta_schedule(epoch: int, warmup_epochs: int = WARMUP_EPOCHS, beta_final: float = 1.0) -> float:
    # FIX: clamp correctly — max() needs two args; nest inside min()
    t = min(1.0, max(0.0, epoch / max(1, warmup_epochs)))
    return beta_final * t

def train_one_epoch(model: nn.Module, dl: DataLoader, opt: torch.optim.Optimizer, scaler_amp: Optional[torch.cuda.amp.GradScaler], epoch: int) -> float:
    model.train(); losses: List[float] = []; beta = beta_schedule(epoch)
    for xb,_ in dl:
        xb = xb.to(DEVICE, non_blocking=True); opt.zero_grad(set_to_none=True)
        if USE_AMP and scaler_amp is not None and DEVICE == "cuda":
            with torch.cuda.amp.autocast():
                xhat, mu, logvar = model(xb, sample=True)
                recon = F.l1_loss(xhat, xb)
                kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                loss = recon + beta * kl
            scaler_amp.scale(loss).backward(); nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM); scaler_amp.step(opt); scaler_amp.update()
        else:
            xhat, mu, logvar = model(xb, sample=True)
            recon = F.l1_loss(xhat, xb)
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon + beta * kl
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM); opt.step()
        losses.append(float(recon.detach().cpu().item()))
    return float(np.mean(losses)) if losses else float("nan")

@torch.no_grad()
def validate(model: nn.Module, dl: DataLoader, epoch: int) -> Tuple[float, float]:
    model.eval(); losses_l1: List[float] = []; elbos: List[float] = []; beta = beta_schedule(epoch)
    for xb,_ in dl:
        xb = xb.to(DEVICE)
        xhat, mu, logvar = model(xb, sample=False)
        recon = F.l1_loss(xhat, xb)
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        elbo = recon + beta * kl
        losses_l1.append(float(recon.item())); elbos.append(float(elbo.item()))
    return float(np.mean(losses_l1)), float(np.mean(elbos))

# ====================== VIS HELPERS (DS2-style) ======================

def _colorbar_ticks_0_02_0_2() -> np.ndarray:
    return np.round(np.arange(0.0, 0.2001, 0.02), 2)

def _field_title(field_name: str) -> str:
    try:
        k = int(field_name.split("_")[1]); return f"Source {k} ({field_name})"
    except Exception:
        return field_name

def plot_vstack_orig_recon_err(orig: np.ndarray, recon: np.ndarray, outpath: str, field_name: str,
                               vmin: float = 0.0, vmax: float = 0.2) -> None:
    err = np.abs(orig - recon); ticks = _colorbar_ticks_0_02_0_2()
    titles = [f"{_field_title(field_name)} Original", f"{_field_title(field_name)} Reconstruction", f"{_field_title(field_name)} Error"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 10.2), sharex=True, sharey=True, gridspec_kw={'hspace': 0.20})
    im_last = None
    for i, (img, title) in enumerate(zip([orig, recon, err], titles)):
        ax = axes[i]
        im_last = ax.imshow(np.clip(img, vmin, vmax), origin="lower", extent=[0, ROOM_W, 0, ROOM_H], aspect="auto",
                            interpolation="bilinear", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=13, pad=6)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.xaxis.set_major_locator(MultipleLocator(1)); ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.set_xlim(0, ROOM_W); ax.set_ylim(0, ROOM_H)
        ax.tick_params(axis='both', which='both', length=3, pad=0)
        ax.set_ylabel("y [m]", labelpad=2)
        if i < 2: ax.tick_params(axis='x', bottom=False, labelbottom=False)
    axes[-1].set_xlabel("x [m]", labelpad=2)
    plt.subplots_adjust(left=0.07, right=0.88, top=0.95, bottom=0.07, hspace=0.18)
    pos_top, pos_bot = axes[0].get_position(), axes[-1].get_position()
    cb_left = pos_top.x1 + 0.006; cb_bottom = pos_bot.y0
    cb_height = pos_top.y1 - pos_bot.y0; cb_width = 0.022
    cax = fig.add_axes([cb_left, cb_bottom, cb_width, cb_height])
    cb = fig.colorbar(im_last, cax=cax, orientation='vertical')
    cb.set_ticks(ticks); cb.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    cb.set_label("Particle concentration [–]", fontsize=12, labelpad=8)
    cb.outline.set_visible(False); cb.ax.tick_params(length=3, pad=2)
    ensure_dir(os.path.dirname(outpath)); fig.savefig(outpath, dpi=200); plt.close(fig)

@torch.no_grad()
def latent_scatter_from_mu(
    model: nn.Module,
    ds: Dataset,
    out_root: str,
    scaler: Scaler,
    batch_size: int = 32,
):
    """Single latent plot: μ z1–z2, color = Reconstruction MAE (original scale)."""
    device = next(model.parameters()).device
    viz_root = ensure_dir(os.path.join(out_root, "viz_test"))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=True)

    mus: List[np.ndarray] = []
    maes: List[float] = []

    for xb, _ in dl:
        xb = xb.to(device)
        # μ und xhat im *scaled* Raum holen
        mu, _, _ = model.encode(xb)
        xhat, _, _ = model(xb, sample=False)
        # In original scale für MAE
        xb_np    = xb.detach().cpu().numpy()
        xhat_np  = xhat.detach().cpu().numpy()
        # inverse pro Sample, weil scaler auf [C,H,W] wirkt
        batch_mae = []
        for i in range(xb_np.shape[0]):
            gt_o  = scaler.inverse_transform(xb_np[i])
            pr_o  = scaler.inverse_transform(xhat_np[i])
            mae_i = float(np.mean(np.abs(pr_o - gt_o)))
            batch_mae.append(mae_i)
        maes.extend(batch_mae)
        mus.append(mu.detach().cpu().numpy())

    if not mus:
        log("[LATENT] Keine μ-Daten – skip."); return

    Z = np.concatenate(mus, axis=0)
    C = np.asarray(maes, dtype=float)

    np.save(os.path.join(viz_root, "z_mu.npy"), Z)
    np.save(os.path.join(viz_root, "z_color_mae.npy"), C)

    if Z.shape[1] < 2:
        log(f"[LATENT] zdim={Z.shape[1]} < 2 – kein 2D-Scatter möglich.")
        return

    fig = plt.figure(figsize=(6.5, 5.5))
    ax = plt.gca()
    sc = ax.scatter(Z[:,0], Z[:,1], c=C, s=22)
    ax.axhline(0, color="k", linewidth=0.6, alpha=0.3)
    ax.axvline(0, color="k", linewidth=0.6, alpha=0.3)
    ax.set_aspect("equal")
    ax.set_xlabel("z₁"); ax.set_ylabel("z₂")
    ax.set_title("Latent Space (μ): z₁ vs. z₂")
    cb = plt.colorbar(sc); cb.set_label("Reconstruction MAE (original scale)")
    ax.ticklabel_format(style='plain', axis='both', useOffset=False)
    plt.tight_layout()
    out_latent = os.path.join(viz_root, "latent_scatter_z1_z2_mae.png")
    plt.savefig(out_latent, dpi=220)
    plt.close(fig)
    log(f"[LATENT] Gespeichert: {out_latent}")

# ====================== NEU: LATENT CLUSTER (PCA + KMEANS) ÜBER ALLE SPLITS ======================
@torch.no_grad()
def latent_space_cluster_all_cases(
    model: nn.Module,
    datasets: List[Dataset],
    out_root: str,
    n_clusters: int = 9,
    batch_size: int = 64,
) -> None:
    device = next(model.parameters()).device
    viz_root = ensure_dir(os.path.join(out_root, "viz_test"))
    mus: List[np.ndarray] = []
    metas_all: List[Dict[str, Any]] = []

    for ds in datasets:
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=True)
        for xb, meta_batch in dl:
            xb = xb.to(device); mu, _, _ = model.encode(xb)
            mus.append(mu.detach().cpu().numpy())
            metas = meta_batch.get("meta", [])
            if isinstance(metas, list): metas_all.extend([m if isinstance(m, dict) else {} for m in metas])
            else: metas_all.extend([{}]*mu.size(0))

    if not mus: log("[LATENT-CLUSTER] keine μ – skip."); return
    Z = np.concatenate(mus, axis=0)

    scaler = StandardScaler(); Zstd = scaler.fit_transform(Z)
    pca = PCA(n_components=2, random_state=SEED); Z2 = pca.fit_transform(Zstd)
    var = pca.explained_variance_ratio_
    k = int(n_clusters); kmeans = KMeans(n_clusters=k, random_state=SEED, n_init="auto"); labels = kmeans.fit_predict(Zstd)
    try: sil = float(silhouette_score(Zstd, labels))
    except Exception: sil = float("nan")

    np.save(os.path.join(viz_root, "latent_mu_all.npy"), Z)
    np.save(os.path.join(viz_root, "latent_mu_std.npy"), Zstd)
    np.save(os.path.join(viz_root, "latent_mu_pca2.npy"), Z2)
    np.save(os.path.join(viz_root, f"latent_clusters_k{k}.npy"), labels)
    with open(os.path.join(viz_root, "latent_cluster_info.json"), "w", encoding="utf-8") as f:
        json.dump({"k": k, "silhouette": sil, "explained_variance_ratio": var.tolist()}, f, indent=2)

    fig = plt.figure(figsize=(7.5,5.8)); ax = plt.gca()
    sc = ax.scatter(Z2[:,0], Z2[:,1], c=labels, s=18, cmap=plt.get_cmap("tab10", k))
    ax.set_xlabel(f"PCA-1 (μ) – {var[0]*100:.1f}%"); ax.set_ylabel(f"PCA-2 (μ) – {var[1]*100:.1f}%")
    cbar = plt.colorbar(sc, ticks=np.arange(k)); cbar.set_label("Cluster")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.5)
    plt.tight_layout(); plt.savefig(os.path.join(viz_root, f"latent_cluster_pca2_k{k}.png"), dpi=220); plt.close(fig)

# ====================== EVAL & VIS (DS2-style: only TEST gets PNGs) ======================
@torch.no_grad()
def evaluate_and_save_case_outputs(model: nn.Module, ds_paths: List[str], scaler: Scaler, out_root: str, tag: str) -> pd.DataFrame:
    out_dir = ensure_dir(os.path.join(out_root, f"eval_{tag}"))
    rows: List[Dict[str, Any]] = []
    for p in ds_paths:
        try:
            with np.load(p) as npz:
                data_orig = npz["data"].astype(np.float32)
                meta = json.loads(str(npz["meta"]))
            x_scaled = scaler.transform(data_orig)
            t = torch.from_numpy(x_scaled[None, ...]).to(DEVICE)
            xhat_scaled, _, _ = model(t, sample=False)
            xhat_scaled_np = xhat_scaled.squeeze(0).detach().cpu().numpy()
            x_gt_orig = scaler.inverse_transform(x_scaled)
            x_hat_orig = scaler.inverse_transform(xhat_scaled_np)
            case_name = os.path.splitext(os.path.basename(p))[0]
            case_dir = ensure_dir(os.path.join(out_dir, case_name))
            for ci, field in enumerate(FIELDS[:data_orig.shape[0]]):
                gt_s = x_scaled[ci]; pr_s = xhat_scaled_np[ci]
                gt_o = x_gt_orig[ci]; pr_o = x_hat_orig[ci]
                mae_s = float(np.mean(np.abs(pr_s - gt_s)))
                mse_s = float(np.mean((pr_s - gt_s) ** 2))
                mae_o = float(np.mean(np.abs(pr_o - gt_o)))
                mse_o = float(np.mean((pr_o - gt_o) ** 2))
                rows.append({"case": case_name, "field": field, "mae_scaled": mae_s, "mse_scaled": mse_s, "mae_original": mae_o, "mse_original": mse_o})
                # Visuals ONLY for TEST set
                if tag == 'test':
                    out_png = os.path.join(case_dir, f"{field}_orig-recon-err.png")
                    plot_vstack_orig_recon_err(gt_o, pr_o, out_png, field_name=field, vmin=0.0, vmax=0.2)
        except Exception as e:
            log(f"[WARN] Eval-Fehler bei {os.path.basename(p)}: {e}")
    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_root, f"metrics_{tag}.csv"); df.to_csv(csv_path, index=False)
    return df

# ====================== MAIN TRAINING PIPELINE ======================

def main() -> None:
    run_dir = ensure_dir(os.path.join(OUT_DIR, ts()))
    try:
        set_seed(SEED); log(f"[INFO] Device: {DEVICE}"); log(f"[INFO] Output: {run_dir}")
        # 1) Cache
        log("[STEP] Scanne CSVs & baue Cache…")
        npz_paths = scan_and_cache_all(DATA_DIR, FIELDS)
        log(f"[INFO] Gefundene Cases: {len(npz_paths)}")
        # 2) Split
        split = split_casewise(npz_paths, seed=SEED, ratios=(0.7, 0.15, 0.15))
        log(f"[SPLIT] train={len(split.train)} | val={len(split.val)} | test={len(split.test)}")
        # 3) Scaler
        log("[STEP] Fitte Scaler (log1p + P1/P99 MinMax, kanalweise) auf Train…")
        scaler = fit_scaler_from_train(split.train)
        save_json(scaler.to_json(), os.path.join(run_dir, SCALER_JSON))
        # 4) Datasets & Loaders
        ds_tr = CaseDataset(split.train, scaler)
        ds_va = CaseDataset(split.val, scaler)
        ds_te = CaseDataset(split.test, scaler)
        dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True, drop_last=False, pin_memory=True)
        dl_va = DataLoader(ds_va, batch_size=1, shuffle=False, drop_last=False, pin_memory=True)
        # 5) Model/Opt/Sched
        model = MultiChannelVAE(in_ch=len(FIELDS), base=BASE_CH, latent_dim=LATENT_DIM, logvar_max=LOGVAR_MAX).to(DEVICE)
        model.materialize((RES_H, RES_W), torch.device(DEVICE))
        opt = torch.optim.Adam(model.parameters(), lr=LR_INIT, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=ETA_MIN)
        scaler_amp = torch.cuda.amp.GradScaler(enabled=(USE_AMP and DEVICE == "cuda"))
        # 6) Train
        history = {"train_L1": [], "val_L1": [], "val_ELBO": []}
        best_val = float("inf"); best_path = os.path.join(run_dir, BEST_CKPT); last_path = os.path.join(run_dir, LAST_CKPT)
        for ep in range(EPOCHS):
            tr_l1 = train_one_epoch(model, dl_tr, opt, scaler_amp, ep)
            va_l1, va_elbo = validate(model, dl_va, ep)
            sched.step()
            history["train_L1"].append(tr_l1); history["val_L1"].append(va_l1); history["val_ELBO"].append(va_elbo)
            log(f"[E{ep:03d}] train_L1={tr_l1:.4f} | val_L1={va_l1:.4f} | val_ELBO={va_elbo:.4f} | beta={beta_schedule(ep):.3f}")
            if va_l1 < best_val - 1e-6:
                best_val = va_l1; torch.save(model.state_dict(), best_path)
            torch.save(model.state_dict(), last_path)
        save_json(history, os.path.join(run_dir, HISTORY_JSON))
        # Curves
        plt.figure(figsize=(10,4)); plt.plot(history["train_L1"], label="train L1"); plt.plot(history["val_L1"], label="val L1"); plt.xlabel("Epoch"); plt.ylabel("L1"); plt.title("Training"); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(run_dir, "curve_l1.png"), dpi=160); plt.close()
        plt.figure(figsize=(10,4)); plt.plot(history["val_ELBO"], label="val ELBO"); plt.xlabel("Epoch"); plt.ylabel("ELBO"); plt.title("Validation"); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(run_dir, "curve_elbo.png"), dpi=160); plt.close()
        # 8) Eval with best
        model.load_state_dict(torch.load(best_path, map_location=DEVICE)); model.eval()
        log("[STEP] Eval auf Train/Val/Test (Plots nur Test)…")
        df_tr = evaluate_and_save_case_outputs(model, split.train, scaler, run_dir, tag="train")
        df_va = evaluate_and_save_case_outputs(model, split.val,   scaler, run_dir, tag="val")
        df_te = evaluate_and_save_case_outputs(model, split.test,  scaler, run_dir, tag="test")
        # 9) Latent scatter (only once, test set)
        latent_scatter_from_mu(model, ds_te, run_dir, scaler, batch_size=32)
        # 10) NEW: PCA + KMeans clustering (Train+Val+Test) — DS2-style
        latent_space_cluster_all_cases(model, [ds_tr, ds_va, ds_te], run_dir, n_clusters=9, batch_size=64)
    except Exception as e:
        err = f"[ERROR] {type(e).__name__}: {e}{traceback.format_exc()}"; print(err)
        try:
            with open(os.path.join(run_dir, "error.log"), "w", encoding="utf-8") as f:
                f.write(err)
        except Exception:
            pass
        raise

if __name__ == "__main__":
    main()
