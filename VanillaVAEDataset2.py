# -*- coding: utf-8 -*-

from __future__ import annotations
"""
Vanilla VAE – Dataset 2 (Multi-Channel) + PCA/KMeans Latent-Cluster-Plot
------------------------------------------------------------------------
• Rekursive CSV->Grid-Interpolation (Triangulation), Case-Caching (.npz)
• 70/15/15 Split, log1p + P1/P99-MinMax pro Kanal
• Training: Adam, Cosine LR, KL-Warmup, Grad Clipping, AMP
• Visuals (nur Test): 3er-Stack pro Kanal (Original/Reconstruction/Error)
• Latent:
   - einfacher z1–z2 Plot (μ) für Test
   - NEU: PCA(2D) + KMeans(k) über alle Splits (Train+Val+Test)
   - Speichert PNG + Arrays (.npy) + Metadaten (.jsonl)
"""

import os, re, json, time, glob, random, traceback
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

import matplotlib
matplotlib.use("Agg")  # kein GUI – sicher für Spyder
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Optional: scikit-learn für PCA + KMeans (Cluster-Plot)
_SK_OK = True
try:
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
except Exception:
    _SK_OK = False

# ====================== USER SETUP ======================
DATA_DIR: str =r"C:\Users\lezens\Desktop\Masterarbeit\Abgabe\Datensets\DatenSet2Neu"   # <— anpassen
OUT_DIR:  str = r"C:\Users\lezens\Desktop\Masterarbeit\Abgabe\BigFinal\VanillaVAE\DS2"  # <— anpassen

FIELDS:   List[str] = [f"ps_{i:02d}" for i in range(1, 10)]
X_COL:    str = "X (m)"
Y_COL:    str = "Y (m)"
ROOM_W, ROOM_H = 9.0, 3.0
RES_W, RES_H   = 384, 128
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
LATENT_DIM     = 9
LOGVAR_MAX     = 6.0

# Sonstiges
CACHE_DIRNAME  = "_cache_npz"
HISTORY_JSON   = "history.json"
SCALER_JSON    = "scaler.json"
BEST_CKPT      = "best.pt"
LAST_CKPT      = "last.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ====================== UTILS ======================
def ts() -> str: return time.strftime("%Y%m%d_%H%M%S")
def set_seed(seed: int = SEED) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
def ensure_dir(path: str) -> str: os.makedirs(path, exist_ok=True); return path
def save_json(obj: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f: json.dump(obj, f, indent=2, ensure_ascii=False)
def log(msg: str) -> None: print(msg, flush=True)

# ====================== PARSING (Re, ix, iy) ======================
def parse_re_from_path(csv_path: str, data_root: str) -> Optional[int]:
    try: rel = os.path.relpath(csv_path, data_root)
    except Exception: rel = csv_path
    parts = os.path.normpath(rel).split(os.sep)
    for p in parts[:-1]:
        if re.fullmatch(r"\d{3,6}", p): return int(p)
        m = re.fullmatch(r"[Rr][Ee]_?(\d{3,6})", p)
        if m: return int(m.group(1))
    return None

def parse_ix_iy_from_filename(csv_path: str) -> Tuple[Optional[int], Optional[int]]:
    name = os.path.basename(csv_path)
    m = re.search(r"ix(\d+)_iy(\d+)", name, flags=re.IGNORECASE)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)

# ====================== DATA: INTERPOLATION & CACHING ======================
def interpolate_field(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                      W: int = RES_W, H: int = RES_H, x_max: float = ROOM_W, y_max: float = ROOM_H) -> np.ndarray:
    gx = np.linspace(0.0, x_max, W, dtype=np.float32)
    gy = np.linspace(0.0, y_max, H, dtype=np.float32)
    GX, GY = np.meshgrid(gx, gy)
    tri = mtri.Triangulation(x, y)
    Zi = mtri.LinearTriInterpolator(tri, z)(GX, GY)
    Zi = np.array(Zi, dtype=np.float32)
    if np.isnan(Zi).any():
        mv = np.nanmean(Zi); mv = 0.0 if not np.isfinite(mv) else mv
        Zi = np.nan_to_num(Zi, nan=mv, posinf=mv, neginf=mv)
    return Zi

def make_unique_cache_path(csv_path: str, data_root: str, cache_root: str) -> str:
    try: rel = os.path.relpath(csv_path, data_root)
    except Exception: rel = os.path.basename(csv_path)
    base = os.path.splitext(rel)[0].replace(os.sep, "__")
    return os.path.join(cache_root, f"{base}__{RES_W}x{RES_H}.npz")

def csv_to_npz_cached(csv_path: str, data_root: str, cache_root: str, fields: List[str]) -> str:
    ensure_dir(cache_root)
    npz_path = make_unique_cache_path(csv_path, data_root, cache_root)
    if os.path.isfile(npz_path): return npz_path
    df = pd.read_csv(csv_path)
    if X_COL not in df.columns or Y_COL not in df.columns:
        raise ValueError(f"Spalten '{X_COL}'/'{Y_COL}' fehlen in {csv_path}.")
    x = df[X_COL].to_numpy(np.float32); y = df[Y_COL].to_numpy(np.float32)
    channels = []
    for f in fields:
        if f not in df.columns: raise ValueError(f"Spalte '{f}' fehlt in {csv_path}.")
        channels.append(interpolate_field(x, y, df[f].to_numpy(np.float32)))
    data = np.stack(channels, axis=0).astype(np.float32)
    re_val = parse_re_from_path(csv_path, data_root)
    ix_steps, iy_steps = parse_ix_iy_from_filename(csv_path)
    ix_cm = ix_steps * 10 if ix_steps is not None else None
    iy_cm = iy_steps * 10 if iy_steps is not None else None
    ix_m = (ix_cm / 100.0) if ix_cm is not None else None
    iy_m = (iy_cm / 100.0) if iy_cm is not None else None
    meta = {"csv": csv_path, "fields": fields,
            "room_w": ROOM_W, "room_h": ROOM_H, "res_w": RES_W, "res_h": RES_H,
            "Re": re_val, "ix": ix_steps, "iy": iy_steps,
            "ix_cm": ix_cm, "iy_cm": iy_cm, "ix_m": ix_m, "iy_m": iy_m}
    np.savez_compressed(npz_path, data=data, meta=json.dumps(meta))
    return npz_path

def scan_and_cache_all_recursive(data_dir: str, fields: List[str]) -> List[str]:
    csv_paths = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    if len(csv_paths) == 0: raise FileNotFoundError(f"Keine CSVs rekursiv gefunden in: {data_dir}")
    cache_root = os.path.join(data_dir, CACHE_DIRNAME)
    npz_paths: List[str] = []
    for csv in csv_paths:
        try: npz_paths.append(csv_to_npz_cached(csv, data_root=data_dir, cache_root=cache_root, fields=fields))
        except Exception as e: log(f"[WARN] Überspringe {os.path.relpath(csv, data_dir)}: {e}")
    if len(npz_paths) == 0: raise RuntimeError("Kein einziger Case konnte erfolgreich gecached werden.")
    return npz_paths

# ====================== SPLIT ======================
@dataclass
class SplitSets:
    train: List[str]; val: List[str]; test: List[str]
def split_casewise(npz_paths: List[str], seed: int = SEED, ratios=(0.7, 0.15, 0.15)) -> SplitSets:
    rng = np.random.default_rng(seed); idxs = list(range(len(npz_paths))); rng.shuffle(idxs)
    n = len(npz_paths); n_tr = int(round(ratios[0]*n)); n_va = int(round(ratios[1]*n))
    tr = [npz_paths[i] for i in idxs[:n_tr]]
    va = [npz_paths[i] for i in idxs[n_tr:n_tr+n_va]]
    te = [npz_paths[i] for i in idxs[n_tr+n_va:]]
    return SplitSets(tr, va, te)

# ====================== SCALER ======================
@dataclass
class Scaler:
    p1: np.ndarray; p99: np.ndarray; use_log1p: bool = True
    def transform(self, x: np.ndarray) -> np.ndarray:
        arr = np.log1p(np.clip(x, 0.0, None)) if self.use_log1p else x
        p1 = self.p1.reshape(-1,1,1); p99 = self.p99.reshape(-1,1,1); denom = np.maximum(1e-8, (p99-p1))
        return np.clip((arr - p1)/denom, 0.0, 1.0)
    def inverse_transform(self, x_scaled: np.ndarray) -> np.ndarray:
        p1 = self.p1.reshape(-1,1,1); p99 = self.p99.reshape(-1,1,1); denom = np.maximum(1e-8, (p99-p1))
        x_log = x_scaled*denom + p1
        return np.expm1(x_log) if self.use_log1p else x_log
    def to_json(self) -> Dict[str, Any]: return {"p1": self.p1.tolist(), "p99": self.p99.tolist(), "use_log1p": self.use_log1p}
    @staticmethod
    def from_json(d: Dict[str, Any]) -> "Scaler":
        return Scaler(np.array(d["p1"], np.float32), np.array(d["p99"], np.float32), bool(d.get("use_log1p", True)))

def fit_scaler_from_train(train_npz: List[str]) -> Scaler:
    with np.errstate(invalid="ignore"):
        with np.load(train_npz[0]) as npz0: C = npz0["data"].shape[0]
        p1, p99 = np.zeros(C, np.float32), np.ones(C, np.float32)
        for c in range(C):
            vals = []
            for p in train_npz:
                with np.load(p) as npz: data = np.clip(npz["data"][c].astype(np.float32), 0.0, None)
                vals.append(np.log1p(data).reshape(-1))
            allv = np.concatenate(vals, 0)
            p1[c], p99[c] = np.percentile(allv, 1.0), np.percentile(allv, 99.0)
            if not np.isfinite(p99[c]) or abs(p99[c]-p1[c])<1e-7:
                p1[c], p99[c] = float(np.nanmin(allv)), float(np.nanmax(allv))
                if not np.isfinite(p1[c]) or not np.isfinite(p99[c]) or p99[c]<=p1[c]: p1[c], p99[c] = 0.0, 1.0
    return Scaler(p1, p99, True)

# ====================== DATASET ======================
class CaseDataset(Dataset):
    def __init__(self, npz_paths: List[str], scaler: Scaler) -> None:
        self.paths = npz_paths; self.scaler = scaler
    def __len__(self) -> int: return len(self.paths)
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        p = self.paths[idx]
        with np.load(p) as npz:
            data = npz["data"].astype(np.float32); meta = json.loads(str(npz["meta"]))
        x = self.scaler.transform(data)
        return torch.from_numpy(x), {"path": p, "meta": meta}

# ====================== MODEL ======================
class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__(); self.pad = nn.ReflectionPad2d(1)
        self.conv = nn.Conv2d(c_in, c_out, 3, padding=0); self.act = nn.LeakyReLU(0.1, inplace=True)
    def forward(self, x): return self.act(self.conv(self.pad(x)))

class Down(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__(); self.b1 = ConvBlock(c_in, c_out); self.b2 = ConvBlock(c_out, c_out)
        self.down = nn.Conv2d(c_out, c_out, 4, stride=2, padding=1); self.act = nn.LeakyReLU(0.1, inplace=True)
    def forward(self, x): x = self.b1(x); x = self.b2(x); skip = x; x = self.act(self.down(x)); return x, skip

class Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__(); self.b1 = ConvBlock(in_ch+skip_ch, out_ch); self.b2 = ConvBlock(out_ch, out_ch)
    def forward(self, x, skip): x = F.interpolate(x, size=skip.shape[-2:], mode="nearest"); x = torch.cat([x, skip], 1); x = self.b1(x); x = self.b2(x); return x

class MultiChannelVAE(nn.Module):
    def __init__(self, in_ch: int = 9, base: int = BASE_CH, latent_dim: int = LATENT_DIM, logvar_max: float = LOGVAR_MAX) -> None:
        super().__init__()
        self.in_ch, self.base, self.latent_dim, self.logvar_max = in_ch, base, latent_dim, float(logvar_max)
        self.d1 = Down(in_ch, base); self.d2 = Down(base, base*2); self.d3 = Down(base*2, base*4)
        self.fc_mu = None; self.fc_logvar_raw = None; self.fc_dec = None
        self.u1 = Up(base*4, base*2, base*2); self.u2 = Up(base*2, base, base)
        self.tail1 = ConvBlock(base, base//2); self.pad = nn.ReflectionPad2d(1); self.tail2 = nn.Conv2d(base//2, in_ch, 3, padding=0)
        self._enc_ch = None; self._enc_hw = None; self._in_hw = None

    @staticmethod
    def _pad_to_mult8(x):
        B,C,H,W = x.shape; ph=(8-(H%8))%8; pw=(8-(W%8))%8
        return (F.pad(x,(0,pw,0,ph),mode="reflect") if (ph or pw) else x), (ph,pw)

    def _mat_heads(self, flat_dim: int, device: torch.device):
        if self.fc_mu is None: self.fc_mu = nn.Linear(flat_dim, self.latent_dim).to(device)
        if self.fc_logvar_raw is None: self.fc_logvar_raw = nn.Linear(flat_dim, self.latent_dim).to(device)

    def _mat_dec(self, out_flat: int, device: torch.device):
        if self.fc_dec is None or self.fc_dec.out_features != out_flat: self.fc_dec = nn.Linear(self.latent_dim, out_flat).to(device)

    def encode(self, x):
        x,_ = self._pad_to_mult8(x); x,s1 = self.d1(x); x,s2 = self.d2(x); x,s3 = self.d3(x)
        B,C,H3,W3 = s3.shape; flat = torch.flatten(s3,1); self._mat_heads(flat.size(1), s3.device)
        mu = self.fc_mu(flat); logvar = torch.tanh(self.fc_logvar_raw(flat)) * LOGVAR_MAX
        self._enc_ch, self._enc_hw = C, (H3, W3); return mu, logvar, (s1,s2,s3)

    def reparam(self, mu, logvar, sample: bool=True): 
        if not sample: return mu
        std = (0.5*logvar).exp(); return mu + torch.randn_like(std)*std

    def decode(self, z, skips):
        s1,s2,s3 = skips; B = s3.size(0); C = self._enc_ch; H3,W3 = self._enc_hw
        if z.dim()==1: z=z.unsqueeze(0)
        if z.size(0)!=B: z = z.expand(B,-1)
        out_flat = C*H3*W3; self._mat_dec(out_flat, z.device)
        x = self.fc_dec(z).view(B,C,H3,W3); x = self.u1(x, s2); x = self.u2(x, s1)
        x = F.interpolate(x, scale_factor=2, mode="nearest"); x = self.tail1(x); x = self.tail2(self.pad(x))
        return torch.sigmoid(x)

    def forward(self, x, sample: bool=True):
        self._in_hw = x.shape[-2:]; mu,logvar,skips = self.encode(x); z = self.reparam(mu,logvar,sample)
        xhat = self.decode(z,skips); 
        if xhat.shape[-2:] != self._in_hw: xhat = F.interpolate(xhat, size=self._in_hw, mode="nearest")
        return xhat, mu, logvar
    def materialize(self, in_hw: Tuple[int,int], device: torch.device):
        with torch.no_grad(): _ = self.forward(torch.zeros(1, self.in_ch, in_hw[0], in_hw[1], device=device), sample=False)

# ====================== LOSS & TRAIN LOOP ======================
def beta_schedule(epoch: int, warmup_epochs: int = WARMUP_EPOCHS, beta_final: float = 1.0) -> float:
    t = epoch / max(1, warmup_epochs); t = max(0.0, min(1.0, t)); return beta_final * t

def train_one_epoch(model, dl, opt, scaler_amp, epoch: int) -> float:
    model.train(); losses=[]; beta = beta_schedule(epoch)
    for xb,_ in dl:
        xb = xb.to(DEVICE, non_blocking=True); opt.zero_grad(set_to_none=True)
        if USE_AMP and scaler_amp is not None and DEVICE=="cuda":
            with torch.cuda.amp.autocast():
                xhat,mu,logvar = model(xb, sample=True)
                recon = F.l1_loss(xhat, xb); kl = -0.5*torch.mean(1+logvar - mu.pow(2) - logvar.exp()); loss = recon + beta*kl
            scaler_amp.scale(loss).backward(); nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            scaler_amp.step(opt); scaler_amp.update()
        else:
            xhat,mu,logvar = model(xb, sample=True)
            recon = F.l1_loss(xhat, xb); kl = -0.5*torch.mean(1+logvar - mu.pow(2) - logvar.exp()); loss = recon + beta*kl
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM); opt.step()
        losses.append(float(recon.detach().cpu().item()))
    return float(np.mean(losses)) if losses else float("nan")

@torch.no_grad()
def validate(model, dl, epoch: int) -> Tuple[float,float]:
    model.eval(); losses_l1=[]; elbos=[]; beta = beta_schedule(epoch)
    for xb,_ in dl:
        xb = xb.to(DEVICE); xhat,mu,logvar = model(xb, sample=False)
        recon = F.l1_loss(xhat, xb); kl = -0.5*torch.mean(1+logvar - mu.pow(2) - logvar.exp()); elbo = recon + beta*kl
        losses_l1.append(float(recon.item())); elbos.append(float(elbo.item()))
    return float(np.mean(losses_l1)), float(np.mean(elbos))

# ====================== VISUALISIERUNG ======================
def _source_title_from_field(field_name: str) -> str:
    try: k = int(field_name.split("_")[1]); return f"Source {k} ({field_name})"
    except Exception: return field_name

def _colorbar_ticks_0_02_0_2() -> np.ndarray:
    return np.round(np.arange(0.0, 0.2001, 0.02), 2)

def plot_vstack_orig_recon_err_thesis(
    orig: np.ndarray,
    recon: np.ndarray,
    outpath: str,
    field_name: str,
    vmin: float = 0.0,
    vmax: float = 0.2,
) -> None:
    err = np.abs(orig - recon)
    ticks = _colorbar_ticks_0_02_0_2()
    titles = [
        f"{_source_title_from_field(field_name)} Original",
        f"{_source_title_from_field(field_name)} Reconstruction",
        f"{_source_title_from_field(field_name)} Error",
    ]

    fig, axes = plt.subplots(3, 1, figsize=(10, 10.2), sharex=True, sharey=True,
                             gridspec_kw={'hspace': 0.20})
    im_last = None
    for i, (img, title) in enumerate(zip([orig, recon, err], titles)):
        ax = axes[i]
        im_last = ax.imshow(np.clip(img, vmin, vmax), origin="lower",
                            extent=[0, ROOM_W, 0, ROOM_H], aspect="auto",
                            interpolation="bilinear", cmap="viridis",
                            vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=13, pad=6)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.yaxis.set_major_locator(MultipleLocator(1))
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

    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath, dpi=200)
    plt.close(fig)

@torch.no_grad()
def simple_latent_scatter_test(model: nn.Module, ds: Dataset, out_root: str) -> None:
    """Einfacher z1–z2 Scatter (μ) NUR Testset (Farbfallback: Index)."""
    device = next(model.parameters()).device
    viz_root = ensure_dir(os.path.join(out_root, "viz_test"))
    dl = DataLoader(ds, batch_size=32, shuffle=False, drop_last=False, pin_memory=True)

    mus: List[np.ndarray] = []; cols: List[float] = []
    for xb, meta_batch in dl:
        xb = xb.to(device); mu, _, _ = model.encode(xb)
        mus.append(mu.detach().cpu().numpy())
        metas = meta_batch.get("meta", [])
        if isinstance(metas, list):
            for i in range(mu.size(0)):
                m = metas[i] if i < len(metas) and isinstance(metas[i], dict) else {}
                val = m.get("Re", None)
                if val is None: val = m.get("ix", float(i))
                cols.append(float(val) if val is not None else float(i))
        else:
            cols.extend(list(map(float, range(mu.size(0)))))

    if not mus: return
    Z = np.concatenate(mus, 0)
    np.save(os.path.join(viz_root, "z_mu.npy"), Z)
    if Z.shape[1] < 2: return

    fig = plt.figure(figsize=(6,5))
    sc = plt.scatter(Z[:,0], Z[:,1], c=np.asarray(cols, float), s=16)
    plt.xlabel("z₁"); plt.ylabel("z₂"); plt.title("Latent Space (μ): z₁ vs. z₂")
    cb = plt.colorbar(sc); cb.set_label("Meta (Re / ix / Index)")
    plt.tight_layout()
    plt.savefig(os.path.join(viz_root, "latent_scatter_z1_z2.png"), dpi=200)
    plt.close(fig)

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

# ====================== EVAL & VIS ======================
@torch.no_grad()
def evaluate_and_save_case_outputs(model: nn.Module, ds_paths: List[str], scaler: Scaler,
                                   out_root: str, tag: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for p in ds_paths:
        try:
            with np.load(p) as npz:
                data_orig = npz["data"].astype(np.float32); meta = json.loads(str(npz["meta"]))
            x_scaled = scaler.transform(data_orig)
            t = torch.from_numpy(x_scaled[None, ...]).to(DEVICE)
            xhat_scaled, _, _ = model(t, sample=False)
            xhat_scaled_np = xhat_scaled.squeeze(0).detach().cpu().numpy()
            x_gt_orig = scaler.inverse_transform(x_scaled)
            x_hat_orig = scaler.inverse_transform(xhat_scaled_np)
            case_name = os.path.splitext(os.path.basename(p))[0]

            for ci, field in enumerate(FIELDS):
                gt_s, pr_s = x_scaled[ci], xhat_scaled_np[ci]
                gt_o, pr_o = x_gt_orig[ci], x_hat_orig[ci]
                rows.append({
                    "case": case_name, "field": field,
                    "mae_scaled": float(np.mean(np.abs(pr_s - gt_s))),
                    "mse_scaled": float(np.mean((pr_s - gt_s)**2)),
                    "mae_original": float(np.mean(np.abs(pr_o - gt_o))),
                    "mse_original": float(np.mean((pr_o - gt_o)**2)),
                    "Re": meta.get("Re", None), "ix": meta.get("ix", None), "iy": meta.get("iy", None),
                })
                if tag == 'test':
                    viz_root = ensure_dir(os.path.join(out_root, 'viz_test', case_name))
                    out_png = os.path.join(viz_root, f"{field}_orig-recon-err.png")
                    plot_vstack_orig_recon_err_thesis(gt_o, pr_o, out_png, field_name=field, vmin=0.0, vmax=0.2)
        except Exception as e:
            log(f"[WARN] Eval-Fehler bei {os.path.basename(p)}: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_root, f"metrics_{tag}.csv"), index=False)
    return df

# ====================== MAIN ======================
def main() -> None:
    run_dir = ensure_dir(os.path.join(OUT_DIR, ts()))
    try:
        set_seed(SEED); log(f"[INFO] Device: {DEVICE}"); log(f"[INFO] Output: {run_dir}")

        npz_paths = scan_and_cache_all_recursive(DATA_DIR, FIELDS)
        split = split_casewise(npz_paths, seed=SEED, ratios=(0.7, 0.15, 0.15))
        log(f"[SPLIT] train={len(split.train)} | val={len(split.val)} | test={len(split.test)}")

        scaler = fit_scaler_from_train(split.train)
        save_json(scaler.to_json(), os.path.join(run_dir, SCALER_JSON))

        ds_tr, ds_va, ds_te = CaseDataset(split.train, scaler), CaseDataset(split.val, scaler), CaseDataset(split.test, scaler)
        dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True, drop_last=False, pin_memory=True)
        dl_va = DataLoader(ds_va, batch_size=1, shuffle=False, drop_last=False, pin_memory=True)

        model = MultiChannelVAE(in_ch=len(FIELDS), base=BASE_CH, latent_dim=LATENT_DIM, logvar_max=LOGVAR_MAX).to(DEVICE)
        model.materialize((RES_H, RES_W), torch.device(DEVICE))

        opt = torch.optim.Adam(model.parameters(), lr=LR_INIT, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=ETA_MIN)
        scaler_amp = torch.cuda.amp.GradScaler(enabled=(USE_AMP and DEVICE == "cuda"))

        history = {"train_L1": [], "val_L1": [], "val_ELBO": []}
        best_val = float("inf")
        best_path = os.path.join(run_dir, BEST_CKPT); last_path = os.path.join(run_dir, LAST_CKPT)

        for ep in range(EPOCHS):
            tr_l1 = train_one_epoch(model, dl_tr, opt, scaler_amp, ep)
            va_l1, va_elbo = validate(model, dl_va, ep)
            sched.step()
            history["train_L1"].append(tr_l1); history["val_L1"].append(va_l1); history["val_ELBO"].append(va_elbo)
            log(f"[E{ep:03d}] train_L1={tr_l1:.4f} | val_L1={va_l1:.4f} | val_ELBO={va_elbo:.4f} | beta={beta_schedule(ep):.3f}")
            if va_l1 < best_val - 1e-6: best_val = va_l1; torch.save(model.state_dict(), best_path)
            torch.save(model.state_dict(), last_path)

        save_json(history, os.path.join(run_dir, HISTORY_JSON))
        plt.figure(figsize=(10,4)); plt.plot(history["train_L1"], label="train L1"); plt.plot(history["val_L1"], label="val L1")
        plt.xlabel("Epoch"); plt.ylabel("L1"); plt.title("Training"); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(run_dir, "curve_l1.png"), dpi=160); plt.close()
        plt.figure(figsize=(10,4)); plt.plot(history["val_ELBO"], label="val ELBO")
        plt.xlabel("Epoch"); plt.ylabel("ELBO"); plt.title("Validation"); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(run_dir, "curve_elbo.png"), dpi=160); plt.close()

        model.load_state_dict(torch.load(best_path, map_location=DEVICE)); model.eval()
        log("[STEP] Eval + Visuals …")
        df_tr = evaluate_and_save_case_outputs(model, split.train, scaler, run_dir, tag="train")
        df_va = evaluate_and_save_case_outputs(model, split.val,   scaler, run_dir, tag="val")
        df_te = evaluate_and_save_case_outputs(model, split.test,  scaler, run_dir, tag="test")

        # Latent (einfacher z1–z2 Plot nur Test)
        simple_latent_scatter_test(model, ds_te, run_dir)

        # NEU: PCA+KMeans Cluster über ALLE Cases (Train+Val+Test)
        latent_space_cluster_all_cases(model, [ds_tr, ds_va, ds_te], run_dir, n_clusters=9, batch_size=64)

        # Summaries
        for tag, df in [("train", df_tr), ("val", df_va), ("test", df_te)]:
            g = df.groupby("field").agg(mae_scaled_mean=("mae_scaled","mean"),
                                        mse_scaled_mean=("mse_scaled","mean"),
                                        mae_original_mean=("mae_original","mean"),
                                        mse_original_mean=("mse_original","mean")).reset_index()
            g.to_csv(os.path.join(run_dir, f"metrics_summary_{tag}.csv"), index=False)

        log(f"[DONE] Alle Ergebnisse in: {run_dir}")

    except Exception as e:
        err = f"[ERROR] {type(e).__name__}: {e}\n{traceback.format_exc()}"; print(err)
        try:
            with open(os.path.join(run_dir, "error.log"), "w", encoding="utf-8") as f: f.write(err)
        except Exception: pass
        raise

if __name__ == "__main__":
    main()
