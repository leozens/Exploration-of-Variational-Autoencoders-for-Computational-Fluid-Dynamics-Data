# -*- coding: utf-8 -*-


from __future__ import annotations

import os, re, json, time, math, glob, random, warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # Spyder-safe: nur speichern, nicht anzeigen
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ====================== USER SETUP ======================
DATASET_MODE: str = "dataset1"   # "dataset1" | "dataset2"

# Pfade (anpassen)
DATA_DIR_DS1: str = r"C:\Users\lezens\Desktop\Masterarbeit\Abgabe\Datensets\DatenSet1Neu"
DATA_DIR_DS2: str = r"C:\Users\lezens\Desktop\Masterarbeit\Abgabe\Datensets\DatenSet2Neu"
OUT_ROOT:     str = r"C:\Users\lezens\Desktop\Masterarbeit\Abgabe\BigFinal\ßVAE\DS2"

# Spalten / Raster / Felder
X_COL: str = "X (m)"
Y_COL: str = "Y (m)"
ROOM_W, ROOM_H = 9.0, 3.0
RES_W, RES_H   = 384, 128  # (W,H)
FIELDS: List[str] = [f"ps_{i:02d}" for i in range(1, 10)]  # 9 Kanäle

# Training / Schedules
EPOCHS: int        = 200
BATCH_SIZE: int    = 4
LR_INIT: float     = 1e-3
ETA_MIN: float     = 1e-5
WEIGHT_DECAY: float = 0.0
USE_AMP: bool      = False
GRAD_CLIP_NORM: float = 0.5
SEED: int          = 42

# β-VAE – langsamer Anstieg (HOLD + Cosine Ramp)
BETA_FINAL: float     = 4.0      # Ziel-β
BETA_HOLD_EPOCHS: int = 20       # Epochen mit β=0.0
BETA_RAMP_EPOCHS: int = 200      # Cosine-Ramp 0→β_final über diese Epochen
LOGVAR_MAX: float     = 2.0

# Early-Stopping Kontrolle
ES_MIN_EPOCHS: int = 0
ES_ACTIVATE_AFTER_BETA_FINAL: int = 10
ES_PATIENCE: int = 20

# Modell
BASE_CH: int     = 48
LATENT_DIM: int  = 9   # thesis-konform

# Sonstiges
CACHE_DIRNAME: str = "_cache_npz"
HISTORY_JSON:  str = "history.json"
SCALER_JSON:   str = "scaler.json"
BEST_CKPT:     str = "best.pt"
LAST_CKPT:     str = "last.pt"

DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

# ====================== UTILS ======================
def ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S")

def set_seed(seed: int = SEED) -> None:
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True); return path

def save_json(obj: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f: json.dump(obj, f, indent=2, ensure_ascii=False)

def log(msg: str) -> None:
    print(msg, flush=True)

# ====================== Interpolation (Delaunay + NN-Fallback) ======================
def _stencil_dir(data_dir: str) -> str:
    p = os.path.join(data_dir, CACHE_DIRNAME, "_stencils")
    os.makedirs(p, exist_ok=True)
    return p

def _stencil_path_for_csv(csv_path: str, data_dir: str) -> str:
    if DATASET_MODE == "dataset1":
        rel = os.path.basename(csv_path)
    else:
        rel = os.path.relpath(csv_path, data_dir).replace(os.sep, "__")
    base = os.path.splitext(rel)[0]
    return os.path.join(_stencil_dir(data_dir), f"{base}__{RES_W}x{RES_H}.stencil.npz")

try:
    from scipy.spatial import cKDTree
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

def _build_stencil(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gx = np.linspace(0.0, ROOM_W, RES_W); gy = np.linspace(0.0, ROOM_H, RES_H)
    GX, GY = np.meshgrid(gx, gy)
    tri = mtri.Triangulation(x, y)
    finder = tri.get_trifinder()
    tri_idx = finder(GX, GY).astype(np.int64).ravel()  # -1 außerhalb
    simplices = tri.triangles.astype(np.int64)

    v = simplices[np.clip(tri_idx, 0, simplices.shape[0]-1)]
    X = tri.x; Y = tri.y
    x0,y0 = X[v[:,0]], Y[v[:,0]]
    x1,y1 = X[v[:,1]], Y[v[:,1]]
    x2,y2 = X[v[:,2]], Y[v[:,2]]

    A11 = (x1 - x0); A12 = (x2 - x0)
    A21 = (y1 - y0); A22 = (y2 - y0)
    det = A11*A22 - A12*A21
    RX = GX.ravel() - x0
    RY = GY.ravel() - y0
    det = np.where(np.abs(det) < 1e-20, 1e-20, det)
    w1 = ( A22*RX - A12*RY) / det
    w2 = (-A21*RY + A11*RX) / det
    w0 = 1.0 - w1 - w2

    m_out = tri_idx < 0
    w0[m_out] = np.nan; w1[m_out] = np.nan; w2[m_out] = np.nan

    nn_idx = np.full(w0.shape, -1, dtype=np.int32)
    if m_out.any():
        if _HAS_SCIPY:
            tree = cKDTree(np.c_[x, y])
            qx = GX.ravel()[m_out]; qy = GY.ravel()[m_out]
            _, idx = tree.query(np.c_[qx, qy], k=1, workers=-1)
            nn_idx[m_out] = idx.astype(np.int32)
        else:
            XY = np.c_[x.astype(np.float32), y.astype(np.float32)]
            Q  = np.c_[GX.ravel()[m_out].astype(np.float32), GY.ravel()[m_out].astype(np.float32)]
            for j, q in enumerate(Q):
                d2 = np.sum((XY - q)**2, axis=1)
                nn_idx[np.where(m_out)[0][j]] = int(np.argmin(d2))

    return v.astype(np.int32), w0.astype(np.float32), w1.astype(np.float32), w2.astype(np.float32), nn_idx

def _load_or_make_stencil(csv_path: str, data_dir: str, x: np.ndarray, y: np.ndarray):
    spath = _stencil_path_for_csv(csv_path, data_dir)
    if os.path.exists(spath):
        try:
            with np.load(spath) as d:
                return d["v"], d["w0"], d["w1"], d["w2"], d.get("nn_idx", np.full(d["w0"].shape, -1, dtype=np.int32))
        except Exception:
            pass
    v, w0, w1, w2, nn_idx = _build_stencil(x, y)
    os.makedirs(os.path.dirname(spath), exist_ok=True)
    np.savez_compressed(spath, v=v, w0=w0, w1=w1, w2=w2, nn_idx=nn_idx)
    return v, w0, w1, w2, nn_idx

def _interp_with_stencil(z: np.ndarray, stencil) -> np.ndarray:
    v, w0, w1, w2, nn_idx = stencil
    z = z.astype(np.float32)
    out = np.empty_like(w0, dtype=np.float32)
    m_out = np.isnan(w0) | np.isnan(w1) | np.isnan(w2)
    inside = ~m_out
    out[inside] = w0[inside]*z[v[inside,0]] + w1[inside]*z[v[inside,1]] + w2[inside]*z[v[inside,2]]
    if m_out.any():
        out[m_out] = z[nn_idx[m_out]]
    return out.reshape(RES_H, RES_W)

# ====================== Caching & Datenscan ======================
@dataclass
class CaseItem:
    csv_path: str
    cache_path: str
    name: str
    data_dir: str

def _cache_path_for_ds1(csv_path: str, data_dir: str) -> str:
    cache_root = os.path.join(data_dir, CACHE_DIRNAME)
    base = os.path.splitext(os.path.basename(csv_path))[0]
    return os.path.join(cache_root, f"{base}__{RES_W}x{RES_H}.npz")

def _cache_path_for_ds2(csv_path: str, data_dir: str) -> str:
    cache_root = os.path.join(data_dir, CACHE_DIRNAME)
    rel = os.path.relpath(csv_path, data_dir)
    base = os.path.splitext(rel)[0].replace(os.sep, "__")
    return os.path.join(cache_root, f"{base}__{RES_W}x{RES_H}.npz")

def scan_dataset() -> Tuple[List[CaseItem], str, str]:
    assert DATASET_MODE in ("dataset1", "dataset2")
    data_dir = DATA_DIR_DS1 if DATASET_MODE == "dataset1" else DATA_DIR_DS2
    if DATASET_MODE == "dataset1":
        csv_paths = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    else:
        csv_paths = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    assert len(csv_paths) > 0, f"Keine CSVs gefunden unter: {data_dir}"
    out_dir = ensure_dir(os.path.join(OUT_ROOT, f"ds{'1' if DATASET_MODE=='dataset1' else '2'}_{ts()}"))

    items: List[CaseItem] = []
    for p in csv_paths:
        if DATASET_MODE == "dataset1":
            cache_path = _cache_path_for_ds1(p, data_dir)
            name = os.path.basename(p)
        else:
            cache_path = _cache_path_for_ds2(p, data_dir)
            name = os.path.basename(p)
        items.append(CaseItem(csv_path=p, cache_path=cache_path, name=name, data_dir=data_dir))
    return items, out_dir, data_dir

def try_load_cache(cache_path: str) -> Optional[np.ndarray]:
    if os.path.exists(cache_path):
        try:
            with np.load(cache_path) as z:
                if "data" in z:
                    arr = z["data"].astype(np.float32)
                    if arr.ndim == 3 and arr.shape[0] == len(FIELDS):
                        return arr
        except Exception:
            pass
    return None

def build_cache_from_csv(csv_path: str, cache_path: str, data_dir: str) -> np.ndarray:
    df = pd.read_csv(csv_path, sep=None, engine="python")
    df.columns = (df.columns
                  .str.replace("\ufeff", "", regex=False)
                  .str.replace("\xa0", " ", regex=False)
                  .str.strip())
    if X_COL not in df.columns or Y_COL not in df.columns:
        raise KeyError(f"Spalten '{X_COL}'/'{Y_COL}' fehlen in {csv_path}")

    x = df[X_COL].to_numpy(dtype=np.float64)
    y = df[Y_COL].to_numpy(dtype=np.float64)
    stencil = _load_or_make_stencil(csv_path, data_dir, x, y)

    out = np.zeros((len(FIELDS), RES_H, RES_W), dtype=np.float32)
    for i, ch in enumerate(FIELDS):
        if ch not in df.columns:
            raise KeyError(f"Feld '{ch}' fehlt in {csv_path}")
        v = df[ch].to_numpy(dtype=np.float64)
        Zi = _interp_with_stencil(v, stencil)
        out[i] = Zi.astype(np.float32)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, data=out)
    return out

# ====================== Split & Scaler ======================
@dataclass
class Split:
    train: List[CaseItem]
    val:   List[CaseItem]
    test:  List[CaseItem]

def split_casewise(items: List[CaseItem], seed: int = SEED, ratios=(0.7, 0.15, 0.15)) -> Split:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(items)); rng.shuffle(idx)
    n = len(idx); n_tr = int(ratios[0]*n); n_va = int(ratios[1]*n)
    tr_idx = idx[:n_tr]; va_idx = idx[n_tr:n_tr+n_va]; te_idx = idx[n_tr+n_va:]
    get = lambda I: [items[i] for i in I]
    return Split(train=get(tr_idx), val=get(va_idx), test=get(te_idx))

@dataclass
class ImageScaler:
    p1: np.ndarray
    p99: np.ndarray
    def to_json(self) -> Dict[str, Any]:
        return {"p1": self.p1.tolist(), "p99": self.p99.tolist()}
    @staticmethod
    def from_json(d: Dict[str, Any]) -> "ImageScaler":
        return ImageScaler(p1=np.array(d["p1"], dtype=np.float32), p99=np.array(d["p99"], dtype=np.float32))
    def transform01(self, x_log: np.ndarray) -> np.ndarray:
        x = (x_log - self.p1[None, :, None, None]) / (self.p99 - self.p1)[None, :, None, None]
        return np.clip(x, 0.0, 1.0)
    def inverse01_to_log(self, x01: np.ndarray) -> np.ndarray:
        return x01 * (self.p99 - self.p1)[None, :, None, None] + self.p1[None, :, None, None]

def fit_scaler_from_train(train_items: List[CaseItem]) -> ImageScaler:
    vals = []
    for it in train_items:
        arr = try_load_cache(it.cache_path)
        if arr is None: arr = build_cache_from_csv(it.csv_path, it.cache_path, it.data_dir)
        logv = np.log1p(np.clip(arr, 0.0, None)).astype(np.float32)[None, ...]  # (1,C,H,W)
        vals.append(logv)
    big = np.concatenate(vals, axis=0)  # (N,C,H,W)
    C = big.shape[1]
    p1  = np.zeros(C, dtype=np.float32)
    p99 = np.zeros(C, dtype=np.float32)
    flat = big.transpose(1,0,2,3).reshape(C, -1)
    for c in range(C):
        p1[c]  = np.percentile(flat[c], 1.0)
        p99[c] = np.percentile(flat[c], 99.0)
        if p99[c] <= p1[c]: p99[c] = p1[c] + 1e-6
    return ImageScaler(p1=p1, p99=p99)

# ====================== Dataset / Loader ======================
class CaseDataset(Dataset):
    def __init__(self, items: List[CaseItem], scaler: ImageScaler):
        self.items = items; self.scaler = scaler
    def __len__(self) -> int: return len(self.items)
    def __getitem__(self, idx: int):
        it = self.items[idx]
        arr = try_load_cache(it.cache_path)
        if arr is None: arr = build_cache_from_csv(it.csv_path, it.cache_path, it.data_dir)
        logv = np.log1p(np.clip(arr, 0.0, None)).astype(np.float32)[None, ...]  # (1,C,H,W)
        x01  = self.scaler.transform01(logv)[0]                                  # (C,H,W)
        return torch.from_numpy(x01).float(), {"name": it.name}

# ====================== Modell (General VAE) ======================
class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.pad = nn.ReflectionPad2d(1)
        self.conv = nn.Conv2d(c_in, c_out, 3, padding=0)
        self.act  = nn.LeakyReLU(0.1, inplace=True)
    def forward(self, x): return self.act(self.conv(self.pad(x)))

class Down(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.b1 = ConvBlock(c_in, c_out)
        self.b2 = ConvBlock(c_out, c_out)
        self.ds = nn.Conv2d(c_out, c_out, kernel_size=4, stride=2, padding=1)  # stride-2
    def forward(self, x):
        x = self.b1(x); x = self.b2(x)
        skip = x
        x = self.ds(x)
        return x, skip

class Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.b1 = ConvBlock(in_ch + skip_ch, out_ch)
        self.b2 = ConvBlock(out_ch, out_ch)
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        x = torch.cat([x, skip], dim=1)
        x = self.b1(x); x = self.b2(x)
        return x

class BetaVAE(nn.Module):
    def __init__(self, in_ch: int = 9, base: int = BASE_CH, latent_dim: int = LATENT_DIM, logvar_max: float = LOGVAR_MAX):
        super().__init__()
        self.in_ch, self.base, self.latent_dim = in_ch, base, latent_dim
        self.logvar_max = float(logvar_max)
        # Encoder
        self.d1 = Down(in_ch, base)
        self.d2 = Down(base, base*2)
        self.d3 = Down(base*2, base*4)
        self._enc_ch: Optional[int] = None
        self._enc_hw: Optional[Tuple[int,int]] = None
        # Heads
        self.fc_mu: Optional[nn.Linear] = None
        self.fc_logvar_raw: Optional[nn.Linear] = None
        self.fc_dec: Optional[nn.Linear] = None
        # Decoder (korrekte Skip-Kanäle)
        self.u1 = Up(base*4, base*4, base*2)
        self.u2 = Up(base*2, base*2, base)
        self.tail1 = ConvBlock(base*2, base)  # nach concat mit skip1
        self.pad   = nn.ReflectionPad2d(1)
        self.tail2 = nn.Conv2d(base, in_ch, kernel_size=3, padding=0)
        self.out_act = nn.Sigmoid()

    @staticmethod
    def _pad_to_mult8(x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int,int]]:
        B, C, H, W = x.shape
        ph = (8 - (H % 8)) % 8
        pw = (8 - (W % 8)) % 8
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        return x, (ph, pw)

    @staticmethod
    def _unpad(x: torch.Tensor, pad: Tuple[int,int]) -> torch.Tensor:
        ph, pw = pad
        if ph or pw: x = x[..., :x.shape[-2]-ph, :x.shape[-1]-pw]
        return x

    def materialize(self, in_hw: Tuple[int,int], device: torch.device):
        with torch.no_grad():
            dummy = torch.zeros(1, self.in_ch, in_hw[0], in_hw[1], device=device)
            dummy, _ = self._pad_to_mult8(dummy)
            x, s1 = self.d1(dummy)
            x, s2 = self.d2(x)
            x, s3 = self.d3(x)
            self._enc_ch = x.shape[1]
            self._enc_hw = (x.shape[2], x.shape[3])
            feat_dim = self._enc_ch * self._enc_hw[0] * self._enc_hw[1]
            self.fc_mu = nn.Linear(feat_dim, self.latent_dim).to(device)
            self.fc_logvar_raw = nn.Linear(feat_dim, self.latent_dim).to(device)
            self.fc_dec = nn.Linear(self.latent_dim, feat_dim).to(device)

    def encode(self, x):
        x, skip1 = self.d1(x)
        x, skip2 = self.d2(x)
        x, skip3 = self.d3(x)
        flat = torch.flatten(x, 1)
        mu = self.fc_mu(flat)
        logvar = torch.tanh(self.fc_logvar_raw(flat)) * self.logvar_max
        return mu, logvar, (skip1, skip2, skip3)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, skips, out_size: Tuple[int,int], unpad: Tuple[int,int]):
        Hc, Wc = self._enc_hw
        x = self.fc_dec(z).view(-1, self._enc_ch, Hc, Wc)
        s1, s2, s3 = skips
        x = self.u1(x, s3)
        x = self.u2(x, s2)
        x = F.interpolate(x, size=s1.shape[-2:], mode="nearest")
        x = torch.cat([x, s1], dim=1)
        x = self.tail1(x)
        x = self.out_act(self.tail2(self.pad(x)))
        x = F.interpolate(x, size=out_size, mode="nearest")
        x = self._unpad(x, unpad)
        return x

    def forward(self, x, out_size: Tuple[int,int]):
        x, pad = self._pad_to_mult8(x)
        mu, logvar, skips = self.encode(x)
        z = self.reparameterize(mu, logvar)
        xr = self.decode(z, skips, out_size=out_size, unpad=pad)
        return xr, mu, logvar

# ====================== Loss & β-Schedule ======================
def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor, free_bits: float = 0.02) -> torch.Tensor:
    assert mu.dim() == 2 and mu.shape[1] == LATENT_DIM, f"mu shape {mu.shape}, expected [B,{LATENT_DIM}]"
    assert logvar.shape == mu.shape, f"logvar shape {logvar.shape}, expected {mu.shape}"
    kl_i = 0.5 * (torch.exp(logvar) + mu**2 - 1.0 - logvar)  # [B, D]
    if free_bits is not None and free_bits > 0:
        kl_i = torch.maximum(kl_i, torch.full_like(kl_i, free_bits))  # per-dim floor
    return kl_i.sum(dim=1).mean()

def beta_schedule(epoch: int, beta_final: float = BETA_FINAL,
                  hold: int = BETA_HOLD_EPOCHS, ramp: int = BETA_RAMP_EPOCHS) -> float:
    if epoch < hold: return 0.0
    t = epoch - hold
    if t < ramp:
        s = 0.5 * (1 - math.cos(math.pi * t / float(max(1, ramp))))
        return beta_final * s
    return beta_final

# ====================== Train / Val ======================
def train_one_epoch(model: BetaVAE, dl: DataLoader, opt, scaler_amp, epoch: int) -> Tuple[float,float,float]:
    model.train()
    m_l1 = m_kl = m_elbo = 0.0; steps = 0
    beta = beta_schedule(epoch)
    for x, _info in dl:
        x = x.to(DEVICE, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        if USE_AMP and isinstance(scaler_amp, torch.cuda.amp.GradScaler) and DEVICE == "cuda":
            with torch.cuda.amp.autocast():
                xr, mu, logvar = model(x, out_size=(RES_H, RES_W))
                l1 = F.l1_loss(xr, x, reduction="mean")
            mu_ = mu.float().clamp_(-8.0, 8.0)
            logvar_ = logvar.float()
            kl = kl_divergence(mu_, logvar_)
            loss = l1 + beta * kl
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(opt)
            if GRAD_CLIP_NORM is not None:
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            scaler_amp.step(opt); scaler_amp.update()
        else:
            xr, mu, logvar = model(x, out_size=(RES_H, RES_W))
            l1 = F.l1_loss(xr, x, reduction="mean")
            mu_ = mu.float().clamp_(-8.0, 8.0)
            logvar_ = logvar.float()
            kl = kl_divergence(mu_, logvar_)
            loss = l1 + beta * kl
            loss.backward()
            if GRAD_CLIP_NORM is not None:
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            opt.step()
        m_l1 += float(l1.item()); m_kl += float(kl.item()); m_elbo += float((l1 + beta*kl).item()); steps += 1
    return m_l1/steps, m_kl/steps, m_elbo/steps

@torch.no_grad()
def validate(model: BetaVAE, dl: DataLoader, epoch: int) -> Tuple[float, float, float]:
    model.eval()
    m_l1 = m_kl = m_elbo = 0.0; steps = 0
    beta = beta_schedule(epoch)
    for x, _info in dl:
        x = x.to(DEVICE, non_blocking=True)
        xr, mu, logvar = model(x, out_size=(RES_H, RES_W))
        l1 = F.l1_loss(xr, x, reduction="mean")
        mu_ = mu.float().clamp_(-8.0, 8.0)
        logvar_ = logvar.float()
        kl = kl_divergence(mu_, logvar_)
        elbo = l1 + beta * kl
        m_l1 += float(l1.item()); m_kl += float(kl.item()); m_elbo += float(elbo.item()); steps += 1
    return m_l1/steps, m_kl/steps, m_elbo/steps

# ====================== DS2-Style Visuals ======================
def _source_title_from_field(field_name: str) -> str:
    try:
        k = int(field_name.split("_")[1]); return f"Source {k} ({field_name})"
    except Exception:
        return field_name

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
def evaluate_and_save_case_outputs_beta(model: nn.Module, items: List[CaseItem], scaler: ImageScaler,
                                        out_root: str, tag: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for it in items:
        try:
            arr = try_load_cache(it.cache_path)
            if arr is None:
                arr = build_cache_from_csv(it.csv_path, it.cache_path, it.data_dir)
            # log-space arrays
            logv = np.log1p(np.clip(arr, 0.0, None)).astype(np.float32)[None, ...]  # (1,C,H,W)
            x01  = scaler.transform01(logv)[0]                                      # (C,H,W)
            t = torch.from_numpy(x01[None, ...]).to(DEVICE)                         # (1,C,H,W)
            xhat01, _, _ = model(t, out_size=(RES_H, RES_W))
            xhat01_np = xhat01.squeeze(0).detach().cpu().numpy()

            # Zurück in Original-Skala
            gt_log = scaler.inverse01_to_log(x01[None, ...])        # (1,C,H,W) log
            pr_log = scaler.inverse01_to_log(xhat01_np[None, ...])
            gt_orig = np.expm1(gt_log)[0]                           # (C,H,W)
            pr_orig = np.expm1(pr_log)[0]

            case_name = it.name

            for ci, field in enumerate(FIELDS):
                gt_s = x01[ci]; pr_s = xhat01_np[ci]
                gt_o = gt_orig[ci]; pr_o = pr_orig[ci]
                rows.append({
                    "case": case_name, "field": field,
                    "mae_scaled": float(np.mean(np.abs(pr_s - gt_s))),
                    "mse_scaled": float(np.mean((pr_s - gt_s)**2)),
                    "mae_original": float(np.mean(np.abs(pr_o - gt_o))),
                    "mse_original": float(np.mean((pr_o - gt_o)**2)),
                })
                if tag == 'test':
                    viz_root = ensure_dir(os.path.join(out_root, 'viz_test', case_name))
                    out_png = os.path.join(viz_root, f"{field}_orig-recon-err.png")
                    plot_vstack_orig_recon_err_thesis(gt_o, pr_o, out_png, field_name=field, vmin=0.0, vmax=0.2)
        except Exception as e:
            log(f"[WARN] Eval-Fehler bei {os.path.basename(it.csv_path)}: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_root, f"metrics_{tag}.csv"), index=False)
    return df

@torch.no_grad()
def simple_latent_scatter_test(model: nn.Module, ds: Dataset, out_root: str) -> None:
    device = next(model.parameters()).device
    viz_root = ensure_dir(os.path.join(out_root, "viz_test"))
    dl = DataLoader(ds, batch_size=32, shuffle=False, drop_last=False, pin_memory=True)

    mus: List[np.ndarray] = []; cols: List[float] = []
    i_global = 0
    for xb, meta_batch in dl:
        xb = xb.to(device); mu, _, _ = model.encode(xb)
        mus.append(mu.detach().cpu().numpy())
        for _ in range(mu.size(0)):
            cols.append(float(i_global)); i_global += 1

    if not mus: return
    Z = np.concatenate(mus, 0)
    np.save(os.path.join(viz_root, "z_mu.npy"), Z)
    if Z.shape[1] < 2: return

    fig = plt.figure(figsize=(6,5))
    sc = plt.scatter(Z[:,0], Z[:,1], c=np.asarray(cols, float), s=16)
    plt.xlabel("z₁"); plt.ylabel("z₂"); plt.title("Latent Space (μ): z₁ vs. z₂")
    cb = plt.colorbar(sc); cb.set_label("Index")
    plt.tight_layout()
    plt.savefig(os.path.join(viz_root, "latent_scatter_z1_z2.png"), dpi=200)
    plt.close(fig)

# scikit-learn optional
_SK_OK = True
try:
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
except Exception:
    _SK_OK = False
    
    
@torch.no_grad()
def latent_scatter_mu_color_mae_beta(model: nn.Module, ds: Dataset, scaler_img: ImageScaler, out_root: str, batch_size: int = 32) -> None:
    device = next(model.parameters()).device
    viz_root = ensure_dir(os.path.join(out_root, "viz_test"))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=True)

    mus: List[np.ndarray] = []; maes: List[float] = []
    for xb, _ in dl:
        xb = xb.to(device)
        mu, _, _ = model.encode(xb)
        xhat, _, _ = model(xb, out_size=(RES_H, RES_W))
        xb_np = xb.detach().cpu().numpy()
        xh_np = xhat.detach().cpu().numpy()
        # MAE auf Originalskala
        for i in range(xb_np.shape[0]):
            gt_o = np.expm1(scaler_img.inverse01_to_log(xb_np[i:i+1]))[0]
            pr_o = np.expm1(scaler_img.inverse01_to_log(xh_np[i:i+1]))[0]
            maes.append(float(np.mean(np.abs(pr_o - gt_o))))
        mus.append(mu.detach().cpu().numpy())

    if not mus: return
    Z = np.concatenate(mus, 0); C = np.asarray(maes, float)
    np.save(os.path.join(viz_root, "z_mu.npy"), Z); np.save(os.path.join(viz_root, "z_color_mae.npy"), C)
    if Z.shape[1] < 2: return
    plt.figure(figsize=(6.5,5.5))
    sc = plt.scatter(Z[:,0], Z[:,1], c=C, s=22)
    plt.xlabel("z₁"); plt.ylabel("z₂"); plt.title("Latent Space (μ): z₁ vs. z₂ (β-VAE)")
    cb = plt.colorbar(sc); cb.set_label("Reconstruction MAE (orig)")
    plt.tight_layout(); plt.savefig(os.path.join(viz_root, "latent_scatter_z1_z2_mae.png"), dpi=220); plt.close()


@torch.no_grad()
def latent_space_cluster_all_cases(
    model: nn.Module,
    datasets: List[Dataset],
    out_root: str,
    n_clusters: int = 9,         # <- k=9
    batch_size: int = 64,
) -> None:
    device = next(model.parameters()).device
    viz_root = ensure_dir(os.path.join(out_root, "viz_test"))

    mus: List[np.ndarray] = []
    for ds in datasets:
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=True)
        for xb, _ in dl:
            xb = xb.to(device)
            mu, _, _ = model.encode(xb)
            mus.append(mu.detach().cpu().numpy())

    if not mus:
        log("[LATENT-CLUSTER] keine μ – skip."); return

    Z = np.concatenate(mus, axis=0)  # [N, zdim]

    # Standardisierung vor PCA/KMeans
    scaler = StandardScaler()
    Zstd = scaler.fit_transform(Z)

    # PCA (2D) für Plot
    pca = PCA(n_components=2, random_state=SEED)
    Z2 = pca.fit_transform(Zstd)
    var = pca.explained_variance_ratio_
    var_txt = f"{var[0]*100:.1f}% / {var[1]*100:.1f}%"

    # KMeans im standardisierten vollen Raum
    k = int(n_clusters)
    kmeans = KMeans(n_clusters=k, random_state=SEED, n_init="auto")
    labels = kmeans.fit_predict(Zstd)

    # Silhouette
    try:
        sil = float(silhouette_score(Zstd, labels))
    except Exception:
        sil = float("nan")

    # Save arrays + meta
    np.save(os.path.join(viz_root, "latent_mu_all.npy"), Z)
    np.save(os.path.join(viz_root, "latent_mu_std.npy"), Zstd)
    np.save(os.path.join(viz_root, "latent_mu_pca2.npy"), Z2)
    np.save(os.path.join(viz_root, f"latent_clusters_k{k}.npy"), labels)
    with open(os.path.join(viz_root, "latent_cluster_info.json"), "w", encoding="utf-8") as f:
        json.dump({"k": k, "silhouette": sil, "explained_variance_ratio": var.tolist()}, f, indent=2)

    # Plot
    cmap = plt.get_cmap("tab10", k) if k<=10 else (plt.get_cmap("tab20", k) if k<=20 else plt.get_cmap("viridis", k))
    fig = plt.figure(figsize=(7.5,5.8)); ax = plt.gca()
    sc = ax.scatter(Z2[:,0], Z2[:,1], c=labels, s=18, cmap=cmap)
    ax.set_xlabel(f"PCA-1 (μ) – {var[0]*100:.1f}%"); ax.set_ylabel(f"PCA-2 (μ) – {var[1]*100:.1f}%")
    cbar = plt.colorbar(sc, ticks=np.arange(k)); cbar.set_label("Cluster")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.5)
    plt.tight_layout()
    out_png = os.path.join(viz_root, f"latent_cluster_pca2_k{k}.png")
    plt.savefig(out_png, dpi=220); plt.close(fig)
    log(f"[LATENT-CLUSTER] k={k}, silhouette={sil:.3f} | {out_png}")

# ====================== History-Plots ======================
def plot_history(hist: Dict[str, List[float]], out_dir: str):
    plt.figure(figsize=(10,4))
    plt.plot(hist["train_L1"], label="train L1")
    plt.plot(hist["val_L1"], label="val L1")
    plt.xlabel("Epoch"); plt.ylabel("L1"); plt.title("Training"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "curve_l1.png"), dpi=160); plt.close()

    plt.figure(figsize=(10,4))
    plt.plot(hist["val_ELBO"], label="val ELBO")
    plt.xlabel("Epoch"); plt.ylabel("ELBO (L1 + β·KL)"); plt.title("Validation"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "curve_elbo.png"), dpi=160); plt.close()

    plt.figure(figsize=(10,4))
    plt.plot(hist["val_KL"], label="val KL")
    plt.xlabel("Epoch"); plt.ylabel("KL"); plt.title("Validation KL"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "curve_kl.png"), dpi=160); plt.close()

# ====================== Main ======================
def main():
    # Optional: MKL-Warnung minimieren (Windows)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    warnings.filterwarnings("ignore", category=FutureWarning)
    set_seed(SEED)

    # 1) Scan & Out-Ordner
    items, out_dir, _ = scan_dataset()
    log(f"[INFO] Dataset={DATASET_MODE} | Cases={len(items)}")
    log(f"[OUT]  {out_dir}")

    # 2) Split
    split = split_casewise(items, seed=SEED, ratios=(0.7, 0.15, 0.15))
    log(f"[SPLIT] train={len(split.train)} | val={len(split.val)} | test={len(split.test)}")

    # 3) Scaler fitten (nur Train)
    log("[STEP] Fitte Scaler (log1p + P1/P99-MinMax) auf Train…")
    scaler = fit_scaler_from_train(split.train)
    save_json(scaler.to_json(), os.path.join(out_dir, SCALER_JSON))

    # 4) Datasets & Loader
    ds_tr = CaseDataset(split.train, scaler)
    ds_va = CaseDataset(split.val, scaler)
    ds_te = CaseDataset(split.test, scaler)
    pin = (DEVICE == "cuda")
    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, pin_memory=pin, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=max(1, BATCH_SIZE//2), shuffle=False, pin_memory=pin, num_workers=0)

    # 5) Modell + Opt/Sched
    model = BetaVAE(in_ch=len(FIELDS), base=BASE_CH, latent_dim=LATENT_DIM, logvar_max=LOGVAR_MAX).to(DEVICE)
    model.materialize((RES_H, RES_W), device=torch.device(DEVICE))
    opt = torch.optim.Adam(model.parameters(), lr=LR_INIT, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=ETA_MIN)
    scaler_amp = torch.cuda.amp.GradScaler() if (USE_AMP and DEVICE == "cuda") else None

    # 6) Train-Schleife mit Early Stopping
    best_val_l1 = float("inf"); best_epoch = -1
    hist = {"train_L1":[], "val_L1":[], "val_KL":[], "val_ELBO":[], "beta":[], "lr":[]}
    reached_beta_final_epoch = None

    for epoch in range(EPOCHS):
        if reached_beta_final_epoch is None and beta_schedule(epoch) >= BETA_FINAL - 1e-8:
            reached_beta_final_epoch = epoch

        l1_tr, kl_tr, elbo_tr = train_one_epoch(model, dl_tr, opt, scaler_amp, epoch)
        l1_va, kl_va, elbo_va = validate(model, dl_va, epoch)
        sched.step()

        hist["train_L1"].append(l1_tr)
        hist["val_L1"].append(l1_va)
        hist["val_KL"].append(kl_va)
        hist["val_ELBO"].append(elbo_va)
        hist["beta"].append(beta_schedule(epoch))
        hist["lr"].append(opt.param_groups[0]["lr"])

        # Save last/best
        torch.save({"model": model.state_dict(), "epoch": epoch}, os.path.join(out_dir, LAST_CKPT))
        if l1_va < best_val_l1:
            best_val_l1 = l1_va; best_epoch = epoch
            torch.save({"model": model.state_dict(), "epoch": epoch}, os.path.join(out_dir, BEST_CKPT))

        # Early Stopping (optional)
        can_stop = False
        if reached_beta_final_epoch is not None and epoch >= reached_beta_final_epoch + ES_ACTIVATE_AFTER_BETA_FINAL:
            if ES_MIN_EPOCHS <= 0 or epoch >= ES_MIN_EPOCHS:
                window = hist["val_ELBO"][-(ES_PATIENCE+1):]
                if len(window) == ES_PATIENCE+1 and min(window[:-1]) <= window[-1]:
                    can_stop = True

        log(f"[E{epoch:03d}] L1(tr/va)={l1_tr:.5f}/{l1_va:.5f} | KL(va)={kl_va:.5f} | ELBO(va)={elbo_va:.5f} | beta={hist['beta'][-1]:.3f} | lr={hist['lr'][-1]:.2e}")
        if can_stop:
            log(f"[EARLY-STOP] nach E{epoch} (best @E{best_epoch})")
            break

    # 7) Plots + History
    save_json(hist, os.path.join(out_dir, HISTORY_JSON))
    plot_history(hist, out_dir)

    # 8) Bestes Modell laden
    try:
        ckpt = torch.load(os.path.join(out_dir, BEST_CKPT), map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
    except Exception:
        pass
    model.eval()

    # 9) Evaluation + Visuals (DS2-Style)
    evaluate_and_save_case_outputs_beta(model, split.train, scaler, out_dir, tag='train')
    evaluate_and_save_case_outputs_beta(model, split.val,   scaler, out_dir, tag='val')
    evaluate_and_save_case_outputs_beta(model, split.test,  scaler, out_dir, tag='test')
    
    latent_scatter_mu_color_mae_beta(model, ds_te, scaler, out_dir, batch_size=32)
    latent_space_cluster_all_cases(model, [ds_tr, ds_va, ds_te], out_dir, n_clusters=9, batch_size=64)


    # 10) Latent Visuals
    simple_latent_scatter_test(model, ds_te, out_dir)
    latent_space_cluster_all_cases(model, [ds_tr, ds_va, ds_te], out_dir, n_clusters=10, batch_size=64)

    log(f"[DONE] Ergebnisse in: {out_dir}")

if __name__ == "__main__":
    main()
