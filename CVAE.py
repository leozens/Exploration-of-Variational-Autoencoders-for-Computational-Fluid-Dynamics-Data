# -*- coding: utf-8 -*-


from __future__ import annotations

import os, re, json, time, glob, hashlib, warnings, random
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

import matplotlib
matplotlib.use("Agg")  # Spyder-safe
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Optional: SciPy for fast NN fallback
try:
    from scipy.spatial import cKDTree
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

# Optional: scikit-learn for PCA / KMeans
_SK_OK = True
try:
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
except Exception:
    _SK_OK = False

# ====================== CONFIG ======================
# >>> Set this to "dataset1" or "dataset2" <<<
DATASET_MODE: str = "dataset1"  # "dataset1" | "dataset2"

# ---- PATHS: adjust to your machine ----
CSV_ROOT: str = r"C:\Users\lezens\Desktop\Masterarbeit\Abgabe\Datensets\DatenSet1Neu"
if DATASET_MODE.lower() == "dataset2":
    CSV_ROOT = r"C:\Users\lezens\Desktop\Masterarbeit\Abgabe\Datensets\DatenSet2Neu"

CACHE_DIR: str = os.path.join(CSV_ROOT, "_cache_npz")
OUT_DIR: str   = r"C:\Users\lezens\Desktop\Masterarbeit\Abgabe\Codes\out_cvae"

# Grid (3:1 for 9m x 3m)
W: int = 384
H: int = 128
ROOM_X_MAX: float = 9.0
ROOM_Y_MAX: float = 3.0

# Channels (9 fields)
FIELDS: List[str] = [f"ps_{i:02d}" for i in range(1, 10)]

# Training / GPU
SEED: int = 42
FORCE_CUDA: bool = False
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE: int = 4
EPOCHS: int = 100
LR: float = 1e-3
ETA_MIN_FACTOR: float = 0.2   # Cosine eta_min = LR * 0.2
USE_AMP: bool = True
GRAD_CLIP: float = 1.0

# Loss
ALPHA_PEAK: float = 2.0
LAMBDA_GRAD: float = 0.25

# KL-Schedule (tiny, as per your setup)
BETA_WARMUP_EPOCHS: int = 20
BETA_FINAL: float = 1e-5

# Image scaling
USE_LOG1P: bool = True

# Architecture
BASE: int = 32
Z_DIM: int = 9

# Eval/Plots
PLOT_LIMIT_PER_SPLIT: int = 6

# ============== Utils ==============
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ts() -> str: return time.strftime("%Y%m%d_%H%M%S")
def ensure_dir(p: str) -> str: os.makedirs(p, exist_ok=True); return p
def log(msg: str) -> None: print(msg, flush=True)
def save_json(obj: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f: json.dump(obj, f, indent=2, ensure_ascii=False)

# ============== Interpolation / Stencil ==============
def _stencil_dir() -> str:
    p = os.path.join(CACHE_DIR, "_stencils")
    os.makedirs(p, exist_ok=True)
    return p

def _stencil_path_for_csv(csv_path: str) -> str:
    if DATASET_MODE.lower() == "dataset1":
        base = os.path.splitext(os.path.basename(csv_path))[0]
    else:
        base = os.path.splitext(os.path.relpath(csv_path, CSV_ROOT).replace(os.sep, "__"))[0]
    tag  = f"{base}__{W}x{H}.stencil.npz"
    return os.path.join(_stencil_dir(), tag)

def _hash_xy(x: np.ndarray, y: np.ndarray) -> str:
    import hashlib
    h = hashlib.md5()
    h.update(x.astype(np.float32).tobytes())
    h.update(y.astype(np.float32).tobytes())
    return h.hexdigest()

def _build_stencil_per_csv(x: np.ndarray, y: np.ndarray):
    gx = np.linspace(0.0, ROOM_X_MAX, W); gy = np.linspace(0.0, ROOM_Y_MAX, H)
    GX, GY = np.meshgrid(gx, gy)

    tri = mtri.Triangulation(x, y)
    finder = tri.get_trifinder()
    tri_idx = finder(GX, GY).astype(np.int64).ravel()  # -1 outside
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

    return (v.astype(np.int32),
            w0.astype(np.float32),
            w1.astype(np.float32),
            w2.astype(np.float32),
            nn_idx)

def _load_or_make_stencil(csv_path: str, x: np.ndarray, y: np.ndarray):
    spath = _stencil_path_for_csv(csv_path)
    xy_hash = _hash_xy(x, y)
    if os.path.exists(spath):
        try:
            with np.load(spath) as d:
                if ("xy_hash" in d and str(d["xy_hash"]) == xy_hash
                    and int(d["W"])==W and int(d["H"])==H):
                    v, w0, w1, w2 = d["v"], d["w0"], d["w1"], d["w2"]
                    nn_idx = d["nn_idx"] if "nn_idx" in d else np.full(w0.shape, -1, dtype=np.int32)
                    return (v, w0, w1, w2, nn_idx)
        except Exception:
            pass
    v, w0, w1, w2, nn_idx = _build_stencil_per_csv(x, y)
    os.makedirs(os.path.dirname(spath), exist_ok=True)
    tmp = spath + f".tmp.{os.getpid()}"
    try:
        np.savez_compressed(tmp, v=v, w0=w0, w1=w1, w2=w2,
                            nn_idx=nn_idx, W=W, H=H, xy_hash=xy_hash)
        os.replace(tmp, spath)
    finally:
        if os.path.exists(tmp):
            try: os.remove(tmp)
            except OSError: pass
    return (v, w0, w1, w2, nn_idx)

def _interp_with_stencil(z: np.ndarray, stencil) -> np.ndarray:
    v, w0, w1, w2, nn_idx = stencil
    z = z.astype(np.float32)
    out = np.empty_like(w0, dtype=np.float32)
    m_out = np.isnan(w0) | np.isnan(w1) | np.isnan(w2)
    inside = ~m_out
    out[inside] = w0[inside]*z[v[inside,0]] + w1[inside]*z[v[inside,1]] + w2[inside]*z[v[inside,2]]
    if m_out.any():
        out[m_out] = z[nn_idx[m_out]]
    return out.reshape(H, W)

# ============== Cache I/O ==============
def build_cache_from_csv(csv_path: str, cache_path: str) -> np.ndarray:
    df = pd.read_csv(csv_path)

    # robust X/Y columns
    x_col = None; y_col = None
    for c in df.columns:
        cl = c.strip().lower()
        if x_col is None and cl.startswith("x"): x_col = c
        if y_col is None and cl.startswith("y"): y_col = c
    if x_col is None or y_col is None:
        raise ValueError(f"X/Y columns not found: {csv_path}")

    x = df[x_col].to_numpy(np.float32)
    y = df[y_col].to_numpy(np.float32)
    stencil = _load_or_make_stencil(csv_path, x, y)

    chans = []
    for fld in FIELDS:
        if fld not in df.columns:
            raise ValueError(f"Field '{fld}' missing in {csv_path}")
        z = df[fld].to_numpy(np.float32)
        Zi = _interp_with_stencil(z, stencil)
        chans.append(Zi)

    arr = np.stack(chans, axis=0).astype(np.float32)  # (C,H,W)

    ensure_dir(os.path.dirname(cache_path))
    tmp_path = cache_path + f".tmp.{os.getpid()}"
    try:
        np.savez_compressed(tmp_path, img=arr.astype(np.float16))
        os.replace(tmp_path, cache_path)
    finally:
        if os.path.exists(tmp_path):
            try: os.remove(tmp_path)
            except OSError: pass

    return arr

def try_load_cache(cache_path: str) -> Optional[np.ndarray]:
    if not os.path.exists(cache_path):
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as d:
            for k in ("img", "arr", "data"):
                if k in d:
                    arr = d[k].astype(np.float32)
                    if arr.ndim == 3 and arr.shape[0] == len(FIELDS):
                        return arr
    except Exception:
        pass
    try: os.remove(cache_path)
    except OSError: pass
    return None

# ============== Meta Parsing ==============
def parse_dataset1_meta(csv_path: str) -> Dict[str, Any]:
    df = pd.read_csv(csv_path, nrows=1)
    cols = {c.lower(): c for c in df.columns}
    def get_col(*aliases):
        for a in aliases:
            if a.lower() in cols: return cols[a.lower()]
        return None
    re_col  = get_col("Re","re","Reynolds","Reynoldszahl")
    ar_col  = get_col("Ar","ar","Archimedes","Archimedeszahl")
    gh_col  = get_col("geo_h_y","inlet_h","geo_h","h_in")
    gt_col  = get_col("geo_t_y","outlet_h","geo_t","h_out")
    for need, nm in [("Re", re_col), ("Ar", ar_col), ("geo_h_y", gh_col), ("geo_t_y", gt_col)]:
        if nm is None: raise ValueError(f"Condition column '{need}' missing: {csv_path}")
    df2 = pd.read_csv(csv_path, usecols=[re_col, ar_col, gh_col, gt_col])
    r = df2.iloc[0]
    return {"Re": float(r[re_col]), "Ar": float(r[ar_col]), "geo_h_y": float(r[gh_col]), "geo_t_y": float(r[gt_col])}

def parse_dataset2_meta(csv_path: str) -> Dict[str, Any]:
    # Re from folder name; ix/iy from file name ("ix6_iy2")
    p = os.path.normpath(csv_path)
    parts = p.split(os.sep)
    re_val = None
    for comp in reversed(parts[:-1]):
        m = re.search(r"(\d{3,6})", comp)
        if m: re_val = int(m.group(1)); break
    fname = os.path.basename(p)
    m2 = re.search(r"ix(\d+)_iy(\d+)", fname, re.IGNORECASE)
    if not m2: raise ValueError(f"Filename without ix/iy: {fname}")
    ix, iy = int(m2.group(1)), int(m2.group(2))
    dx, dy = ix*0.10, iy*0.10
    return {"Re": float(re_val) if re_val is not None else 0.0, "dx": dx, "dy": dy}

# ============== Scalers ==============
@dataclass
class ImageScaler:
    p1: List[float]
    p99: List[float]
    use_log1p: bool = True
    def transform(self, x: np.ndarray) -> np.ndarray:
        x_proc = np.maximum(x, 0.0) if self.use_log1p else x
        x_proc = np.log1p(x_proc)    if self.use_log1p else x_proc
        out = []
        for c in range(x.shape[0]):
            lo, hi = self.p1[c], self.p99[c]; rng = max(1e-8, hi-lo)
            out.append(np.clip((x_proc[c]-lo)/rng, 0.0, 1.0))
        return np.stack(out, axis=0).astype(np.float32)
    def inverse(self, x01: np.ndarray) -> np.ndarray:
        out = []
        for c in range(x01.shape[0]):
            lo, hi = self.p1[c], self.p99[c]; rng = max(1e-8, hi-lo)
            v = x01[c]*rng + lo
            v = np.expm1(np.maximum(v, 0.0)) if self.use_log1p else v
            out.append(v)
        return np.stack(out, axis=0).astype(np.float32)

def fit_image_scaler_from_train(arrs: List[np.ndarray], use_log1p: bool=True) -> ImageScaler:
    big = np.stack(arrs, axis=0).astype(np.float32)
    if use_log1p:
        big = np.maximum(big, 0.0)
        big = np.log1p(big)
    p1  = np.percentile(big, 1,  axis=(0,2,3)).tolist()
    p99 = np.percentile(big, 99, axis=(0,2,3)).tolist()
    return ImageScaler(p1=p1, p99=p99, use_log1p=use_log1p)

@dataclass
class CondScaler:
    num_cols: List[str]
    num_mean: List[float]
    num_std:  List[float]
    cat_cols: List[str]
    cat_maps: Dict[str, List[str]]
    def transform(self, meta: Dict[str, Any]) -> np.ndarray:
        parts = []
        for i, col in enumerate(self.num_cols):
            v = float(meta.get(col, 0.0)); m = self.num_mean[i]; s = self.num_std[i] if self.num_std[i]>1e-8 else 1.0
            parts.append((v - m) / s)
        for col in self.cat_cols:
            cats = self.cat_maps[col]; val = str(meta.get(col, "<UNK>"))
            if val not in cats: val = "<UNK>"
            one = np.zeros((len(cats),), dtype=np.float32); one[cats.index(val)] = 1.0
            parts.append(one)
        return np.concatenate([p if isinstance(p, np.ndarray) else np.array([p], np.float32) for p in parts]).astype(np.float32)
    def out_dim(self) -> int:
        dim = len(self.num_cols)
        for col in self.cat_cols: dim += len(self.cat_maps[col])
        return dim

# ============== Dataset/Loader ==============
@dataclass
class CaseItem:
    csv_path: str
    cache_path: str
    meta: Dict[str, Any]

class CVAEDataset(Dataset):
    def __init__(self, items: List[CaseItem], img_scaler: ImageScaler, cond_scaler: CondScaler):
        self.items = items
        self.img_scaler = img_scaler
        self.cond_scaler = cond_scaler
    def __len__(self) -> int: return len(self.items)
    def __getitem__(self, idx: int):
        it = self.items[idx]
        arr = try_load_cache(it.cache_path)
        if arr is None: arr = build_cache_from_csv(it.csv_path, it.cache_path)
        x01 = self.img_scaler.transform(arr)                      # (C,H,W)
        c   = self.cond_scaler.transform(it.meta)                 # (D,)
        return torch.from_numpy(x01).float(), torch.from_numpy(c).float(), {"name": os.path.basename(it.csv_path)}

# ============== Model ==============
class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.pad = nn.ReflectionPad2d(1)
        self.conv = nn.Conv2d(c_in, c_out, 3, padding=0)
        self.act = nn.LeakyReLU(0.1, inplace=True)
    def forward(self, x):
        return self.act(self.conv(self.pad(x)))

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

class FiLM(nn.Module):
    def __init__(self, c_dim: int, feat_ch: int):
        super().__init__()
        hid = max(128, c_dim*2)
        self.mlp = nn.Sequential(
            nn.Linear(c_dim, hid), nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(hid, 2*feat_ch)
        )
    def forward(self, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gb = self.mlp(c)
        gamma, beta = gb.chunk(2, dim=1)
        # return [B,C,1,1]
        return gamma.unsqueeze(-1).unsqueeze(-1), beta.unsqueeze(-1).unsqueeze(-1)

class CVAE(nn.Module):
    def __init__(self, in_ch: int, base: int, z_dim: int, img_size: Tuple[int,int], c_dim: int):
        super().__init__()
        H, W = img_size
        self.base = base
        self.H3, self.W3 = H//8, W//8  # after 3 downs
        self.in_ch = in_ch
        self.z_dim = z_dim
        self.c_dim = c_dim

        # Encoder
        self.down1 = Down(in_ch, base)
        self.down2 = Down(base, base*2)
        self.down3 = Down(base*2, base*4)
        enc_flat = base*4*self.H3*self.W3
        self.fc_mu_q   = nn.Linear(enc_flat, z_dim)
        self.fc_logv_q = nn.Linear(enc_flat, z_dim)

        # Decoder
        self.fc_dec = nn.Linear(z_dim, enc_flat)                  # -> (4b,H/8,W/8)
        self.up1 = Up(in_ch=base*4, skip_ch=base*4, out_ch=base*4) # -> H/4 + s3
        self.up2 = Up(in_ch=base*4, skip_ch=base*2, out_ch=base*2) # -> H/2 + s2
        self.up3 = Up(in_ch=base*2, skip_ch=base,   out_ch=base)   # -> H   + s1
        self.conv_last1 = ConvBlock(base, base//2)
        self.pad = nn.ReflectionPad2d(1)
        self.conv_last2 = nn.Conv2d(base//2, in_ch, 3, padding=0)

        # FiLM (decoder only)
        self.film_u1 = FiLM(c_dim, base*4)
        self.film_u2 = FiLM(c_dim, base*2)
        self.film_u3 = FiLM(c_dim, base)

        # Prior p(z|c)
        hid = max(128, c_dim*2)
        self.prior_net = nn.Sequential(
            nn.Linear(c_dim, hid), nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(hid, 2*z_dim)
        )

    @staticmethod
    def apply_film(x: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # g,b expected shapes: [B,C,1,1]
        return x * (1.0 + g) + b

    def encode(self, x: torch.Tensor, c: torch.Tensor):
        x, s1 = self.down1(x)
        x, s2 = self.down2(x)
        x, s3 = self.down3(x)
        flat = torch.flatten(x, 1)
        mu_q   = self.fc_mu_q(flat)
        logv_q = self.fc_logv_q(flat)
        return mu_q, logv_q, (s1, s2, s3)

    def prior(self, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gb = self.prior_net(c); z = gb.shape[1]//2
        mu_p, logv_p = gb[:, :z], gb[:, z:]
        # stabilize: limit logvar range
        return mu_p, torch.tanh(logv_p) * 4.0

    def reparam(self, mu: torch.Tensor, logv: torch.Tensor, sample: bool=True) -> torch.Tensor:
        logv = torch.tanh(logv) * 4.0
        if not sample: return mu
        std = torch.exp(0.5*logv).clamp_min(1e-6)
        eps = torch.randn_like(std)
        return torch.nan_to_num(mu + eps*std, nan=0.0, posinf=0.0, neginf=0.0)

    def _decode_core(self, x: torch.Tensor, skips, c: torch.Tensor) -> torch.Tensor:
        s1, s2, s3 = skips
        x = self.up1(x, s3); g,b = self.film_u1(c); x = self.apply_film(x, g, b)
        x = self.up2(x, s2); g,b = self.film_u2(c); x = self.apply_film(x, g, b)
        x = self.up3(x, s1); g,b = self.film_u3(c); x = self.apply_film(x, g, b)
        x = self.conv_last1(x)
        x = self.conv_last2(self.pad(x))
        return torch.sigmoid(x)

    def decode(self, z: torch.Tensor, skips, c: torch.Tensor) -> torch.Tensor:
        B = z.size(0)
        x = self.fc_dec(z).view(B, self.base*4, self.H3, self.W3)
        return self._decode_core(x, skips, c)

    def forward(self, x: torch.Tensor, c: torch.Tensor, sample: bool=True):
        mu_q, logv_q, skips = self.encode(x, c)
        mu_p, logv_p = self.prior(c)
        z = self.reparam(mu_q, logv_q, sample=sample)
        xhat = self.decode(z, skips, c)
        return xhat, {"mu_q":mu_q, "logv_q":logv_q, "mu_p":mu_p, "logv_p":logv_p}

    # ---- pure prior decoding (generation) ----
    @torch.no_grad()
    def decode_from_prior(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        B = z.size(0); device = z.device
        # feature at H/8, W/8
        x = self.fc_dec(z).view(B, self.base*4, self.H3, self.W3)
        # zero-skips with correct target sizes for Up blocks:
        s3 = torch.zeros(B, self.base*4, self.H3*2, self.W3*2, device=device)  # for up1 (H/4, W/4)
        s2 = torch.zeros(B, self.base*2, self.H3*4, self.W3*4, device=device)  # for up2 (H/2, W/2)
        s1 = torch.zeros(B, self.base,   self.H3*8, self.W3*8, device=device)  # for up3 (H,   W)
        return self._decode_core(x, (s1, s2, s3), c)

    @torch.no_grad()
    def sample_from_conditions(self, c: torch.Tensor, n_per_cond: int = 1, use_mean: bool = False,
                               temperature: float = 1.0) -> torch.Tensor:
        """
        c:  [B, c_dim]
        Returns: [B*n_per_cond, C, H, W]
        """
        self.eval()
        B = c.size(0)
        mu_p, logv_p = self.prior(c)
        if use_mean:
            z = mu_p.repeat_interleave(n_per_cond, dim=0)
            c_rep = c.repeat_interleave(n_per_cond, dim=0)
        else:
            # temperature scaling for more/less diversity
            std = torch.exp(0.5*logv_p).clamp_min(1e-6) * max(1e-3, float(temperature))
            z_list = []
            for _ in range(n_per_cond):
                z_list.append(mu_p + torch.randn_like(std) * std)
            z = torch.cat(z_list, dim=0)
            c_rep = c.repeat_interleave(n_per_cond, dim=0)
        xhat = self.decode_from_prior(z, c_rep)
        return xhat

# ============== Losses ==============
def sobel_kernels(device: str, channels: int) -> Tuple[torch.Tensor, torch.Tensor]:
    kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32, device=device).view(1,1,3,3)
    ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32, device=device).view(1,1,3,3)
    return kx.repeat(channels,1,1,1), ky.repeat(channels,1,1,1)

@dataclass
class LossCfg:
    alpha_peak: float = ALPHA_PEAK
    lambda_grad: float = LAMBDA_GRAD
    beta_final: float  = BETA_FINAL

def kl_gaussians(mu_q: torch.Tensor, logv_q_raw: torch.Tensor, mu_p: torch.Tensor, logv_p: torch.Tensor) -> torch.Tensor:
    logv_q = torch.tanh(logv_q_raw) * 4.0
    var_q = torch.exp(logv_q).clamp_min(1e-12)
    var_p = torch.exp(logv_p).clamp_min(1e-12)
    term = (logv_p - logv_q) + (var_q + (mu_q - mu_p).pow(2)) / var_p - 1.0
    return 0.5 * term.mean()

def gradient(x: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    gx = F.conv2d(x, kx, padding=1, groups=x.shape[1])
    gy = F.conv2d(x, ky, padding=1, groups=x.shape[1])
    return gx, gy

def _align_hw(xhat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if xhat.shape[-2:] != x.shape[-2:]:
        xhat = F.interpolate(xhat, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return xhat

def cvae_loss(xhat: torch.Tensor, x: torch.Tensor, stats: Dict[str,torch.Tensor],
              kx: torch.Tensor, ky: torch.Tensor, cfg: LossCfg, beta: float) -> Tuple[torch.Tensor, float, float, float]:
    xhat = _align_hw(xhat, x)
    w = 1.0 + cfg.alpha_peak * x.clamp(0,1)
    recon_l1 = (w * (xhat - x).abs()).mean()
    gx_h, gy_h = gradient(xhat, kx, ky); gx_t, gy_t = gradient(x, kx, ky)
    grad_l1 = cfg.lambda_grad * ((gx_h - gx_t).abs().mean() + (gy_h - gy_t).abs().mean())
    kl = kl_gaussians(stats["mu_q"], stats["logv_q"], stats["mu_p"], stats["logv_p"])
    loss = recon_l1 + grad_l1 + beta * kl
    return loss, float(recon_l1.item()), float(grad_l1.item()), float(kl.item())

def beta_schedule(epoch: int, warmup_epochs: int, beta_final: float) -> float:
    t = min(1.0, epoch / max(1, warmup_epochs))
    return beta_final * t

# ============== Build / Split / Loaders ==============
def build_items_and_metas() -> List[CaseItem]:
    items: List[CaseItem] = []
    if DATASET_MODE.lower() == "dataset1":
        csvs = sorted(glob.glob(os.path.join(CSV_ROOT, "*.csv")))
        if not csvs: raise FileNotFoundError(f"No CSVs in {CSV_ROOT}")
        for csv_path in csvs:
            base = os.path.splitext(os.path.basename(csv_path))[0]
            cache_path = os.path.join(CACHE_DIR, f"{base}__{W}x{H}.npz")
            meta = parse_dataset1_meta(csv_path)
            items.append(CaseItem(csv_path=csv_path, cache_path=cache_path, meta=meta))
    elif DATASET_MODE.lower() == "dataset2":
        csvs = sorted(glob.glob(os.path.join(CSV_ROOT, "**", "*.csv"), recursive=True))
        if not csvs: raise FileNotFoundError(f"No CSVs (recursive) in {CSV_ROOT}")
        for csv_path in csvs:
            rel = os.path.relpath(csv_path, CSV_ROOT).replace(os.sep, "__")
            base = os.path.splitext(rel)[0]
            cache_path = os.path.join(CACHE_DIR, f"{base}__{W}x{H}.npz")
            meta = parse_dataset2_meta(csv_path)
            items.append(CaseItem(csv_path=csv_path, cache_path=cache_path, meta=meta))
    else:
        raise ValueError("DATASET_MODE must be 'dataset1' or 'dataset2'.")
    return items

def split_cases(items: List[CaseItem], seed: int=SEED, val_frac: float=0.15, test_frac: float=0.15):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(items)); rng.shuffle(idx)
    n = len(items); n_val = int(n*val_frac); n_test = int(n*test_frac)
    val_ids = idx[:n_val]; test_ids = idx[n_val:n_val+n_test]; train_ids = idx[n_val+n_test:]
    get = lambda ids: [items[i] for i in ids]
    return get(train_ids), get(val_ids), get(test_ids)

def fit_cond_scaler(train_items: List[CaseItem]) -> CondScaler:
    if DATASET_MODE.lower() == "dataset1":
        num_cols = ["Re","Ar","geo_h_y","geo_t_y"]; cat_cols: List[str] = []
    else:
        num_cols = ["Re","dx","dy"]; cat_cols = []
    vals = {k: [] for k in num_cols}
    for it in train_items:
        for k in num_cols: vals[k].append(float(it.meta[k]))
    num_mean = [float(np.mean(vals[k])) for k in num_cols]
    num_std  = [float(np.std(vals[k]) + 1e-8) for k in num_cols]
    return CondScaler(num_cols=num_cols, num_mean=num_mean, num_std=num_std, cat_cols=[], cat_maps={})

def prepare_img_scaler(train_items: List[CaseItem]) -> ImageScaler:
    arrays: List[np.ndarray] = []
    for it in train_items:
        arr = try_load_cache(it.cache_path)
        if arr is None: arr = build_cache_from_csv(it.csv_path, it.cache_path)
        arrays.append(arr)
    return fit_image_scaler_from_train(arrays, use_log1p=USE_LOG1P)

def make_dataloaders(train_items, val_items, test_items, img_scaler, cond_scaler, device_str: str):
    pin = (device_str == "cuda")
    num_workers = 0
    train_ds = CVAEDataset(train_items, img_scaler, cond_scaler)
    val_ds   = CVAEDataset(val_items,   img_scaler, cond_scaler)
    test_ds  = CVAEDataset(test_items,  img_scaler, cond_scaler)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          drop_last=True, pin_memory=pin, num_workers=num_workers)
    val_dl   = DataLoader(val_ds,   batch_size=max(1, BATCH_SIZE//2), shuffle=False,
                          pin_memory=pin, num_workers=num_workers)
    test_dl  = DataLoader(test_ds,  batch_size=1, shuffle=False,
                          pin_memory=pin, num_workers=num_workers)
    return train_dl, val_dl, test_dl

# ============== Visuals (DS2 style) ==============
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
                            extent=[0, ROOM_X_MAX, 0, ROOM_Y_MAX], aspect="auto",
                            interpolation="bilinear", cmap="viridis",
                            vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=13, pad=6)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.set_xlim(0, ROOM_X_MAX); ax.set_ylim(0, ROOM_Y_MAX)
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
def eval_and_plot(split_name: str, dl: DataLoader, model: CVAE, img_scaler: ImageScaler, out_dir: str, limit: int=-1) -> pd.DataFrame:
    model.eval()
    rows = []
    plotted = 0
    with torch.no_grad():
        for xb, cb, info in dl:
            xb = xb.to(DEVICE); cb = cb.to(DEVICE)
            xhat, _ = model(xb, cb, sample=False)
            x_np = xb[0].cpu().numpy(); xhat_np = xhat[0].cpu().numpy()
            abs_s = np.abs(xhat_np - x_np)
            x_orig = img_scaler.inverse(x_np)
            xhat_orig = img_scaler.inverse(xhat_np)
            abs_o = np.abs(xhat_orig - x_orig)
            mae_s = float(np.mean(abs_s)); mse_s = float(np.mean((xhat_np - x_np)**2))
            mae_o = float(np.mean(abs_o)); mse_o = float(np.mean((xhat_orig - x_orig)**2))
            name0 = info["name"][0] if isinstance(info["name"], list) else info["name"]
            rows.append({"split":split_name, "case":name0, "MAE_scaled":mae_s, "MSE_scaled":mse_s, "MAE_original":mae_o, "MSE_original":mse_o})
            if split_name.lower() == "test" and (limit < 0 or plotted < limit):
                case_dir = ensure_dir(os.path.join(out_dir, f"viz_test", os.path.splitext(name0)[0]))
                for ci, fld in enumerate(FIELDS):
                    out_png = os.path.join(case_dir, f"{fld}_orig-recon-err.png")
                    plot_vstack_orig_recon_err_thesis(x_orig[ci], xhat_orig[ci], out_png, field_name=fld, vmin=0.0, vmax=0.2)
                plotted += 1
    return pd.DataFrame(rows)

# ---- Latent Visuals ----
@torch.no_grad()
def latent_scatter_mu_color_mae(model: CVAE, dl: DataLoader, img_scaler: ImageScaler, out_root: str) -> None:
    device = next(model.parameters()).device
    viz_root = ensure_dir(os.path.join(out_root, "viz_test"))
    mus: List[np.ndarray] = []; maes: List[float] = []
    for xb, cb, _ in dl:
        xb = xb.to(device); cb = cb.to(device)
        mu, _, _ = model.encode(xb, cb)
        xhat, _ = model(xb, cb, sample=False)
        xb_np   = xb.detach().cpu().numpy()
        xhat_np = xhat.detach().cpu().numpy()
        for i in range(xb_np.shape[0]):
            gt_o  = img_scaler.inverse(xb_np[i])
            pr_o  = img_scaler.inverse(xhat_np[i])
            mae_i = float(np.mean(np.abs(pr_o - gt_o)))
            maes.append(mae_i)
        mus.append(mu.detach().cpu().numpy())
    if not mus:
        log("[LATENT] no μ – skip."); return
    Z = np.concatenate(mus, axis=0)
    C = np.asarray(maes, dtype=float)
    np.save(os.path.join(viz_root, "z_mu.npy"), Z)
    np.save(os.path.join(viz_root, "z_color_mae.npy"), C)
    if Z.shape[1] < 2:
        log(f"[LATENT] zdim={Z.shape[1]} < 2 – skip 2D scatter."); return
    fig = plt.figure(figsize=(6.5, 5.5)); ax = plt.gca()
    sc = ax.scatter(Z[:,0], Z[:,1], c=C, s=22)
    ax.axhline(0, color="k", linewidth=0.6, alpha=0.3)
    ax.axvline(0, color="k", linewidth=0.6, alpha=0.3)
    ax.set_aspect("equal"); ax.set_xlabel("z₁"); ax.set_ylabel("z₂")
    ax.set_title("Latent Space (μ): z₁ vs. z₂")
    cb = plt.colorbar(sc); cb.set_label("Reconstruction MAE (original scale)")
    plt.tight_layout()
    out_latent = os.path.join(viz_root, "latent_scatter_z1_z2_mae.png")
    plt.savefig(out_latent, dpi=220); plt.close(fig)
    log(f"[LATENT] saved: {out_latent}")

@torch.no_grad()
def latent_space_cluster_all_cases(model: CVAE, dls: List[DataLoader], out_root: str, n_clusters: int = 9) -> None:
    device = next(model.parameters()).device
    viz_root = ensure_dir(os.path.join(out_root, "viz_test"))
    mus: List[np.ndarray] = []
    for dl in dls:
        for xb, cb, _ in dl:
            xb = xb.to(device); cb = cb.to(device)
            mu, _, _ = model.encode(xb, cb)
            mus.append(mu.detach().cpu().numpy())
    if not mus: log("[LATENT-CLUSTER] no μ – skip."); return

    Z = np.concatenate(mus, 0)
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

    fig, ax = plt.subplots(figsize=(7.5,5.8))
    sc = ax.scatter(Z2[:,0], Z2[:,1], c=labels, s=18, cmap=plt.get_cmap("tab10", k))
    ax.set_xlabel(f"PCA-1 (μ) – {var[0]*100:.1f}%"); ax.set_ylabel(f"PCA-2 (μ) – {var[1]*100:.1f}%")
    cb = plt.colorbar(sc, ticks=np.arange(k)); cb.set_label("Cluster")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.5)
    plt.tight_layout(); plt.savefig(os.path.join(viz_root, f"latent_cluster_pca2_k{k}.png"), dpi=220); plt.close(fig)

# ============== Generation from conditions ==============
@torch.no_grad()
def generate_from_conditions_and_save(model: CVAE,
                                      cond_scaler: CondScaler,
                                      img_scaler: ImageScaler,
                                      cond_dicts: List[Dict[str, Any]],
                                      out_root: str,
                                      n_per_cond: int = 3,
                                      use_mean: bool = False,
                                      temperature: float = 1.0) -> None:
    """
    cond_dicts: list of raw condition dicts (same fields as meta parser).
    Saves PNGs under out_root/generated/.
    """
    device = next(model.parameters()).device
    gen_dir = ensure_dir(os.path.join(out_root, "generated"))

    # transform conditions (+ log a quick summary)
    C_list = []
    for i, m in enumerate(cond_dicts):
        c = cond_scaler.transform(m); C_list.append(c)
        c_arr = np.asarray(c, dtype=np.float32)
        log(f"[GEN][cond {i}] c_min={c_arr.min():.4f} c_max={c_arr.max():.4f} c_mean={c_arr.mean():.4f}")
    C = torch.from_numpy(np.stack(C_list, 0)).float().to(device)  # [B, c_dim]

    # sample from prior conditioned on c
    X01 = model.sample_from_conditions(C, n_per_cond=n_per_cond, use_mean=use_mean, temperature=temperature)
    X01_np = X01.detach().cpu().numpy()  # [B*n, C, H, W] in [0,1]
    # back to original scale
    B = len(cond_dicts)
    for i in range(B):
        for j in range(n_per_cond):
            idx = i*n_per_cond + j
            x01 = X01_np[idx]
            x_orig = img_scaler.inverse(x01)
            # save each field
            case_dir = ensure_dir(os.path.join(gen_dir, f"cond{i:03d}__s{j:02d}"))
            for ci, fld in enumerate(FIELDS):
                plt.figure(figsize=(12,4))
                im = plt.imshow(x_orig[ci], origin="lower",
                                extent=[0,ROOM_X_MAX,0,ROOM_Y_MAX], aspect="equal",
                                interpolation="bilinear", cmap="viridis")
                plt.colorbar(im); plt.title(f"Generated {fld} (orig scale)")
                plt.xlabel("X (m)"); plt.ylabel("Y (m)")
                plt.tight_layout()
                plt.savefig(os.path.join(case_dir, f"{fld}_generated.png"), dpi=150)
                plt.close()

# ============== MAIN ==============
def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # reduce MKL KMeans warning
    warnings.filterwarnings("ignore", category=FutureWarning)
    set_all_seeds(SEED)

    if FORCE_CUDA and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available.")

    global DEVICE
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"[INFO] Device: {DEVICE}")

    # cases
    log("[STEP] Build items & cache (if needed)…")
    items = build_items_and_metas()
    train_items, val_items, test_items = split_cases(items, seed=SEED, val_frac=0.15, test_frac=0.15)
    log(f"[INFO] Split: train={len(train_items)}, val={len(val_items)}, test={len(test_items)}")

    # scalers
    log("[STEP] Fit image/cond scalers (train only)…")
    img_scaler = prepare_img_scaler(train_items)
    cond_scaler = fit_cond_scaler(train_items)
    c_dim = cond_scaler.out_dim()

    # loaders
    train_dl, val_dl, test_dl = make_dataloaders(train_items, val_items, test_items, img_scaler, cond_scaler, DEVICE)

    # model
    log("[STEP] Init model…")
    model = CVAE(in_ch=len(FIELDS), base=BASE, z_dim=Z_DIM, img_size=(H,W), c_dim=c_dim).to(DEVICE)

    # optim
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR*ETA_MIN_FACTOR)
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    # loss helpers
    kx, ky = sobel_kernels(DEVICE, channels=len(FIELDS))
    cfg = LossCfg()

    # out dir
    run_name = f"{ts()}__{DATASET_MODE}__z{Z_DIM}__b{BASE}"
    out_run = ensure_dir(os.path.join(OUT_DIR, run_name))
    save_json({
        "DATASET_MODE": DATASET_MODE, "W": W, "H": H,
        "FIELDS": FIELDS, "SEED": SEED, "LR": LR, "EPOCHS": EPOCHS,
        "ETA_MIN": LR*ETA_MIN_FACTOR, "BETA_FINAL": BETA_FINAL, "BETA_WARMUP": BETA_WARMUP_EPOCHS,
        "USE_LOG1P": USE_LOG1P, "BASE": BASE, "Z_DIM": Z_DIM,
        "DOWN_CONV": "4x4 stride2 padding1", "FiLM_decoder_only": True,
        "NN_FALLBACK": _HAS_SCIPY
    }, os.path.join(out_run, "config.json"))

    # train
    log("[STEP] Train…")
    best_val = float("inf"); best_path = os.path.join(out_run, "best.pt")
    hist = {"train_L1": [], "val_L1": [], "val_ELBO": []}
    for epoch in range(1, EPOCHS+1):
        model.train()
        beta = beta_schedule(epoch, BETA_WARMUP_EPOCHS, BETA_FINAL)
        l1_acc = []; elbo_acc_tr = []
        for xb, cb, _ in train_dl:
            xb = xb.to(DEVICE, non_blocking=True)
            cb = cb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=USE_AMP):
                xhat, stats = model(xb, cb, sample=True)
                loss, recon_l1, grad_l1, kl_v = cvae_loss(xhat, xb, stats, kx, ky, cfg, beta=beta)
            l1_acc.append(recon_l1); elbo_acc_tr.append(float(recon_l1 + grad_l1 + kl_v*beta))
            scaler.scale(loss).backward()
            if GRAD_CLIP is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt); scaler.update()
        sched.step()

        # validation
        model.eval()
        val_l1_acc = []; elbo_acc = []; kl_acc = []
        with torch.no_grad():
            for xb, cb, _ in val_dl:
                xb = xb.to(DEVICE); cb = cb.to(DEVICE)
                xhat, stats = model(xb, cb, sample=False)
                loss, recon_l1, grad_l1, kl_v = cvae_loss(xhat, xb, stats, kx, ky, cfg, beta=beta)
                val_l1_acc.append(recon_l1)
                elbo_acc.append(float(recon_l1 + grad_l1 + kl_v*beta))
                kl_acc.append(float(kl_v))

        tr_l1 = float(np.mean(l1_acc)) if l1_acc else 0.0
        tr_el = float(np.mean(elbo_acc_tr)) if elbo_acc_tr else 0.0
        va_l1 = float(np.mean(val_l1_acc)) if val_l1_acc else 0.0
        va_el = float(np.mean(elbo_acc)) if elbo_acc else 0.0
        va_kl = float(np.mean(kl_acc)) if kl_acc else 0.0

        hist["train_L1"].append(tr_l1); hist["val_L1"].append(va_l1); hist["val_ELBO"].append(va_el)
        if va_el < best_val:
            best_val = va_el
            torch.save(model.state_dict(), best_path)

        log(f"[E{epoch:03d}] beta={beta:.2e} | train L1={tr_l1:.5f} | train ELBO={tr_el:.5f} | "
            f"val L1={va_l1:.5f} | val ELBO={va_el:.5f} | val KL={va_kl:.2f}")

    # eval with best
    log("[STEP] Eval on train/val/test…")
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    df_tr = eval_and_plot("train", train_dl, model, img_scaler, out_run, limit=PLOT_LIMIT_PER_SPLIT)
    df_va = eval_and_plot("val",   val_dl,   model, img_scaler, out_run, limit=PLOT_LIMIT_PER_SPLIT)
    df_te = eval_and_plot("test",  test_dl,  model, img_scaler, out_run, limit=PLOT_LIMIT_PER_SPLIT)
    df_tr.to_csv(os.path.join(out_run, "metrics_train.csv"), index=False)
    df_va.to_csv(os.path.join(out_run, "metrics_val.csv"),   index=False)
    df_te.to_csv(os.path.join(out_run, "metrics_test.csv"),  index=False)

    # curves
    plt.figure(figsize=(10,4)); plt.plot(hist["train_L1"], label="train L1"); plt.plot(hist["val_L1"], label="val L1")
    plt.xlabel("Epoch"); plt.ylabel("L1"); plt.title("Training"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_run, "curve_l1.png"), dpi=150); plt.close()
    plt.figure(figsize=(10,4)); plt.plot(hist["val_ELBO"], label="val ELBO")
    plt.xlabel("Epoch"); plt.ylabel("ELBO"); plt.title("Training (ELBO)"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_run, "curve_elbo.png"), dpi=150); plt.close()

    # latent visuals
    latent_scatter_mu_color_mae(model, test_dl, img_scaler, out_run)
    latent_space_cluster_all_cases(model, [train_dl, val_dl, test_dl], out_run, n_clusters=9)

    # generation demo: 3 conditions from test, 3 samples each
    demo_conds = [it.meta for it in test_items[:3]]
    generate_from_conditions_and_save(model, cond_scaler, img_scaler,
                                      cond_dicts=demo_conds,
                                      out_root=out_run,
                                      n_per_cond=3,
                                      use_mean=False,
                                      temperature=1.0)

    log(f"[DONE] Results in: {out_run}")

if __name__ == "__main__":
    main()
