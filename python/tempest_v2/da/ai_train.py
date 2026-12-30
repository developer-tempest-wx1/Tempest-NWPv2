"""RTX 3060 (6 GB VRAM, SM 8.6 BF16/TF32) Training Pipeline for AI-QC & AI 4D-Var.

Implements leak-free chronological episode sampling, causal 6-hourly background generation,
4-layer QC feature generation, and GPU-optimized PyTorch training:
- `BF16` AMP + `TF32` tensor cores (`torch.set_float32_matmul_precision("high")`)
- `AdamW(fused=True)` + `LinearLR` warmup + `CosineAnnealingLR` / `ReduceLROnPlateau`
- Gradient checkpointing (`use_reentrant=False`) + gradient accumulation
- Safe `torch.compile` stability probe with automatic eager fallback
- `ModelEMA` shadow weights & `EarlyStopping` restoring best validation EMA checkpoint
"""

from __future__ import annotations

from dataclasses import dataclass
import copy
import datetime
import json
import logging
import math
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import zarr

from tempest_v2.da.ai_4dvar import (
    build_ai_4dvar_model,
    save_ai_da_checkpoint,
    splat_arrays_to_4d_grid,
)
from tempest_v2.da.ai_normalizer import (
    AI_PLEV_PA,
    C_STATIC,
    C_STATIC_UNIFIED,
    C_STATE,
    ChronologicalSplitSpec,
    PerLevelSINormalizer,
    VAR2D_IDX,
    VAR3D_SLICES,
    _build_coarse_projected_spec,
    build_analysis_domain_spec,
    build_chronological_splits,
    build_static_conditioning,
    doy_basis_from_epochs,
    resolve_domain_family,
    verify_zero_leakage,
)
from tempest_v2.da.ai_qc import (
    F_QC,
    build_ai_qc_model,
    extract_obs_qc_features,
    load_ai_qc_model,
    save_ai_qc_checkpoint,
)
from tempest_v2.da.var3d import VarObservation
from tempest_v2.projection import DomainSpec, KAPPA

logger = logging.getLogger("tempest_v2.da.ai_train")
DEFAULT_AI_CKPT_ROOT = Path("/home/j_ord/AI/Tempest/ai_da_checkpoints")


def configure_rtx3060_cuda() -> torch.device:
    """Enable SM 8.6 TF32 and cudnn benchmark optimizations."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        return torch.device("cuda")
    return torch.device("cpu")


class ModelEMA:
    """FP32 Exponential Moving Average shadow weights with warmup ramp."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().to(dtype=torch.float32).clone()
            for k, v in model.state_dict().items()
            if torch.is_floating_point(v)
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].lerp_(v.detach().to(dtype=torch.float32), 1.0 - d)

    def state_dict_for(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        out = {}
        for k, v in model.state_dict().items():
            if k in self.shadow:
                out[k] = self.shadow[k].to(dtype=v.dtype, device="cpu").clone()
            else:
                out[k] = v.detach().cpu().clone()
        return out


class EarlyStopping:
    """Stops training when validation metric stalls and keeps best EMA state_dict."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4, mode: str = "min"):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.best_score: Optional[float] = None
        self.best_epoch: int = -1
        self.best_state_dict: Optional[Dict[str, torch.Tensor]] = None
        self.counter: int = 0

    def step(self, score: float, epoch: int, state_dict: Dict[str, torch.Tensor]) -> bool:
        improved = False
        if self.best_score is None:
            improved = True
        elif self.mode == "min" and score < self.best_score - self.min_delta:
            improved = True
        elif self.mode == "max" and score > self.best_score + self.min_delta:
            improved = True

        if improved:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.best_state_dict = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def maybe_compile_model(
    model: nn.Module,
    sample_inputs: Tuple[torch.Tensor, ...],
    *,
    use_compile: bool = True,
    device: torch.device = torch.device("cpu"),
) -> nn.Module:
    """Attempt `torch.compile` and probe 1 forward+backward step; safely fall back to eager if unstable."""
    if not use_compile or device.type != "cuda" or not hasattr(torch, "compile"):
        return model
    try:
        compiled = torch.compile(model, mode="default")
        compiled.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = compiled(*sample_inputs)
            loss = (out[0].sum() if isinstance(out, tuple) else out.sum()) * 0.0
        loss.backward()
        compiled.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        logger.info("torch.compile probe succeeded (mode='default').")
        return compiled
    except Exception as exc:
        logger.warning("torch.compile unavailable or unstable (%s); continuing in eager CUDA BF16+TF32.", exc)
        model.zero_grad(set_to_none=True)
        return model


@dataclass
class CompiledArchive:
    """In-memory / chunk-backed handle to compiled multi-year Zarr + leak-free splits + Train normalizer."""

    domain_family: str
    spec: DomainSpec
    states: Any               # (T, 66, H, W) float32 memmap or Zarr accessor
    epochs_s: np.ndarray      # (T,) int64
    static_4: np.ndarray      # (4, H, W) float32
    static_7: np.ndarray      # (7, H, W) float32
    hs_m: np.ndarray          # (H, W) float32
    lsm: np.ndarray           # (H, W) float32
    normalizer: PerLevelSINormalizer
    split: ChronologicalSplitSpec
    obs_by_epoch: Dict[int, Tuple[int, int]]
    obs_arrays: Dict[str, np.ndarray]
    diurnal_delta: np.ndarray  # (4, 66, H, W) float32 fitted ONLY on Train!


class _ZarrStateAccessor:
    """Read-only chunk-cached Zarr state wrapper supporting integer and fancy-array indexing without disk duplication."""

    def __init__(self, zarr_path: Path):
        self._zarr_path = str(zarr_path)
        self._arr = zarr.open_group(self._zarr_path, mode="r")["state"]
        self.shape = tuple(self._arr.shape)
        self.dtype = np.dtype(np.float32)

    def __getstate__(self):
        return {"zarr_path": self._zarr_path}

    def __setstate__(self, st):
        self._zarr_path = st["zarr_path"]
        self._arr = zarr.open_group(self._zarr_path, mode="r")["state"]
        self.shape = tuple(self._arr.shape)
        self.dtype = np.dtype(np.float32)

    def __getitem__(self, item):
        if isinstance(item, (int, np.integer)):
            return np.asarray(self._arr[int(item)], dtype=np.float32)
        if isinstance(item, np.ndarray):
            # Zarr v3 basic/orthogonal/point indexing cleanly via list of ints or step slice
            idx_list = [int(i) for i in item]
            out = np.empty((len(idx_list),) + self.shape[1:], dtype=np.float32)
            for k, i in enumerate(idx_list):
                out[k] = np.asarray(self._arr[i], dtype=np.float32)
            return out
        return np.asarray(self._arr[item], dtype=np.float32)


def _ensure_state_memmap(
    zarr_path: Path,
    *,
    use_memmap: Optional[bool] = None,
) -> Tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grp = zarr.open_group(str(zarr_path), mode="r")
    st_z = grp["state"]
    t_len, c_len, ny, nx = st_z.shape
    mmap_path = zarr_path.with_suffix(".state_f32.mmap")
    meta_path = zarr_path.with_suffix(".state_f32.json")
    expected_bytes = t_len * c_len * ny * nx * 4

    has_existing = mmap_path.is_file() and mmap_path.stat().st_size == expected_bytes and meta_path.is_file()
    if use_memmap is False:
        create_mmap = False
    elif has_existing:
        create_mmap = True
    elif use_memmap is True:
        create_mmap = True
    else:
        # Never duplicate huge uncompressed .state_f32.mmap on /mnt/* or tight mounts
        free_b = shutil.disk_usage(zarr_path.parent).free
        is_mnt = str(zarr_path.resolve()).startswith("/mnt/")
        create_mmap = (not is_mnt) and (free_b >= 3 * expected_bytes) and (expected_bytes <= 10_000_000_000)

    if create_mmap:
        if not has_existing:
            logger.info("Materializing fast float32 memmap %s (%d x %d x %d x %d)...", mmap_path.name, t_len, c_len, ny, nx)
            mm = np.memmap(mmap_path, dtype=np.float32, mode="w+", shape=(t_len, c_len, ny, nx))
            for t0 in range(0, t_len, 256):
                mm[t0 : t0 + 256] = np.asarray(st_z[t0 : t0 + 256], dtype=np.float32)
            mm.flush()
            del mm
            meta_path.write_text(json.dumps({"shape": [t_len, c_len, ny, nx]}), encoding="utf-8")
        states: Any = np.memmap(mmap_path, dtype=np.float32, mode="r", shape=(t_len, c_len, ny, nx))
    else:
        logger.info("Using direct chunk-cached Zarr reader for %s (%d x %d x %d x %d)...", zarr_path.name, t_len, c_len, ny, nx)
        states = _ZarrStateAccessor(zarr_path)

    epochs_s = np.asarray(grp["epoch_s"][:], dtype=np.int64)
    static_raw = np.asarray(grp["static"][:], dtype=np.float32)
    static_4 = static_raw[:C_STATIC].astype(np.float32)
    hs_m = np.asarray(grp["hs_m"][:], dtype=np.float32)
    lsm = np.asarray(grp["lsm"][:], dtype=np.float32)
    return states, epochs_s, static_4, static_raw, hs_m, lsm


def _obs_parquet_name_for_family(fam: str) -> str:
    if fam == "lam_bnl_ns_de_2p5km":
        return "obs_lam.parquet"
    if fam == "d2_eu_lcc":
        return "obs_d2_eu.parquet"
    return "obs_global.parquet"


def load_compiled_archive(
    domain_family: str,
    data_root: Path | str,
    *,
    obs_parquet_path: Optional[Path | str] = None,
    normalizer_override: Optional[PerLevelSINormalizer] = None,
    use_memmap: Optional[bool] = None,
) -> CompiledArchive:
    """Load compiled dataset, verify strict chronological zero leakage, and pre-index observations."""
    fam = resolve_domain_family(domain_family)
    root = Path(data_root) / "compiled"
    zarr_p = root / f"{fam}.zarr"
    norm_p = root / f"{fam}_normalizer.json"
    split_p = root / f"{fam}_split.json"
    if obs_parquet_path is None:
        obs_pq = root / _obs_parquet_name_for_family(fam)
    else:
        obs_pq = Path(obs_parquet_path)

    states, epochs_s, static_4, static_raw, hs_m, lsm = _ensure_state_memmap(zarr_p, use_memmap=use_memmap)
    normalizer = normalizer_override if normalizer_override is not None else PerLevelSINormalizer.load_json(norm_p)
    split_raw = json.loads(split_p.read_text(encoding="utf-8"))
    split = build_chronological_splits(
        epochs_s,
        min_buffer_days=int(split_raw.get("buffer_days", 14)),
        min_val_days=365,
        train_end_utc=split_raw["train_end_utc"],
        val_end_utc=split_raw["val_end_utc"],
    )
    verify_zero_leakage(epochs_s[split.train_idx], epochs_s[split.val_idx], epochs_s[split.test_idx])

    # Hard check that normalizer fit timestamp <= split.train_end_epoch (no future leakage)
    if normalizer.fit_end_utc:
        fit_end_ep = int(datetime.datetime.fromisoformat(normalizer.fit_end_utc.replace("Z", "+00:00")).timestamp())
        if fit_end_ep > split.train_end_epoch:
            raise ValueError(f"Normalizer fit_end_utc {normalizer.fit_end_utc} exceeds Train end {split.train_end_utc}!")

    # Compute 6-hourly diurnal mean tendency strictly on Train timestamps only
    train_epochs = epochs_s[split.train_idx]
    hrs = ((train_epochs // 3600) % 24) // 6  # 0=00Z, 1=06Z, 2=12Z, 3=18Z
    diurnal_mean = np.zeros((4, C_STATE, states.shape[2], states.shape[3]), dtype=np.float64)
    for slot in range(4):
        idx_s = split.train_idx[hrs == slot]
        if idx_s.size > 0:
            step = max(1, len(idx_s) // 240)
            diurnal_mean[slot] = np.mean(states[idx_s[::step]], axis=0, dtype=np.float64)
    diurnal_delta = np.zeros((4, C_STATE, states.shape[2], states.shape[3]), dtype=np.float32)
    for slot in range(4):
        prev_slot = (slot - 1) % 4
        diurnal_delta[slot] = (diurnal_mean[slot] - diurnal_mean[prev_slot]).astype(np.float32)

    # Load and pre-index observations in memory as contiguous NumPy arrays
    obs_by_epoch: Dict[int, Tuple[int, int]] = {}
    obs_arrays: Dict[str, np.ndarray] = {}
    if obs_pq.is_file() and obs_pq.stat().st_size > 0:
        df = pd.read_parquet(obs_pq)
        if len(df) > 0:
            df = df.sort_values("epoch_s").reset_index(drop=True)
            ep_arr = df["epoch_s"].to_numpy(dtype=np.int64)
            obs_arrays = {
                "epoch_s": ep_arr,
                "lat": df["lat"].to_numpy(dtype=np.float32),
                "lon": df["lon"].to_numpy(dtype=np.float32),
                "elev_m": df["elev_m"].to_numpy(dtype=np.float32),
                "pressure_pa": df["pressure_pa"].to_numpy(dtype=np.float32),
                "var_type": df["var_type"].to_numpy(dtype=object),
                "value": df["value"].to_numpy(dtype=np.float64),
                "sigma_obs": df["sigma_obs"].to_numpy(dtype=np.float32),
                "provider": df["provider"].to_numpy(dtype=object),
                "station_id": df["station_id"].to_numpy(dtype=object),
                "provider_qc": df["provider_qc"].to_numpy(dtype=np.int8),
                "is_withheld": (df["station_split"].to_numpy(dtype=object) == "withheld_verify"),
            }
            uniq_ep, starts, counts = np.unique(ep_arr, return_index=True, return_counts=True)
            obs_by_epoch = {int(e): (int(s), int(s + c)) for e, s, c in zip(uniq_ep, starts, counts)}

    spec = build_analysis_domain_spec(fam, nz=65)
    static_7 = (
        static_raw.astype(np.float32)
        if static_raw.shape[0] == C_STATIC_UNIFIED
        else build_static_conditioning(spec, hs_m, lsm, unified=True)
    )
    return CompiledArchive(
        domain_family=fam,
        spec=spec,
        states=states,
        epochs_s=epochs_s,
        static_4=static_4,
        static_7=static_7,
        hs_m=hs_m,
        lsm=lsm,
        normalizer=normalizer,
        split=split,
        obs_by_epoch=obs_by_epoch,
        obs_arrays=obs_arrays,
        diurnal_delta=diurnal_delta,
    )


def _advect_6h_state(state: np.ndarray, spec: DomainSpec, dt_sec: float = 21_600.0) -> np.ndarray:
    """Semi-Lagrangian / Eulerian conservative 6h advection of a 66-ch state to construct a strictly causal background."""
    out = np.asarray(state, dtype=np.float32).copy()
    ny, nx = spec.ny, spec.nx
    if ny < 3 or nx < 3:
        return out
    dx_eff = np.maximum(float(spec.dx_m) / np.maximum(spec.map_factor, 0.1), 1000.0)
    dy_eff = max(float(spec.dy_m), 1000.0)

    # Advect 3D dynamics (T, u, v, qv) using 700/850/500 hPa winds and 2D sfc using 10m winds (skip SST)
    u3 = state[VAR3D_SLICES["u"]].astype(np.float64)
    v3 = state[VAR3D_SLICES["v"]].astype(np.float64)
    # Limit Courant advection step for smooth synoptic trajectory proxy
    dt_eff = 0.55 * float(dt_sec)

    def _adv_arr(arr_2d_or_3d: np.ndarray, u_vel: np.ndarray, v_vel: np.ndarray) -> np.ndarray:
        a = np.asarray(arr_2d_or_3d, dtype=np.float64)
        if spec.is_periodic_lon:
            dax = 0.5 * (np.roll(a, -1, axis=-1) - np.roll(a, 1, axis=-1)) / dx_eff
        else:
            dax = np.gradient(a, axis=-1) / dx_eff
        day = np.gradient(a, dy_eff, axis=-2)
        cap = 0.35 * np.maximum(np.std(a, axis=(-2, -1), keepdims=True), 1e-4)
        tend = np.clip(-dt_eff * (u_vel * dax + v_vel * day), -cap, cap)
        return (a + tend).astype(np.float32)

    for key in ("T", "u", "v", "qv"):
        sl = VAR3D_SLICES[key]
        out[sl] = _adv_arr(state[sl], u3, v3)
    out[VAR3D_SLICES["qv"]] = np.clip(out[VAR3D_SLICES["qv"]], 1e-8, 0.04)

    u10 = state[VAR2D_IDX["u10"]].astype(np.float64)
    v10 = state[VAR2D_IDX["v10"]].astype(np.float64)
    for key in ("ps", "t2m", "q2m", "u10", "v10"):
        idx2 = VAR2D_IDX[key]
        out[idx2] = _adv_arr(state[idx2], u10, v10)
    out[VAR2D_IDX["q2m"]] = np.clip(out[VAR2D_IDX["q2m"]], 1e-8, 0.04)
    return out


def build_causal_4d_background(
    archive: CompiledArchive,
    idx_t0: int,
    *,
    rng: Optional[np.random.Generator] = None,
    nmc_train_indices: Optional[np.ndarray] = None,
    augment_nmc: bool = False,
) -> np.ndarray:
    """Construct strictly causal 4D background trajectory `(3, 66, H, W)` using ONLY past state `idx_t0 - 1`."""
    idx_prev = max(0, idx_t0 - 1)
    x_prev = np.asarray(archive.states[idx_prev], dtype=np.float32)
    slot_t0 = int((archive.epochs_s[idx_t0] // 3600) % 24) // 6
    slot_next = (slot_t0 + 1) % 4

    x_bg_0 = _advect_6h_state(x_prev, archive.spec, dt_sec=21_600.0)
    # Apply Train-climatological 6h diurnal tendency to preserve exact diurnal cycle without seeing x_true(t0)
    for k2 in ("t2m", "u10", "v10"):
        i2 = VAR2D_IDX[k2]
        x_bg_0[i2] = x_bg_0[i2] + archive.diurnal_delta[slot_t0, i2]
    x_bg_0[VAR2D_IDX["t2m"]] = np.clip(x_bg_0[VAR2D_IDX["t2m"]], 185.0, 335.0)

    if augment_nmc and rng is not None and nmc_train_indices is not None and len(nmc_train_indices) > 8:
        # Add realistic Train-era balanced NMC perturbation (0.15..0.35 of a 6h difference)
        j = int(rng.choice(nmc_train_indices))
        j_prev = max(0, j - 1)
        diff = np.asarray(archive.states[j], dtype=np.float32) - np.asarray(archive.states[j_prev], dtype=np.float32)
        scale = float(rng.uniform(0.15, 0.40))
        x_bg_0 = x_bg_0 + scale * diff
        x_bg_0[VAR3D_SLICES["qv"]] = np.clip(x_bg_0[VAR3D_SLICES["qv"]], 1e-8, 0.04)
        x_bg_0[VAR3D_SLICES["qc"]] = np.clip(x_bg_0[VAR3D_SLICES["qc"]], 0.0, 0.015)
        x_bg_0[VAR3D_SLICES["qr"]] = np.clip(x_bg_0[VAR3D_SLICES["qr"]], 0.0, 0.015)
        x_bg_0[VAR2D_IDX["q2m"]] = np.clip(x_bg_0[VAR2D_IDX["q2m"]], 1e-8, 0.04)
        x_bg_0[VAR2D_IDX["sst"]] = np.clip(x_bg_0[VAR2D_IDX["sst"]], 271.15, 310.0)

    x_bg_next = _advect_6h_state(x_bg_0, archive.spec, dt_sec=21_600.0)
    for k2 in ("t2m", "u10", "v10"):
        i2 = VAR2D_IDX[k2]
        x_bg_next[i2] = x_bg_next[i2] + archive.diurnal_delta[slot_next, i2]
    return np.stack([x_prev, x_bg_0, x_bg_next], axis=0).astype(np.float32)


def _bilinear_eval_state(
    state_phys: np.ndarray,
    spec: DomainSpec,
    lats: np.ndarray,
    lons: np.ndarray,
    pressures_pa: np.ndarray,
    var_types: Sequence[str],
) -> np.ndarray:
    """Fast forward operator H(x) on the `(66, H, W)` analysis state for archived observations."""
    ny, nx = spec.ny, spec.nx
    n = len(var_types)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    ln_plev = np.log(np.array(AI_PLEV_PA, dtype=np.float64))
    for k in range(n):
        la = float(lats[k])
        lo = float(lons[k])
        if not (math.isfinite(la) and math.isfinite(lo)):
            continue
        if spec.is_projected and spec.projection is not None:
            ox, oy = spec.projection.latlon_to_xy(la, lo)
            fx = (float(ox) - float(spec.x_m[0])) / float(spec.x_m[1] - spec.x_m[0])
            fy = (float(oy) - float(spec.y_m[0])) / float(spec.y_m[1] - spec.y_m[0])
            if fx < -0.5 or fx > nx - 0.5 or fy < -0.5 or fy > ny - 0.5:
                continue
            fx = float(np.clip(fx, 0.0, nx - 1.000001))
            fy = float(np.clip(fy, 0.0, ny - 1.000001))
            i0, i1 = int(math.floor(fx)), min(int(math.floor(fx)) + 1, nx - 1)
            j0, j1 = int(math.floor(fy)), min(int(math.floor(fy)) + 1, ny - 1)
            wx, wy = fx - i0, fy - j0
        else:
            lo_n = lo % 360.0 if float(spec.x_m[-1]) > 180.0 else (((lo + 180.0) % 360.0) - 180.0)
            fy = float(np.clip((la - float(spec.y_m[0])) / float(spec.y_m[1] - spec.y_m[0]), 0.0, ny - 1.000001))
            j0, j1 = int(math.floor(fy)), min(int(math.floor(fy)) + 1, ny - 1)
            wy = fy - j0
            fx = ((lo_n - float(spec.x_m[0])) / float(spec.x_m[1] - spec.x_m[0])) % float(nx)
            i0, i1 = int(math.floor(fx)) % nx, (int(math.floor(fx)) + 1) % nx
            wx = fx - math.floor(fx)

        def _h2(ch: int) -> float:
            f = state_phys[ch]
            return float(
                (1.0 - wy) * (1.0 - wx) * f[j0, i0]
                + (1.0 - wy) * wx * f[j0, i1]
                + wy * (1.0 - wx) * f[j1, i0]
                + wy * wx * f[j1, i1]
            )

        vt = str(var_types[k])
        p_pa = float(pressures_pa[k]) if math.isfinite(float(pressures_pa[k])) and pressures_pa[k] > 0 else None
        if vt == "ps":
            out[k] = _h2(VAR2D_IDX["ps"])
        elif vt == "t2m":
            out[k] = _h2(VAR2D_IDX["t2m"])
        elif vt == "qv2m":
            out[k] = _h2(VAR2D_IDX["q2m"])
        elif vt == "sst":
            out[k] = _h2(VAR2D_IDX["sst"])
        elif vt == "u_geo" and p_pa is None:
            out[k] = _h2(VAR2D_IDX["u10"])
        elif vt == "v_geo" and p_pa is None:
            out[k] = _h2(VAR2D_IDX["v10"])
        elif p_pa is not None:
            pos = float(np.interp(-math.log(max(p_pa, 1000.0)), -ln_plev, np.arange(len(AI_PLEV_PA))))
            pos = float(np.clip(pos, 0.0, len(AI_PLEV_PA) - 1.000001))
            k0, k1 = int(math.floor(pos)), min(int(math.floor(pos)) + 1, len(AI_PLEV_PA) - 1)
            wk = pos - k0
            key_3 = "T" if vt in ("T_ua", "theta_p", "theta") else ("u" if vt == "u_geo" else ("v" if vt == "v_geo" else "qv"))
            c0 = VAR3D_SLICES[key_3].start
            v0 = _h2(c0 + k0)
            v1 = _h2(c0 + k1)
            out[k] = (1.0 - wk) * v0 + wk * v1
    return out


def _gather_window_obs(
    archive: CompiledArchive,
    idx_t0: int,
    *,
    include_withheld: bool = False,
) -> Dict[str, Any]:
    """Gather assimilated (and optionally withheld) archived observations across `[t0-1, t0, t0+1]`."""
    oa = archive.obs_arrays
    empty = {
        "lats": np.zeros(0, dtype=np.float32),
        "lons": np.zeros(0, dtype=np.float32),
        "elevs": np.zeros(0, dtype=np.float32),
        "pressures": np.zeros(0, dtype=np.float32),
        "t_offs": np.zeros(0, dtype=np.float32),
        "var_types": [],
        "values": np.zeros(0, dtype=np.float64),
        "sigmas": np.zeros(0, dtype=np.float32),
        "providers": [],
        "station_ids": [],
        "provider_qc": np.zeros(0, dtype=np.int8),
        "is_withheld": np.zeros(0, dtype=bool),
    }
    if not oa:
        return empty

    t0_ep = int(archive.epochs_s[idx_t0])
    slices = []
    for off_idx in (-1, 0, 1):
        j = idx_t0 + off_idx
        if 0 <= j < len(archive.epochs_s):
            ep_j = int(archive.epochs_s[j])
            if abs(ep_j - t0_ep) <= 21_600 and ep_j in archive.obs_by_epoch:
                s, e = archive.obs_by_epoch[ep_j]
                slices.append(slice(s, e))
    if not slices:
        return empty

    idxs = np.concatenate([np.arange(sl.start, sl.stop, dtype=np.int64) for sl in slices])
    if not include_withheld:
        idxs = idxs[~oa["is_withheld"][idxs]]
    if idxs.size == 0:
        return empty

    return {
        "lats": oa["lat"][idxs],
        "lons": oa["lon"][idxs],
        "elevs": oa["elev_m"][idxs],
        "pressures": oa["pressure_pa"][idxs],
        "t_offs": (oa["epoch_s"][idxs] - t0_ep).astype(np.float32),
        "var_types": oa["var_type"][idxs].tolist(),
        "values": oa["value"][idxs],
        "sigmas": oa["sigma_obs"][idxs],
        "providers": oa["provider"][idxs].tolist(),
        "station_ids": oa["station_id"][idxs].tolist(),
        "provider_qc": oa["provider_qc"][idxs],
        "is_withheld": oa["is_withheld"][idxs],
    }


def _to_qc_var_observations(obs_dict: Dict[str, Any], max_obs: int = 1800, rng: Optional[np.random.Generator] = None) -> List[VarObservation]:
    n = len(obs_dict["values"])
    if n == 0:
        return []
    if n > max_obs:
        if rng is not None:
            sel = np.sort(rng.choice(n, size=max_obs, replace=False))
        else:
            sel = np.linspace(0, n - 1, max_obs, dtype=np.int64)
    else:
        sel = np.arange(n, dtype=np.int64)

    out: List[VarObservation] = []
    for i in sel:
        vt = str(obs_dict["var_types"][i])
        vt_op = "theta_p" if vt == "T_ua" else vt
        p_raw = float(obs_dict["pressures"][i])
        p_opt = p_raw if (math.isfinite(p_raw) and p_raw > 0.0) else None
        val = float(obs_dict["values"][i])
        if vt == "T_ua" and p_opt is not None:
            # Convert SI temperature [K] cleanly to theta_p relative to 288.15K reference
            z_approx = max(0.0, -7400.0 * math.log(max(p_opt / 101_325.0, 1e-4)))
            th_bar = 288.15 * math.exp((1e-4 / 9.80665) * z_approx)
            val = (val / ((p_opt / 100_000.0) ** KAPPA)) - th_bar
        out.append(
            VarObservation(
                station_id=str(obs_dict["station_ids"][i]),
                var_type=vt_op,
                lat=float(obs_dict["lats"][i]),
                lon=float(obs_dict["lons"][i]),
                alt_m=float(obs_dict["elevs"][i]),
                pressure_pa=p_opt,
                value=val,
                error_variance=max(float(obs_dict["sigmas"][i]) ** 2, 1e-8),
                time_offset_sec=float(obs_dict["t_offs"][i]),
                valid=True,
                meta={"value_qc": int(obs_dict["provider_qc"][i])},
            )
        )
    return out


def _eval_qc_features_fast(
    obs_dict: Dict[str, Any],
    bg_4d: np.ndarray,
    spec: DomainSpec,
    hs_m: np.ndarray,
    lsm: np.ndarray,
    epoch_s: int,
    *,
    run_titan: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract QC feature matrix `(N, 28)` + masks directly for archived observations."""
    n = len(obs_dict["values"])
    if n == 0:
        return (
            np.zeros((0, F_QC), dtype=np.float32),
            np.zeros(0, dtype=bool),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )

    bg_0 = bg_4d[1]
    t_offs = obs_dict["t_offs"]
    h_xb = np.empty(n, dtype=np.float64)
    for slot_idx, mask in ((0, t_offs < -3600.0), (1, np.abs(t_offs) <= 3600.0), (2, t_offs > 3600.0)):
        if np.any(mask):
            idx_m = np.where(mask)[0]
            h_xb[idx_m] = _bilinear_eval_state(
                bg_4d[slot_idx],
                spec,
                obs_dict["lats"][idx_m],
                obs_dict["lons"][idx_m],
                obs_dict["pressures"][idx_m],
                [obs_dict["var_types"][i] for i in idx_m],
            )

    # Convert 66-ch bg_0 to lightweight dict [surface, 850hPa, 500hPa] expected by extract_obs_qc_features
    s_t = VAR3D_SLICES["T"].start
    s_u = VAR3D_SLICES["u"].start
    s_v = VAR3D_SLICES["v"].start
    s_q = VAR3D_SLICES["qv"].start
    bg_dict = {
        "ps": bg_0[VAR2D_IDX["ps"]],
        "theta_p": np.stack([bg_0[VAR2D_IDX["t2m"]], bg_0[s_t + 2], bg_0[s_t + 5]], axis=0),
        "u": np.stack([bg_0[VAR2D_IDX["u10"]], bg_0[s_u + 2], bg_0[s_u + 5]], axis=0),
        "v": np.stack([bg_0[VAR2D_IDX["v10"]], bg_0[s_v + 2], bg_0[s_v + 5]], axis=0),
        "qv": np.stack([bg_0[VAR2D_IDX["q2m"]], bg_0[s_q + 2], bg_0[s_q + 5]], axis=0),
        "sst": bg_0[VAR2D_IDX["sst"]],
    }
    obs_objs: List[VarObservation] = []
    for i in range(n):
        vt = str(obs_dict["var_types"][i])
        p_raw = float(obs_dict["pressures"][i])
        val = float(obs_dict["values"][i])
        obs_objs.append(
            VarObservation(
                station_id=str(obs_dict["station_ids"][i]),
                var_type=vt,
                lat=float(obs_dict["lats"][i]),
                lon=float(obs_dict["lons"][i]),
                alt_m=float(obs_dict["elevs"][i]),
                pressure_pa=p_raw if (math.isfinite(p_raw) and p_raw > 0) else None,
                value=val,
                error_variance=max(float(obs_dict["sigmas"][i]) ** 2, 1e-8),
                time_offset_sec=float(obs_dict["t_offs"][i]),
                valid=True,
                meta={"value_qc": int(obs_dict["provider_qc"][i])},
            )
        )

    dt_u = datetime.datetime.fromtimestamp(int(epoch_s), tz=datetime.timezone.utc)
    qc_res = extract_obs_qc_features(
        obs_objs,
        h_xb,
        bg_dict,
        spec,
        hs_m,
        lsm,
        valid_time_utc=dt_u,
        max_bg_sigma=8.0,
        run_titan=run_titan,
    )
    return qc_res.features, qc_res.layer13_pass, qc_res.d, qc_res.z_bg, h_xb


def build_qc_training_tensors(
    archive: CompiledArchive,
    split_indices: np.ndarray,
    *,
    max_timestamps: int = 450,
    seed: int = 42,
    inject_synthetic_outliers: bool = True,
) -> Dict[str, np.ndarray]:
    """Build labeled `(features, y_outlier, z_bg, layer13_pass)` dataset from real multi-year observations."""
    rng = np.random.default_rng(seed)
    # Sample evenly across all seasons in the split (skip first 4 indices so t0-24h causal lag exists)
    valid_idxs = split_indices[split_indices >= 4]
    if len(valid_idxs) > max_timestamps:
        sel = valid_idxs[np.linspace(0, len(valid_idxs) - 1, max_timestamps, dtype=np.int64)]
    else:
        sel = valid_idxs

    feats_l, out_l, zbg_l, l13_l = [], [], [], []
    for idx_t0 in sel:
        obs_d = _gather_window_obs(archive, int(idx_t0), include_withheld=False)
        n = len(obs_d["values"])
        if n == 0:
            continue
        if n > 800:
            sub = np.sort(rng.choice(n, size=800, replace=False))
            obs_d = {
                k: ([v[i] for i in sub] if isinstance(v, list) else v[sub])
                for k, v in obs_d.items()
            }
            n = len(obs_d["values"])

        bg_4d = build_causal_4d_background(archive, int(idx_t0))
        y_outlier = (obs_d["provider_qc"] >= 3).astype(np.float32)

        # Inject realistic sensor faults (spikes, stuck bias, sign flip, unit error) on 10% of clean Train obs
        if inject_synthetic_outliers:
            clean_idx = np.where(y_outlier == 0.0)[0]
            n_corrupt = max(1, int(round(0.10 * len(clean_idx)))) if clean_idx.size > 0 else 0
            if n_corrupt > 0:
                cor_idx = rng.choice(clean_idx, size=n_corrupt, replace=False)
                for ci in cor_idx:
                    vt = str(obs_d["var_types"][ci])
                    sig = max(float(obs_d["sigmas"][ci]), 1e-4)
                    kind = int(rng.integers(0, 4))
                    if kind == 0:  # Gross spike (4..16 sigma)
                        obs_d["values"][ci] += float(rng.choice([-1.0, 1.0]) * rng.uniform(4.0, 16.0) * sig * 1.5)
                    elif kind == 1:  # Wind direction 180 deg sign flip or large bias
                        if vt in ("u_geo", "v_geo") and abs(obs_d["values"][ci]) > 2.0:
                            obs_d["values"][ci] = -obs_d["values"][ci]
                        else:
                            obs_d["values"][ci] += float(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 12.0) * sig)
                    elif kind == 2:  # Unit conversion error (C vs K / hPa vs Pa / % vs kg/kg)
                        if vt in ("t2m", "sst", "T_ua"):
                            obs_d["values"][ci] -= 27.315 if rng.random() < 0.5 else -15.0
                        elif vt == "ps":
                            obs_d["values"][ci] += float(rng.choice([-1.0, 1.0]) * rng.uniform(800.0, 3500.0))
                        elif vt in ("qv2m", "qv"):
                            obs_d["values"][ci] *= float(rng.uniform(2.5, 5.0))
                        else:
                            obs_d["values"][ci] += float(rng.choice([-1.0, 1.0]) * 12.0 * sig)
                    else:  # Calibration drift (3.5..7 sigma)
                        obs_d["values"][ci] += float(rng.choice([-1.0, 1.0]) * rng.uniform(3.5, 7.0) * sig)
                    y_outlier[ci] = 1.0

        feat, l13, _d, z_bg, _h = _eval_qc_features_fast(
            obs_d, bg_4d, archive.spec, archive.hs_m, archive.lsm, int(archive.epochs_s[idx_t0]), run_titan=True
        )
        feats_l.append(feat)
        out_l.append(y_outlier)
        zbg_l.append(np.clip(z_bg, -25.0, 25.0).astype(np.float32))
        l13_l.append(l13.astype(np.float32))

    if not feats_l:
        raise RuntimeError(f"Collected 0 QC training observations for {archive.domain_family}!")
    return {
        "features": np.concatenate(feats_l, axis=0),
        "y_outlier": np.concatenate(out_l, axis=0),
        "z_bg": np.concatenate(zbg_l, axis=0),
        "layer13_pass": np.concatenate(l13_l, axis=0),
    }


def train_ai_qc_stage(
    archive: CompiledArchive,
    ckpt_root: Path | str = DEFAULT_AI_CKPT_ROOT,
    *,
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 1e-3,
    patience: int = 8,
    max_train_ts: int = 450,
    max_val_ts: int = 160,
    seed: int = 42,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train `AIQualityControlNet` on real + augmented Train observations and validate out-of-sample."""
    device = configure_rtx3060_cuda()
    torch.manual_seed(seed)
    np.random.seed(seed)

    logger.info("[%s][AI-QC] Building Train/Val QC feature tensors...", archive.domain_family)
    tr_data = build_qc_training_tensors(
        archive, archive.split.train_idx, max_timestamps=max_train_ts, seed=seed, inject_synthetic_outliers=True
    )
    va_data = build_qc_training_tensors(
        archive, archive.split.val_idx, max_timestamps=max_val_ts, seed=seed + 1, inject_synthetic_outliers=True
    )

    model = build_ai_qc_model(in_features=F_QC, hidden_dim=192, n_blocks=4, dropout=0.1).to(device)
    pos_cnt = float(np.sum(tr_data["y_outlier"] > 0.5))
    neg_cnt = float(np.sum(tr_data["y_outlier"] <= 0.5))
    pos_weight = torch.tensor([min(8.0, max(1.0, neg_cnt / max(pos_cnt, 1.0)))], device=device, dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    sched_warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=max(1, min(3, epochs // 5)))
    sched_plat = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3, min_lr=1e-5)
    ema = ModelEMA(model, decay=0.99)
    early = EarlyStopping(patience=patience, min_delta=1e-4, mode="min")

    x_tr = torch.from_numpy(tr_data["features"])
    y_tr = torch.from_numpy(tr_data["y_outlier"])
    z_tr = torch.from_numpy(tr_data["z_bg"])
    x_va = torch.from_numpy(va_data["features"]).to(device)
    y_va = torch.from_numpy(va_data["y_outlier"]).to(device)
    z_va = torch.from_numpy(va_data["z_bg"]).to(device)

    n_tr = x_tr.shape[0]
    history: List[Dict[str, float]] = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        tr_loss_sum = 0.0
        n_batches = 0
        for s0 in range(0, n_tr, batch_size):
            idx_b = perm[s0 : s0 + batch_size]
            xb = x_tr[idx_b].to(device, non_blocking=True)
            yb = y_tr[idx_b].to(device, non_blocking=True)
            zb = z_tr[idx_b].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logit, log_infl = model(xb)
            logit_f = logit.float()
            log_infl_f = log_infl.float()
            loss_cls = bce(logit_f, yb)
            clean_m = (yb < 0.5).float()
            z_clamped = torch.clamp(zb, -10.0, 10.0)
            loss_nll = 0.5 * torch.sum(
                clean_m * (2.0 * log_infl_f + (z_clamped * torch.exp(-log_infl_f)) ** 2)
            ) / torch.clamp(clean_m.sum(), min=1.0)
            loss = loss_cls + 0.25 * loss_nll
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            tr_loss_sum += float(loss.item())
            n_batches += 1

        if ep <= sched_warm.total_iters:
            sched_warm.step()

        # Validation with EMA weights
        ema_sd = ema.state_dict_for(model)
        eval_m = build_ai_qc_model(in_features=F_QC, hidden_dim=192, n_blocks=4, dropout=0.1).to(device)
        eval_m.load_state_dict({k: v.to(device) for k, v in ema_sd.items()})
        eval_m.eval()
        with torch.inference_mode():
            v_logit, v_infl = eval_m(x_va)
            v_cls = bce(v_logit.float(), y_va)
            v_clean = (y_va < 0.5).float()
            v_nll = 0.5 * torch.sum(
                v_clean * (2.0 * v_infl.float() + (torch.clamp(z_va, -10.0, 10.0) * torch.exp(-v_infl.float())) ** 2)
            ) / torch.clamp(v_clean.sum(), min=1.0)
            val_loss = float((v_cls + 0.25 * v_nll).item())
            probs = torch.sigmoid(v_logit.float()).cpu().numpy()

        sched_plat.step(val_loss)
        y_np = va_data["y_outlier"] > 0.5
        pred = probs >= 0.5
        tp = int(np.sum(pred & y_np))
        fp = int(np.sum(pred & (~y_np)))
        fn = int(np.sum((~pred) & y_np))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        history.append({"epoch": ep, "train_loss": tr_loss_sum / max(1, n_batches), "val_loss": val_loss, "val_f1": f1})
        logger.info(
            "[%s][AI-QC] epoch=%02d/%02d | train=%.4f | val=%.4f | P=%.3f R=%.3f F1=%.3f",
            archive.domain_family, ep, epochs, tr_loss_sum / max(1, n_batches), val_loss, prec, rec, f1,
        )
        if early.step(val_loss, ep, ema_sd):
            logger.info("[%s][AI-QC] Early stopping triggered at epoch %d (best=%d)", archive.domain_family, ep, early.best_epoch)
            break

    assert early.best_state_dict is not None
    best_model = build_ai_qc_model(in_features=F_QC, hidden_dim=192, n_blocks=4, dropout=0.1).to(device)
    best_model.load_state_dict({k: v.to(device) for k, v in early.best_state_dict.items()})
    best_model.eval()

    # Final Val AUROC & F1
    with torch.inference_mode():
        v_logit, _ = best_model(x_va)
        probs = torch.sigmoid(v_logit.float()).cpu().numpy()
    from sklearn.metrics import roc_auc_score
    y_true_b = (va_data["y_outlier"] > 0.5).astype(np.int32)
    auroc = float(roc_auc_score(y_true_b, probs)) if len(np.unique(y_true_b)) > 1 else float("nan")
    pred_b = probs >= 0.5
    tp = int(np.sum(pred_b & (y_true_b == 1)))
    fp = int(np.sum(pred_b & (y_true_b == 0)))
    fn = int(np.sum((~pred_b) & (y_true_b == 1)))
    val_metrics = {
        "best_epoch": early.best_epoch,
        "best_val_loss": early.best_score,
        "val_auroc": auroc,
        "val_precision": tp / max(1, tp + fp),
        "val_recall": tp / max(1, tp + fn),
        "val_f1": (2 * tp) / max(1, 2 * tp + fp + fn),
        "n_train_obs": int(n_tr),
        "n_val_obs": int(len(y_true_b)),
        "history": history,
    }
    ckpt_path = Path(ckpt_root) / archive.domain_family / "ai_qc_best.pt"
    save_ai_qc_checkpoint(
        ckpt_path,
        best_model,
        domain_family=archive.domain_family,
        val_metrics=val_metrics,
        split_metadata=archive.split.to_metadata(),
    )
    logger.info("[%s][AI-QC] Saved best checkpoint %s (val AUROC=%.4f, F1=%.4f)", archive.domain_family, ckpt_path, auroc, val_metrics["val_f1"])
    return best_model, val_metrics


class AI4DVarEpisodeDataset(Dataset):
    """Generates leak-free 4D-Var assimilation episodes `(bg_4d, true_state, innov_4d, prec_4d, doy_basis, withheld_obs)`."""

    def __init__(
        self,
        archive: CompiledArchive,
        indices: np.ndarray,
        qc_model: nn.Module,
        *,
        is_train: bool,
        seed: int = 123,
        max_obs_per_episode: int = 1200,
        normalizer_override: Optional[PerLevelSINormalizer] = None,
        use_unified_static: bool = False,
        multiscale_crop_prob: float = 0.0,
    ):
        self.archive = archive
        # Ensure t0 - 24h causal lag stays strictly inside the split (never cross the 14-day buffer!)
        idx_min = int(indices.min()) + 4
        self.indices = indices[indices >= idx_min].astype(np.int64)
        self.is_train = bool(is_train)
        self.seed = int(seed)
        self.max_obs = int(max_obs_per_episode)
        self.normalizer = normalizer_override if normalizer_override is not None else archive.normalizer
        self.use_unified_static = bool(use_unified_static)
        self.multiscale_crop_prob = float(multiscale_crop_prob)
        self.qc_model = qc_model.cpu().eval()
        for p in self.qc_model.parameters():
            p.requires_grad_(False)

    def __len__(self) -> int:
        return int(len(self.indices))

    def _crop_and_resample_lam(
        self,
        bg_4d: np.ndarray,
        true_phys: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[DomainSpec, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Random sub-domain crop resampled to 64x64 to teach fine/sub-km LAM spatial scales."""
        from dataclasses import replace

        base = self.archive.spec
        ny, nx = base.ny, base.nx
        crop_n = int(rng.integers(max(20, min(ny, nx) // 3), max(21, (3 * min(ny, nx)) // 4 + 1)))
        j0 = int(rng.integers(0, ny - crop_n + 1))
        i0 = int(rng.integers(0, nx - crop_n + 1))

        x_sub = np.linspace(float(base.x_m[i0]), float(base.x_m[i0 + crop_n - 1]), nx, dtype=np.float64)
        y_sub = np.linspace(float(base.y_m[j0]), float(base.y_m[j0 + crop_n - 1]), ny, dtype=np.float64)
        dx_s = float(x_sub[1] - x_sub[0])
        dy_s = float(y_sub[1] - y_sub[0])
        xx, yy = np.meshgrid(x_sub, y_sub)
        assert base.projection is not None
        lat2d, lon2d = base.projection.xy_to_latlon(xx, yy)
        crop_spec = replace(
            base,
            name=f"{base.name}_crop{crop_n}",
            x_m=x_sub,
            y_m=y_sub,
            dx_m=dx_s,
            dy_m=dy_s,
            lat2d=lat2d,
            lon2d=lon2d,
            map_factor=base.projection.map_scale_factor(lat2d),
            coriolis_f=base.projection.coriolis_f(lat2d),
        )
        bg_c = F.interpolate(
            torch.from_numpy(bg_4d[:, :, j0 : j0 + crop_n, i0 : i0 + crop_n]),
            size=(ny, nx),
            mode="bilinear",
            align_corners=True,
        ).numpy()
        tr_c = F.interpolate(
            torch.from_numpy(true_phys[:, j0 : j0 + crop_n, i0 : i0 + crop_n]).unsqueeze(0),
            size=(ny, nx),
            mode="bilinear",
            align_corners=True,
        ).squeeze(0).numpy()
        hs_c = F.interpolate(
            torch.from_numpy(self.archive.hs_m[j0 : j0 + crop_n, i0 : i0 + crop_n])[None, None],
            size=(ny, nx),
            mode="bilinear",
            align_corners=True,
        )[0, 0].numpy()
        lsm_c = np.clip(
            F.interpolate(
                torch.from_numpy(self.archive.lsm[j0 : j0 + crop_n, i0 : i0 + crop_n])[None, None],
                size=(ny, nx),
                mode="bilinear",
                align_corners=True,
            )[0, 0].numpy(),
            0.0,
            1.0,
        )
        st_c = build_static_conditioning(crop_spec, hs_c, lsm_c, unified=True)
        return crop_spec, bg_c, tr_c, hs_c, lsm_c, st_c

    def __getitem__(self, item: int) -> Dict[str, Any]:
        idx_t0 = int(self.indices[item])
        rng = np.random.default_rng(self.seed + idx_t0) if not self.is_train else np.random.default_rng()
        ep_t0 = int(self.archive.epochs_s[idx_t0])
        true_phys = np.asarray(self.archive.states[idx_t0], dtype=np.float32)

        bg_4d_phys = build_causal_4d_background(
            self.archive,
            idx_t0,
            rng=rng,
            nmc_train_indices=self.indices if self.is_train else None,
            augment_nmc=self.is_train,
        )

        ep_spec = self.archive.spec
        ep_hs = self.archive.hs_m
        ep_lsm = self.archive.lsm
        ep_static = self.archive.static_7 if self.use_unified_static else self.archive.static_4
        if (
            self.is_train
            and self.use_unified_static
            and (not ep_spec.is_periodic_lon)
            and self.multiscale_crop_prob > 0.0
            and float(rng.random()) < self.multiscale_crop_prob
        ):
            ep_spec, bg_4d_phys, true_phys, ep_hs, ep_lsm, ep_static = self._crop_and_resample_lam(
                bg_4d_phys, true_phys, rng
            )

        # Real archived observations (80% assimilate + 20% withheld_verify)
        obs_all = _gather_window_obs(self.archive, idx_t0, include_withheld=True)
        wh_mask = obs_all["is_withheld"]
        assimilate_idx = np.where(~wh_mask)[0]
        withheld_idx = np.where(wh_mask & (obs_all["provider_qc"] <= 2) & (np.abs(obs_all["t_offs"]) <= 3600.0))[0]

        if self.is_train and assimilate_idx.size > 10:
            # Random temporal-window dropout so solver handles both t0-only operational DA and 4D windows
            u_t = float(rng.random())
            if u_t < 0.30:
                m_win = np.abs(obs_all["t_offs"][assimilate_idx]) <= 3600.0
                if np.any(m_win):
                    assimilate_idx = assimilate_idx[m_win]
            elif u_t < 0.50:
                m_win = obs_all["t_offs"][assimilate_idx] <= 3600.0
                if np.any(m_win):
                    assimilate_idx = assimilate_idx[m_win]

            drop_p = float(rng.uniform(0.0, 0.25))
            keep_m = rng.random(assimilate_idx.size) >= drop_p
            if np.any(keep_m):
                assimilate_idx = assimilate_idx[keep_m]
        if assimilate_idx.size > self.max_obs:
            assimilate_idx = np.sort(rng.choice(assimilate_idx, size=self.max_obs, replace=False))

        obs_assim = {
            k: ([v[i] for i in assimilate_idx] if isinstance(v, list) else v[assimilate_idx])
            for k, v in obs_all.items()
        }
        # During Train, inject 6% outliers in assimilated obs so AI-QC + Huber-VarQC interaction is trained cleanly
        if self.is_train and len(obs_assim["values"]) > 20:
            n_inj = max(1, int(round(0.06 * len(obs_assim["values"]))))
            inj_idx = rng.choice(len(obs_assim["values"]), size=n_inj, replace=False)
            for ci in inj_idx:
                sig = max(float(obs_assim["sigmas"][ci]), 1e-4)
                obs_assim["values"][ci] += float(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 14.0) * sig)

        if len(obs_assim["values"]) > 0:
            feat, l13, d_arr, _z, _h = _eval_qc_features_fast(
                obs_assim,
                bg_4d_phys,
                ep_spec,
                ep_hs,
                ep_lsm,
                ep_t0,
                run_titan=False,  # Fast KD-tree buddy stats during data-loading; full TITAN used in eval/driver
            )
            with torch.inference_mode():
                w_qc, _, _ = self.qc_model.compute_weights(
                    torch.from_numpy(feat), torch.from_numpy(l13), p_reject=0.65
                )
            w_np = w_qc.numpy().astype(np.float64)
            r_inv_eff = w_np / np.maximum(obs_assim["sigmas"].astype(np.float64) ** 2, 1e-8)
            innov_4d, prec_4d = splat_arrays_to_4d_grid(
                obs_assim["lats"],
                obs_assim["lons"],
                obs_assim["pressures"],
                obs_assim["t_offs"],
                obs_assim["var_types"],
                d_arr,
                r_inv_eff,
                ep_spec,
                self.normalizer.std,
                bg_state_phys=bg_4d_phys[1],
                half_win_sec=21_600.0,
            )
        else:
            ny, nx = ep_spec.ny, ep_spec.nx
            innov_4d = np.zeros((3, C_STATE, ny, nx), dtype=np.float32)
            prec_4d = np.zeros((3, C_STATE, ny, nx), dtype=np.float32)

        # Normalize 4D background & truth strictly using Train-fitted normalizer
        eps_3 = np.array([ep_t0 - 21_600, ep_t0, ep_t0 + 21_600], dtype=np.int64)
        bg_norm_4d = self.normalizer.normalize_np(bg_4d_phys, eps_3)
        true_norm = self.normalizer.normalize_np(true_phys, np.array([ep_t0], dtype=np.int64))
        doy_b = doy_basis_from_epochs([ep_t0])[0].astype(np.float32)

        # Pack fixed-max withheld station observations for optional independent obs-space loss
        max_wh = 96
        wh_ch = np.full(max_wh, -1, dtype=np.int64)
        wh_y = np.zeros(max_wh, dtype=np.float32)
        wh_x = np.zeros(max_wh, dtype=np.float32)
        wh_val = np.zeros(max_wh, dtype=np.float32)
        wh_sig = np.ones(max_wh, dtype=np.float32)
        n_wh = 0
        ny, nx = ep_spec.ny, ep_spec.nx
        if withheld_idx.size > 0:
            if withheld_idx.size > max_wh:
                withheld_idx = np.sort(rng.choice(withheld_idx, size=max_wh, replace=False))
            for wi in withheld_idx:
                vt = str(obs_all["var_types"][wi])
                if vt not in ("t2m", "ps", "qv2m", "u_geo", "v_geo", "sst") or (
                    math.isfinite(float(obs_all["pressures"][wi])) and obs_all["pressures"][wi] > 0
                ):
                    continue
                ch_map = {"ps": "ps", "t2m": "t2m", "qv2m": "q2m", "u_geo": "u10", "v_geo": "v10", "sst": "sst"}
                ch_i = VAR2D_IDX[ch_map[vt]]
                la, lo = float(obs_all["lats"][wi]), float(obs_all["lons"][wi])
                if ep_spec.is_projected and ep_spec.projection is not None:
                    ox, oy = ep_spec.projection.latlon_to_xy(la, lo)
                    fx = (float(ox) - float(ep_spec.x_m[0])) / float(ep_spec.x_m[1] - ep_spec.x_m[0])
                    fy = (float(oy) - float(ep_spec.y_m[0])) / float(ep_spec.y_m[1] - ep_spec.y_m[0])
                else:
                    lo_n = lo % 360.0 if float(ep_spec.x_m[-1]) > 180.0 else (((lo + 180.0) % 360.0) - 180.0)
                    fx = ((lo_n - float(ep_spec.x_m[0])) / float(ep_spec.x_m[1] - ep_spec.x_m[0])) % float(nx)
                    fy = (la - float(ep_spec.y_m[0])) / float(ep_spec.y_m[1] - ep_spec.y_m[0])
                if 0.0 <= fx <= nx - 1.0 and 0.0 <= fy <= ny - 1.0:
                    wh_ch[n_wh] = ch_i
                    wh_x[n_wh] = (2.0 * fx / max(nx - 1, 1)) - 1.0
                    wh_y[n_wh] = (2.0 * fy / max(ny - 1, 1)) - 1.0
                    wh_val[n_wh] = float(obs_all["values"][wi])
                    wh_sig[n_wh] = max(float(obs_all["sigmas"][wi]), 1e-4)
                    n_wh += 1

        return {
            "bg_norm_4d": torch.from_numpy(bg_norm_4d),
            "true_norm": torch.from_numpy(true_norm),
            "innov_4d": torch.from_numpy(innov_4d),
            "prec_4d": torch.from_numpy(prec_4d),
            "static": torch.from_numpy(ep_static),
            "doy_basis": torch.from_numpy(doy_b),
            "wh_ch": torch.from_numpy(wh_ch),
            "wh_xy": torch.from_numpy(np.stack([wh_x, wh_y], axis=-1)),  # (max_wh, 2)
            "wh_val": torch.from_numpy(wh_val),
            "wh_sig": torch.from_numpy(wh_sig),
        }


def _build_channel_loss_weights(device: torch.device) -> torch.Tensor:
    w = np.ones(C_STATE, dtype=np.float32)
    # Extra emphasis on surface & lower troposphere (1000..850 hPa) where weather impacts & obs concentrate
    for var_3 in ("T", "u", "v", "qv"):
        s = VAR3D_SLICES[var_3].start
        w[s : s + 3] = 1.4
    for var_c in ("qc", "qr"):
        sl = VAR3D_SLICES[var_c]
        w[sl] = 0.35
    for k2 in ("ps", "t2m", "q2m", "u10", "v10", "sst"):
        w[VAR2D_IDX[k2]] = 1.6
    return torch.from_numpy(w).to(device).view(1, C_STATE, 1, 1)


def _compute_4dvar_loss(
    dx_norm: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    normalizer: PerLevelSINormalizer,
    area_w: torch.Tensor,
    ch_w: torch.Tensor,
    is_periodic_lon: bool,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Composite FP32 loss: weighted SmoothL1+MSE on 66 ch + withheld station obs loss + smoothness."""
    dx_f = dx_norm.float()
    bg_t0 = batch["bg_norm_4d"][:, 1].float()
    true_norm = batch["true_norm"].float()
    ana_norm = bg_t0 + dx_f

    err = ana_norm - true_norm
    wt = area_w * ch_w
    loss_huber = (F.smooth_l1_loss(ana_norm, true_norm, reduction="none", beta=0.5) * wt).mean()
    loss_mse = ((err * err) * wt).mean()
    loss_state = 0.5 * loss_huber + 0.5 * loss_mse

    # Independent 20% withheld-station observation loss (in normalized observation error units)
    wh_ch = batch["wh_ch"]  # (B, M)
    valid_wh = wh_ch >= 0
    loss_obs = torch.zeros((), device=dx_f.device, dtype=torch.float32)
    if torch.any(valid_wh):
        ana_phys = normalizer.denormalize_torch(ana_norm, batch["doy_basis"].float())
        grid_pts = batch["wh_xy"].unsqueeze(1).float()  # (B, 1, M, 2)
        sampled = F.grid_sample(
            ana_phys,
            grid_pts,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(2)  # (B, 66, M)
        ch_clamped = torch.clamp(wh_ch, min=0).unsqueeze(1)  # (B, 1, M)
        pred_obs = torch.gather(sampled, 1, ch_clamped).squeeze(1)  # (B, M)
        z_wh = (pred_obs - batch["wh_val"].float()) / torch.clamp(batch["wh_sig"].float(), min=1e-4)
        z_wh = torch.where(valid_wh, torch.clamp(z_wh, -15.0, 15.0), torch.zeros_like(z_wh))
        loss_obs = F.smooth_l1_loss(z_wh, torch.zeros_like(z_wh), reduction="sum", beta=1.5) / torch.clamp(
            valid_wh.sum().float(), min=1.0
        )

    # Spatial smoothness regularization on increment dx_norm
    dy_inc = dx_f[:, :, 1:, :] - dx_f[:, :, :-1, :]
    if is_periodic_lon:
        dx_inc = dx_f - torch.roll(dx_f, shifts=1, dims=-1)
    else:
        dx_inc = dx_f[:, :, :, 1:] - dx_f[:, :, :, :-1]
    loss_smooth = 0.5 * (torch.mean(dy_inc * dy_inc) + torch.mean(dx_inc * dx_inc))

    total = loss_state + 0.08 * loss_obs + 2.0e-3 * loss_smooth
    return total, {
        "loss_state": float(loss_state.item()),
        "loss_obs": float(loss_obs.item()),
        "loss_smooth": float(loss_smooth.item()),
    }


def train_ai_4dvar_stage(
    archive: CompiledArchive,
    ckpt_root: Path | str = DEFAULT_AI_CKPT_ROOT,
    *,
    qc_ckpt_path: Optional[Path | str] = None,
    epochs: int = 45,
    batch_size: int = 8,
    grad_accum_steps: int = 4,
    lr: float = 3e-4,
    base_ch: int = 64,
    n_iters: int = 4,
    patience: int = 10,
    use_compile: bool = False,
    num_workers: int = 2,
    seed: int = 42,
    smoke_test: bool = False,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train unrolled `AI4DVarSolver` on RTX 3060 (BF16+TF32, fused AdamW, grad ckpt, EMA, EarlyStopping)."""
    device = configure_rtx3060_cuda()
    torch.manual_seed(seed)
    np.random.seed(seed)

    dom_dir = Path(ckpt_root) / archive.domain_family
    dom_dir.mkdir(parents=True, exist_ok=True)
    if qc_ckpt_path is None:
        qc_ckpt_path = dom_dir / "ai_qc_best.pt"
    qc_model, _ = load_ai_qc_model(qc_ckpt_path, device="cpu")

    tr_idx = archive.split.train_idx[:40] if smoke_test else archive.split.train_idx
    va_idx = archive.split.val_idx[:24] if smoke_test else archive.split.val_idx[:: max(1, len(archive.split.val_idx) // 420)]

    ds_tr = AI4DVarEpisodeDataset(archive, tr_idx, qc_model, is_train=True, seed=seed)
    ds_va = AI4DVarEpisodeDataset(archive, va_idx, qc_model, is_train=False, seed=seed + 999)

    dl_tr = DataLoader(
        ds_tr,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )
    dl_va = DataLoader(
        ds_va,
        batch_size=batch_size,
        shuffle=False,
        num_workers=max(0, min(2, num_workers)),
        pin_memory=(device.type == "cuda"),
    )

    is_per = bool(archive.spec.is_periodic_lon)
    raw_model = build_ai_4dvar_model(
        state_channels=C_STATE,
        static_channels=C_STATIC,
        base_ch=base_ch,
        n_iters=n_iters,
        huber_delta=3.0,
        is_periodic_lon=is_per,
        grad_checkpoint=True,
    ).to(device)

    ny, nx = archive.spec.ny, archive.spec.nx
    if is_per:
        lat_w = np.maximum(np.cos(np.radians(archive.spec.lat2d)), 0.05).astype(np.float32)
        lat_w = lat_w / np.mean(lat_w)
        area_w = torch.from_numpy(lat_w).to(device).view(1, 1, ny, nx)
    else:
        area_w = torch.ones((1, 1, ny, nx), device=device, dtype=torch.float32)
    ch_w = _build_channel_loss_weights(device)

    # Optional torch.compile probe
    sample_batch = next(iter(dl_tr))
    model = maybe_compile_model(
        raw_model,
        (
            sample_batch["bg_norm_4d"][:2].to(device),
            sample_batch["innov_4d"][:2].to(device),
            sample_batch["prec_4d"][:2].to(device),
            sample_batch["static"][:2].to(device),
        ),
        use_compile=use_compile,
        device=device,
    )

    steps_per_epoch = max(1, math.ceil(len(dl_tr) / max(1, grad_accum_steps)))
    total_opt_steps = max(2, epochs * steps_per_epoch)
    warm_steps = max(1, int(round(0.05 * total_opt_steps)))

    opt = torch.optim.AdamW(raw_model.parameters(), lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warm_steps),
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_opt_steps - warm_steps), eta_min=1e-6),
        ],
        milestones=[warm_steps],
    )
    ema = ModelEMA(raw_model, decay=0.995)
    early = EarlyStopping(patience=patience, min_delta=1e-4, mode="min")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: List[Dict[str, float]] = []
    for ep in range(1, epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        opt.zero_grad(set_to_none=True)
        tr_loss_acc = 0.0
        n_tr_batches = 0

        for step_i, batch in enumerate(dl_tr):
            bg4 = batch["bg_norm_4d"].to(device, non_blocking=True)
            inn4 = batch["innov_4d"].to(device, non_blocking=True)
            pre4 = batch["prec_4d"].to(device, non_blocking=True)
            stat = batch["static"].to(device, non_blocking=True)
            batch_dev = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                dx_norm = model(bg4, inn4, pre4, stat)
            loss, _ = _compute_4dvar_loss(dx_norm, batch_dev, archive.normalizer, area_w, ch_w, is_per)
            loss_scaled = loss / float(grad_accum_steps)
            loss_scaled.backward()

            tr_loss_acc += float(loss.item())
            n_tr_batches += 1

            is_step_boundary = ((step_i + 1) % grad_accum_steps == 0) or (step_i + 1 == len(dl_tr))
            if is_step_boundary:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                opt.step()
                sched.step()
                ema.update(raw_model)
                opt.zero_grad(set_to_none=True)

        # Validation using EMA shadow weights
        ema_sd = ema.state_dict_for(raw_model)
        eval_m = build_ai_4dvar_model(
            state_channels=C_STATE,
            static_channels=C_STATIC,
            base_ch=base_ch,
            n_iters=n_iters,
            huber_delta=3.0,
            is_periodic_lon=is_per,
            grad_checkpoint=False,
        ).to(device)
        eval_m.load_state_dict({k: v.to(device) for k, v in ema_sd.items()})
        eval_m.eval()

        val_loss_acc = 0.0
        val_obs_acc = 0.0
        n_va_batches = 0
        with torch.inference_mode():
            for batch in dl_va:
                bg4 = batch["bg_norm_4d"].to(device, non_blocking=True)
                inn4 = batch["innov_4d"].to(device, non_blocking=True)
                pre4 = batch["prec_4d"].to(device, non_blocking=True)
                stat = batch["static"].to(device, non_blocking=True)
                batch_dev = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    dx_norm = eval_m(bg4, inn4, pre4, stat)
                v_loss, v_parts = _compute_4dvar_loss(dx_norm, batch_dev, archive.normalizer, area_w, ch_w, is_per)
                val_loss_acc += float(v_loss.item())
                val_obs_acc += float(v_parts["loss_obs"])
                n_va_batches += 1

        del eval_m
        tr_ep = tr_loss_acc / max(1, n_tr_batches)
        va_ep = val_loss_acc / max(1, n_va_batches)
        va_obs = val_obs_acc / max(1, n_va_batches)
        dt_ep = time.perf_counter() - t_ep0
        peak_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
        history.append({"epoch": ep, "train_loss": tr_ep, "val_loss": va_ep, "val_obs_loss": va_obs, "lr": float(opt.param_groups[0]["lr"]), "peak_vram_mb": peak_mb})
        logger.info(
            "[%s][AI-4DVar] epoch=%02d/%02d | train=%.4f | val=%.4f (obs=%.4f) | lr=%.2e | vram=%.0fMB | %.1fs",
            archive.domain_family, ep, epochs, tr_ep, va_ep, va_obs, opt.param_groups[0]["lr"], peak_mb, dt_ep,
        )
        if early.step(va_ep, ep, ema_sd):
            logger.info("[%s][AI-4DVar] Early stopping at epoch %d (best=%d)", archive.domain_family, ep, early.best_epoch)
            break

    assert early.best_state_dict is not None
    best_model = build_ai_4dvar_model(
        state_channels=C_STATE,
        static_channels=C_STATIC,
        base_ch=base_ch,
        n_iters=n_iters,
        huber_delta=3.0,
        is_periodic_lon=is_per,
        grad_checkpoint=False,
    ).to(device)
    best_model.load_state_dict({k: v.to(device) for k, v in early.best_state_dict.items()})
    best_model.eval()

    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    val_metrics = {
        "best_epoch": early.best_epoch,
        "best_val_loss": early.best_score,
        "peak_vram_mb": peak_vram_mb,
        "history": history,
    }
    ckpt_out = dom_dir / "ai_4dvar_best.pt"
    save_ai_da_checkpoint(
        ckpt_out,
        domain_family=archive.domain_family,
        model=best_model,
        normalizer_dict=archive.normalizer.to_dict(),
        ai_qc_model=qc_model,
        split_metadata=archive.split.to_metadata(),
        train_metrics={"epochs_ran": len(history)},
        val_metrics=val_metrics,
    )
    logger.info("[%s][AI-4DVar] Saved bundled checkpoint %s (best val=%.4f, peak VRAM=%.0f MB)", archive.domain_family, ckpt_out, early.best_score, peak_vram_mb)
    return best_model, val_metrics


def _mirror_checkpoint_if_needed(ckpt_path: Path, rel_subpath: str) -> None:
    """Copy portable ~15 MB unified checkpoint + sha256 into DEFAULT_AI_CKPT_ROOT if stored externally."""
    target = DEFAULT_AI_CKPT_ROOT / rel_subpath
    try:
        if ckpt_path.resolve() == target.resolve():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt_path, target)
        sha_src = ckpt_path.with_suffix(".sha256")
        if sha_src.is_file():
            shutil.copy2(sha_src, target.with_suffix(".sha256"))
    except Exception as exc:
        logger.warning("Could not mirror checkpoint %s -> %s: %s", ckpt_path, target, exc)


def _train_ai_qc_on_tensors(
    tag: str,
    tr_data: Dict[str, np.ndarray],
    va_data: Dict[str, np.ndarray],
    ckpt_path: Path,
    split_metadata: Dict[str, Any],
    *,
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 1e-3,
    patience: int = 8,
    seed: int = 42,
) -> Tuple[nn.Module, Dict[str, Any]]:
    device = configure_rtx3060_cuda()
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_ai_qc_model(in_features=F_QC, hidden_dim=192, n_blocks=4, dropout=0.1).to(device)
    pos_cnt = float(np.sum(tr_data["y_outlier"] > 0.5))
    neg_cnt = float(np.sum(tr_data["y_outlier"] <= 0.5))
    pos_weight = torch.tensor([min(8.0, max(1.0, neg_cnt / max(pos_cnt, 1.0)))], device=device, dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    sched_warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=max(1, min(3, epochs // 5)))
    sched_plat = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3, min_lr=1e-5)
    ema = ModelEMA(model, decay=0.99)
    early = EarlyStopping(patience=patience, min_delta=1e-4, mode="min")

    x_tr = torch.from_numpy(tr_data["features"])
    y_tr = torch.from_numpy(tr_data["y_outlier"])
    z_tr = torch.from_numpy(tr_data["z_bg"])
    x_va = torch.from_numpy(va_data["features"]).to(device)
    y_va = torch.from_numpy(va_data["y_outlier"]).to(device)
    z_va = torch.from_numpy(va_data["z_bg"]).to(device)

    n_tr = x_tr.shape[0]
    history: List[Dict[str, float]] = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        tr_loss_sum = 0.0
        n_batches = 0
        for s0 in range(0, n_tr, batch_size):
            idx_b = perm[s0 : s0 + batch_size]
            xb = x_tr[idx_b].to(device, non_blocking=True)
            yb = y_tr[idx_b].to(device, non_blocking=True)
            zb = z_tr[idx_b].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logit, log_infl = model(xb)
            logit_f = logit.float()
            log_infl_f = log_infl.float()
            loss_cls = bce(logit_f, yb)
            clean_m = (yb < 0.5).float()
            z_clamped = torch.clamp(zb, -10.0, 10.0)
            loss_nll = 0.5 * torch.sum(
                clean_m * (2.0 * log_infl_f + (z_clamped * torch.exp(-log_infl_f)) ** 2)
            ) / torch.clamp(clean_m.sum(), min=1.0)
            loss = loss_cls + 0.25 * loss_nll
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            tr_loss_sum += float(loss.item())
            n_batches += 1

        if ep <= sched_warm.total_iters:
            sched_warm.step()

        ema_sd = ema.state_dict_for(model)
        eval_m = build_ai_qc_model(in_features=F_QC, hidden_dim=192, n_blocks=4, dropout=0.1).to(device)
        eval_m.load_state_dict({k: v.to(device) for k, v in ema_sd.items()})
        eval_m.eval()
        with torch.inference_mode():
            v_logit, v_infl = eval_m(x_va)
            v_cls = bce(v_logit.float(), y_va)
            v_clean = (y_va < 0.5).float()
            v_nll = 0.5 * torch.sum(
                v_clean * (2.0 * v_infl.float() + (torch.clamp(z_va, -10.0, 10.0) * torch.exp(-v_infl.float())) ** 2)
            ) / torch.clamp(v_clean.sum(), min=1.0)
            val_loss = float((v_cls + 0.25 * v_nll).item())
            probs = torch.sigmoid(v_logit.float()).cpu().numpy()

        sched_plat.step(val_loss)
        y_np = va_data["y_outlier"] > 0.5
        pred = probs >= 0.5
        tp = int(np.sum(pred & y_np))
        fp = int(np.sum(pred & (~y_np)))
        fn = int(np.sum((~pred) & y_np))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        history.append({"epoch": ep, "train_loss": tr_loss_sum / max(1, n_batches), "val_loss": val_loss, "val_f1": f1})
        logger.info(
            "[%s][AI-QC] epoch=%02d/%02d | train=%.4f | val=%.4f | P=%.3f R=%.3f F1=%.3f",
            tag, ep, epochs, tr_loss_sum / max(1, n_batches), val_loss, prec, rec, f1,
        )
        if early.step(val_loss, ep, ema_sd):
            logger.info("[%s][AI-QC] Early stopping triggered at epoch %d (best=%d)", tag, ep, early.best_epoch)
            break

    assert early.best_state_dict is not None
    best_model = build_ai_qc_model(in_features=F_QC, hidden_dim=192, n_blocks=4, dropout=0.1).to(device)
    best_model.load_state_dict({k: v.to(device) for k, v in early.best_state_dict.items()})
    best_model.eval()

    with torch.inference_mode():
        v_logit, _ = best_model(x_va)
        probs = torch.sigmoid(v_logit.float()).cpu().numpy()
    from sklearn.metrics import roc_auc_score
    y_true_b = (va_data["y_outlier"] > 0.5).astype(np.int32)
    auroc = float(roc_auc_score(y_true_b, probs)) if len(np.unique(y_true_b)) > 1 else float("nan")
    pred_b = probs >= 0.5
    tp = int(np.sum(pred_b & (y_true_b == 1)))
    fp = int(np.sum(pred_b & (y_true_b == 0)))
    fn = int(np.sum((~pred_b) & (y_true_b == 1)))
    val_metrics = {
        "best_epoch": early.best_epoch,
        "best_val_loss": early.best_score,
        "val_auroc": auroc,
        "val_precision": tp / max(1, tp + fp),
        "val_recall": tp / max(1, tp + fn),
        "val_f1": (2 * tp) / max(1, 2 * tp + fp + fn),
        "n_train_obs": int(n_tr),
        "n_val_obs": int(len(y_true_b)),
        "history": history,
    }
    save_ai_qc_checkpoint(
        ckpt_path,
        best_model,
        domain_family=tag,
        val_metrics=val_metrics,
        split_metadata=split_metadata,
    )
    logger.info("[%s][AI-QC] Saved best checkpoint %s (val AUROC=%.4f, F1=%.4f)", tag, ckpt_path, auroc, val_metrics["val_f1"])
    return best_model, val_metrics


def train_unified_ai_qc_stage(
    archives: Sequence[CompiledArchive],
    ckpt_root: Path | str = DEFAULT_AI_CKPT_ROOT,
    *,
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 1e-3,
    patience: int = 8,
    max_train_ts_per_dom: int = 350,
    max_val_ts_per_dom: int = 120,
    seed: int = 42,
    mirror_to_default: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train ONE unified `AIQualityControlNet` jointly across all domain archives (global + D2 EU + LAM)."""
    if not archives:
        raise ValueError("Need at least one CompiledArchive for unified AI-QC training.")
    tr_parts, va_parts = [], []
    for k_i, arch in enumerate(archives):
        logger.info("[unified/%s][AI-QC] Extracting Train/Val QC tensors...", arch.domain_family)
        tr_parts.append(
            build_qc_training_tensors(
                arch, arch.split.train_idx, max_timestamps=max_train_ts_per_dom, seed=seed + 10 * k_i, inject_synthetic_outliers=True
            )
        )
        va_parts.append(
            build_qc_training_tensors(
                arch, arch.split.val_idx, max_timestamps=max_val_ts_per_dom, seed=seed + 10 * k_i + 1, inject_synthetic_outliers=True
            )
        )
    tr_cat = {k: np.concatenate([p[k] for p in tr_parts], axis=0) for k in tr_parts[0]}
    va_cat = {k: np.concatenate([p[k] for p in va_parts], axis=0) for k in va_parts[0]}
    ckpt_path = Path(ckpt_root) / "unified" / "ai_qc_best.pt"
    split_meta = {a.domain_family: a.split.to_metadata() for a in archives}
    model, met = _train_ai_qc_on_tensors(
        "unified",
        tr_cat,
        va_cat,
        ckpt_path,
        split_meta,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        patience=patience,
        seed=seed,
    )
    if mirror_to_default:
        _mirror_checkpoint_if_needed(ckpt_path, "unified/ai_qc_best.pt")
    return model, met


def train_unified_ai_4dvar_stage(
    archives: Sequence[CompiledArchive],
    ckpt_root: Path | str = DEFAULT_AI_CKPT_ROOT,
    *,
    unified_normalizer: Optional[PerLevelSINormalizer] = None,
    qc_ckpt_path: Optional[Path | str] = None,
    epochs: int = 40,
    batch_size: int = 8,
    grad_accum_steps: int = 4,
    lr: float = 3e-4,
    base_ch: int = 64,
    n_iters: int = 4,
    patience: int = 10,
    use_compile: bool = False,
    num_workers: int = 2,
    seed: int = 42,
    smoke_test: bool = False,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train ONE unified multi-scale `AI4DVarSolver` (C_STATIC_UNIFIED=7) across all global/regional/LAM archives."""
    if not archives:
        raise ValueError("Need at least one CompiledArchive for unified AI 4D-Var training.")

    device = configure_rtx3060_cuda()
    torch.manual_seed(seed)
    np.random.seed(seed)

    uni_dir = Path(ckpt_root) / "unified"
    uni_dir.mkdir(parents=True, exist_ok=True)
    if qc_ckpt_path is None:
        qc_ckpt_path = uni_dir / "ai_qc_best.pt"
    qc_model, _ = load_ai_qc_model(qc_ckpt_path, device="cpu")

    # Fit or use strictly Train-only unified normalizer across all domains
    if unified_normalizer is None:
        min_tr_end = min(int(a.split.train_end_epoch) for a in archives)
        st_batches, ep_batches, sw_list, lsm_list = [], [], [], []
        for a in archives:
            step = max(1, len(a.split.train_idx) // (48 if smoke_test else 3_000))
            sel = a.split.train_idx[::step]
            st_batches.append(np.asarray(a.states[sel], dtype=np.float32))
            ep_batches.append(a.epochs_s[sel])
            cos_w = np.maximum(np.cos(np.radians(a.spec.lat2d)), 0.01) if a.spec.is_spherical else np.ones_like(a.spec.lat2d)
            sw_list.append(cos_w)
            lsm_list.append(a.lsm)
        unified_normalizer = PerLevelSINormalizer("unified").fit_multi(
            st_batches,
            ep_batches,
            allowed_max_train_ts=min_tr_end,
            spatial_weights_list=sw_list,
            lsm_list=lsm_list,
        )

    ch_w = _build_channel_loss_weights(device)
    dom_loaders: List[Dict[str, Any]] = []
    for k_i, arch in enumerate(archives):
        is_per = bool(arch.spec.is_periodic_lon)
        tr_idx = arch.split.train_idx[:32] if smoke_test else arch.split.train_idx
        va_idx = arch.split.val_idx[:20] if smoke_test else arch.split.val_idx[:: max(1, len(arch.split.val_idx) // 280)]
        ds_tr = AI4DVarEpisodeDataset(
            arch,
            tr_idx,
            qc_model,
            is_train=True,
            seed=seed + 100 * k_i,
            normalizer_override=unified_normalizer,
            use_unified_static=True,
            multiscale_crop_prob=(0.0 if is_per else 0.35),
        )
        ds_va = AI4DVarEpisodeDataset(
            arch,
            va_idx,
            qc_model,
            is_train=False,
            seed=seed + 999 + 100 * k_i,
            normalizer_override=unified_normalizer,
            use_unified_static=True,
            multiscale_crop_prob=0.0,
        )
        dl_tr = DataLoader(
            ds_tr,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
            drop_last=False,
        )
        dl_va = DataLoader(
            ds_va,
            batch_size=batch_size,
            shuffle=False,
            num_workers=max(0, min(1, num_workers)),
            pin_memory=(device.type == "cuda"),
        )
        ny, nx = arch.spec.ny, arch.spec.nx
        if is_per:
            lat_w = np.maximum(np.cos(np.radians(arch.spec.lat2d)), 0.05).astype(np.float32)
            lat_w = lat_w / np.mean(lat_w)
            area_w = torch.from_numpy(lat_w).to(device).view(1, 1, ny, nx)
        else:
            area_w = torch.ones((1, 1, ny, nx), device=device, dtype=torch.float32)
        dom_loaders.append({
            "family": arch.domain_family,
            "is_periodic_lon": is_per,
            "dl_tr": dl_tr,
            "dl_va": dl_va,
            "area_w": area_w,
        })

    raw_model = build_ai_4dvar_model(
        state_channels=C_STATE,
        static_channels=C_STATIC_UNIFIED,
        base_ch=base_ch,
        n_iters=n_iters,
        huber_delta=3.0,
        is_periodic_lon=False,
        grad_checkpoint=True,
    ).to(device)

    sample_b = next(iter(dom_loaders[0]["dl_tr"]))
    model = maybe_compile_model(
        raw_model,
        (
            sample_b["bg_norm_4d"][:2].to(device),
            sample_b["innov_4d"][:2].to(device),
            sample_b["prec_4d"][:2].to(device),
            sample_b["static"][:2].to(device),
        ),
        use_compile=use_compile,
        device=device,
    )

    batches_per_epoch = sum(len(d["dl_tr"]) for d in dom_loaders)
    eff_accum = max(len(dom_loaders), int(grad_accum_steps))
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / eff_accum))
    total_opt_steps = max(2, epochs * steps_per_epoch)
    warm_steps = max(1, int(round(0.05 * total_opt_steps)))

    opt = torch.optim.AdamW(raw_model.parameters(), lr=lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warm_steps),
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_opt_steps - warm_steps), eta_min=1e-6),
        ],
        milestones=[warm_steps],
    )
    ema = ModelEMA(raw_model, decay=0.995)
    early = EarlyStopping(patience=patience, min_delta=1e-4, mode="min")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: List[Dict[str, Any]] = []
    for ep in range(1, epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        opt.zero_grad(set_to_none=True)
        tr_loss_acc = 0.0
        n_tr_batches = 0

        iters = [iter(d["dl_tr"]) for d in dom_loaders]
        active = list(range(len(dom_loaders)))
        step_i = 0
        while active:
            next_active: List[int] = []
            for d_i in active:
                try:
                    batch = next(iters[d_i])
                except StopIteration:
                    continue
                next_active.append(d_i)
                dl_info = dom_loaders[d_i]
                is_per = dl_info["is_periodic_lon"]

                bg4 = batch["bg_norm_4d"].to(device, non_blocking=True)
                inn4 = batch["innov_4d"].to(device, non_blocking=True)
                pre4 = batch["prec_4d"].to(device, non_blocking=True)
                stat = batch["static"].to(device, non_blocking=True)
                batch_dev = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    dx_norm = model(bg4, inn4, pre4, stat, periodic_lon=is_per)
                loss, _ = _compute_4dvar_loss(dx_norm, batch_dev, unified_normalizer, dl_info["area_w"], ch_w, is_per)
                (loss / float(eff_accum)).backward()

                tr_loss_acc += float(loss.item())
                n_tr_batches += 1
                step_i += 1
                if step_i % eff_accum == 0:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    ema.update(raw_model)
                    opt.zero_grad(set_to_none=True)
            active = next_active

        if step_i % eff_accum != 0:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(raw_model)
            opt.zero_grad(set_to_none=True)

        # Evaluate EMA shadow weights across ALL domains' validation splits
        ema_sd = ema.state_dict_for(raw_model)
        eval_m = build_ai_4dvar_model(
            state_channels=C_STATE,
            static_channels=C_STATIC_UNIFIED,
            base_ch=base_ch,
            n_iters=n_iters,
            huber_delta=3.0,
            is_periodic_lon=False,
            grad_checkpoint=False,
        ).to(device)
        eval_m.load_state_dict({k: v.to(device) for k, v in ema_sd.items()})
        eval_m.eval()

        per_dom_val: Dict[str, float] = {}
        with torch.inference_mode():
            for dl_info in dom_loaders:
                v_sum, v_cnt = 0.0, 0
                is_per = dl_info["is_periodic_lon"]
                for batch in dl_info["dl_va"]:
                    bg4 = batch["bg_norm_4d"].to(device, non_blocking=True)
                    inn4 = batch["innov_4d"].to(device, non_blocking=True)
                    pre4 = batch["prec_4d"].to(device, non_blocking=True)
                    stat = batch["static"].to(device, non_blocking=True)
                    batch_dev = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        dx_norm = eval_m(bg4, inn4, pre4, stat, periodic_lon=is_per)
                    v_loss, _ = _compute_4dvar_loss(dx_norm, batch_dev, unified_normalizer, dl_info["area_w"], ch_w, is_per)
                    v_sum += float(v_loss.item())
                    v_cnt += 1
                per_dom_val[dl_info["family"]] = v_sum / max(1, v_cnt)

        del eval_m
        tr_ep = tr_loss_acc / max(1, n_tr_batches)
        va_ep = float(np.mean(list(per_dom_val.values())))
        dt_ep = time.perf_counter() - t_ep0
        peak_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
        dom_str = " ".join(f"{k}={v:.4f}" for k, v in per_dom_val.items())
        history.append({"epoch": ep, "train_loss": tr_ep, "val_loss": va_ep, "val_by_domain": per_dom_val, "lr": float(opt.param_groups[0]["lr"]), "peak_vram_mb": peak_mb})
        logger.info(
            "[unified][AI-4DVar] epoch=%02d/%02d | train=%.4f | val=%.4f (%s) | lr=%.2e | vram=%.0fMB | %.1fs",
            ep, epochs, tr_ep, va_ep, dom_str, opt.param_groups[0]["lr"], peak_mb, dt_ep,
        )
        if early.step(va_ep, ep, ema_sd):
            logger.info("[unified][AI-4DVar] Early stopping at epoch %d (best=%d)", ep, early.best_epoch)
            break

    assert early.best_state_dict is not None
    best_model = build_ai_4dvar_model(
        state_channels=C_STATE,
        static_channels=C_STATIC_UNIFIED,
        base_ch=base_ch,
        n_iters=n_iters,
        huber_delta=3.0,
        is_periodic_lon=False,
        grad_checkpoint=False,
    ).to(device)
    best_model.load_state_dict({k: v.to(device) for k, v in early.best_state_dict.items()})
    best_model.eval()

    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    val_metrics = {
        "best_epoch": early.best_epoch,
        "best_val_loss": early.best_score,
        "peak_vram_mb": peak_vram_mb,
        "domains": [a.domain_family for a in archives],
        "history": history,
    }
    ckpt_out = uni_dir / "ai_4dvar_best.pt"
    save_ai_da_checkpoint(
        ckpt_out,
        domain_family="unified",
        model=best_model,
        normalizer_dict=unified_normalizer.to_dict(),
        ai_qc_model=qc_model,
        split_metadata={a.domain_family: a.split.to_metadata() for a in archives},
        train_metrics={"epochs_ran": len(history)},
        val_metrics=val_metrics,
    )
    if not smoke_test:
        _mirror_checkpoint_if_needed(ckpt_out, "unified/ai_4dvar_best.pt")
    logger.info("[unified][AI-4DVar] Saved bundled checkpoint %s (best val=%.4f, peak VRAM=%.0f MB)", ckpt_out, early.best_score, peak_vram_mb)
    return best_model, val_metrics
