"""Leak-Free Chronological Splits & Per-Level SI Physical Normalizer for AI 4D-Var DA.

Strictly enforces:
1. Standard SI units across all 66 prognostic state channels (10 pressure levels + 6 surface fields).
2. Seasonal harmonic Z-score normalization for additive dynamic variables (`T, u, v, ps, t2m, u10, v10, sst`).
3. Strictly non-negative `log1p(x / s)` + Z-score normalization for moisture tracers (`qv, qc, qr, q2m`),
   guaranteeing positivity by mathematical construction upon inversion (`expm1`).
4. Zero data-leakage: normalizer statistics may ONLY be fitted on Train timestamps <= `allowed_max_train_ts`,
   with >= 14-day temporal buffers separating Train -> Val (>= 1 full year / 4 seasons) -> Test.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tempest_v2.projection import (
    EARTH_RADIUS_M,
    OMEGA_RAD_S,
    DomainSpec,
    VerticalGrid,
    get_domain_spec,
)

AI_PLEV_HPA: Tuple[float, ...] = (1000.0, 925.0, 850.0, 700.0, 600.0, 500.0, 400.0, 300.0, 200.0, 100.0)
AI_PLEV_PA: Tuple[float, ...] = tuple(p * 100.0 for p in AI_PLEV_HPA)
N_AI_PLEV: int = len(AI_PLEV_HPA)

STATIC_CHANNELS: Tuple[str, ...] = ("hs_norm", "lsm", "sin_lat", "cos_lat")
C_STATIC: int = len(STATIC_CHANNELS)

STATIC_CHANNELS_UNIFIED: Tuple[str, ...] = (
    "hs_norm",
    "lsm",
    "sin_lat",
    "cos_lat",
    "log_dx_norm",
    "log_dy_norm",
    "is_periodic_lon",
)
C_STATIC_UNIFIED: int = len(STATIC_CHANNELS_UNIFIED)

# Seasons required in validation split: DJF (12,1,2), MAM (3,4,5), JJA (6,7,8), SON (9,10,11)
_SEASON_BY_MONTH = {
    12: "DJF", 1: "DJF", 2: "DJF",
    3: "MAM", 4: "MAM", 5: "MAM",
    6: "JJA", 7: "JJA", 8: "JJA",
    9: "SON", 10: "SON", 11: "SON",
}


@dataclass(frozen=True)
class ChannelSpec:
    """Explicit physical metadata for one channel in the 66-channel 4D-Var state tensor."""

    index: int
    name: str
    var_name: str
    level_idx: Optional[int]
    pressure_pa: Optional[float]
    unit: str
    transform: str  # "seasonal_zscore" or "log1p_zscore"
    log_scale: float
    min_val: float
    max_val: float
    bg_sigma_typical: float


def _build_channel_registry() -> Tuple[ChannelSpec, ...]:
    specs: List[ChannelSpec] = []
    idx = 0
    specs_3d = (
        ("T", "K", "seasonal_zscore", 1.0, 160.0, 340.0, 1.3),
        ("u", "m s-1", "seasonal_zscore", 1.0, -150.0, 150.0, 2.5),
        ("v", "m s-1", "seasonal_zscore", 1.0, -150.0, 150.0, 2.5),
        ("qv", "kg kg-1", "log1p_zscore", 1.0e-4, 1.0e-8, 0.04, 1.2e-3),
        ("qc", "kg kg-1", "log1p_zscore", 1.0e-5, 0.0, 0.015, 2.0e-4),
        ("qr", "kg kg-1", "log1p_zscore", 1.0e-5, 0.0, 0.015, 2.0e-4),
    )
    for var_name, unit, xform, lscale, vmin, vmax, bsig in specs_3d:
        for k_lvl, p_pa in enumerate(AI_PLEV_PA):
            p_hpa = int(round(p_pa / 100.0))
            specs.append(
                ChannelSpec(
                    index=idx,
                    name=f"{var_name}_{p_hpa}hPa",
                    var_name=var_name,
                    level_idx=k_lvl,
                    pressure_pa=float(p_pa),
                    unit=unit,
                    transform=xform,
                    log_scale=float(lscale),
                    min_val=float(vmin),
                    max_val=float(vmax),
                    bg_sigma_typical=float(bsig),
                )
            )
            idx += 1

    specs_2d = (
        ("ps", "Pa", "seasonal_zscore", 1.0, 40_000.0, 109_000.0, 120.0),
        ("t2m", "K", "seasonal_zscore", 1.0, 180.0, 340.0, 1.4),
        ("q2m", "kg kg-1", "log1p_zscore", 1.0e-4, 1.0e-8, 0.04, 1.2e-3),
        ("u10", "m s-1", "seasonal_zscore", 1.0, -100.0, 100.0, 2.0),
        ("v10", "m s-1", "seasonal_zscore", 1.0, -100.0, 100.0, 2.0),
        ("sst", "K", "seasonal_zscore", 1.0, 271.15, 310.0, 0.5),
    )
    for var_name, unit, xform, lscale, vmin, vmax, bsig in specs_2d:
        specs.append(
            ChannelSpec(
                index=idx,
                name=var_name,
                var_name=var_name,
                level_idx=None,
                pressure_pa=None,
                unit=unit,
                transform=xform,
                log_scale=float(lscale),
                min_val=float(vmin),
                max_val=float(vmax),
                bg_sigma_typical=float(bsig),
            )
        )
        idx += 1
    return tuple(specs)


STATE_CHANNELS: Tuple[ChannelSpec, ...] = _build_channel_registry()
C_STATE: int = len(STATE_CHANNELS)  # 66 channels

VAR3D_SLICES: Dict[str, slice] = {
    "T": slice(0, 10),
    "u": slice(10, 20),
    "v": slice(20, 30),
    "qv": slice(30, 40),
    "qc": slice(40, 50),
    "qr": slice(50, 60),
}
VAR2D_IDX: Dict[str, int] = {
    "ps": 60,
    "t2m": 61,
    "q2m": 62,
    "u10": 63,
    "v10": 64,
    "sst": 65,
}
CHANNEL_BY_NAME: Dict[str, ChannelSpec] = {c.name: c for c in STATE_CHANNELS}
ADDITIVE_INDICES: np.ndarray = np.array(
    [c.index for c in STATE_CHANNELS if c.transform == "seasonal_zscore"], dtype=np.int64
)
MOISTURE_INDICES: np.ndarray = np.array(
    [c.index for c in STATE_CHANNELS if c.transform == "log1p_zscore"], dtype=np.int64
)
CHANNEL_LOG_SCALES: np.ndarray = np.array([c.log_scale for c in STATE_CHANNELS], dtype=np.float64)
CHANNEL_MIN_VALS: np.ndarray = np.array([c.min_val for c in STATE_CHANNELS], dtype=np.float64)
CHANNEL_MAX_VALS: np.ndarray = np.array([c.max_val for c in STATE_CHANNELS], dtype=np.float64)
CHANNEL_IS_LOG1P: np.ndarray = np.array([c.transform == "log1p_zscore" for c in STATE_CHANNELS], dtype=bool)


def resolve_domain_family(domain_name: str) -> str:
    """Map any Tempest domain preset name to its AI-DA checkpoint family (`unified`, `d1_global`, `d2_eu_lcc`, `lam_bnl_ns_de_2p5km`)."""
    key = str(domain_name).strip().lower().replace("-", "_")
    if key == "unified":
        return "unified"
    if key in ("d2", "d2_eu", "d2_eu_lcc", "d2_europe", "d2_europe_7p5km") or key.startswith("d2_eu"):
        return "d2_eu_lcc"
    if key.startswith("d1") or "global" in key:
        return "d1_global"
    return "lam_bnl_ns_de_2p5km"


def build_static_conditioning(
    spec: DomainSpec,
    hs_m: np.ndarray,
    lsm: np.ndarray,
    *,
    unified: bool = True,
) -> np.ndarray:
    """Build 4-ch legacy or 7-ch multi-scale resolution/geometry static conditioning tensor `(C, ny, nx)`."""
    hs_norm = np.asarray(hs_m, dtype=np.float32) / np.float32(2000.0)
    lsm_f = np.clip(np.asarray(lsm, dtype=np.float32), 0.0, 1.0)
    lat_r = np.radians(np.asarray(spec.lat2d, dtype=np.float32))
    base = [hs_norm, lsm_f, np.sin(lat_r), np.cos(lat_r)]
    if not unified:
        return np.stack(base, axis=0).astype(np.float32)

    dx_eff = np.maximum(float(spec.dx_m) / np.maximum(np.asarray(spec.map_factor, dtype=np.float64), 0.1), 10.0)
    log_dx_norm = np.clip((np.log10(dx_eff) - 4.0) / 1.5, -2.5, 2.5).astype(np.float32)
    log_dy_val = np.float32(np.clip((math.log10(max(float(spec.dy_m), 10.0)) - 4.0) / 1.5, -2.5, 2.5))
    log_dy_norm = np.full_like(log_dx_norm, log_dy_val)
    is_per = np.full_like(log_dx_norm, np.float32(1.0 if spec.is_periodic_lon else 0.0))
    return np.stack(base + [log_dx_norm, log_dy_norm, is_per], axis=0).astype(np.float32)


def _build_coarse_projected_spec(
    base: DomainSpec,
    ny_c: int,
    nx_c: int,
    name: str,
) -> DomainSpec:
    from dataclasses import replace

    x_m = np.linspace(float(base.x_m[0]), float(base.x_m[-1]), nx_c, dtype=np.float64)
    y_m = np.linspace(float(base.y_m[0]), float(base.y_m[-1]), ny_c, dtype=np.float64)
    dx_c = float(x_m[1] - x_m[0]) if nx_c > 1 else float(base.dx_m)
    dy_c = float(y_m[1] - y_m[0]) if ny_c > 1 else float(base.dy_m)
    xx, yy = np.meshgrid(x_m, y_m)
    if base.is_projected and base.projection is not None:
        lat2d, lon2d = base.projection.xy_to_latlon(xx, yy)
        map_fac = base.projection.map_scale_factor(lat2d)
        cor_f = base.projection.coriolis_f(lat2d)
    else:
        lon2d, lat2d = xx, yy
        cos_lat = np.maximum(np.cos(np.radians(lat2d)), math.cos(math.radians(89.5)))
        map_fac = 1.0 / cos_lat
        cor_f = 2.0 * OMEGA_RAD_S * np.sin(np.radians(lat2d))
    return replace(
        base,
        name=name,
        ny=ny_c,
        nx=nx_c,
        dx_m=dx_c,
        dy_m=dy_c,
        x_m=x_m,
        y_m=y_m,
        lat2d=lat2d,
        lon2d=lon2d,
        map_factor=map_fac,
        coriolis_f=cor_f,
    )


def build_dynamic_analysis_spec(
    spec: DomainSpec,
    nz: Optional[int] = None,
    *,
    max_grid: int = 64,
) -> DomainSpec:
    """Build an exact edge-to-edge analysis DomainSpec for ANY Tempest domain (global, D2, D3, LAM, sub-km LAM)."""
    eff_nz = int(nz if nz is not None else spec.nz)
    if spec.is_periodic_lon:
        return build_analysis_domain_spec("d1_global", nz=eff_nz)
    ny_c = max(16, (min(int(spec.ny), int(max_grid)) // 4) * 4)
    nx_c = max(16, (min(int(spec.nx), int(max_grid)) // 4) * 4)
    base = get_domain_spec(spec.name, nz=eff_nz) if spec.nz != eff_nz else spec
    return _build_coarse_projected_spec(base, ny_c, nx_c, f"{spec.name}_ai{ny_c}x{nx_c}")


def build_analysis_domain_spec(domain_family: str, nz: int = 65) -> DomainSpec:
    """Construct the canonical coarse analysis DomainSpec for AI 4D-Var training & inference.

    - `lam_bnl_ns_de_2p5km`: 64x64 LCC grid spanning exact edge-to-edge extent of the 2.5 km Benelux/NS/DE domain.
    - `d2_eu_lcc`: 64x64 LCC grid spanning exact edge-to-edge extent of the European D2 7.5 km domain.
    - `d1_global`: 32x64 global equiangular grid matching WeatherBench2/ARCO-ERA5 64x32 cell centers directly.
    """
    fam = resolve_domain_family(domain_family)
    if fam in ("lam_bnl_ns_de_2p5km", "d2_eu_lcc"):
        base = get_domain_spec(fam, nz=nz)
        return _build_coarse_projected_spec(base, 64, 64, f"{fam}_ai64")

    # Global 32x64 matching gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr
    ny, nx = 32, 64
    ddeg = 5.625
    lats = -87.1875 + ddeg * np.arange(ny, dtype=np.float64)
    lons = ddeg * np.arange(nx, dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lons, lats)
    dy_m = EARTH_RADIUS_M * math.radians(ddeg)
    cos_lat = np.maximum(np.cos(np.radians(lat2d)), math.cos(math.radians(89.5)))
    vgrid = VerticalGrid(nz=nz, z_top_m=31_000.0 if nz >= 90 else 22_000.0)
    return DomainSpec(
        name="d1_global_ai32x64",
        ny=ny,
        nx=nx,
        dx_m=dy_m,
        dy_m=dy_m,
        is_projected=False,
        is_periodic_lon=True,
        projection=None,
        x_m=lons,
        y_m=lats,
        lat2d=lat2d,
        lon2d=lon2d,
        map_factor=1.0 / cos_lat,
        coriolis_f=2.0 * OMEGA_RAD_S * np.sin(np.radians(lat2d)),
        vertical=vgrid,
        is_spherical=True,
    )


def timestamps_to_epoch_s(timestamps: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Convert timestamps (np.datetime64, datetime, ISO str, or epoch seconds) into int64 UTC epoch seconds."""
    arr = np.asarray(timestamps)
    if arr.size == 0:
        return np.array([], dtype=np.int64)
    if np.issubdtype(arr.dtype, np.datetime64):
        return arr.astype("datetime64[s]").astype(np.int64)
    if np.issubdtype(arr.dtype, np.number):
        return arr.astype(np.int64)
    out = np.empty(len(arr), dtype=np.int64)
    for i, item in enumerate(arr):
        if isinstance(item, datetime.datetime):
            dt = item.astimezone(datetime.timezone.utc) if item.tzinfo else item.replace(tzinfo=datetime.timezone.utc)
            out[i] = int(round(dt.timestamp()))
        elif isinstance(item, str):
            dt = datetime.datetime.fromisoformat(item.strip().replace("Z", "+00:00"))
            dt = dt.astimezone(datetime.timezone.utc) if dt.tzinfo else dt.replace(tzinfo=datetime.timezone.utc)
            out[i] = int(round(dt.timestamp()))
        else:
            out[i] = int(item)
    return out


def epoch_to_iso(epoch_s: int | float) -> str:
    return datetime.datetime.fromtimestamp(int(epoch_s), tz=datetime.timezone.utc).isoformat()


def doy_basis_from_epochs(epochs_s: np.ndarray | Sequence[float]) -> np.ndarray:
    """Return 5-column seasonal Fourier basis [1, sin(w*d), cos(w*d), sin(2w*d), cos(2w*d)]."""
    ep = np.asarray(epochs_s, dtype=np.float64)
    # Days since 1970-01-01 modulo tropical year (365.2422 d) gives exact seasonal phase
    days = ep / 86400.0
    phase = 2.0 * math.pi * (days % 365.2422) / 365.2422
    ones = np.ones_like(phase)
    return np.stack(
        [ones, np.sin(phase), np.cos(phase), np.sin(2.0 * phase), np.cos(2.0 * phase)],
        axis=-1,
    )


@dataclass(frozen=True)
class ChronologicalSplitSpec:
    """Strictly chronological Train / Buffer / Val / Buffer / Test index specification."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_start_utc: str
    train_end_utc: str
    val_start_utc: str
    val_end_utc: str
    test_start_utc: str
    test_end_utc: str
    train_end_epoch: int
    val_start_epoch: int
    val_end_epoch: int
    test_start_epoch: int
    buffer_days: int
    val_seasons: Tuple[str, ...]

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "n_train": int(len(self.train_idx)),
            "n_val": int(len(self.val_idx)),
            "n_test": int(len(self.test_idx)),
            "train_start_utc": self.train_start_utc,
            "train_end_utc": self.train_end_utc,
            "val_start_utc": self.val_start_utc,
            "val_end_utc": self.val_end_utc,
            "test_start_utc": self.test_start_utc,
            "test_end_utc": self.test_end_utc,
            "train_end_epoch": int(self.train_end_epoch),
            "val_start_epoch": int(self.val_start_epoch),
            "val_end_epoch": int(self.val_end_epoch),
            "test_start_epoch": int(self.test_start_epoch),
            "buffer_days": int(self.buffer_days),
            "val_seasons": list(self.val_seasons),
        }


def verify_zero_leakage(
    train_epochs: np.ndarray,
    val_epochs: np.ndarray,
    test_epochs: np.ndarray,
    *,
    min_buffer_days: int = 14,
    min_val_days: int = 360,
) -> Tuple[str, ...]:
    """Verify strict chronological separation with buffers, full-year seasonal validation, and zero overlap."""
    tr = np.asarray(train_epochs, dtype=np.int64)
    va = np.asarray(val_epochs, dtype=np.int64)
    te = np.asarray(test_epochs, dtype=np.int64)
    if tr.size == 0 or va.size == 0 or te.size == 0:
        raise ValueError(f"Empty split detected: n_train={tr.size}, n_val={va.size}, n_test={te.size}")
    if np.any(np.diff(tr) < 0) or np.any(np.diff(va) < 0) or np.any(np.diff(te) < 0):
        raise ValueError("Timestamps within a split must be chronologically sorted (never shuffled!).")

    buf_s = int(min_buffer_days) * 86400
    gap_tv = int(va.min()) - int(tr.max())
    gap_vt = int(te.min()) - int(va.max())
    if gap_tv < buf_s:
        raise ValueError(
            f"Data leakage risk: gap between Train max ({epoch_to_iso(int(tr.max()))}) "
            f"and Val min ({epoch_to_iso(int(va.min()))}) is {gap_tv / 86400.0:.2f}d < {min_buffer_days}d"
        )
    if gap_vt < buf_s:
        raise ValueError(
            f"Data leakage risk: gap between Val max ({epoch_to_iso(int(va.max()))}) "
            f"and Test min ({epoch_to_iso(int(te.min()))}) is {gap_vt / 86400.0:.2f}d < {min_buffer_days}d"
        )

    val_span_s = int(va.max()) - int(va.min())
    if val_span_s < int(min_val_days) * 86400:
        raise ValueError(
            f"Validation span {val_span_s / 86400.0:.1f} days < required {min_val_days} days."
        )

    val_seasons = sorted(
        {
            _SEASON_BY_MONTH[datetime.datetime.fromtimestamp(int(ep), tz=datetime.timezone.utc).month]
            for ep in va[:: max(1, len(va) // 500)]
        }
        | {
            _SEASON_BY_MONTH[datetime.datetime.fromtimestamp(int(ep), tz=datetime.timezone.utc).month]
            for ep in (va[0], va[len(va) // 4], va[len(va) // 2], va[(3 * len(va)) // 4], va[-1])
        }
    )
    if len(val_seasons) < 4:
        raise ValueError(f"Validation set must cover all 4 meteorological seasons, got {val_seasons}")

    if set(tr.tolist()) & set(va.tolist()) or set(va.tolist()) & set(te.tolist()) or set(tr.tolist()) & set(te.tolist()):
        raise ValueError("Overlapping timestamps detected across Train/Val/Test!")

    return tuple(val_seasons)


def build_chronological_splits(
    timestamps_utc: Sequence[Any] | np.ndarray,
    *,
    min_buffer_days: int = 14,
    min_val_days: int = 365,
    train_end_utc: Optional[str] = None,
    val_end_utc: Optional[str] = None,
    test_fraction: float = 0.20,
) -> ChronologicalSplitSpec:
    """Partition sorted timestamps strictly into Train -> 14d buffer -> Val (>= 1yr) -> 14d buffer -> Test."""
    epochs = timestamps_to_epoch_s(timestamps_utc)
    if epochs.size < 200:
        raise ValueError(f"Need >= 200 timestamps for chronological splitting, got {epochs.size}")
    if np.any(np.diff(epochs) <= 0):
        raise ValueError("Timestamps must be strictly increasing in chronological order.")

    buf_s = int(min_buffer_days) * 86400
    t_min = int(epochs[0])
    t_max = int(epochs[-1])

    if train_end_utc is not None and val_end_utc is not None:
        tr_end = int(timestamps_to_epoch_s([train_end_utc])[0])
        va_end = int(timestamps_to_epoch_s([val_end_utc])[0])
    else:
        total_span = t_max - t_min
        test_span = max(int(round(total_span * float(test_fraction))), 180 * 86400)
        va_end = t_max - test_span - buf_s
        tr_end = va_end - int(min_val_days) * 86400 - buf_s

    va_start = tr_end + buf_s
    te_start = va_end + buf_s

    train_idx = np.where(epochs <= tr_end)[0].astype(np.int64)
    val_idx = np.where((epochs >= va_start) & (epochs <= va_end))[0].astype(np.int64)
    test_idx = np.where(epochs >= te_start)[0].astype(np.int64)

    seasons = verify_zero_leakage(
        epochs[train_idx],
        epochs[val_idx],
        epochs[test_idx],
        min_buffer_days=min_buffer_days,
        min_val_days=max(360, min_val_days - 5),
    )

    return ChronologicalSplitSpec(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        train_start_utc=epoch_to_iso(int(epochs[train_idx[0]])),
        train_end_utc=epoch_to_iso(int(epochs[train_idx[-1]])),
        val_start_utc=epoch_to_iso(int(epochs[val_idx[0]])),
        val_end_utc=epoch_to_iso(int(epochs[val_idx[-1]])),
        test_start_utc=epoch_to_iso(int(epochs[test_idx[0]])),
        test_end_utc=epoch_to_iso(int(epochs[test_idx[-1]])),
        train_end_epoch=int(epochs[train_idx[-1]]),
        val_start_epoch=int(epochs[val_idx[0]]),
        val_end_epoch=int(epochs[val_idx[-1]]),
        test_start_epoch=int(epochs[test_idx[0]]),
        buffer_days=int(min_buffer_days),
        val_seasons=seasons,
    )


class PerLevelSINormalizer:
    """Per-variable and per-level normalizer strictly fitted ONLY on the chronological Train split.

    - Additive channels (`T, u, v, ps, t2m, u10, v10, sst`): 2-harmonic seasonal climatology mu(DOY) + Z-score.
    - Moisture tracers (`qv, qc, qr, q2m`): `y = log1p(max(x, 0) / s_c)` + mean/std Z-score; inverse guarantees >= min_val >= 0.
    """

    def __init__(
        self,
        domain_family: str,
        coeffs_seasonal: Optional[np.ndarray] = None,  # (C_STATE, 5) float64
        std: Optional[np.ndarray] = None,              # (C_STATE,) float64
        fit_start_utc: str = "",
        fit_end_utc: str = "",
        n_train_samples: int = 0,
    ):
        self.domain_family = resolve_domain_family(domain_family)
        self.coeffs_seasonal = (
            np.asarray(coeffs_seasonal, dtype=np.float64)
            if coeffs_seasonal is not None
            else np.zeros((C_STATE, 5), dtype=np.float64)
        )
        self.std = (
            np.asarray(std, dtype=np.float64)
            if std is not None
            else np.ones(C_STATE, dtype=np.float64)
        )
        self.fit_start_utc = str(fit_start_utc)
        self.fit_end_utc = str(fit_end_utc)
        self.n_train_samples = int(n_train_samples)

    @property
    def is_fitted(self) -> bool:
        return self.n_train_samples > 0 and np.all(self.std > 0.0)

    def fit(
        self,
        states: np.ndarray,
        timestamps_utc: Sequence[Any] | np.ndarray,
        *,
        allowed_max_train_ts: int | float | str,
        spatial_weights: Optional[np.ndarray] = None,
        lsm: Optional[np.ndarray] = None,
    ) -> "PerLevelSINormalizer":
        """Fit per-channel statistics strictly on Train samples with timestamp <= `allowed_max_train_ts`."""
        arr = np.asarray(states)
        if arr.ndim != 4 or arr.shape[1] != C_STATE:
            raise ValueError(f"Expected states shape (N, {C_STATE}, H, W), got {arr.shape}")
        epochs = timestamps_to_epoch_s(timestamps_utc)
        if len(epochs) != arr.shape[0]:
            raise ValueError(f"Timestamp count {len(epochs)} != batch size {arr.shape[0]}")

        max_allowed = int(timestamps_to_epoch_s([allowed_max_train_ts])[0])
        if int(epochs.max()) > max_allowed:
            raise ValueError(
                f"DATA LEAKAGE BLOCKED: attempted to fit normalizer on timestamp "
                f"{epoch_to_iso(int(epochs.max()))} > allowed Train max {epoch_to_iso(max_allowed)}!"
            )

        n, _, ny, nx = arr.shape
        if spatial_weights is not None:
            w2d = np.asarray(spatial_weights, dtype=np.float64)
            w2d = w2d / np.maximum(np.sum(w2d), 1e-12)
        else:
            w2d = np.full((ny, nx), 1.0 / float(ny * nx), dtype=np.float64)

        basis = doy_basis_from_epochs(epochs)  # (N, 5)
        coeffs = np.zeros((C_STATE, 5), dtype=np.float64)
        stds = np.ones(C_STATE, dtype=np.float64)

        sea_mask = (np.asarray(lsm, dtype=np.float64) < 0.5) if lsm is not None else None
        if sea_mask is not None and np.any(sea_mask):
            w_sea = np.where(sea_mask, w2d, 0.0)
            w_sea = w_sea / np.maximum(np.sum(w_sea), 1e-12)
        else:
            w_sea = w2d

        min_std_floor = {
            "T": 0.5,
            "u": 0.5,
            "v": 0.5,
            "qv": 0.05,
            "qc": 0.02,
            "qr": 0.02,
            "ps": 50.0,
            "t2m": 0.5,
            "q2m": 0.05,
            "u10": 0.5,
            "v10": 0.5,
            "sst": 0.25,
        }

        for spec_c in STATE_CHANNELS:
            c = spec_c.index
            ch_data = arr[:, c, :, :].astype(np.float64)
            w_eff = w_sea if spec_c.var_name == "sst" else w2d

            if spec_c.transform == "log1p_zscore":
                y = np.log1p(np.clip(ch_data, 0.0, spec_c.max_val) / spec_c.log_scale)
                finite = np.isfinite(y)
                y_safe = np.where(finite, y, 0.0)
                mu = float(np.sum(np.mean(y_safe, axis=0) * w_eff))
                var = float(np.sum(np.mean((y_safe - mu) ** 2, axis=0) * w_eff))
                coeffs[c, 0] = mu
                stds[c] = max(math.sqrt(max(var, 0.0)), min_std_floor.get(spec_c.var_name, 0.05))
            else:
                finite = np.isfinite(ch_data)
                if not np.all(finite):
                    col_med = float(np.nanmedian(ch_data))
                    ch_safe = np.where(finite, ch_data, col_med)
                else:
                    ch_safe = ch_data
                # Weighted spatial mean per timestamp -> OLS seasonal harmonic regression
                ts_mean = np.tensordot(ch_safe, w_eff, axes=([1, 2], [0, 1]))  # (N,)
                beta, _, _, _ = np.linalg.lstsq(basis, ts_mean, rcond=None)
                clim_t = basis @ beta  # (N,)
                anom = ch_safe - clim_t[:, None, None]
                var = float(np.sum(np.mean(anom * anom, axis=0) * w_eff))
                coeffs[c] = beta
                stds[c] = max(math.sqrt(max(var, 0.0)), min_std_floor.get(spec_c.var_name, 0.2))

        self.coeffs_seasonal = coeffs
        self.std = stds
        self.fit_start_utc = epoch_to_iso(int(epochs.min()))
        self.fit_end_utc = epoch_to_iso(int(epochs.max()))
        self.n_train_samples = int(n)
        return self

    def fit_multi(
        self,
        state_batches: Sequence[np.ndarray],
        epoch_batches: Sequence[np.ndarray | Sequence[Any]],
        *,
        allowed_max_train_ts: int | float | str,
        spatial_weights_list: Optional[Sequence[Optional[np.ndarray]]] = None,
        lsm_list: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> "PerLevelSINormalizer":
        """Fit balanced unified statistics strictly on Train samples across multiple domains."""
        if len(state_batches) == 0 or len(state_batches) != len(epoch_batches):
            raise ValueError("state_batches and epoch_batches must be non-empty and equal length.")

        max_allowed = int(timestamps_to_epoch_s([allowed_max_train_ts])[0])
        min_ep = None
        max_ep = None
        total_samples = 0

        bases: List[np.ndarray] = []
        w_all: List[np.ndarray] = []
        w_sea_all: List[np.ndarray] = []
        ep_list: List[np.ndarray] = []

        for d_idx, (st_b, ep_raw) in enumerate(zip(state_batches, epoch_batches)):
            arr = np.asarray(st_b)
            if arr.ndim != 4 or arr.shape[1] != C_STATE:
                raise ValueError(f"Expected states shape (N, {C_STATE}, H, W), got {arr.shape}")
            epochs = timestamps_to_epoch_s(ep_raw)
            if len(epochs) != arr.shape[0] or arr.shape[0] == 0:
                raise ValueError(f"Empty or mismatched epoch count in batch {d_idx}")
            if int(epochs.max()) > max_allowed:
                raise ValueError(
                    f"DATA LEAKAGE BLOCKED: batch {d_idx} timestamp {epoch_to_iso(int(epochs.max()))} "
                    f"> allowed Train max {epoch_to_iso(max_allowed)}!"
                )
            min_ep = int(epochs.min()) if min_ep is None else min(min_ep, int(epochs.min()))
            max_ep = int(epochs.max()) if max_ep is None else max(max_ep, int(epochs.max()))
            total_samples += int(arr.shape[0])
            ep_list.append(epochs)
            bases.append(doy_basis_from_epochs(epochs))

            _, _, ny, nx = arr.shape
            sw = spatial_weights_list[d_idx] if spatial_weights_list is not None else None
            if sw is not None:
                w2d = np.asarray(sw, dtype=np.float64)
                w2d = w2d / np.maximum(np.sum(w2d), 1e-12)
            else:
                w2d = np.full((ny, nx), 1.0 / float(ny * nx), dtype=np.float64)
            w_all.append(w2d)

            lsm_d = lsm_list[d_idx] if lsm_list is not None else None
            sea_mask = (np.asarray(lsm_d, dtype=np.float64) < 0.5) if lsm_d is not None else None
            if sea_mask is not None and np.any(sea_mask):
                ws = np.where(sea_mask, w2d, 0.0)
                ws = ws / np.maximum(np.sum(ws), 1e-12)
            else:
                ws = w2d
            w_sea_all.append(ws)

        basis_cat = np.concatenate(bases, axis=0)
        coeffs = np.zeros((C_STATE, 5), dtype=np.float64)
        stds = np.ones(C_STATE, dtype=np.float64)
        min_std_floor = {
            "T": 0.5, "u": 0.5, "v": 0.5, "qv": 0.05, "qc": 0.02, "qr": 0.02,
            "ps": 50.0, "t2m": 0.5, "q2m": 0.05, "u10": 0.5, "v10": 0.5, "sst": 0.25,
        }

        n_dom = float(len(state_batches))
        for spec_c in STATE_CHANNELS:
            c = spec_c.index
            if spec_c.transform == "log1p_zscore":
                dom_means = []
                for d_idx, st_b in enumerate(state_batches):
                    w_eff = w_sea_all[d_idx] if spec_c.var_name == "sst" else w_all[d_idx]
                    y = np.log1p(np.clip(np.asarray(st_b[:, c, :, :], dtype=np.float64), 0.0, spec_c.max_val) / spec_c.log_scale)
                    y_safe = np.where(np.isfinite(y), y, 0.0)
                    dom_means.append(float(np.sum(np.mean(y_safe, axis=0) * w_eff)))
                mu = float(np.mean(dom_means))
                dom_vars = []
                for d_idx, st_b in enumerate(state_batches):
                    w_eff = w_sea_all[d_idx] if spec_c.var_name == "sst" else w_all[d_idx]
                    y = np.log1p(np.clip(np.asarray(st_b[:, c, :, :], dtype=np.float64), 0.0, spec_c.max_val) / spec_c.log_scale)
                    y_safe = np.where(np.isfinite(y), y, mu)
                    dom_vars.append(float(np.sum(np.mean((y_safe - mu) ** 2, axis=0) * w_eff)))
                coeffs[c, 0] = mu
                stds[c] = max(math.sqrt(max(float(np.mean(dom_vars)), 0.0)), min_std_floor.get(spec_c.var_name, 0.05))
            else:
                ts_means = []
                row_weights = []
                for d_idx, st_b in enumerate(state_batches):
                    w_eff = w_sea_all[d_idx] if spec_c.var_name == "sst" else w_all[d_idx]
                    ch_data = np.asarray(st_b[:, c, :, :], dtype=np.float64)
                    finite = np.isfinite(ch_data)
                    ch_safe = ch_data if np.all(finite) else np.where(finite, ch_data, float(np.nanmedian(ch_data)))
                    ts_m = np.tensordot(ch_safe, w_eff, axes=([1, 2], [0, 1]))
                    ts_means.append(ts_m)
                    # Equal weight per domain in weighted OLS regression
                    row_weights.append(np.full(len(ts_m), 1.0 / (n_dom * len(ts_m)), dtype=np.float64))
                y_cat = np.concatenate(ts_means, axis=0)
                rw = np.sqrt(np.concatenate(row_weights, axis=0))[:, None]
                beta, _, _, _ = np.linalg.lstsq(basis_cat * rw, y_cat * rw[:, 0], rcond=None)
                dom_vars = []
                off = 0
                for d_idx, st_b in enumerate(state_batches):
                    n_d = len(ep_list[d_idx])
                    w_eff = w_sea_all[d_idx] if spec_c.var_name == "sst" else w_all[d_idx]
                    ch_data = np.asarray(st_b[:, c, :, :], dtype=np.float64)
                    finite = np.isfinite(ch_data)
                    ch_safe = ch_data if np.all(finite) else np.where(finite, ch_data, float(np.nanmedian(ch_data)))
                    clim_t = bases[d_idx] @ beta
                    anom = ch_safe - clim_t[:, None, None]
                    dom_vars.append(float(np.sum(np.mean(anom * anom, axis=0) * w_eff)))
                    off += n_d
                coeffs[c] = beta
                stds[c] = max(math.sqrt(max(float(np.mean(dom_vars)), 0.0)), min_std_floor.get(spec_c.var_name, 0.2))

        self.domain_family = "unified"
        self.coeffs_seasonal = coeffs
        self.std = stds
        self.fit_start_utc = epoch_to_iso(int(min_ep or 0))
        self.fit_end_utc = epoch_to_iso(int(max_ep or 0))
        self.n_train_samples = int(total_samples)
        return self

    def mean_per_sample(self, epochs_s: np.ndarray | Sequence[float]) -> np.ndarray:
        """Return `(N, C_STATE)` seasonal mean in transformed units (`phys` for additive, `log1p` for moisture)."""
        basis = doy_basis_from_epochs(epochs_s)  # (N, 5)
        return basis @ self.coeffs_seasonal.T  # (N, C_STATE)

    def normalize_np(self, states: np.ndarray, epochs_s: np.ndarray | Sequence[float]) -> np.ndarray:
        """Normalize physical SI states `(N, 66, H, W)` or `(66, H, W)` -> standardized float32."""
        arr = np.asarray(states, dtype=np.float64)
        single = arr.ndim == 3
        if single:
            arr = arr[None, ...]
        ep = np.asarray(epochs_s, dtype=np.float64).reshape(-1)
        if ep.size == 1 and arr.shape[0] > 1:
            ep = np.full(arr.shape[0], float(ep[0]), dtype=np.float64)

        work = arr.copy()
        for c in MOISTURE_INDICES:
            work[:, c] = np.log1p(np.clip(work[:, c], 0.0, CHANNEL_MAX_VALS[c]) / CHANNEL_LOG_SCALES[c])
        mean_nc = self.mean_per_sample(ep)[:, :, None, None]
        std_nc = self.std[None, :, None, None]
        out = ((work - mean_nc) / std_nc).astype(np.float32)
        return out[0] if single else out

    def denormalize_np(self, norm_states: np.ndarray, epochs_s: np.ndarray | Sequence[float]) -> np.ndarray:
        """Invert normalization back to strict SI physical units with hard positivity & safety bounds."""
        arr = np.asarray(norm_states, dtype=np.float64)
        single = arr.ndim == 3
        if single:
            arr = arr[None, ...]
        ep = np.asarray(epochs_s, dtype=np.float64).reshape(-1)
        if ep.size == 1 and arr.shape[0] > 1:
            ep = np.full(arr.shape[0], float(ep[0]), dtype=np.float64)

        mean_nc = self.mean_per_sample(ep)[:, :, None, None]
        std_nc = self.std[None, :, None, None]
        phys = arr * std_nc + mean_nc
        for c in MOISTURE_INDICES:
            # Clamp log1p value before expm1 to avoid float overflow, guaranteeing exact >= min_val >= 0
            y_clamped = np.clip(phys[:, c], 0.0, 20.0)
            phys[:, c] = np.expm1(y_clamped) * CHANNEL_LOG_SCALES[c]
        for c in range(C_STATE):
            phys[:, c] = np.clip(phys[:, c], CHANNEL_MIN_VALS[c], CHANNEL_MAX_VALS[c])
        out = phys.astype(np.float32)
        return out[0] if single else out

    def normalize_torch(self, states_t, doy_basis_t):
        """Differentiable PyTorch normalization of physical states `(B, 66, H, W)`."""
        import torch

        dev = states_t.device
        dtype = torch.float32
        x = states_t.to(dtype)
        coeffs = torch.as_tensor(self.coeffs_seasonal, device=dev, dtype=dtype)  # (C, 5)
        std = torch.as_tensor(self.std, device=dev, dtype=dtype).view(1, C_STATE, 1, 1)
        scales = torch.as_tensor(CHANNEL_LOG_SCALES, device=dev, dtype=dtype).view(1, C_STATE, 1, 1)
        max_vals = torch.as_tensor(CHANNEL_MAX_VALS, device=dev, dtype=dtype).view(1, C_STATE, 1, 1)
        is_log = torch.as_tensor(CHANNEL_IS_LOG1P, device=dev, dtype=torch.bool).view(1, C_STATE, 1, 1)

        x_log = torch.log1p(torch.clamp(x, min=0.0, max=max_vals) / scales)
        work = torch.where(is_log, x_log, x)
        mean = torch.matmul(doy_basis_t.to(dev, dtype=dtype), coeffs.t()).unsqueeze(-1).unsqueeze(-1)
        return (work - mean) / std

    def denormalize_torch(self, norm_states_t, doy_basis_t):
        """Differentiable PyTorch inverse normalization to strict SI units with non-negativity."""
        import torch

        dev = norm_states_t.device
        dtype = torch.float32
        z = norm_states_t.to(dtype)
        coeffs = torch.as_tensor(self.coeffs_seasonal, device=dev, dtype=dtype)
        std = torch.as_tensor(self.std, device=dev, dtype=dtype).view(1, C_STATE, 1, 1)
        scales = torch.as_tensor(CHANNEL_LOG_SCALES, device=dev, dtype=dtype).view(1, C_STATE, 1, 1)
        min_vals = torch.as_tensor(CHANNEL_MIN_VALS, device=dev, dtype=dtype).view(1, C_STATE, 1, 1)
        max_vals = torch.as_tensor(CHANNEL_MAX_VALS, device=dev, dtype=dtype).view(1, C_STATE, 1, 1)
        is_log = torch.as_tensor(CHANNEL_IS_LOG1P, device=dev, dtype=torch.bool).view(1, C_STATE, 1, 1)

        mean = torch.matmul(doy_basis_t.to(dev, dtype=dtype), coeffs.t()).unsqueeze(-1).unsqueeze(-1)
        raw = z * std + mean
        moist = torch.expm1(torch.clamp(raw, min=0.0, max=20.0)) * scales
        phys = torch.where(is_log, moist, raw)
        return torch.clamp(phys, min=min_vals, max=max_vals)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain_family": self.domain_family,
            "n_channels": C_STATE,
            "plev_hpa": list(AI_PLEV_HPA),
            "coeffs_seasonal": self.coeffs_seasonal.tolist(),
            "std": self.std.tolist(),
            "fit_start_utc": self.fit_start_utc,
            "fit_end_utc": self.fit_end_utc,
            "n_train_samples": int(self.n_train_samples),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PerLevelSINormalizer":
        return cls(
            domain_family=str(payload["domain_family"]),
            coeffs_seasonal=np.array(payload["coeffs_seasonal"], dtype=np.float64),
            std=np.array(payload["std"], dtype=np.float64),
            fit_start_utc=str(payload.get("fit_start_utc", "")),
            fit_end_utc=str(payload.get("fit_end_utc", "")),
            n_train_samples=int(payload.get("n_train_samples", 0)),
        )

    def save_json(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: Path | str) -> "PerLevelSINormalizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
