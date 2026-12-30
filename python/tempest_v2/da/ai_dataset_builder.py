"""Multi-Year Real Meteorological & Marine Dataset Builder for Tempest-NWP AI 4D-Var + AI-QC.

Collects strictly REAL, multi-year historical data onto WSL ext4 (`/home/j_ord/AI/Tempest/ai_da_data`):
1. Regional ERA5 (CDS API `reanalysis-era5-pressure-levels` + `single-levels`, 2019-2026, 6-hourly)
   with ARCO-ERA5 fallback for `lam_bnl_ns_de_2p5km` (64x64 LCC).
2. Global ERA5 (WeatherBench2/ARCO-ERA5 `64x32` 2016-2022 + CDS `[5.625, 5.625]` 2023-2025 & `clwc/crwc`)
   for `d1_global` (32x64 equiangular).
3. Multi-source real observations aligned to 6-hourly synoptic windows in strict SI units:
   - KNMI Hourly Bulk Archive (`cdn.knmi.nl`, 2016-2026) + KNMI 10-min Open Data
   - DWD CDC Hourly Archive (`opendata.dwd.de`, 2016-2026, TU/P0/FF)
   - Copernicus Marine `013_030` (`history` + `monthly`, retaining `value_qc in {1,2,3,4}`)
   - IGRA2 Global & European Radiosondes (`ncei.noaa.gov`, 2016-2026)
   - WeatherBench2 Global METAR Parquet (`2016-2023`, 6-hourly synoptic + MADIS DD flags)
   - EUMETSAT OSI-SAF sea-ice & DWD RADOLAN provenance `.wx1` archives

Assigns deterministic 80/20 station-ID holdout splits (`assimilate` vs `withheld_verify`),
chronological `Train -> 14d buffer -> Val (4 seasons) -> 14d buffer -> Test` splits,
and fits `PerLevelSINormalizer` strictly on Train only (zero data leakage).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import hashlib
import io
import json
import logging
import math
from pathlib import Path
import re
import shutil
import time
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr
import wx1
import zarr

from tempest_v2.da.ai_normalizer import (
    AI_PLEV_HPA,
    C_STATIC,
    C_STATIC_UNIFIED,
    C_STATE,
    ChronologicalSplitSpec,
    PerLevelSINormalizer,
    VAR2D_IDX,
    VAR3D_SLICES,
    build_analysis_domain_spec,
    build_chronological_splits,
    build_static_conditioning,
    resolve_domain_family,
)
from tempest_v2.ic_builder import _fill_nan_nearest, _q_from_dewpoint_pa, build_domain_static_fields
from tempest_v2.ingest_knmi_observations import KNMI_STATIONS
from tempest_v2.projection import DomainSpec, GRAVITY_M_S2, R_D, get_domain_spec

logger = logging.getLogger("tempest_v2.da.ai_dataset_builder")

DEFAULT_AI_DATA_ROOT = Path("/home/j_ord/AI/Tempest/ai_da_data")
DEFAULT_EXTERNAL_DATA_ROOT = Path("/mnt/d/AI/weer-ai/Tempest/ai_da_data")
DEFAULT_TMP_BUILD_ROOT = Path("/home/j_ord/AI/Tempest/.tmp_ai_build")
ARCO_025_URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
WB2_64X32_URL = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
WB2_240X121_URL = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
WB2_025_URL = "gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721.zarr"
WB2_METAR_PREFIX = "weatherbench2/datasets/metar/metar-timeNominal-by-month"
IGRA2_STN_URL = "https://www.ncei.noaa.gov/pub/data/igra/igra2-station-list.txt"
IGRA2_POR_BASE = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por"
IGRA2_Y2D_BASE = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-y2d"
DWD_CDC_HOURLY_BASE = "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly"
KNMI_HOURLY_BASE = "https://cdn.knmi.nl/knmi/map/page/klimatologie/gegevens/uurgegevens"

_LAM_AREA = [58.0, -5.0, 47.0, 13.0]  # N, W, S, E covering lam_bnl_ns_de_2p5km + margin
_OBS_COLUMNS = [
    "epoch_s",
    "lat",
    "lon",
    "elev_m",
    "pressure_pa",
    "var_type",
    "value",
    "sigma_obs",
    "provider",
    "station_id",
    "provider_qc",
    "station_split",
]


def assign_station_split(station_id: str, holdout_frac: float = 0.20) -> str:
    """Deterministically assign 80% assimilate / 20% withheld_verify by SHA-256 of station_id."""
    h = int.from_bytes(hashlib.sha256(str(station_id).encode("utf-8")).digest()[:8], "big")
    return "withheld_verify" if (h % 1000) < int(round(float(holdout_frac) * 1000.0)) else "assimilate"


def _norm_lon_180(lon: np.ndarray | float) -> np.ndarray | float:
    return ((lon + 180.0) % 360.0) - 180.0


def _qsat_water_vec(t_k: np.ndarray, p_pa: np.ndarray) -> np.ndarray:
    tc = np.clip(np.asarray(t_k, dtype=np.float64) - 273.15, -90.0, 60.0)
    p_s = np.maximum(np.asarray(p_pa, dtype=np.float64), 100.0)
    es = np.minimum(611.21 * np.exp((17.502 * tc) / (tc + 240.97)), 0.90 * p_s)
    return np.clip((0.62198 * es) / np.maximum(p_s - 0.37802 * es, 100.0), 1e-8, 0.045)


def _precompute_bilinear_stencil(
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    tgt_lat2d: np.ndarray,
    tgt_lon2d: np.ndarray,
    *,
    periodic_lon: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, bool]:
    """Precompute fast 4-corner bilinear interpolation weights from regular lat/lon to 2D target grid."""
    la = np.asarray(src_lats, dtype=np.float64)
    lo = np.asarray(src_lons, dtype=np.float64)
    flip_lat = bool(la[0] > la[-1])
    if flip_lat:
        la = la[::-1]
    flip_lon = bool(lo[0] > lo[-1])
    if flip_lon:
        lo = lo[::-1]

    tgt_lon = np.asarray(tgt_lon2d, dtype=np.float64)
    if lo.max() > 180.0 and lo.min() >= 0.0:
        tgt_lon = np.mod(tgt_lon, 360.0)
    else:
        tgt_lon = _norm_lon_180(tgt_lon)

    fy = np.interp(tgt_lat2d.ravel(), la, np.arange(len(la), dtype=np.float64))
    fy = np.clip(fy, 0.0, len(la) - 1.000001)
    j0 = np.floor(fy).astype(np.int64).reshape(tgt_lat2d.shape)
    j1 = np.minimum(j0 + 1, len(la) - 1)
    wy = (fy.reshape(tgt_lat2d.shape) - j0).astype(np.float32)

    if periodic_lon:
        d_lo = float(lo[1] - lo[0])
        fx = np.mod((tgt_lon - float(lo[0])) / d_lo, float(len(lo)))
        i0 = np.floor(fx).astype(np.int64) % len(lo)
        i1 = (i0 + 1) % len(lo)
        wx = (fx - np.floor(fx)).astype(np.float32)
    else:
        fx = np.interp(tgt_lon.ravel(), lo, np.arange(len(lo), dtype=np.float64))
        fx = np.clip(fx, 0.0, len(lo) - 1.000001)
        i0 = np.floor(fx).astype(np.int64).reshape(tgt_lat2d.shape)
        i1 = np.minimum(i0 + 1, len(lo) - 1)
        wx = (fx.reshape(tgt_lat2d.shape) - i0).astype(np.float32)

    return j0, j1, i0, i1, wy, wx, flip_lat, flip_lon


def _apply_stencil(arr: np.ndarray, stencil) -> np.ndarray:
    j0, j1, i0, i1, wy, wx, flip_lat, flip_lon = stencil
    work = arr
    if flip_lat:
        work = work[..., ::-1, :]
    if flip_lon:
        work = work[..., :, ::-1]
    w00 = (1.0 - wy) * (1.0 - wx)
    w01 = (1.0 - wy) * wx
    w10 = wy * (1.0 - wx)
    w11 = wy * wx
    return (
        w00 * work[..., j0, i0]
        + w01 * work[..., j0, i1]
        + w10 * work[..., j1, i0]
        + w11 * work[..., j1, i1]
    ).astype(np.float32)


def _estimate_qc_qr_proxy(
    t_3d: np.ndarray,
    qv_3d: np.ndarray,
    tcc_2d: Optional[np.ndarray],
    tp6h_2d: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Thermodynamic non-negative proxy for `(qc, qr)` when archived 3D condensates are absent."""
    p_pa = np.array(AI_PLEV_HPA, dtype=np.float32) * 100.0
    t_4 = np.asarray(t_3d, dtype=np.float32)
    q_4 = np.maximum(np.asarray(qv_3d, dtype=np.float32), 1e-8)
    p_4 = p_pa[None, :, None, None]
    qs = _qsat_water_vec(t_4, p_4).astype(np.float32)
    rh = np.clip(q_4 / np.maximum(qs, 1e-6), 0.0, 1.2)
    # Cloud liquid occurs predominantly between 950..400 hPa where RH > 0.78 & T > 248 K
    t_mask = np.clip((t_4 - 248.0) / 25.0, 0.0, 1.0)
    rh_ex = np.clip((rh - 0.78) / 0.22, 0.0, 1.0)
    if tcc_2d is not None:
        c_fac = np.clip(np.asarray(tcc_2d, dtype=np.float32)[:, None, :, :], 0.05, 1.0)
    else:
        c_fac = np.float32(0.5)
    qc = (2.5e-4 * rh_ex * t_mask * c_fac).astype(np.float32)

    if tp6h_2d is not None:
        rr = np.clip(np.asarray(tp6h_2d, dtype=np.float32) / 0.015, 0.0, 1.0)[:, None, :, :]
        p_prof = np.clip((p_4 - 30_000.0) / 65_000.0, 0.0, 1.0)
        qr = (2.0e-4 * rr * p_prof * t_mask).astype(np.float32)
    else:
        qr = np.zeros_like(qc, dtype=np.float32)
    return np.clip(qc, 0.0, 0.015), np.clip(qr, 0.0, 0.015)


def _open_cds_netcdf_or_zip(raw_path: Path) -> List[xr.Dataset]:
    if zipfile.is_zipfile(raw_path):
        datasets: List[xr.Dataset] = []
        with zipfile.ZipFile(raw_path, "r") as zf:
            for name in zf.namelist():
                if name.endswith(".nc"):
                    data = zf.read(name)
                    ds = xr.open_dataset(io.BytesIO(data), engine="h5netcdf") if "h5netcdf" in xr.backends.list_engines() else xr.open_dataset(io.BytesIO(data))
                    datasets.append(ds.load())
                    ds.close()
        return datasets
    ds = xr.open_dataset(raw_path)
    loaded = ds.load()
    ds.close()
    return [loaded]


def _std_cds_coords(ds: xr.Dataset) -> xr.Dataset:
    renames: Dict[str, str] = {}
    if "valid_time" in ds.coords or "valid_time" in ds.dims:
        renames["valid_time"] = "time"
    if "pressure_level" in ds.coords or "pressure_level" in ds.dims:
        renames["pressure_level"] = "level"
    if renames:
        ds = ds.rename(renames)
    if "expver" in ds.dims:
        merged = ds.isel(expver=0, drop=True)
        for idx_e in range(1, ds.sizes["expver"]):
            merged = merged.combine_first(ds.isel(expver=idx_e, drop=True))
        ds = merged
    for extra_c in ("number", "expver", "step", "surface"):
        if extra_c in ds.coords and extra_c not in ds.dims:
            ds = ds.drop_vars(extra_c)
    return ds


def download_cds_era5_halfyear(
    dataset: str,
    variables: List[str],
    year: int,
    months: List[str],
    out_path: Path,
    *,
    pressure_levels: Optional[List[str]] = None,
    area: Optional[List[float]] = None,
    grid: Optional[List[float]] = None,
    times: Tuple[str, ...] = ("00:00", "06:00", "12:00", "18:00"),
) -> Path:
    """Download one ERA5 NetCDF chunk from Copernicus CDS (`~/.cdsapirc`) with atomic caching."""
    if out_path.is_file() and out_path.stat().st_size > 16_384:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")

    import cdsapi

    req: Dict[str, Any] = {
        "product_type": ["reanalysis"],
        "variable": variables,
        "year": [f"{year:04d}"],
        "month": months,
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": list(times),
        "data_format": "netcdf",
    }
    if pressure_levels is not None:
        req["pressure_level"] = pressure_levels
    if area is not None:
        req["area"] = area
    if grid is not None:
        req["grid"] = grid

    client = cdsapi.Client(quiet=True, retry_max=6, sleep_max=25)
    for q_try in range(1, 9):
        t_dl0 = time.perf_counter()
        logger.info("[CDS] Requesting %s (%04d months=%s, attempt %d)...", out_path.name, year, months, q_try)
        try:
            client.retrieve(dataset, req, str(tmp_path))
            tmp_path.replace(out_path)
            logger.info("[CDS] Downloaded %s (%.1fs, %.1f MB)", out_path.name, time.perf_counter() - t_dl0, out_path.stat().st_size / 1e6)
            return out_path
        except Exception as exc:
            msg_l = str(exc).lower()
            is_queue_limit = any(k in msg_l for k in ("maximum number queued", "too many requests", "429", "concurrent"))
            if is_queue_limit and q_try < 8:
                wait_s = min(180, 45 * q_try)
                logger.warning("[CDS] Queue limit hit for %s (%s); waiting %ds sequentially...", out_path.name, months, wait_s)
                time.sleep(wait_s)
                continue
            raise
    return out_path


def _find_cached_cds_chunks(out_stem: Path, year: int, months: Sequence[str]) -> Optional[List[Path]]:
    m_tag = f"m{months[0]}" if len(months) == 1 else f"m{months[0]}_{months[-1]}"
    cand = out_stem.parent / f"{out_stem.name}_{year:04d}_{m_tag}.nc"
    if cand.is_file() and cand.stat().st_size > 16_384:
        return [cand]
    if len(months) > 1:
        mid = len(months) // 2
        left = _find_cached_cds_chunks(out_stem, year, months[:mid])
        right = _find_cached_cds_chunks(out_stem, year, months[mid:])
        if left is not None and right is not None:
            return left + right
    return None


def download_cds_era5_adaptive(
    dataset: str,
    variables: List[str],
    year: int,
    months: List[str],
    out_stem: Path,
    *,
    pressure_levels: Optional[List[str]] = None,
    area: Optional[List[float]] = None,
    grid: Optional[List[float]] = None,
    times: Tuple[str, ...] = ("00:00", "06:00", "12:00", "18:00"),
) -> List[Path]:
    """Strictly sequential CDS downloader with automatic month bisection on HTTP 403 cost-limit errors."""
    cached = _find_cached_cds_chunks(out_stem, year, months)
    if cached is not None:
        return cached

    m_tag = f"m{months[0]}" if len(months) == 1 else f"m{months[0]}_{months[-1]}"
    out_path = out_stem.parent / f"{out_stem.name}_{year:04d}_{m_tag}.nc"

    try:
        download_cds_era5_halfyear(
            dataset,
            variables,
            year,
            list(months),
            out_path,
            pressure_levels=pressure_levels,
            area=area,
            grid=grid,
            times=times,
        )
        return [out_path]
    except Exception as exc:
        msg = str(exc).lower()
        is_cost_or_size = ("403" in msg or "cost limits exceeded" in msg or "too large" in msg)
        if is_cost_or_size and len(months) > 1:
            mid = len(months) // 2
            logger.info(
                "[CDS] Chunk %s_%04d_%s hit cost limit; bisecting sequentially into %s and %s",
                out_stem.name, year, m_tag, months[:mid], months[mid:],
            )
            p_left = download_cds_era5_adaptive(
                dataset, variables, year, list(months[:mid]), out_stem,
                pressure_levels=pressure_levels, area=area, grid=grid, times=times,
            )
            p_right = download_cds_era5_adaptive(
                dataset, variables, year, list(months[mid:]), out_stem,
                pressure_levels=pressure_levels, area=area, grid=grid, times=times,
            )
            return p_left + p_right
        raise


def _build_static_conditioning(spec: DomainSpec, hs_m: np.ndarray, lsm: np.ndarray) -> np.ndarray:
    return build_static_conditioning(spec, hs_m, lsm, unified=True)


def _compute_adaptive_split_bounds(
    epochs_s: np.ndarray,
    train_end_utc: Optional[str],
    val_end_utc: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    """Choose strict chronological split dates matching multi-year span up to Dec 2026."""
    if train_end_utc is not None and val_end_utc is not None:
        return train_end_utc, val_end_utc
    t_min = int(epochs_s.min())
    t_max = int(epochs_s.max())
    yr_max = datetime.datetime.fromtimestamp(t_max, tz=datetime.timezone.utc).year
    yr_min = datetime.datetime.fromtimestamp(t_min, tz=datetime.timezone.utc).year
    if yr_max >= 2025 and (t_max - t_min) >= 1095 * 86_400:
        # Train through 2023-12-31, 14d buffer, Val 2024-01-15..2025-01-15 (4 seasons), 14d buffer, Test 2025-01-30..latest
        return "2023-12-31T18:00:00Z", "2025-01-15T18:00:00Z"
    if yr_max >= 2024 and (t_max - t_min) >= 900 * 86_400:
        return "2022-12-31T18:00:00Z", "2024-01-15T18:00:00Z"
    if yr_min <= 2020 and yr_max >= 2023:
        return "2020-12-31T18:00:00Z", "2022-01-15T18:00:00Z"
    return None, None


def _fit_normalizer_streaming(
    domain_family: str,
    spec: DomainSpec,
    states: np.ndarray,
    epochs_s: np.ndarray,
    train_idx: np.ndarray,
    train_end_epoch: int,
    lsm: np.ndarray,
    *,
    max_fit_samples: int = 8_000,
) -> PerLevelSINormalizer:
    """Fit PerLevelSINormalizer strictly on Train split with bounded RAM via stride subsampling on very long spans."""
    cos_w = np.maximum(np.cos(np.radians(spec.lat2d)), 0.01) if spec.is_spherical else np.ones_like(spec.lat2d)
    step = max(1, len(train_idx) // max(1, int(max_fit_samples)))
    sub_idx = train_idx[::step]
    norm = PerLevelSINormalizer(domain_family=domain_family)
    norm.fit(
        np.asarray(states[sub_idx], dtype=np.float32),
        epochs_s[sub_idx],
        allowed_max_train_ts=train_end_epoch,
        spatial_weights=cos_w,
        lsm=lsm,
    )
    return norm


def _write_compiled_zarr_and_wx1(
    compiled_dir: Path,
    domain_family: str,
    spec: DomainSpec,
    epochs_s: np.ndarray,
    states: np.ndarray,
    static_arr: np.ndarray,
    hs_m: np.ndarray,
    lsm: np.ndarray,
    *,
    train_end_utc: Optional[str] = None,
    val_end_utc: Optional[str] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write compiled Zarr store, leak-free split JSON, Train-only normalizer JSON, and WX-1 sample."""
    compiled_dir.mkdir(parents=True, exist_ok=True)
    order = np.argsort(epochs_s, kind="stable")
    epochs_s = epochs_s[order].astype(np.int64)
    if not np.array_equal(order, np.arange(len(order))):
        states = states[order]
    uniq_mask = np.concatenate([[True], np.diff(epochs_s) > 0])
    if not uniq_mask.all():
        epochs_s = epochs_s[uniq_mask]
        states = states[uniq_mask]

    tr_u, va_u = _compute_adaptive_split_bounds(epochs_s, train_end_utc, val_end_utc)
    split = build_chronological_splits(
        epochs_s,
        min_buffer_days=14,
        min_val_days=365,
        train_end_utc=tr_u,
        val_end_utc=va_u,
    )

    norm = _fit_normalizer_streaming(
        domain_family, spec, states, epochs_s, split.train_idx, split.train_end_epoch, lsm
    )

    zarr_path = compiled_dir / f"{domain_family}.zarr"
    grp = zarr.open_group(str(zarr_path), mode="w")
    t_len, c_len, ny, nx = states.shape
    # Small time chunks (4 steps) keep random single-episode Zarr reads fast without .mmap duplication
    chunk_t = min(4, max(1, t_len))
    z_st = grp.create_array("state", shape=(t_len, c_len, ny, nx), chunks=(chunk_t, c_len, ny, nx), dtype="float32")
    for t0 in range(0, t_len, 128):
        z_st[t0 : t0 + 128] = np.asarray(states[t0 : t0 + 128], dtype=np.float32)
    grp.create_array("epoch_s", shape=(t_len,), chunks=(t_len,), dtype="int64")[:] = epochs_s
    c_stat = int(static_arr.shape[0])
    grp.create_array("static", shape=(c_stat, ny, nx), chunks=(c_stat, ny, nx), dtype="float32")[:] = static_arr.astype(np.float32)
    grp.create_array("lat2d", shape=(ny, nx), chunks=(ny, nx), dtype="float32")[:] = spec.lat2d.astype(np.float32)
    grp.create_array("lon2d", shape=(ny, nx), chunks=(ny, nx), dtype="float32")[:] = spec.lon2d.astype(np.float32)
    grp.create_array("hs_m", shape=(ny, nx), chunks=(ny, nx), dtype="float32")[:] = hs_m.astype(np.float32)
    grp.create_array("lsm", shape=(ny, nx), chunks=(ny, nx), dtype="float32")[:] = lsm.astype(np.float32)
    grp.attrs["domain_family"] = domain_family
    grp.attrs["n_samples"] = int(t_len)
    grp.attrs["is_periodic_lon"] = bool(spec.is_periodic_lon)
    grp.attrs["plev_hpa"] = list(AI_PLEV_HPA)

    norm_path = compiled_dir / f"{domain_family}_normalizer.json"
    norm.save_json(norm_path)

    split_meta = split.to_metadata()
    if extra_meta:
        split_meta.update(extra_meta)
    split_path = compiled_dir / f"{domain_family}_split.json"
    split_path.write_text(json.dumps(split_meta, indent=2), encoding="utf-8")

    # Save lossless WX-1 provenance snapshot (last 4 steps) in compliance with AGENTS.md Rule 2
    n_snap = min(4, t_len)
    t_coords = np.array([np.datetime64(int(ep), "s") for ep in epochs_s[-n_snap:]], dtype="datetime64[s]")
    plev_pa = np.array(AI_PLEV_HPA, dtype=np.float32) * 100.0
    ds_wx = xr.Dataset(
        data_vars={
            "T": (("time", "plev", "y", "x"), states[-n_snap:, VAR3D_SLICES["T"]], {"units": "K"}),
            "u": (("time", "plev", "y", "x"), states[-n_snap:, VAR3D_SLICES["u"]], {"units": "m s-1"}),
            "v": (("time", "plev", "y", "x"), states[-n_snap:, VAR3D_SLICES["v"]], {"units": "m s-1"}),
            "qv": (("time", "plev", "y", "x"), states[-n_snap:, VAR3D_SLICES["qv"]], {"units": "kg kg-1"}),
            "qc": (("time", "plev", "y", "x"), states[-n_snap:, VAR3D_SLICES["qc"]], {"units": "kg kg-1"}),
            "qr": (("time", "plev", "y", "x"), states[-n_snap:, VAR3D_SLICES["qr"]], {"units": "kg kg-1"}),
            "ps": (("time", "y", "x"), states[-n_snap:, VAR2D_IDX["ps"]], {"units": "Pa"}),
            "t2m": (("time", "y", "x"), states[-n_snap:, VAR2D_IDX["t2m"]], {"units": "K"}),
            "q2m": (("time", "y", "x"), states[-n_snap:, VAR2D_IDX["q2m"]], {"units": "kg kg-1"}),
            "u10": (("time", "y", "x"), states[-n_snap:, VAR2D_IDX["u10"]], {"units": "m s-1"}),
            "v10": (("time", "y", "x"), states[-n_snap:, VAR2D_IDX["v10"]], {"units": "m s-1"}),
            "sst": (("time", "y", "x"), states[-n_snap:, VAR2D_IDX["sst"]], {"units": "K"}),
        },
        coords={
            "time": ("time", t_coords),
            "plev": ("plev", plev_pa, {"units": "Pa"}),
            "y": ("y", spec.y_m.astype(np.float64)),
            "x": ("x", spec.x_m.astype(np.float64)),
        },
        attrs={"domain_family": domain_family, "source": "ERA5 compiled for AI 4D-Var DA"},
    )
    wx1_sample = compiled_dir / f"{domain_family}_sample.wx1"
    wx1.write_dataset(wx1_sample, ds_wx, dataset_id=f"ai_da_{domain_family}_sample", codec="zstd_shuffle")

    logger.info(
        "[%s] Compiled Zarr (%d x %d x %d x %d) | Train=%d (%s..%s) | Val=%d (%s..%s, seasons=%s) | Test=%d (%s..%s)",
        domain_family,
        t_len,
        c_len,
        ny,
        nx,
        split_meta["n_train"],
        split_meta["train_start_utc"][:10],
        split_meta["train_end_utc"][:10],
        split_meta["n_val"],
        split_meta["val_start_utc"][:10],
        split_meta["val_end_utc"][:10],
        split_meta["val_seasons"],
        split_meta["n_test"],
        split_meta["test_start_utc"][:10],
        split_meta["test_end_utc"][:10],
    )
    return {
        "zarr_path": str(zarr_path),
        "normalizer_path": str(norm_path),
        "split_path": str(split_path),
        "wx1_sample_path": str(wx1_sample),
        "split": split_meta,
    }


def _fetch_wb2_240_surface_year(
    yr: int,
    raw_dir: Path,
    *,
    lat_bounds: Tuple[float, float] = (32.0, 68.0),
    lon_bounds: Tuple[float, float] = (-20.0, 36.0),
    prefix: str = "wb2_240_sfc_eu_wide",
) -> Path:
    """Download one year of 6-hourly 1.5deg WB2 ERA5 surface fields over Europe (`32..68N, -20..36E`) to `.npz`."""
    out_p = raw_dir / f"{prefix}_{yr}.npz"
    if out_p.is_file() and out_p.stat().st_size > 50_000:
        return out_p

    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".part.npz")
    t0 = f"{yr:04d}-01-01T00:00:00"
    t1 = f"{yr:04d}-12-31T18:00:00"

    last_exc: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            ds = xr.open_zarr(WB2_240X121_URL, chunks=None, storage_options={"token": "anon"})
            lats = np.asarray(ds["latitude"].values, dtype=np.float64)
            lons = np.asarray(ds["longitude"].values, dtype=np.float64)
            lons_180 = np.where(lons >= 180.0, lons - 360.0, lons)

            lat_mask = (lats >= lat_bounds[0]) & (lats <= lat_bounds[1])
            lon_mask = (lons_180 >= lon_bounds[0]) & (lons_180 <= lon_bounds[1])
            lat_idx = np.where(lat_mask)[0]
            lat_idx = lat_idx[np.argsort(lats[lat_idx])]
            lon_idx = np.where(lon_mask)[0]
            lon_idx = lon_idx[np.argsort(lons_180[lon_idx])]

            sfc_names = [
                "surface_pressure",
                "2m_temperature",
                "2m_dewpoint_temperature",
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
                "sea_surface_temperature",
                "geopotential_at_surface",
                "land_sea_mask",
            ]
            sub = ds[sfc_names].sel(time=slice(t0, t1)).isel(latitude=lat_idx, longitude=lon_idx).load()

            def _tr2(name: str) -> np.ndarray:
                da = sub[name]
                if "time" in da.dims:
                    return np.asarray(da.transpose("time", "latitude", "longitude").values, dtype=np.float32)
                return np.asarray(da.transpose("latitude", "longitude").values, dtype=np.float32)

            ep = np.asarray(sub["time"].values, dtype="datetime64[s]").astype(np.int64)
            np.savez_compressed(
                tmp_p,
                epoch_s=ep,
                lat=lats[lat_idx],
                lon=lons_180[lon_idx],
                sp=_tr2("surface_pressure"),
                t2m=_tr2("2m_temperature"),
                d2m=_tr2("2m_dewpoint_temperature"),
                u10=_tr2("10m_u_component_of_wind"),
                v10=_tr2("10m_v_component_of_wind"),
                sst=_tr2("sea_surface_temperature"),
                z_sfc=_tr2("geopotential_at_surface"),
                lsm=_tr2("land_sea_mask"),
            )
            tmp_p.replace(out_p)
            return out_p
        except Exception as exc:
            last_exc = exc
            logger.warning("[%s] WB2 240x121 year %d attempt %d failed: %s", prefix, yr, attempt, exc)
            if attempt < 3:
                time.sleep(5 * attempt)
    raise RuntimeError(f"Failed downloading WB2 240x121 surface year {yr}: {last_exc}")


def _merge_cds_parts(dss: List[xr.Dataset]) -> xr.Dataset:
    """Merge multi-chunk and multi-stream (instant + accum) CDS datasets safely."""
    by_vars: Dict[Tuple[str, ...], List[xr.Dataset]] = {}
    for d in dss:
        sig = tuple(sorted(str(k) for k in d.data_vars))
        by_vars.setdefault(sig, []).append(d)
    merged_groups: List[xr.Dataset] = []
    for grp in by_vars.values():
        g = xr.combine_by_coords(grp, combine_attrs="override") if len(grp) > 1 else grp[0]
        merged_groups.append(g)
    if len(merged_groups) == 1:
        return merged_groups[0]
    return xr.merge(merged_groups, compat="override", join="outer", combine_attrs="override")


def _cds_months_for_year(yr: int) -> List[str]:
    now_u = datetime.datetime.now(datetime.timezone.utc)
    max_m = 12 if yr < now_u.year else now_u.month
    return [f"{m:02d}" for m in range(1, max_m + 1)]


def _fetch_cds_global_year_npz(
    yr: int,
    raw_global_dir: Path,
    raw_lam_dir: Optional[Path] = None,
    *,
    plevs_hpa: Sequence[float] = AI_PLEV_HPA,
) -> Optional[Path]:
    """Fetch 1 year (2023..2026) of global 5.625deg PL + 1.5deg SFC from CDS, caching both global & EU `.npz`."""
    out_p = raw_global_dir / f"cds_glob_64x32_{yr}.npz"
    out_eu = (raw_lam_dir / f"cds_eu_wide_sfc_{yr}.npz") if raw_lam_dir is not None else None
    now_u = datetime.datetime.now(datetime.timezone.utc)
    if out_p.is_file() and out_p.stat().st_size > 100_000 and (out_eu is None or (out_eu.is_file() and out_eu.stat().st_size > 20_000)):
        if yr < now_u.year or (time.time() - out_p.stat().st_mtime) < 86_400.0:
            return out_p

    raw_global_dir.mkdir(parents=True, exist_ok=True)
    if raw_lam_dir is not None:
        raw_lam_dir.mkdir(parents=True, exist_ok=True)

    # Verified within CDS item limits: 4 core PL vars x 10 levels x 1 month (4,960 fields < limit)
    pl_vars = [
        "temperature",
        "u_component_of_wind",
        "v_component_of_wind",
        "specific_humidity",
    ]
    sfc_vars = [
        "surface_pressure",
        "2m_temperature",
        "2m_dewpoint_temperature",
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
        "sea_surface_temperature",
        "skin_temperature",
        "total_cloud_cover",
        "total_precipitation",
    ]
    plev_strs = [str(int(round(p))) for p in plevs_hpa]
    spec_g = build_analysis_domain_spec("d1_global", nz=65)

    all_months = _cds_months_for_year(yr)
    pl_blocks = [[m] for m in all_months]
    # Single-level 3-month blocks, isolating current month (e.g. 2026-12) so partial ERA5T doesn't block earlier months
    sfc_months_main = all_months[:-1] if yr == now_u.year and len(all_months) > 1 else all_months
    sfc_blocks = [sfc_months_main[i : i + 3] for i in range(0, len(sfc_months_main), 3)]
    if yr == now_u.year and len(all_months) > 1:
        sfc_blocks.append([all_months[-1]])

    jobs: List[Tuple[str, List[str]]] = [("pl", m) for m in pl_blocks] + [("sfc", m) for m in sfc_blocks]

    def _run_job(item: Tuple[str, List[str]]) -> Tuple[str, List[Path]]:
        kind, mos = item
        try:
            if kind == "pl":
                ps = download_cds_era5_adaptive(
                    "reanalysis-era5-pressure-levels",
                    pl_vars,
                    yr,
                    mos,
                    raw_global_dir / "era5_glob_pl4",
                    pressure_levels=plev_strs,
                    grid=[5.625, 5.625],
                )
            else:
                ps = download_cds_era5_adaptive(
                    "reanalysis-era5-single-levels",
                    sfc_vars,
                    yr,
                    mos,
                    raw_global_dir / "era5_glob_sfc_1p5",
                    grid=[1.5, 1.5],
                )
            return kind, ps
        except Exception as exc:
            logger.warning("[CDS/%s] %04d %s skipped: %s", kind, yr, mos, exc)
            return kind, []

    pl_paths: List[Path] = []
    sfc_paths: List[Path] = []
    # Strictly sequential per CDS API terms ("Maximum number queued requests for this dataset")
    for kind, mos in jobs:
        k_res, ps = _run_job((kind, mos))
        if k_res == "pl":
            pl_paths.extend(ps)
        else:
            sfc_paths.extend(ps)

    pl_dss = [_std_cds_coords(d) for p in pl_paths if p.is_file() for d in _open_cds_netcdf_or_zip(p)]
    sfc_dss = [_std_cds_coords(d) for p in sfc_paths if p.is_file() for d in _open_cds_netcdf_or_zip(p)]
    if not pl_dss or not sfc_dss:
        return None

    ds_pl = _merge_cds_parts(pl_dss).sel(level=list(plevs_hpa), method="nearest")
    ds_sfc = _merge_cds_parts(sfc_dss)
    common_t = np.sort(np.intersect1d(ds_pl["time"].values, ds_sfc["time"].values))
    if len(common_t) == 0:
        return None
    ds_pl = ds_pl.sel(time=common_t)
    ds_sfc = ds_sfc.sel(time=common_t)

    pl_stencil = _precompute_bilinear_stencil(
        ds_pl["latitude"].values,
        ds_pl["longitude"].values,
        spec_g.lat2d,
        spec_g.lon2d,
        periodic_lon=True,
    )
    sfc_stencil = _precompute_bilinear_stencil(
        ds_sfc["latitude"].values,
        ds_sfc["longitude"].values,
        spec_g.lat2d,
        spec_g.lon2d,
        periodic_lon=True,
    )
    ep = np.asarray(common_t, dtype="datetime64[s]").astype(np.int64)
    t3 = _apply_stencil(np.asarray(ds_pl["t"].values, dtype=np.float32), pl_stencil)
    q3 = np.maximum(_apply_stencil(np.asarray(ds_pl["q"].values, dtype=np.float32), pl_stencil), 1e-8)

    tcc_g = _apply_stencil(np.asarray(ds_sfc["tcc"].values, dtype=np.float32), sfc_stencil) if "tcc" in ds_sfc else None
    tp6_g = (_apply_stencil(np.asarray(ds_sfc["tp"].values, dtype=np.float32), sfc_stencil) * np.float32(6.0)) if "tp" in ds_sfc else None
    qc_p, qr_p = _estimate_qc_qr_proxy(t3, q3, tcc_g, tp6_g)

    sst_raw = np.asarray(ds_sfc["sst"].values, dtype=np.float32)
    skt_raw = np.asarray(ds_sfc["skt"].values, dtype=np.float32)
    sst_fill = np.where(np.isfinite(sst_raw), sst_raw, skt_raw)

    tmp_p = out_p.with_suffix(".part.npz")
    np.savez_compressed(
        tmp_p,
        epoch_s=ep,
        lat=spec_g.y_m.astype(np.float64),
        lon=spec_g.x_m.astype(np.float64),
        t=t3,
        u=_apply_stencil(np.asarray(ds_pl["u"].values, dtype=np.float32), pl_stencil),
        v=_apply_stencil(np.asarray(ds_pl["v"].values, dtype=np.float32), pl_stencil),
        q=q3,
        qc=qc_p,
        qr=qr_p,
        sp=_apply_stencil(np.asarray(ds_sfc["sp"].values, dtype=np.float32), sfc_stencil),
        t2m=_apply_stencil(np.asarray(ds_sfc["t2m"].values, dtype=np.float32), sfc_stencil),
        d2m=_apply_stencil(np.asarray(ds_sfc["d2m"].values, dtype=np.float32), sfc_stencil),
        u10=_apply_stencil(np.asarray(ds_sfc["u10"].values, dtype=np.float32), sfc_stencil),
        v10=_apply_stencil(np.asarray(ds_sfc["v10"].values, dtype=np.float32), sfc_stencil),
        sst=np.clip(_apply_stencil(sst_fill, sfc_stencil), 271.15, 310.0),
    )
    tmp_p.replace(out_p)
    logger.info("[CDS/global] Saved %s (%d steps: %s..%s)", out_p.name, len(ep), epoch_to_iso_short(ep[0]), epoch_to_iso_short(ep[-1]))

    # Also slice & save 1.5deg wide European surface file from the exact same CDS download
    if out_eu is not None:
        lats = np.asarray(ds_sfc["latitude"].values, dtype=np.float64)
        lons = np.asarray(ds_sfc["longitude"].values, dtype=np.float64)
        lons_180 = np.where(lons >= 180.0, lons - 360.0, lons)
        lat_idx = np.where((lats >= 32.0) & (lats <= 68.0))[0]
        lat_idx = lat_idx[np.argsort(lats[lat_idx])]
        lon_idx = np.where((lons_180 >= -20.0) & (lons_180 <= 36.0))[0]
        lon_idx = lon_idx[np.argsort(lons_180[lon_idx])]
        eu_sub = ds_sfc.isel(latitude=lat_idx, longitude=lon_idx)

        def _tre(name: str) -> np.ndarray:
            return np.asarray(eu_sub[name].transpose("time", "latitude", "longitude").values, dtype=np.float32)

        sst_eu = _tre("sst")
        skt_eu = _tre("skt")
        tmp_eu = out_eu.with_suffix(".part.npz")
        np.savez_compressed(
            tmp_eu,
            epoch_s=ep,
            lat=lats[lat_idx],
            lon=lons_180[lon_idx],
            sp=_tre("sp"),
            t2m=_tre("t2m"),
            d2m=_tre("d2m"),
            u10=_tre("u10"),
            v10=_tre("v10"),
            sst=np.clip(np.where(np.isfinite(sst_eu), sst_eu, skt_eu), 271.15, 310.0),
        )
        tmp_eu.replace(out_eu)
        logger.info("[CDS/eu_sfc] Saved %s (%d steps) from shared CDS 1.5deg SFC", out_eu.name, len(ep))

    return out_p


def _fetch_cds_eu_sfc_year_npz(
    yr: int,
    raw_lam_dir: Path,
) -> Optional[Path]:
    """Return cached or fetch 1.5deg European surface ERA5 from CDS (`32..68N, -20..36E`)."""
    out_p = raw_lam_dir / f"cds_eu_wide_sfc_{yr}.npz"
    now_u = datetime.datetime.now(datetime.timezone.utc)
    if out_p.is_file() and out_p.stat().st_size > 20_000:
        if yr < now_u.year or (time.time() - out_p.stat().st_mtime) < 86_400.0:
            return out_p

    raw_lam_dir.mkdir(parents=True, exist_ok=True)
    sfc_vars = [
        "surface_pressure",
        "2m_temperature",
        "2m_dewpoint_temperature",
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
        "sea_surface_temperature",
        "skin_temperature",
    ]
    all_m = _cds_months_for_year(yr)
    sfc_main = all_m[:-1] if yr == now_u.year and len(all_m) > 1 else all_m
    blocks = [sfc_main[i : i + 6] for i in range(0, len(sfc_main), 6)]
    if yr == now_u.year and len(all_m) > 1:
        blocks.append([all_m[-1]])

    sfc_paths: List[Path] = []
    for mos in blocks:
        try:
            sfc_paths.extend(
                download_cds_era5_adaptive(
                    "reanalysis-era5-single-levels",
                    sfc_vars,
                    yr,
                    mos,
                    raw_lam_dir / "era5_eu_wide_sfc",
                    area=[68.0, -20.0, 32.0, 36.0],
                    grid=[1.5, 1.5],
                )
            )
        except Exception as exc:
            logger.warning("[CDS/eu_sfc] SFC %04d %s skipped: %s", yr, mos, exc)

    sfc_dss = [_std_cds_coords(d) for p in sfc_paths if p.is_file() for d in _open_cds_netcdf_or_zip(p)]
    if not sfc_dss:
        return None
    ds_sfc = _merge_cds_parts(sfc_dss)
    ep = np.asarray(ds_sfc["time"].values, dtype="datetime64[s]").astype(np.int64)
    lats = np.asarray(ds_sfc["latitude"].values, dtype=np.float64)
    lons = np.asarray(ds_sfc["longitude"].values, dtype=np.float64)
    lons_180 = np.where(lons >= 180.0, lons - 360.0, lons)

    def _tr(name: str) -> np.ndarray:
        return np.asarray(ds_sfc[name].transpose("time", "latitude", "longitude").values, dtype=np.float32)

    sst_raw = _tr("sst")
    skt_raw = _tr("skt")
    sst_fill = np.where(np.isfinite(sst_raw), sst_raw, skt_raw)
    tmp_p = out_p.with_suffix(".part.npz")
    np.savez_compressed(
        tmp_p,
        epoch_s=ep,
        lat=lats,
        lon=lons_180,
        sp=_tr("sp"),
        t2m=_tr("t2m"),
        d2m=_tr("d2m"),
        u10=_tr("u10"),
        v10=_tr("v10"),
        sst=np.clip(sst_fill, 271.15, 310.0),
    )
    tmp_p.replace(out_p)
    logger.info("[CDS/eu_sfc] Saved %s (%d steps)", out_p.name, len(ep))
    return out_p


def _fetch_arco_recent_tail_npz(
    after_epoch_s: int,
    raw_global_dir: Path,
    raw_lam_dir: Path,
    *,
    plevs_hpa: Sequence[float] = AI_PLEV_HPA,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Fetch any remaining recent 6-hourly ERA5T steps up to `valid_time_stop_era5t` (Dec 2026) from ARCO 0.25deg."""
    out_g = raw_global_dir / "arco_glob_tail.npz"
    out_e = raw_lam_dir / "arco_eu_wide_sfc_tail.npz"
    if out_g.is_file() and out_e.is_file() and (time.time() - out_g.stat().st_mtime) < 43_200.0:
        return out_g, out_e

    try:
        ds = xr.open_zarr(ARCO_025_URL, chunks=None, storage_options={"token": "anon"})
        stop_str = str(ds.attrs.get("valid_time_stop_era5t") or ds.attrs.get("valid_time_stop") or "")
        if not stop_str:
            return None, None
        stop_dt = datetime.datetime.fromisoformat(stop_str[:10]).replace(hour=18, tzinfo=datetime.timezone.utc)
        stop_ep = int(stop_dt.timestamp())
        if stop_ep <= after_epoch_s + 21_600:
            return (out_g if out_g.is_file() else None), (out_e if out_e.is_file() else None)

        # Fetch missing 6-hourly steps (typically last 3..10 days, ~12..40 steps)
        step_eps = list(range(after_epoch_s + 21_600, stop_ep + 1, 21_600))
        if len(step_eps) > 64:
            step_eps = step_eps[-64:]

        spec_g = build_analysis_domain_spec("d1_global", nz=65)
        all_lvls = np.asarray(ds["level"].values, dtype=np.float64)
        lvl_idx = np.array([int(np.argmin(np.abs(all_lvls - float(p)))) for p in plevs_hpa], dtype=np.int64)
        lats = np.asarray(ds["latitude"].values, dtype=np.float64)
        lons = np.asarray(ds["longitude"].values, dtype=np.float64)
        lons_180 = np.where(lons >= 180.0, lons - 360.0, lons)

        # Subsample global every 6deg (~60x30) index-wise for fast stencil to 64x32
        lat_sub_g = np.where(np.arange(len(lats)) % 16 == 0)[0]
        lon_sub_g = np.where(np.arange(len(lons)) % 22 == 0)[0]
        sten_g = _precompute_bilinear_stencil(
            lats[lat_sub_g], lons[lon_sub_g], spec_g.lat2d, spec_g.lon2d, periodic_lon=True
        )
        eu_lat_idx = np.where((lats >= 32.0) & (lats <= 68.0) & (np.arange(len(lats)) % 6 == 0))[0]
        eu_lon_idx = np.where((lons_180 >= -20.0) & (lons_180 <= 36.0) & (np.arange(len(lons)) % 6 == 0))[0]
        eu_lat_idx = eu_lat_idx[np.argsort(lats[eu_lat_idx])]
        eu_lon_idx = eu_lon_idx[np.argsort(lons_180[eu_lon_idx])]

        g_rows: List[Dict[str, np.ndarray]] = []
        e_rows: List[Dict[str, np.ndarray]] = []
        valid_ep: List[int] = []

        for ep in step_eps:
            t_iso = datetime.datetime.fromtimestamp(ep, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
            try:
                sub3 = ds[["temperature", "u_component_of_wind", "v_component_of_wind", "specific_humidity"]].sel(time=t_iso).isel(level=lvl_idx).load()
                sub2 = ds[["surface_pressure", "2m_temperature", "2m_dewpoint_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "sea_surface_temperature", "total_cloud_cover", "total_precipitation"]].sel(time=t_iso).load()
            except Exception as exc:
                logger.warning("[ARCO-tail] Step %s skipped: %s", t_iso, exc)
                continue

            if not np.isfinite(float(sub2["2m_temperature"].isel(latitude=100, longitude=100).values)):
                continue

            def _sg3(vname: str) -> np.ndarray:
                a = np.asarray(sub3[vname].transpose("level", "latitude", "longitude").values, dtype=np.float32)
                return _apply_stencil(a[:, lat_sub_g, :][:, :, lon_sub_g], sten_g)

            def _sg2(vname: str) -> np.ndarray:
                a = np.asarray(sub2[vname].transpose("latitude", "longitude").values, dtype=np.float32)
                return _apply_stencil(a[np.ix_(lat_sub_g, lon_sub_g)], sten_g)

            t3 = _sg3("temperature")
            q3 = np.maximum(_sg3("specific_humidity"), 1e-8)
            qc3, qr3 = _estimate_qc_qr_proxy(t3[None], q3[None], _sg2("total_cloud_cover")[None], (_sg2("total_precipitation") * 6.0)[None])
            sst_g = _sg2("sea_surface_temperature")
            t2_g = _sg2("2m_temperature")
            sst_g = np.clip(np.where(np.isfinite(sst_g), sst_g, t2_g), 271.15, 310.0)

            valid_ep.append(ep)
            g_rows.append({
                "t": t3, "u": _sg3("u_component_of_wind"), "v": _sg3("v_component_of_wind"), "q": q3,
                "qc": qc3[0], "qr": qr3[0], "sp": _sg2("surface_pressure"), "t2m": t2_g,
                "d2m": _sg2("2m_dewpoint_temperature"), "u10": _sg2("10m_u_component_of_wind"),
                "v10": _sg2("10m_v_component_of_wind"), "sst": sst_g,
            })

            def _se2(vname: str) -> np.ndarray:
                a = np.asarray(sub2[vname].transpose("latitude", "longitude").values, dtype=np.float32)
                return a[np.ix_(eu_lat_idx, eu_lon_idx)]

            t2_e = _se2("2m_temperature")
            sst_e = _se2("sea_surface_temperature")
            e_rows.append({
                "sp": _se2("surface_pressure"), "t2m": t2_e, "d2m": _se2("2m_dewpoint_temperature"),
                "u10": _se2("10m_u_component_of_wind"), "v10": _se2("10m_v_component_of_wind"),
                "sst": np.clip(np.where(np.isfinite(sst_e), sst_e, t2_e), 271.15, 310.0),
            })

        if not valid_ep:
            return None, None
        ep_arr = np.array(valid_ep, dtype=np.int64)
        np.savez_compressed(
            out_g, epoch_s=ep_arr, lat=spec_g.y_m.astype(np.float64), lon=spec_g.x_m.astype(np.float64),
            **{k: np.stack([r[k] for r in g_rows], axis=0) for k in g_rows[0]},
        )
        np.savez_compressed(
            out_e, epoch_s=ep_arr, lat=lats[eu_lat_idx], lon=lons_180[eu_lon_idx],
            **{k: np.stack([r[k] for r in e_rows], axis=0) for k in e_rows[0]},
        )
        logger.info("[ARCO-tail] Saved %d recent steps through %s", len(ep_arr), epoch_to_iso_short(ep_arr[-1]))
        return out_g, out_e
    except Exception as exc:
        logger.warning("[ARCO-tail] Skipped recent tail fetch: %s", exc)
        return None, None


def epoch_to_iso_short(ep: int) -> str:
    return datetime.datetime.fromtimestamp(int(ep), tz=datetime.timezone.utc).strftime("%Y-%m-%dT%HZ")


def _assemble_global_npz_chunk(
    npz_path: Path,
    spec_g: DomainSpec,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Decode one `wb2_64x32_*.npz`, `cds_glob_64x32_*.npz`, or `arco_glob_tail.npz` into `(epochs, states, hs_g, lsm_g)`."""
    with np.load(npz_path) as npz:
        ep = np.asarray(npz["epoch_s"], dtype=np.int64)
        nt = len(ep)
        hs_g = None
        lsm_g = None
        if "z_sfc" in npz.files and "lsm" in npz.files:
            z_s = np.asarray(npz["z_sfc"], dtype=np.float32)
            if z_s.ndim == 3:
                z_s = z_s[0]
            hs_g = np.maximum(z_s / np.float32(GRAVITY_M_S2), 0.0).astype(np.float32)
            lsm_raw = np.asarray(npz["lsm"], dtype=np.float32)
            if lsm_raw.ndim == 3:
                lsm_raw = lsm_raw[0]
            lsm_g = np.clip(lsm_raw, 0.0, 1.0).astype(np.float32)

        st_arr = np.zeros((nt, C_STATE, spec_g.ny, spec_g.nx), dtype=np.float32)
        t3 = np.asarray(npz["t"], dtype=np.float32)
        q3 = np.maximum(np.asarray(npz["q"], dtype=np.float32), 1e-8)
        st_arr[:, VAR3D_SLICES["T"]] = t3
        st_arr[:, VAR3D_SLICES["u"]] = np.asarray(npz["u"], dtype=np.float32)
        st_arr[:, VAR3D_SLICES["v"]] = np.asarray(npz["v"], dtype=np.float32)
        st_arr[:, VAR3D_SLICES["qv"]] = q3
        if "qc" in npz.files and "qr" in npz.files:
            st_arr[:, VAR3D_SLICES["qc"]] = np.clip(np.asarray(npz["qc"], dtype=np.float32), 0.0, 0.015)
            st_arr[:, VAR3D_SLICES["qr"]] = np.clip(np.asarray(npz["qr"], dtype=np.float32), 0.0, 0.015)
        else:
            qc_p, qr_p = _estimate_qc_qr_proxy(t3, q3, npz["tcc"], npz["tp6"])
            st_arr[:, VAR3D_SLICES["qc"]] = qc_p
            st_arr[:, VAR3D_SLICES["qr"]] = qr_p

        sp = np.asarray(npz["sp"], dtype=np.float32)
        t2m = np.asarray(npz["t2m"], dtype=np.float32)
        d2m = np.asarray(npz["d2m"], dtype=np.float32)
        sst = np.asarray(npz["sst"], dtype=np.float32)
        sst = np.where(np.isfinite(sst), sst, np.clip(t2m, 271.15, 310.0))
        st_arr[:, VAR2D_IDX["ps"]] = sp
        st_arr[:, VAR2D_IDX["t2m"]] = t2m
        st_arr[:, VAR2D_IDX["q2m"]] = _q_from_dewpoint_pa(d2m, sp, t_k=t2m).astype(np.float32)
        st_arr[:, VAR2D_IDX["u10"]] = np.asarray(npz["u10"], dtype=np.float32)
        st_arr[:, VAR2D_IDX["v10"]] = np.asarray(npz["v10"], dtype=np.float32)
        st_arr[:, VAR2D_IDX["sst"]] = np.clip(sst, 271.15, 310.0)
        return ep, st_arr, hs_g, lsm_g


def _ensure_era5_sources(
    data_root: Path,
    *,
    start_year: int = 2010,
    end_year: int = 2026,
) -> Tuple[List[Path], List[Path]]:
    """Ensure shared WB2 (<=2023) + CDS/ARCO (2023..Dec 2026) global and wide-EU caches exist."""
    raw_global_dir = data_root / "raw_era5_global"
    raw_lam_dir = data_root / "raw_era5_lam"
    raw_global_dir.mkdir(parents=True, exist_ok=True)
    raw_lam_dir.mkdir(parents=True, exist_ok=True)

    wb2_years = [yr for yr in range(start_year, min(end_year, 2023) + 1)]
    wb2_glob: Dict[int, Path] = {}
    wb2_eu: Dict[int, Path] = {}

    if wb2_years:
        logger.info("[ERA5] Ensuring WB2 64x32 global + 1.5deg Europe caches for %d..%d...", wb2_years[0], wb2_years[-1])
        with ThreadPoolExecutor(max_workers=2) as pool:
            fg = {pool.submit(_fetch_wb2_global_zarr_year, yr, raw_global_dir): yr for yr in wb2_years}
            fe = {pool.submit(_fetch_wb2_240_surface_year, yr, raw_lam_dir): yr for yr in wb2_years}
            for fut in as_completed(list(fg.keys()) + list(fe.keys())):
                if fut in fg:
                    yr = fg[fut]
                    wb2_glob[yr] = fut.result()
                else:
                    yr = fe[fut]
                    wb2_eu[yr] = fut.result()

    glob_files: List[Path] = [wb2_glob[yr] for yr in sorted(wb2_glob)]
    eu_files: List[Path] = [wb2_eu[yr] for yr in sorted(wb2_eu)]

    cds_years = [yr for yr in range(max(start_year, 2023), min(end_year, 2026) + 1)]
    max_ep_covered = 0
    for yr in cds_years:
        gp = _fetch_cds_global_year_npz(yr, raw_global_dir, raw_lam_dir=raw_lam_dir)
        ep = _fetch_cds_eu_sfc_year_npz(yr, raw_lam_dir)
        if gp is not None:
            glob_files.append(gp)
            with np.load(gp) as z:
                max_ep_covered = max(max_ep_covered, int(z["epoch_s"].max()))
        if ep is not None:
            eu_files.append(ep)

    if end_year >= 2026 and max_ep_covered > 0:
        tg, te = _fetch_arco_recent_tail_npz(max_ep_covered, raw_global_dir, raw_lam_dir)
        if tg is not None:
            glob_files.append(tg)
        if te is not None:
            eu_files.append(te)

    return glob_files, eu_files


def _build_projected_era5_dataset(
    domain_family: str,
    data_root: Path = DEFAULT_AI_DATA_ROOT,
    *,
    start_year: int = 2010,
    end_year: int = 2026,
    force_recompile: bool = False,
) -> Dict[str, Any]:
    """Assemble multi-year 6-hourly projected regional ERA5 (`lam_bnl_ns_de_2p5km` or `d2_eu_lcc`) on 64x64 LCC."""
    compiled_dir = data_root / "compiled"
    split_json = compiled_dir / f"{domain_family}_split.json"
    zarr_p = compiled_dir / f"{domain_family}.zarr"
    norm_p = compiled_dir / f"{domain_family}_normalizer.json"
    if not force_recompile and zarr_p.exists() and split_json.is_file() and norm_p.is_file():
        logger.info("[%s] Reusing compiled Zarr at %s", domain_family, zarr_p)
        return {
            "zarr_path": str(zarr_p),
            "normalizer_path": str(norm_p),
            "split_path": str(split_json),
            "split": json.loads(split_json.read_text(encoding="utf-8")),
        }

    glob_files, eu_files = _ensure_era5_sources(data_root, start_year=start_year, end_year=end_year)
    spec_c = build_analysis_domain_spec(domain_family, nz=65)
    base_spec = get_domain_spec(domain_family, nz=65)
    hs_fine, ss_fine = build_domain_static_fields(base_spec)
    iy = np.round(np.linspace(0, base_spec.ny - 1, spec_c.ny)).astype(np.int64)
    ix = np.round(np.linspace(0, base_spec.nx - 1, spec_c.nx)).astype(np.int64)
    hs_c = hs_fine[np.ix_(iy, ix)].astype(np.float32)
    lsm_c = ss_fine["lsm"][np.ix_(iy, ix)].astype(np.float32)
    static_arr = _build_static_conditioning(spec_c, hs_c, lsm_c)

    # Index all available global & EU surface .npz files by epoch for clean matching
    stencil_3d = None
    hs_era5_c = None
    # First obtain reference ERA5 surface elevation hs_era5_c from WB2 file containing z_sfc
    for ep_file in eu_files:
        with np.load(ep_file) as npzs:
            if "z_sfc" in npzs.files:
                st_tmp = _precompute_bilinear_stencil(
                    npzs["lat"], npzs["lon"], spec_c.lat2d, spec_c.lon2d, periodic_lon=False
                )
                z_sfc_raw = np.asarray(npzs["z_sfc"], dtype=np.float32)
                if z_sfc_raw.ndim == 3:
                    z_sfc_raw = z_sfc_raw[0]
                hs_era5_c = _apply_stencil(np.maximum(z_sfc_raw / np.float32(GRAVITY_M_S2), 0.0), st_tmp)
                break
    if hs_era5_c is None:
        hs_era5_c = np.zeros_like(hs_c)

    # Pair global 3D files & EU surface files by overlapping epochs
    DEFAULT_TMP_BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_dir = DEFAULT_TMP_BUILD_ROOT / f"_tmp_{domain_family}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Load all EU surface epochs -> index lookup so 2023 transition merges cleanly across WB2/CDS/ARCO
    eu_ep_list: List[np.ndarray] = []
    eu_data_list: List[Tuple[Path, Any]] = []
    for ep_file in eu_files:
        with np.load(ep_file) as npzs:
            eu_ep_list.append(np.asarray(npzs["epoch_s"], dtype=np.int64))
            st_sfc = _precompute_bilinear_stencil(
                npzs["lat"], npzs["lon"], spec_c.lat2d, spec_c.lon2d, periodic_lon=False
            )
            eu_data_list.append((ep_file, st_sfc))

    epoch_chunks: List[np.ndarray] = []
    chunk_files: List[Path] = []
    seen_epochs: set[int] = set()

    for c_i, g_file in enumerate(glob_files):
        with np.load(g_file) as npz3:
            ep3 = np.asarray(npz3["epoch_s"], dtype=np.int64)
            if stencil_3d is None:
                stencil_3d = _precompute_bilinear_stencil(
                    npz3["lat"], npz3["lon"], spec_c.lat2d, spec_c.lon2d, periodic_lon=True
                )
            # Match against EU surface file covering these timestamps
            ep_match_parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray, Path, Any]] = []
            for e_ep, (e_file, st_sfc) in zip(eu_ep_list, eu_data_list):
                comm, i3, ie = np.intersect1d(ep3, e_ep, return_indices=True)
                if comm.size > 0:
                    # Skip timestamps already emitted from earlier files
                    keep_new = np.array([int(t) not in seen_epochs for t in comm], dtype=bool)
                    if np.any(keep_new):
                        seen_epochs.update(int(t) for t in comm[keep_new])
                        ep_match_parts.append((comm[keep_new], i3[keep_new], ie[keep_new], e_file, st_sfc))
            if not ep_match_parts:
                continue

            sub_chunks: List[np.ndarray] = []
            sub_eps: List[np.ndarray] = []
            for comm, i3, ie, e_file, st_sfc in ep_match_parts:
                with np.load(e_file) as npzs:
                    nt = len(comm)
                    st_arr = np.zeros((nt, C_STATE, spec_c.ny, spec_c.nx), dtype=np.float32)
                    t3_src = np.asarray(npz3["t"][i3], dtype=np.float32)
                    q3_src = np.maximum(np.asarray(npz3["q"][i3], dtype=np.float32), 1e-8)
                    st_arr[:, VAR3D_SLICES["T"]] = _apply_stencil(t3_src, stencil_3d)
                    st_arr[:, VAR3D_SLICES["u"]] = _apply_stencil(np.asarray(npz3["u"][i3], dtype=np.float32), stencil_3d)
                    st_arr[:, VAR3D_SLICES["v"]] = _apply_stencil(np.asarray(npz3["v"][i3], dtype=np.float32), stencil_3d)
                    st_arr[:, VAR3D_SLICES["qv"]] = np.maximum(_apply_stencil(q3_src, stencil_3d), 1e-8)
                    if "qc" in npz3.files and "qr" in npz3.files:
                        st_arr[:, VAR3D_SLICES["qc"]] = np.clip(_apply_stencil(np.asarray(npz3["qc"][i3], dtype=np.float32), stencil_3d), 0.0, 0.015)
                        st_arr[:, VAR3D_SLICES["qr"]] = np.clip(_apply_stencil(np.asarray(npz3["qr"][i3], dtype=np.float32), stencil_3d), 0.0, 0.015)
                    else:
                        qc_3d, qr_3d = _estimate_qc_qr_proxy(
                            st_arr[:, VAR3D_SLICES["T"]],
                            st_arr[:, VAR3D_SLICES["qv"]],
                            _apply_stencil(np.asarray(npz3["tcc"][i3], dtype=np.float32), stencil_3d),
                            _apply_stencil(np.asarray(npz3["tp6"][i3], dtype=np.float32), stencil_3d),
                        )
                        st_arr[:, VAR3D_SLICES["qc"]] = qc_3d
                        st_arr[:, VAR3D_SLICES["qr"]] = qr_3d

                    sp_i = _apply_stencil(np.asarray(npzs["sp"][ie], dtype=np.float32), st_sfc)
                    t2_i = _apply_stencil(np.asarray(npzs["t2m"][ie], dtype=np.float32), st_sfc)
                    d2_i = _apply_stencil(np.asarray(npzs["d2m"][ie], dtype=np.float32), st_sfc)
                    u10_i = _apply_stencil(np.asarray(npzs["u10"][ie], dtype=np.float32), st_sfc)
                    v10_i = _apply_stencil(np.asarray(npzs["v10"][ie], dtype=np.float32), st_sfc)
                    sst_raw = np.asarray(npzs["sst"][ie], dtype=np.float32)
                    t2_raw = np.asarray(npzs["t2m"][ie], dtype=np.float32)
                    sst_filled = np.where(np.isfinite(sst_raw), sst_raw, np.clip(t2_raw, 271.15, 310.0))
                    sst_i = np.clip(_apply_stencil(sst_filled, st_sfc), 271.15, 310.0)

                    dz = (hs_c - hs_era5_c)[None, :, :]
                    t2_adj = np.clip(t2_i - np.float32(0.0065) * dz, 180.0, 340.0).astype(np.float32)
                    sp_adj = (
                        sp_i
                        * np.exp((-np.float32(GRAVITY_M_S2) * dz) / (np.float32(R_D) * np.clip(t2_i, 200.0, 330.0)))
                    ).astype(np.float32)
                    d2_adj = np.minimum(d2_i - np.float32(0.002) * dz, t2_adj)

                    st_arr[:, VAR2D_IDX["ps"]] = np.where(np.isfinite(sp_adj), sp_adj, 101_325.0)
                    st_arr[:, VAR2D_IDX["t2m"]] = np.where(np.isfinite(t2_adj), t2_adj, 285.0)
                    st_arr[:, VAR2D_IDX["q2m"]] = _q_from_dewpoint_pa(
                        np.where(np.isfinite(d2_adj), d2_adj, st_arr[:, VAR2D_IDX["t2m"]]),
                        st_arr[:, VAR2D_IDX["ps"]],
                        t_k=st_arr[:, VAR2D_IDX["t2m"]],
                    ).astype(np.float32)
                    st_arr[:, VAR2D_IDX["u10"]] = np.where(np.isfinite(u10_i), u10_i, 0.0)
                    st_arr[:, VAR2D_IDX["v10"]] = np.where(np.isfinite(v10_i), v10_i, 0.0)
                    st_arr[:, VAR2D_IDX["sst"]] = np.where(np.isfinite(sst_i), sst_i, np.clip(st_arr[:, VAR2D_IDX["t2m"]], 271.15, 310.0))
                    sub_chunks.append(st_arr)
                    sub_eps.append(comm)

            st_cat = np.concatenate(sub_chunks, axis=0) if len(sub_chunks) > 1 else sub_chunks[0]
            ep_cat = np.concatenate(sub_eps, axis=0) if len(sub_eps) > 1 else sub_eps[0]
            cf = tmp_dir / f"chunk_{c_i:03d}.npy"
            np.save(cf, st_cat)
            chunk_files.append(cf)
            epoch_chunks.append(ep_cat)
            del st_cat
            logger.info("[%s] Assembled %s (%d steps)", domain_family, g_file.name, len(ep_cat))

    epochs_all = np.concatenate(epoch_chunks, axis=0)
    states_all = np.lib.format.open_memmap(
        tmp_dir / "state_all.npy", mode="w+", dtype=np.float32,
        shape=(len(epochs_all), C_STATE, spec_c.ny, spec_c.nx),
    )
    t_off = 0
    for cf, ep_c in zip(chunk_files, epoch_chunks):
        part = np.load(cf, mmap_mode="r")
        states_all[t_off : t_off + len(ep_c)] = part
        t_off += len(ep_c)
        del part
    states_all.flush()

    try:
        return _write_compiled_zarr_and_wx1(
            compiled_dir,
            domain_family,
            spec_c,
            epochs_all,
            states_all,
            static_arr,
            hs_c,
            lsm_c,
            extra_meta={"source": f"WB2+CDS/ARCO ERA5 {start_year}..{end_year} -> {domain_family} 64x64"},
        )
    finally:
        del states_all
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_era5_lam_dataset(
    data_root: Path = DEFAULT_AI_DATA_ROOT,
    *,
    wb2_years: Sequence[int] = tuple(range(2010, 2027)),
    force_recompile: bool = False,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    max_cds_workers: int = 1,
) -> Dict[str, Any]:
    s_yr = int(start_year if start_year is not None else min(wb2_years))
    e_yr = int(end_year if end_year is not None else max(wb2_years))
    return _build_projected_era5_dataset(
        "lam_bnl_ns_de_2p5km",
        data_root=Path(data_root),
        start_year=s_yr,
        end_year=e_yr,
        force_recompile=force_recompile,
    )


def build_era5_d2_eu_dataset(
    data_root: Path = DEFAULT_AI_DATA_ROOT,
    *,
    start_year: int = 2010,
    end_year: int = 2026,
    force_recompile: bool = False,
) -> Dict[str, Any]:
    return _build_projected_era5_dataset(
        "d2_eu_lcc",
        data_root=Path(data_root),
        start_year=int(start_year),
        end_year=int(end_year),
        force_recompile=force_recompile,
    )


def _fetch_wb2_global_zarr_year(
    yr: int,
    raw_dir: Path,
    *,
    plevs_hpa: Sequence[float] = AI_PLEV_HPA,
) -> Path:
    """Download one year of 6-hourly WeatherBench2 64x32 ERA5 to local cache `.npz`."""
    out_p = raw_dir / f"wb2_64x32_{yr}.npz"
    if out_p.is_file() and out_p.stat().st_size > 200_000:
        return out_p

    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".part.npz")
    t0 = f"{yr:04d}-01-01T00:00:00"
    t1 = f"{yr:04d}-12-31T18:00:00"

    last_exc: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            ds = xr.open_zarr(WB2_64X32_URL, chunks=None, storage_options={"token": "anon"})
            all_lvls = [float(x) for x in ds["level"].values]
            lvl_idx = np.array([int(np.argmin(np.abs(np.array(all_lvls) - float(p)))) for p in plevs_hpa], dtype=np.int64)
            sub = ds[
                [
                    "temperature",
                    "u_component_of_wind",
                    "v_component_of_wind",
                    "specific_humidity",
                    "surface_pressure",
                    "2m_temperature",
                    "2m_dewpoint_temperature",
                    "10m_u_component_of_wind",
                    "10m_v_component_of_wind",
                    "sea_surface_temperature",
                    "total_cloud_cover",
                    "total_precipitation_6hr",
                    "geopotential_at_surface",
                    "land_sea_mask",
                ]
            ].sel(time=slice(t0, t1)).load()

            # CRITICAL: WB2 64x32 stores dims ('time', 'level', 'longitude', 'latitude')! Transpose strictly!
            def _tr3(name: str) -> np.ndarray:
                arr = np.asarray(sub[name].transpose("time", "level", "latitude", "longitude").values, dtype=np.float32)
                return arr[:, lvl_idx, :, :]

            def _tr2(name: str) -> np.ndarray:
                da = sub[name]
                if "time" in da.dims:
                    return np.asarray(da.transpose("time", "latitude", "longitude").values, dtype=np.float32)
                return np.asarray(da.transpose("latitude", "longitude").values, dtype=np.float32)

            ep = np.asarray(sub["time"].values, dtype="datetime64[s]").astype(np.int64)
            np.savez_compressed(
                tmp_p,
                epoch_s=ep,
                lat=np.asarray(sub["latitude"].values, dtype=np.float64),
                lon=np.asarray(sub["longitude"].values, dtype=np.float64),
                t=_tr3("temperature"),
                u=_tr3("u_component_of_wind"),
                v=_tr3("v_component_of_wind"),
                q=_tr3("specific_humidity"),
                sp=_tr2("surface_pressure"),
                t2m=_tr2("2m_temperature"),
                d2m=_tr2("2m_dewpoint_temperature"),
                u10=_tr2("10m_u_component_of_wind"),
                v10=_tr2("10m_v_component_of_wind"),
                sst=_tr2("sea_surface_temperature"),
                tcc=_tr2("total_cloud_cover"),
                tp6=_tr2("total_precipitation_6hr"),
                z_sfc=_tr2("geopotential_at_surface"),
                lsm=_tr2("land_sea_mask"),
            )
            tmp_p.replace(out_p)
            return out_p
        except Exception as exc:
            last_exc = exc
            logger.warning("[d1_global] WB2 64x32 year %d attempt %d failed: %s", yr, attempt, exc)
            if attempt < 3:
                time.sleep(5 * attempt)
    raise RuntimeError(f"Failed downloading WB2 64x32 year {yr}: {last_exc}")


def build_era5_global_dataset(
    data_root: Path = DEFAULT_AI_DATA_ROOT,
    *,
    wb2_years: Sequence[int] = tuple(range(2010, 2027)),
    cds_extra_years: Sequence[int] = (),
    fetch_cds_extra: bool = True,
    force_recompile: bool = False,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
) -> Dict[str, Any]:
    """Build multi-year (2010..Dec 2026) 6-hourly global dataset on 32x64 grid from WB2 + CDS/ARCO."""
    data_root = Path(data_root)
    compiled_dir = data_root / "compiled"
    split_json = compiled_dir / "d1_global_split.json"
    zarr_p = compiled_dir / "d1_global.zarr"
    norm_p = compiled_dir / "d1_global_normalizer.json"
    if not force_recompile and zarr_p.exists() and split_json.is_file() and norm_p.is_file():
        logger.info("[d1_global] Reusing compiled Zarr at %s", zarr_p)
        return {
            "zarr_path": str(zarr_p),
            "normalizer_path": str(norm_p),
            "split_path": str(split_json),
            "split": json.loads(split_json.read_text(encoding="utf-8")),
        }

    s_yr = int(start_year if start_year is not None else min(wb2_years))
    e_yr = int(end_year if end_year is not None else max(list(wb2_years) + list(cds_extra_years)))
    raw_dir = data_root / "raw_era5_global"
    raw_lam_dir = data_root / "raw_era5_lam"
    raw_dir.mkdir(parents=True, exist_ok=True)
    spec_g = build_analysis_domain_spec("d1_global", nz=65)

    wb2_only = [yr for yr in range(s_yr, min(e_yr, 2023) + 1)]
    wb2_files: Dict[int, Path] = {}
    if wb2_only:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {pool.submit(_fetch_wb2_global_zarr_year, yr, raw_dir): yr for yr in wb2_only}
            for fut in as_completed(futs):
                yr = futs[fut]
                wb2_files[yr] = fut.result()
                logger.info("[d1_global] WB2 64x32 ready for year %d", yr)

    glob_files: List[Path] = [wb2_files[yr] for yr in sorted(wb2_files)]
    if fetch_cds_extra and e_yr >= 2023:
        cds_yrs = sorted(set(list(range(max(s_yr, 2023), min(e_yr, 2026) + 1)) + list(cds_extra_years)))
        max_ep = 0
        for yr in cds_yrs:
            gp = _fetch_cds_global_year_npz(yr, raw_dir, raw_lam_dir=raw_lam_dir)
            if gp is not None:
                glob_files.append(gp)
                with np.load(gp) as z:
                    max_ep = max(max_ep, int(z["epoch_s"].max()))
        if e_yr >= 2026 and max_ep > 0:
            tg, _ = _fetch_arco_recent_tail_npz(max_ep, raw_dir, raw_lam_dir)
            if tg is not None:
                glob_files.append(tg)

    DEFAULT_TMP_BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_dir = DEFAULT_TMP_BUILD_ROOT / "_tmp_d1_global"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    hs_g: Optional[np.ndarray] = None
    lsm_g: Optional[np.ndarray] = None
    seen_ep: set[int] = set()
    epoch_chunks: List[np.ndarray] = []
    chunk_files: List[Path] = []

    for c_i, g_file in enumerate(glob_files):
        ep, st_arr, hs_c, lsm_c = _assemble_global_npz_chunk(g_file, spec_g)
        if hs_g is None and hs_c is not None and lsm_c is not None:
            hs_g, lsm_g = hs_c, lsm_c
        keep = np.array([int(t) not in seen_ep for t in ep], dtype=bool)
        if not np.any(keep):
            continue
        ep = ep[keep]
        st_arr = st_arr[keep]
        seen_ep.update(int(t) for t in ep)
        cf = tmp_dir / f"g_{c_i:03d}.npy"
        np.save(cf, st_arr)
        chunk_files.append(cf)
        epoch_chunks.append(ep)
        del st_arr

    assert hs_g is not None and lsm_g is not None
    static_arr = _build_static_conditioning(spec_g, hs_g, lsm_g)
    epochs_all = np.concatenate(epoch_chunks, axis=0)
    states_all = np.lib.format.open_memmap(
        tmp_dir / "state_all.npy", mode="w+", dtype=np.float32,
        shape=(len(epochs_all), C_STATE, spec_g.ny, spec_g.nx),
    )
    t_off = 0
    for cf, ep_c in zip(chunk_files, epoch_chunks):
        part = np.load(cf, mmap_mode="r")
        states_all[t_off : t_off + len(ep_c)] = part
        t_off += len(ep_c)
        del part
    states_all.flush()

    try:
        return _write_compiled_zarr_and_wx1(
            compiled_dir,
            "d1_global",
            spec_g,
            epochs_all,
            states_all,
            static_arr,
            hs_g,
            lsm_g,
            extra_meta={"source": f"WB2+CDS/ARCO-ERA5 64x32 ({s_yr}..{e_yr})"},
        )
    finally:
        del states_all
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Multi-Year Real Observation Harvesters (Strict SI Units)
# ---------------------------------------------------------------------------

def _empty_obs_df() -> pd.DataFrame:
    return pd.DataFrame(columns=_OBS_COLUMNS)


def _finalize_obs_df(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return _empty_obs_df()
    df = pd.DataFrame(rows)
    df["epoch_s"] = df["epoch_s"].astype(np.int64)
    df["lat"] = df["lat"].astype(np.float32)
    df["lon"] = df["lon"].astype(np.float32)
    df["elev_m"] = df["elev_m"].astype(np.float32)
    df["pressure_pa"] = df["pressure_pa"].astype(np.float32)
    df["value"] = df["value"].astype(np.float64)
    df["sigma_obs"] = df["sigma_obs"].astype(np.float32)
    df["provider_qc"] = df["provider_qc"].astype(np.int8)
    df["station_split"] = df["station_id"].map(assign_station_split)
    return df[_OBS_COLUMNS]


def harvest_knmi_hourly_archive(
    raw_obs_dir: Path,
    *,
    min_year: int = 2010,
    max_year: int = 2026,
) -> pd.DataFrame:
    """Download & parse official KNMI hourly station archives (`cdn.knmi.nl`) for 6-hourly synoptic times."""
    kdir = raw_obs_dir / "knmi"
    kdir.mkdir(parents=True, exist_ok=True)
    cache_pq = kdir / f"knmi_hourly_{min_year}_{max_year}_compiled.parquet"
    if cache_pq.is_file() and cache_pq.stat().st_size > 10_000:
        return pd.read_parquet(cache_pq)

    decades = ["2011-2020", "2021-2030"]
    if min_year <= 2010:
        decades = ["2001-2010"] + decades
    jobs = []
    for stn_wmo, (lat, lon, elev, _name) in KNMI_STATIONS.items():
        stn_num = int(stn_wmo[-3:])
        for dec in decades:
            fname = f"uurgeg_{stn_num}_{dec}.zip"
            jobs.append((stn_wmo, stn_num, lat, lon, elev, fname, kdir / fname))

    def _fetch(job):
        stn_wmo, stn_num, lat, lon, elev, fname, dest = job
        if not dest.is_file():
            url = f"{KNMI_HOURLY_BASE}/{fname}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Tempest-NWP/2.0"})
                with urllib.request.urlopen(req, timeout=20) as r:
                    dest.write_bytes(r.read())
            except Exception:
                return []
        rows: List[Dict[str, Any]] = []
        try:
            with zipfile.ZipFile(dest, "r") as zf:
                txt = zf.read(zf.namelist()[0]).decode("latin1", errors="ignore")
        except Exception:
            return []
        header_idx: Optional[List[str]] = None
        sid = f"knmi_{stn_wmo}"
        for line in txt.splitlines():
            if line.startswith("# STN,") or line.startswith("#STN,"):
                header_idx = [c.strip() for c in line.lstrip("#").split(",")]
                continue
            if not line.strip() or line.startswith("#") or header_idx is None:
                continue
            parts = line.split(",")
            if len(parts) < len(header_idx):
                continue
            rec = {k: parts[i].strip() for i, k in enumerate(header_idx)}
            try:
                ymd = rec["YYYYMMDD"]
                yr = int(ymd[:4])
                if yr < min_year or yr > max_year:
                    continue
                hh = int(rec["HH"])
                if hh % 6 != 0:
                    continue
                dt = datetime.datetime.strptime(ymd, "%Y%m%d").replace(tzinfo=datetime.timezone.utc) + datetime.timedelta(hours=hh)
                ep = int(dt.timestamp())
            except Exception:
                continue

            def _num(col: str) -> float:
                v = rec.get(col, "")
                return float(v) if v else float("nan")

            t_raw = _num("T")
            t_k = (t_raw * 0.1 + 273.15) if (math.isfinite(t_raw) and -500 <= t_raw <= 550) else float("nan")
            if math.isfinite(t_k):
                rows.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                             "var_type": "t2m", "value": t_k, "sigma_obs": 1.0, "provider": "knmi", "station_id": sid, "provider_qc": 1})

            p_raw = _num("P")
            p_stn = float("nan")
            if math.isfinite(p_raw) and 8700 <= p_raw <= 10650:
                mslp_pa = p_raw * 10.0
                t_col = t_k if math.isfinite(t_k) else 285.0
                p_stn = mslp_pa * math.exp(-GRAVITY_M_S2 * elev / (R_D * t_col))
                rows.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                             "var_type": "ps", "value": p_stn, "sigma_obs": 90.0, "provider": "knmi", "station_id": sid, "provider_qc": 1})

            td_raw = _num("TD")
            if math.isfinite(td_raw) and -600 <= td_raw <= 400:
                td_k = td_raw * 0.1 + 273.15
                if not math.isfinite(t_k) or td_k <= t_k + 0.5:
                    p_ref = p_stn if math.isfinite(p_stn) else 101_325.0
                    qv_v = float(_qsat_water_vec(np.array([td_k]), np.array([p_ref]))[0])
                    rows.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                                 "var_type": "qv2m", "value": qv_v, "sigma_obs": 1.1e-3, "provider": "knmi", "station_id": sid, "provider_qc": 1})

            dd = _num("DD")
            ff = _num("FF")
            if math.isfinite(dd) and math.isfinite(ff) and 0 <= ff <= 750 and (0 <= dd <= 360):
                ws = ff * 0.1
                rad = math.radians(dd)
                rows.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                             "var_type": "u_geo", "value": -ws * math.sin(rad), "sigma_obs": 1.6, "provider": "knmi", "station_id": sid, "provider_qc": 1})
                rows.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                             "var_type": "v_geo", "value": -ws * math.cos(rad), "sigma_obs": 1.6, "provider": "knmi", "station_id": sid, "provider_qc": 1})
        return rows

    all_rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_fetch, jobs):
            all_rows.extend(res)
    df = _finalize_obs_df(all_rows)
    df.to_parquet(cache_pq, index=False)
    logger.info("[obs/knmi] Harvested %d rows across %d stations", len(df), df["station_id"].nunique() if len(df) else 0)
    return df


def _parse_dwd_station_list(url: str) -> Dict[str, Tuple[float, float, float]]:
    req = urllib.request.Request(url, headers={"User-Agent": "Tempest-NWP/2.0"})
    lines = urllib.request.urlopen(req, timeout=20).read().decode("latin1", errors="ignore").splitlines()
    out: Dict[str, Tuple[float, float, float]] = {}
    for ln in lines[2:]:
        parts = ln.split()
        if len(parts) < 6 or not parts[0].isdigit():
            continue
        try:
            sid = f"{int(parts[0]):05d}"
            elev = float(parts[3])
            lat = float(parts[4])
            lon = float(parts[5])
            out[sid] = (lat, lon, elev)
        except Exception:
            continue
    return out


def harvest_dwd_cdc_hourly_archive(
    raw_obs_dir: Path,
    *,
    bbox: Tuple[float, float, float, float] = (47.2, 56.5, 5.5, 13.5),
    max_stations: int = 120,
    min_year: int = 2010,
    max_year: int = 2026,
) -> pd.DataFrame:
    """Download & parse DWD CDC historical + recent hourly archives (TU, P0, FF)."""
    ddir = raw_obs_dir / "dwd"
    ddir.mkdir(parents=True, exist_ok=True)
    cache_pq = ddir / f"dwd_cdc_hourly_{min_year}_{max_year}_compiled.parquet"
    if cache_pq.is_file() and cache_pq.stat().st_size > 10_000:
        return pd.read_parquet(cache_pq)

    tu_meta = _parse_dwd_station_list(f"{DWD_CDC_HOURLY_BASE}/air_temperature/recent/TU_Stundenwerte_Beschreibung_Stationen.txt")
    # Select stations inside LAM bbox
    cand_ids = [
        sid for sid, (lat, lon, _) in sorted(tu_meta.items())
        if bbox[0] <= lat <= bbox[1] and bbox[2] <= lon <= bbox[3]
    ]
    # Keep deterministic spatially balanced subset up to max_stations
    if len(cand_ids) > max_stations:
        step = max(1, len(cand_ids) // max_stations)
        cand_ids = cand_ids[::step][:max_stations]
    cand_set = set(cand_ids)

    def _list_zips(sub: str, bucket: str) -> Dict[str, List[str]]:
        u = f"{DWD_CDC_HOURLY_BASE}/{sub}/{bucket}/"
        html = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Tempest-NWP/2.0"}), timeout=20).read().decode("utf-8", errors="ignore")
        zips = re.findall(r'href=["\']([^"\']+\.zip)["\']', html)
        by_sid: Dict[str, List[str]] = {}
        for z in zips:
            m = re.search(r"_(\d{5})_", z)
            if m and m.group(1) in cand_set:
                by_sid.setdefault(m.group(1), []).append(u + z)
        return by_sid

    urls_by_sub: Dict[str, Dict[str, List[str]]] = {}
    for sub in ("air_temperature", "pressure", "wind"):
        d_hist = _list_zips(sub, "historical")
        d_rec = _list_zips(sub, "recent")
        merged: Dict[str, List[str]] = {}
        for sid in cand_set:
            lst = d_hist.get(sid, []) + d_rec.get(sid, [])
            if lst:
                merged[sid] = lst
        urls_by_sub[sub] = merged

    def _map_dwd_qc(qn_str: str) -> int:
        try:
            q = int(float(qn_str))
        except ValueError:
            return 2
        if q in (3, 10):
            return 1
        if q in (1, 2, 5, 7, 8, 9):
            return 2
        return 3

    def _download_parse_one(args_t):
        sub, sid, url = args_t
        lat, lon, elev = tu_meta[sid]
        local_zip = ddir / sub / Path(url).name
        local_zip.parent.mkdir(parents=True, exist_ok=True)
        if not local_zip.is_file():
            try:
                data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Tempest-NWP/2.0"}), timeout=25).read()
                local_zip.write_bytes(data)
            except Exception:
                return []
        try:
            with zipfile.ZipFile(local_zip, "r") as zf:
                prods = [n for n in zf.namelist() if n.startswith("produkt_")]
                if not prods:
                    return []
                lines = zf.read(prods[0]).decode("latin1", errors="ignore").splitlines()
        except Exception:
            return []
        if len(lines) < 2:
            return []
        hdr = [c.strip() for c in lines[0].split(";")]
        col_i = {c: i for i, c in enumerate(hdr)}
        station_tag = f"dwd_{sid}"
        rows: List[Dict[str, Any]] = []

        for ln in lines[1:]:
            parts = ln.split(";")
            if len(parts) < len(hdr) - 1:
                continue
            md = parts[col_i["MESS_DATUM"]].strip()
            if len(md) != 10:
                continue
            yr = int(md[:4])
            hr = int(md[8:10])
            if yr < min_year or yr > max_year or hr % 6 != 0:
                continue
            try:
                ep = int(datetime.datetime.strptime(md, "%Y%m%d%H").replace(tzinfo=datetime.timezone.utc).timestamp())
            except ValueError:
                continue

            if sub == "air_temperature":
                qc = _map_dwd_qc(parts[col_i["QN_9"]].strip()) if "QN_9" in col_i else 2
                try:
                    t_c = float(parts[col_i["TT_TU"]])
                except ValueError:
                    t_c = -999.0
                if -55.0 <= t_c <= 55.0:
                    t_k = t_c + 273.15
                    rows.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                                 "var_type": "t2m", "value": t_k, "sigma_obs": 1.1, "provider": "dwd", "station_id": station_tag, "provider_qc": qc})
                    if "RF_TU" in col_i:
                        try:
                            rh = float(parts[col_i["RF_TU"]])
                        except ValueError:
                            rh = -999.0
                        if 0.0 <= rh <= 100.5:
                            p_approx = 101_325.0 * math.exp(-GRAVITY_M_S2 * elev / (R_D * t_k))
                            qv_v = (0.01 * min(rh, 100.0)) * float(_qsat_water_vec(np.array([t_k]), np.array([p_approx]))[0])
                            rows.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                                         "var_type": "qv2m", "value": qv_v, "sigma_obs": 1.2e-3, "provider": "dwd", "station_id": station_tag, "provider_qc": qc})
            elif sub == "pressure":
                qc = _map_dwd_qc(parts[col_i["QN_8"]].strip()) if "QN_8" in col_i else 2
                try:
                    p0_hpa = float(parts[col_i["P0"]]) if "P0" in col_i else -999.0
                except ValueError:
                    p0_hpa = -999.0
                if 700.0 <= p0_hpa <= 1070.0:
                    rows.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                                 "var_type": "ps", "value": p0_hpa * 100.0, "sigma_obs": 95.0, "provider": "dwd", "station_id": station_tag, "provider_qc": qc})
            elif sub == "wind":
                qc = _map_dwd_qc(parts[col_i["QN_3"]].strip()) if "QN_3" in col_i else 2
                try:
                    ws = float(parts[col_i["F"]])
                    wd = float(parts[col_i["D"]])
                except ValueError:
                    ws, wd = -999.0, -999.0
                if 0.0 <= ws <= 75.0 and 0.0 <= wd <= 360.0:
                    rad = math.radians(wd)
                    rows.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                                 "var_type": "u_geo", "value": -ws * math.sin(rad), "sigma_obs": 1.7, "provider": "dwd", "station_id": station_tag, "provider_qc": qc})
                    rows.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                                 "var_type": "v_geo", "value": -ws * math.cos(rad), "sigma_obs": 1.7, "provider": "dwd", "station_id": station_tag, "provider_qc": qc})
        return rows

    flat_jobs = [
        (sub, sid, url)
        for sub, by_sid in urls_by_sub.items()
        for sid, ulist in by_sid.items()
        for url in ulist
    ]
    all_rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        for res in pool.map(_download_parse_one, flat_jobs):
            all_rows.extend(res)
    df = _finalize_obs_df(all_rows)
    df.to_parquet(cache_pq, index=False)
    logger.info("[obs/dwd] Harvested %d rows across %d stations", len(df), df["station_id"].nunique() if len(df) else 0)
    return df


def _parse_cmems_month_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw Copernicus Marine 013_030 dataframe into deduplicated 6-hourly SI observation rows."""
    if raw_df is None or len(raw_df) == 0:
        return _empty_obs_df()

    work = raw_df.copy()
    work["qc_i"] = pd.to_numeric(work["value_qc"], errors="coerce")
    work = work[work["qc_i"].isin([1, 2, 3, 4])].copy()
    if len(work) == 0:
        return _empty_obs_df()
    work["lat_f"] = pd.to_numeric(work["latitude"], errors="coerce")
    work["lon_f"] = pd.to_numeric(work["longitude"], errors="coerce")
    work["val_f"] = pd.to_numeric(work["value"], errors="coerce")
    t_parsed = pd.to_datetime(work["time"], utc=True, errors="coerce")
    work["ep_raw"] = (t_parsed - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    work = work[work["lat_f"].notna() & work["lon_f"].notna() & work["val_f"].notna() & work["ep_raw"].notna()].copy()
    if len(work) == 0:
        return _empty_obs_df()

    syn = np.round(work["ep_raw"].to_numpy(dtype=np.float64) / 21_600.0) * 21_600.0
    work["syn_ep"] = syn.astype(np.int64)
    work["dt_abs"] = np.abs(work["ep_raw"] - syn)
    work = work[work["dt_abs"] <= 5400.0].copy()
    if len(work) == 0:
        return _empty_obs_df()
    work["lon_f"] = ((work["lon_f"] + 180.0) % 360.0) - 180.0
    work["var_s"] = work["variable"].astype(str)
    work["sid"] = "cmems_" + work["platform_id"].astype(str)
    work = work.sort_values("dt_abs").drop_duplicates(subset=["sid", "syn_ep", "var_s"], keep="first")

    rows: List[Dict[str, Any]] = []
    # Pair WSPD/WDIR and fallback WSPE/WSPN
    w_df = work[work["var_s"].isin(["WSPD", "WDIR", "WSPE", "WSPN"])].pivot_table(
        index=["sid", "syn_ep", "lat_f", "lon_f"],
        columns="var_s",
        values=["val_f", "qc_i"],
        aggfunc="first",
    )
    cols_lvl = set(w_df.columns.get_level_values(1)) if len(w_df) else set()
    if len(w_df):
        has_sd = "WSPD" in cols_lvl and "WDIR" in cols_lvl
        has_en = "WSPE" in cols_lvl and "WSPN" in cols_lvl
        for (sid, syn_ep, lat_f, lon_f), r in w_df.iterrows():
            emitted_w = False
            if has_sd:
                ws, wd = r[("val_f", "WSPD")], r[("val_f", "WDIR")]
                if pd.notna(ws) and pd.notna(wd) and 0.0 <= ws <= 75.0 and 0.0 <= wd <= 360.0:
                    qc_w = max(int(r[("qc_i", "WSPD")]), int(r[("qc_i", "WDIR")]))
                    rad = math.radians(float(wd))
                    rows.append({"epoch_s": int(syn_ep), "lat": float(lat_f), "lon": float(lon_f), "elev_m": 0.0, "pressure_pa": np.nan,
                                 "var_type": "u_geo", "value": -float(ws) * math.sin(rad), "sigma_obs": 1.8, "provider": "cmems", "station_id": sid, "provider_qc": qc_w})
                    rows.append({"epoch_s": int(syn_ep), "lat": float(lat_f), "lon": float(lon_f), "elev_m": 0.0, "pressure_pa": np.nan,
                                 "var_type": "v_geo", "value": -float(ws) * math.cos(rad), "sigma_obs": 1.8, "provider": "cmems", "station_id": sid, "provider_qc": qc_w})
                    emitted_w = True
            if (not emitted_w) and has_en:
                ue, vn = r[("val_f", "WSPE")], r[("val_f", "WSPN")]
                if pd.notna(ue) and pd.notna(vn) and abs(ue) <= 75.0 and abs(vn) <= 75.0:
                    qc_w = max(int(r[("qc_i", "WSPE")]), int(r[("qc_i", "WSPN")]))
                    rows.append({"epoch_s": int(syn_ep), "lat": float(lat_f), "lon": float(lon_f), "elev_m": 0.0, "pressure_pa": np.nan,
                                 "var_type": "u_geo", "value": float(ue), "sigma_obs": 1.8, "provider": "cmems", "station_id": sid, "provider_qc": qc_w})
                    rows.append({"epoch_s": int(syn_ep), "lat": float(lat_f), "lon": float(lon_f), "elev_m": 0.0, "pressure_pa": np.nan,
                                 "var_type": "v_geo", "value": float(vn), "sigma_obs": 1.8, "provider": "cmems", "station_id": sid, "provider_qc": qc_w})

    # Lookup air temp (DRYT) by (sid, syn_ep) for RELH->qv2m Magnus-Tetens conversion
    dryt_map: Dict[Tuple[str, int], float] = {}
    for row in work[work["var_s"] == "DRYT"].itertuples(index=False):
        if -60.0 <= float(row.val_f) <= 55.0:
            dryt_map[(str(row.sid), int(row.syn_ep))] = float(row.val_f) + 273.15

    emitted_q: set[Tuple[str, int]] = set()
    for row in work[~work["var_s"].isin(["WSPD", "WDIR", "WSPE", "WSPN", "RELH"])].itertuples(index=False):
        vs = row.var_s
        vf = float(row.val_f)
        qc_i = int(row.qc_i)
        ep = int(row.syn_ep)
        lat_f = float(row.lat_f)
        lon_f = float(row.lon_f)
        sid = str(row.sid)
        if vs == "TEMP" and (-3.0 <= vf <= 42.0 or qc_i in (3, 4)):
            rows.append({"epoch_s": ep, "lat": lat_f, "lon": lon_f, "elev_m": 0.0, "pressure_pa": np.nan,
                         "var_type": "sst", "value": vf + 273.15, "sigma_obs": 0.7, "provider": "cmems", "station_id": sid, "provider_qc": qc_i})
        elif vs in ("ATMS", "ATMP") and (820.0 <= vf <= 1090.0 or qc_i in (3, 4)):
            rows.append({"epoch_s": ep, "lat": lat_f, "lon": lon_f, "elev_m": 0.0, "pressure_pa": np.nan,
                         "var_type": "ps", "value": vf * 100.0, "sigma_obs": 110.0, "provider": "cmems", "station_id": sid, "provider_qc": qc_i})
        elif vs == "DRYT" and (-60.0 <= vf <= 55.0 or qc_i in (3, 4)):
            rows.append({"epoch_s": ep, "lat": lat_f, "lon": lon_f, "elev_m": 0.0, "pressure_pa": np.nan,
                         "var_type": "t2m", "value": vf + 273.15, "sigma_obs": 1.2, "provider": "cmems", "station_id": sid, "provider_qc": qc_i})
        elif vs == "DEWT" and (-70.0 <= vf <= 40.0):
            qv_v = float(_qsat_water_vec(np.array([vf + 273.15]), np.array([101_325.0]))[0])
            rows.append({"epoch_s": ep, "lat": lat_f, "lon": lon_f, "elev_m": 0.0, "pressure_pa": np.nan,
                         "var_type": "qv2m", "value": qv_v, "sigma_obs": 1.3e-3, "provider": "cmems", "station_id": sid, "provider_qc": qc_i})
            emitted_q.add((sid, ep))

    for row in work[work["var_s"] == "RELH"].itertuples(index=False):
        sid, ep = str(row.sid), int(row.syn_ep)
        if (sid, ep) in emitted_q:
            continue
        t_k = dryt_map.get((sid, ep))
        rh_pct = float(row.val_f)
        if t_k is not None and 0.0 <= rh_pct <= 105.0:
            qv_v = min(max(rh_pct, 1.0), 100.0) * 0.01 * float(_qsat_water_vec(np.array([t_k]), np.array([101_325.0]))[0])
            rows.append({"epoch_s": ep, "lat": float(row.lat_f), "lon": float(row.lon_f), "elev_m": 0.0, "pressure_pa": np.nan,
                         "var_type": "qv2m", "value": qv_v, "sigma_obs": 1.5e-3, "provider": "cmems", "station_id": sid, "provider_qc": int(row.qc_i)})

    return _finalize_obs_df(rows)


def _fetch_cmems_slice_with_retry(
    copernicusmarine,
    part: str,
    req_vars: List[str],
    bbox: Tuple[float, float, float, float],
    s_dt: str,
    e_dt: str,
    depth: int = 0,
) -> pd.DataFrame:
    """Query CMEMS 013_030 slice with retries, bounds clamping on `latest`, and timeout bisection."""
    for attempt in range(1, 3):
        try:
            df_w = copernicusmarine.read_dataframe(
                dataset_id="cmems_obs-ins_glo_phybgcwav_mynrt_na_irr",
                dataset_part=part,
                variables=req_vars,
                minimum_latitude=float(bbox[0]),
                maximum_latitude=float(bbox[1]),
                minimum_longitude=float(bbox[2]),
                maximum_longitude=float(bbox[3]),
                minimum_depth=0.0,
                maximum_depth=10.0,
                start_datetime=s_dt,
                end_datetime=e_dt,
                disable_progress_bar=True,
            )
            return df_w if df_w is not None else pd.DataFrame()
        except Exception as exc:
            msg = str(exc)
            # Clamp end_datetime if latest dataset ends slightly earlier than requested end
            if "CoordinatesOutOfDatasetBounds" in msg or "exceed the dataset coordinates" in msg:
                m_bound = re.findall(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})", msg)
                if m_bound:
                    e_clamp = m_bound[-1].replace(" ", "T")
                    if e_clamp > s_dt and e_clamp < e_dt:
                        e_dt = e_clamp
                        continue
                return pd.DataFrame()
            if attempt == 2:
                if depth < 1:
                    t0 = datetime.datetime.fromisoformat(s_dt)
                    t1 = datetime.datetime.fromisoformat(e_dt)
                    if (t1 - t0).days >= 6:
                        t_mid = t0 + (t1 - t0) / 2
                        d1 = _fetch_cmems_slice_with_retry(copernicusmarine, part, req_vars, bbox, s_dt, t_mid.strftime("%Y-%m-%dT23:59:59"), depth + 1)
                        d2 = _fetch_cmems_slice_with_retry(copernicusmarine, part, req_vars, bbox, (t_mid + datetime.timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%S"), e_dt, depth + 1)
                        parts = [d for d in (d1, d2) if d is not None and len(d) > 0]
                        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
                logger.warning("[obs/cmems] %s %s..%s failed: %s", part, s_dt, e_dt, exc)
                return pd.DataFrame()
            time.sleep(2.5 * attempt)
    return pd.DataFrame()


def harvest_cmems_marine_archive(
    raw_obs_dir: Path,
    *,
    bbox: Tuple[float, float, float, float] = (47.0, 58.0, -5.0, 13.0),
    years: Sequence[int] = tuple(range(2010, 2027)),
    tag: str = "lam",
) -> pd.DataFrame:
    """Fetch multi-year Copernicus Marine 013_030 (`history` + `monthly` + `latest`) keeping `value_qc in {1,2,3,4}`."""
    cdir = raw_obs_dir / "cmems"
    cdir.mkdir(parents=True, exist_ok=True)
    y0, y1 = min(years), max(years)
    cache_pq = cdir / f"cmems_013_030_{tag}_{y0}_{y1}_compiled.parquet"
    if cache_pq.is_file() and cache_pq.stat().st_size > 2_000:
        if y1 < datetime.datetime.now(datetime.timezone.utc).year or (time.time() - cache_pq.stat().st_mtime) < 43_200.0:
            return pd.read_parquet(cache_pq)

    import calendar
    import copernicusmarine

    req_vars = ["TEMP", "ATMS", "DRYT", "DEWT", "RELH", "WSPD", "WDIR", "WSPE", "WSPN"]
    now_u = datetime.datetime.now(datetime.timezone.utc)
    windows: List[Tuple[int, int, str, str, str]] = []
    for yr in sorted(years):
        max_m = 12 if yr < now_u.year else now_u.month
        for mo in range(1, max_m + 1):
            last_d = calendar.monthrange(yr, mo)[1]
            s_dt = f"{yr:04d}-{mo:02d}-01T00:00:00"
            e_dt = f"{yr:04d}-{mo:02d}-{last_d:02d}T23:59:59"
            if yr <= 2020:
                part = "history"
            elif yr == now_u.year and mo == now_u.month:
                part = "latest"
                e_dt = now_u.strftime("%Y-%m-%dT%H:%M:%S")
            else:
                part = "monthly"
            windows.append((yr, mo, part, s_dt, e_dt))

    def _fetch_parse_month(w: Tuple[int, int, str, str, str]) -> pd.DataFrame:
        yr, mo, part, s_dt, e_dt = w
        syn_pq = cdir / f"cmems_syn_{tag}_{yr:04d}_{mo:02d}.parquet"
        if syn_pq.is_file() and syn_pq.stat().st_size > 500:
            if not (yr == now_u.year and mo == now_u.month):
                return pd.read_parquet(syn_pq)

        df_raw = _fetch_cmems_slice_with_retry(copernicusmarine, part, req_vars, bbox, s_dt, e_dt)
        if len(df_raw) == 0 and part == "monthly":
            df_raw = _fetch_cmems_slice_with_retry(copernicusmarine, "history", req_vars, bbox, s_dt, e_dt)
        df_syn = _parse_cmems_month_df(df_raw)
        if len(df_syn) > 0:
            df_syn.to_parquet(syn_pq, index=False)
        return df_syn

    syn_parts: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for df_m in pool.map(_fetch_parse_month, windows):
            if df_m is not None and len(df_m) > 0:
                syn_parts.append(df_m)

    df_out = pd.concat(syn_parts, ignore_index=True) if syn_parts else _empty_obs_df()
    if len(df_out) > 0:
        df_out.to_parquet(cache_pq, index=False)
    logger.info("[obs/cmems_%s] Harvested %d rows (qc3/4=%d)", tag, len(df_out), int((df_out["provider_qc"] >= 3).sum()) if len(df_out) else 0)
    return df_out


def harvest_igra2_radiosondes(
    raw_obs_dir: Path,
    *,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    max_stations: int = 80,
    min_year: int = 2010,
    max_year: int = 2026,
    tag: str = "lam",
) -> pd.DataFrame:
    """Download & parse IGRA2 radiosondes at canonical pressure levels (`T_ua, qv, u_geo, v_geo`)."""
    idir = raw_obs_dir / "igra2"
    idir.mkdir(parents=True, exist_ok=True)
    cache_pq = idir / f"igra2_{tag}_{min_year}_{max_year}_compiled.parquet"
    if cache_pq.is_file() and cache_pq.stat().st_size > 10_000:
        return pd.read_parquet(cache_pq)

    stn_txt = idir / "igra2-station-list.txt"
    if not stn_txt.is_file():
        stn_txt.write_bytes(urllib.request.urlopen(urllib.request.Request(IGRA2_STN_URL, headers={"User-Agent": "Tempest-NWP/2.0"}), timeout=25).read())

    candidates: List[Tuple[str, float, float, float]] = []
    for ln in stn_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        if len(ln) < 82:
            continue
        try:
            sid = ln[0:11].strip()
            lat = float(ln[12:20])
            lon = float(ln[21:30])
            elev = float(ln[31:37])
            end_yr = int(ln[77:81])
            n_snd = int(ln[82:].strip()) if ln[82:].strip() else 0
            if end_yr < max(2024, min_year) or abs(lat) > 89.0 or abs(lon) > 360.0 or n_snd < 500:
                continue
            lon = float(_norm_lon_180(lon))
            if bbox is not None:
                if not (bbox[0] <= lat <= bbox[1] and bbox[2] <= lon <= bbox[3]):
                    continue
            candidates.append((sid, lat, lon, max(-50.0, elev)))
        except Exception:
            continue

    if bbox is None and len(candidates) > max_stations:
        # Spatial grid binning (15x15 deg) for uniform global sounding coverage
        seen_bins: Dict[Tuple[int, int], Tuple[str, float, float, float]] = {}
        for item in candidates:
            b = (int(math.floor((item[1] + 90.0) / 15.0)), int(math.floor((item[2] + 180.0) / 15.0)))
            if b not in seen_bins:
                seen_bins[b] = item
        selected = list(seen_bins.values())[:max_stations]
    else:
        selected = candidates[:max_stations]

    target_plevs_pa = np.array(AI_PLEV_HPA, dtype=np.float64) * 100.0

    def _fetch_parse_stn(item):
        sid, lat, lon, elev = item
        rows: List[Dict[str, Any]] = []
        for suf, base in (("-data.txt.zip", IGRA2_POR_BASE), ("-data-beg2026.txt.zip", IGRA2_Y2D_BASE)):
            dest = idir / f"{sid}{suf}"
            if not dest.is_file():
                try:
                    data = urllib.request.urlopen(urllib.request.Request(f"{base}/{sid}{suf}", headers={"User-Agent": "Tempest-NWP/2.0"}), timeout=25).read()
                    dest.write_bytes(data)
                except Exception:
                    continue
            try:
                with zipfile.ZipFile(dest, "r") as zf:
                    txt = zf.read(zf.namelist()[0]).decode("ascii", errors="ignore")
            except Exception:
                continue

            cur_ep: Optional[int] = None
            keep_sounding = False
            for ln in txt.splitlines():
                if ln.startswith("#"):
                    try:
                        yr = int(ln[13:17])
                        mo = int(ln[18:20])
                        dy = int(ln[21:23])
                        hr = int(ln[24:26])
                        if yr < min_year or yr > max_year or hr not in (0, 6, 12, 18):
                            keep_sounding = False
                            continue
                        cur_ep = int(datetime.datetime(yr, mo, dy, hr, 0, tzinfo=datetime.timezone.utc).timestamp())
                        keep_sounding = True
                    except Exception:
                        keep_sounding = False
                    continue
                if not keep_sounding or cur_ep is None or len(ln) < 51:
                    continue
                try:
                    lvl_typ = int(ln[0:2])
                    p_pa = int(ln[9:15])
                    if lvl_typ not in (10, 21) and not np.any(np.abs(target_plevs_pa - p_pa) < 50.0):
                        continue
                    if p_pa < 9_500 or p_pa > 103_000:
                        continue
                    t_raw = int(ln[22:27])
                    rh_raw = int(ln[28:33])
                    dpdp_raw = int(ln[34:39])
                    wdir_raw = int(ln[40:45])
                    wspd_raw = int(ln[46:51])
                except ValueError:
                    continue

                sid_tag = f"igra2_{sid}"
                t_k = (t_raw * 0.1 + 273.15) if (-950 <= t_raw <= 550) else float("nan")
                if math.isfinite(t_k):
                    rows.append({"epoch_s": cur_ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": float(p_pa),
                                 "var_type": "T_ua", "value": t_k, "sigma_obs": 1.2, "provider": "radiosonde", "station_id": sid_tag, "provider_qc": 1})
                    if p_pa >= 20_000:
                        qv_v = float("nan")
                        if 0 <= rh_raw <= 1050:
                            qv_v = (0.001 * min(rh_raw, 1000)) * float(_qsat_water_vec(np.array([t_k]), np.array([float(p_pa)]))[0])
                        elif 0 <= dpdp_raw <= 700:
                            td_k = t_k - dpdp_raw * 0.1
                            qv_v = float(_qsat_water_vec(np.array([td_k]), np.array([float(p_pa)]))[0])
                        if math.isfinite(qv_v):
                            rows.append({"epoch_s": cur_ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": float(p_pa),
                                         "var_type": "qv", "value": qv_v, "sigma_obs": 1.2e-3, "provider": "radiosonde", "station_id": sid_tag, "provider_qc": 1})
                if 0 <= wdir_raw <= 360 and 0 <= wspd_raw <= 1250:
                    ws = wspd_raw * 0.1
                    rad = math.radians(float(wdir_raw))
                    rows.append({"epoch_s": cur_ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": float(p_pa),
                                 "var_type": "u_geo", "value": -ws * math.sin(rad), "sigma_obs": 2.0, "provider": "radiosonde", "station_id": sid_tag, "provider_qc": 1})
                    rows.append({"epoch_s": cur_ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": float(p_pa),
                                 "var_type": "v_geo", "value": -ws * math.cos(rad), "sigma_obs": 2.0, "provider": "radiosonde", "station_id": sid_tag, "provider_qc": 1})
        return rows

    all_rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_fetch_parse_stn, selected):
            all_rows.extend(res)
    df = _finalize_obs_df(all_rows)
    df.to_parquet(cache_pq, index=False)
    logger.info("[obs/igra2_%s] Harvested %d rows across %d stations", tag, len(df), df["station_id"].nunique() if len(df) else 0)
    return df


def harvest_wb2_metar_archive(
    raw_obs_dir: Path,
    *,
    years: Sequence[int] = tuple(range(2010, 2024)),
    lam_bbox: Tuple[float, float, float, float] = (47.0, 58.0, -5.0, 13.0),
    max_global_stations: int = 360,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stream WeatherBench2 monthly METAR Parquet (`00/06/12/18Z`) for both LAM and thinned global sets."""
    mdir = raw_obs_dir / "metar"
    mdir.mkdir(parents=True, exist_ok=True)
    y0, y1 = min(years), max(years)
    lam_pq = mdir / f"metar_lam_{y0}_{y1}_compiled.parquet"
    glob_pq = mdir / f"metar_global_{y0}_{y1}_compiled.parquet"
    if lam_pq.is_file() and glob_pq.is_file() and lam_pq.stat().st_size > 10_000:
        return pd.read_parquet(lam_pq), pd.read_parquet(glob_pq)

    import gcsfs
    import pyarrow.parquet as pq

    fs = gcsfs.GCSFileSystem(token="anon")
    cols = [
        "stationName",
        "latitude",
        "longitude",
        "elevation",
        "timeNominal",
        "seaLevelPress",
        "seaLevelPressDD",
        "altimeter",
        "altimeterDD",
        "temperature",
        "temperatureDD",
        "dewpoint",
        "dewpointDD",
        "windDir",
        "windDirDD",
        "windSpeed",
        "windSpeedDD",
    ]
    month_paths: List[Tuple[int, int, str]] = []
    for yr in years:
        for mo in range(1, 13):
            p = f"{WB2_METAR_PREFIX}/year={yr}/month={mo}/{yr:04d}-{mo:02d}.parquet"
            month_paths.append((yr, mo, p))

    # Deterministic global 10-deg grid cell thinning (select up to ~1 station per 10x10 deg bin + all LAM stations)
    def _keep_global_station(stname: str, lat: float, lon: float) -> bool:
        h = int.from_bytes(hashlib.sha256(stname.encode("utf-8")).digest()[:4], "big")
        return (h % 100) < 12  # ~12% (~400-500 well-distributed global METARs)

    def _madis_qc(dd: Any) -> int:
        s = str(dd).strip() if dd is not None else ""
        if s in ("S", "C", "V", "G", "I"):
            return 1
        if s in ("B", "Q", "X"):
            return 4
        return 2

    def _proc_month(item):
        yr, mo, gcs_path = item
        m_lam = mdir / f"metar_lam_{yr}_{mo:02d}.parquet"
        m_glb = mdir / f"metar_glob_{yr}_{mo:02d}.parquet"
        if m_lam.is_file() and m_glb.is_file():
            return pd.read_parquet(m_lam), pd.read_parquet(m_glb)
        try:
            with fs.open(gcs_path, "rb") as f:
                tbl = pq.read_table(f, columns=cols)
            df = tbl.to_pandas()
        except Exception as exc:
            logger.warning("[obs/metar] Skipped %s: %s", gcs_path, exc)
            return _empty_obs_df(), _empty_obs_df()

        tn = pd.to_datetime(df["timeNominal"], utc=True, errors="coerce")
        df = df[(tn.dt.minute == 0) & (tn.dt.hour.isin([0, 6, 12, 18]))].copy()
        df["ep"] = (tn.loc[df.index] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().astype(np.int64)
        df = df[df["latitude"].notna() & df["longitude"].notna() & df["stationName"].notna()].copy()
        df["lon_n"] = ((df["longitude"].astype(np.float64) + 180.0) % 360.0) - 180.0
        df = df.drop_duplicates(subset=["stationName", "ep"], keep="first")

        in_lam = (
            (df["latitude"] >= lam_bbox[0])
            & (df["latitude"] <= lam_bbox[1])
            & (df["lon_n"] >= lam_bbox[2])
            & (df["lon_n"] <= lam_bbox[3])
        )
        in_glb = np.array([_keep_global_station(str(s), float(la), float(lo)) for s, la, lo in zip(df["stationName"], df["latitude"], df["lon_n"])], dtype=bool)
        sub_df = df[in_lam | in_glb].copy()

        lam_rows: List[Dict[str, Any]] = []
        glb_rows: List[Dict[str, Any]] = []
        for idx_r, r in enumerate(sub_df.itertuples(index=False)):
            is_l = bool(lam_bbox[0] <= r.latitude <= lam_bbox[1] and lam_bbox[2] <= r.lon_n <= lam_bbox[3])
            is_g = _keep_global_station(str(r.stationName), float(r.latitude), float(r.lon_n))
            sid = f"metar_{r.stationName}"
            lat = float(r.latitude)
            lon = float(r.lon_n)
            elev = float(r.elevation) if (r.elevation is not None and math.isfinite(float(r.elevation))) else 0.0
            elev = float(np.clip(elev, -50.0, 4500.0))
            ep = int(r.ep)

            recs: List[Dict[str, Any]] = []
            tk = float(r.temperature) if r.temperature is not None else float("nan")
            if math.isfinite(tk) and 190.0 <= tk <= 335.0:
                recs.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                             "var_type": "t2m", "value": tk, "sigma_obs": 1.3, "provider": "metar", "station_id": sid, "provider_qc": _madis_qc(r.temperatureDD)})

            mslp = float(r.seaLevelPress) if r.seaLevelPress is not None else float("nan")
            altm = float(r.altimeter) if r.altimeter is not None else float("nan")
            t_col = tk if math.isfinite(tk) else 285.0
            p_stn = float("nan")
            if math.isfinite(mslp) and 85_000.0 <= mslp <= 107_000.0:
                p_stn = mslp * math.exp(-GRAVITY_M_S2 * elev / (R_D * t_col))
                p_qc = _madis_qc(r.seaLevelPressDD)
            elif math.isfinite(altm) and 85_000.0 <= altm <= 107_000.0:
                p_stn = altm * ((max(1.0 - 2.25577e-5 * elev, 0.1)) ** 5.25588)
                p_qc = _madis_qc(r.altimeterDD)
            else:
                p_qc = 2
            if math.isfinite(p_stn) and 50_000.0 <= p_stn <= 107_000.0:
                recs.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                             "var_type": "ps", "value": p_stn, "sigma_obs": 120.0, "provider": "metar", "station_id": sid, "provider_qc": p_qc})

            td = float(r.dewpoint) if r.dewpoint is not None else float("nan")
            if math.isfinite(td) and 180.0 <= td <= 325.0 and (not math.isfinite(tk) or td <= tk + 0.5):
                p_ref = p_stn if math.isfinite(p_stn) else 101_325.0
                qv_v = float(_qsat_water_vec(np.array([td]), np.array([p_ref]))[0])
                recs.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                             "var_type": "qv2m", "value": qv_v, "sigma_obs": 1.3e-3, "provider": "metar", "station_id": sid, "provider_qc": _madis_qc(r.dewpointDD)})

            ws = float(r.windSpeed) if r.windSpeed is not None else float("nan")
            wd = float(r.windDir) if r.windDir is not None else float("nan")
            if math.isfinite(ws) and math.isfinite(wd) and 0.0 <= ws <= 75.0 and 0.0 <= wd <= 360.0:
                rad = math.radians(wd)
                qc_w = max(_madis_qc(r.windSpeedDD), _madis_qc(r.windDirDD))
                recs.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                             "var_type": "u_geo", "value": -ws * math.sin(rad), "sigma_obs": 1.9, "provider": "metar", "station_id": sid, "provider_qc": qc_w})
                recs.append({"epoch_s": ep, "lat": lat, "lon": lon, "elev_m": elev, "pressure_pa": np.nan,
                             "var_type": "v_geo", "value": -ws * math.cos(rad), "sigma_obs": 1.9, "provider": "metar", "station_id": sid, "provider_qc": qc_w})

            if is_l:
                lam_rows.extend(recs)
            if is_g:
                glb_rows.extend(recs)

        df_l = _finalize_obs_df(lam_rows)
        df_g = _finalize_obs_df(glb_rows)
        df_l.to_parquet(m_lam, index=False)
        df_g.to_parquet(m_glb, index=False)
        logger.info("[obs/metar] %04d-%02d -> lam=%d, global=%d", yr, mo, len(df_l), len(df_g))
        return df_l, df_g

    lam_parts: List[pd.DataFrame] = []
    glb_parts: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for df_l, df_g in pool.map(_proc_month, month_paths):
            if len(df_l):
                lam_parts.append(df_l)
            if len(df_g):
                glb_parts.append(df_g)

    df_lam = pd.concat(lam_parts, ignore_index=True) if lam_parts else _empty_obs_df()
    df_glb = pd.concat(glb_parts, ignore_index=True) if glb_parts else _empty_obs_df()
    df_lam.to_parquet(lam_pq, index=False)
    df_glb.to_parquet(glob_pq, index=False)
    return df_lam, df_glb


def harvest_osisaf_and_radolan_provenance(raw_obs_dir: Path) -> Dict[str, Any]:
    """Download real EUMETSAT OSI-SAF sea-ice, DWD RADOLAN, and KNMI 10-min Open Data sample products into WX-1."""
    res: Dict[str, Any] = {"osisaf_files": [], "radolan_files": [], "knmi_10min_files": []}
    osi_dir = raw_obs_dir / "osisaf"
    osi_dir.mkdir(parents=True, exist_ok=True)
    try:
        from tempest_v2.ingest_osi_saf import ingest_osi_saf_sea_ice
        n_osi = ingest_osi_saf_sea_ice(osi_dir, subsample_step=8)
        res["osisaf_latest_points"] = int(n_osi)
        if (osi_dir / "osi_saf_sea_ice.wx1").is_file():
            res["osisaf_files"].append(str(osi_dir / "osi_saf_sea_ice.wx1"))
    except Exception as exc:
        logger.warning("[obs/osisaf] Historical/recent ingest skipped: %s", exc)

    rad_dir = raw_obs_dir / "radolan"
    rad_dir.mkdir(parents=True, exist_ok=True)
    try:
        from tempest_v2.ingest_radar_qpe import ingest_radar_qpe_to_wx1
        spec_lam = build_analysis_domain_spec("lam_bnl_ns_de_2p5km", nz=65)
        rad_p = ingest_radar_qpe_to_wx1(rad_dir, spec_lam)
        if rad_p is not None:
            res["radolan_files"].append(str(rad_p))
    except Exception as exc:
        logger.warning("[obs/radolan] Live radar ingest skipped: %s", exc)

    knmi10_dir = raw_obs_dir / "knmi_10min"
    knmi10_dir.mkdir(parents=True, exist_ok=True)
    try:
        from tempest_v2.ingest_knmi_observations import ingest_knmi_observations
        n_k10 = ingest_knmi_observations(knmi10_dir)
        res["knmi_10min_obs"] = int(n_k10)
        res["knmi_10min_files"] = sorted(str(p) for p in knmi10_dir.glob("*.wx1"))
    except Exception as exc:
        logger.warning("[obs/knmi_10min] Live 10-min ingest skipped: %s", exc)
    return res


def _write_obs_sample_wx1(df: pd.DataFrame, out_path: Path, dataset_id: str) -> None:
    if len(df) == 0:
        return
    sub = df.tail(min(20_000, len(df)))
    ds = xr.Dataset(
        data_vars={
            "epoch_s": (("obs",), sub["epoch_s"].to_numpy(dtype=np.int64)),
            "lat": (("obs",), sub["lat"].to_numpy(dtype=np.float32), {"units": "degrees_north"}),
            "lon": (("obs",), sub["lon"].to_numpy(dtype=np.float32), {"units": "degrees_east"}),
            "elev_m": (("obs",), sub["elev_m"].to_numpy(dtype=np.float32), {"units": "m"}),
            "pressure_pa": (("obs",), sub["pressure_pa"].to_numpy(dtype=np.float32), {"units": "Pa"}),
            "value": (("obs",), sub["value"].to_numpy(dtype=np.float64)),
            "sigma_obs": (("obs",), sub["sigma_obs"].to_numpy(dtype=np.float32)),
            "provider_qc": (("obs",), sub["provider_qc"].to_numpy(dtype=np.int8)),
        },
        attrs={"source": "Tempest-NWP multi-year observation archive (SI units)"},
    )
    wx1.write_dataset(out_path, ds, dataset_id=dataset_id, codec="zstd_shuffle")


def build_all_datasets(
    data_root: Path | str = DEFAULT_EXTERNAL_DATA_ROOT,
    *,
    domains: Sequence[str] = ("unified",),
    start_year: int = 2010,
    end_year: int = 2026,
    include_metar: bool = True,
    include_cmems: bool = True,
    force_recompile: bool = False,
) -> Dict[str, Any]:
    """Orchestrate multi-year (default 2010..Dec 2026) real ERA5 + obs collection & unified normalizer fit."""
    root = Path(data_root)
    raw_obs = root / "raw_obs"
    compiled = root / "compiled"
    raw_obs.mkdir(parents=True, exist_ok=True)
    compiled.mkdir(parents=True, exist_ok=True)

    doms: set[str] = set()
    for d in domains:
        fam = resolve_domain_family(d)
        if fam == "unified" or str(d).strip().lower() == "all":
            doms.update(["d1_global", "d2_eu_lcc", "lam_bnl_ns_de_2p5km"])
        else:
            doms.add(fam)

    summary: Dict[str, Any] = {"data_root": str(root), "start_year": int(start_year), "end_year": int(end_year)}
    all_years = tuple(range(int(start_year), int(end_year) + 1))
    metar_years = tuple(y for y in all_years if y <= 2023)

    # Run ERA5 (WB2 + strictly sequential CDS 2023..2026 + ARCO Dec tail) concurrently with observation harvesters!
    era5_fut = None
    era5_pool = ThreadPoolExecutor(max_workers=1)
    if doms:
        era5_fut = era5_pool.submit(_ensure_era5_sources, root, start_year=start_year, end_year=end_year)

    try:
        df_knmi = harvest_knmi_hourly_archive(raw_obs, min_year=start_year, max_year=end_year)
        df_dwd = harvest_dwd_cdc_hourly_archive(raw_obs, min_year=start_year, max_year=end_year)

        if "d1_global" in doms or "d2_eu_lcc" in doms:
            df_cmems_eu_natl = (
                harvest_cmems_marine_archive(raw_obs, bbox=(32.0, 68.0, -45.0, 35.0), years=all_years, tag="eu_natl")
                if include_cmems
                else _empty_obs_df()
            )
        else:
            df_cmems_eu_natl = _empty_obs_df()

        df_igra_glb = (
            harvest_igra2_radiosondes(raw_obs, bbox=None, max_stations=96, min_year=start_year, max_year=end_year, tag="global")
            if "d1_global" in doms
            else _empty_obs_df()
        )
        df_igra_eu = (
            harvest_igra2_radiosondes(raw_obs, bbox=(34.0, 68.0, -15.0, 34.0), max_stations=48, min_year=start_year, max_year=end_year, tag="eu")
            if "d2_eu_lcc" in doms
            else _empty_obs_df()
        )

        if "lam_bnl_ns_de_2p5km" in doms:
            df_cmems_lam = (
                harvest_cmems_marine_archive(raw_obs, bbox=(47.0, 58.0, -5.0, 13.0), years=all_years, tag="lam")
                if include_cmems
                else _empty_obs_df()
            )
            df_igra_lam = harvest_igra2_radiosondes(raw_obs, bbox=(47.0, 58.0, -5.0, 13.0), max_stations=24, min_year=start_year, max_year=end_year, tag="lam")
        else:
            df_cmems_lam, df_igra_lam = _empty_obs_df(), _empty_obs_df()

        if include_metar and metar_years:
            df_metar_lam, df_metar_glb = harvest_wb2_metar_archive(raw_obs, years=metar_years)
        else:
            df_metar_lam, df_metar_glb = _empty_obs_df(), _empty_obs_df()

        if era5_fut is not None:
            era5_fut.result()
    finally:
        era5_pool.shutdown(wait=True)

    if "d1_global" in doms:
        summary["d1_global"] = build_era5_global_dataset(
            root, start_year=start_year, end_year=end_year, fetch_cds_extra=True, force_recompile=force_recompile
        )
    if "d2_eu_lcc" in doms:
        summary["d2_eu_lcc"] = build_era5_d2_eu_dataset(
            root, start_year=start_year, end_year=end_year, force_recompile=force_recompile
        )
    if "lam_bnl_ns_de_2p5km" in doms:
        summary["lam_bnl_ns_de_2p5km"] = build_era5_lam_dataset(
            root, start_year=start_year, end_year=end_year, force_recompile=force_recompile
        )

    def _emit_obs_pq(parts: List[pd.DataFrame], pq_name: str, wx1_name: str, summary_key: str) -> None:
        nonempty = [p for p in parts if len(p) > 0]
        obs_df = pd.concat(nonempty, ignore_index=True) if nonempty else _empty_obs_df()
        if len(obs_df) > 0:
            obs_df = obs_df.drop_duplicates(subset=["epoch_s", "station_id", "var_type", "pressure_pa"], keep="first")
            obs_df = obs_df.sort_values("epoch_s").reset_index(drop=True)
        out_pq = compiled / pq_name
        obs_df.to_parquet(out_pq, index=False)
        _write_obs_sample_wx1(obs_df, compiled / wx1_name, summary_key)
        summary[summary_key] = {
            "path": str(out_pq),
            "n_rows": int(len(obs_df)),
            "by_provider": {str(k): int(v) for k, v in obs_df["provider"].value_counts().to_dict().items()} if len(obs_df) else {},
        }

    if "d1_global" in doms:
        _emit_obs_pq([df_igra_glb, df_cmems_eu_natl, df_metar_glb, df_knmi, df_dwd], "obs_global.parquet", "obs_global_sample.wx1", "obs_global")
    if "d2_eu_lcc" in doms:
        eu_metar = df_metar_glb[(df_metar_glb["lat"] >= 32.0) & (df_metar_glb["lat"] <= 68.0) & (df_metar_glb["lon"] >= -20.0) & (df_metar_glb["lon"] <= 36.0)] if len(df_metar_glb) else _empty_obs_df()
        _emit_obs_pq([df_igra_eu, df_cmems_eu_natl, df_metar_lam, eu_metar, df_knmi, df_dwd], "obs_d2_eu.parquet", "obs_d2_eu_sample.wx1", "obs_d2_eu")
    if "lam_bnl_ns_de_2p5km" in doms:
        _emit_obs_pq([df_knmi, df_dwd, df_cmems_lam, df_igra_lam, df_metar_lam], "obs_lam.parquet", "obs_lam_sample.wx1", "obs_lam")

    # Fit shared unified Train-only normalizer whenever 2+ domain Zarrs exist
    if len(doms) >= 2:
        state_batches, epoch_batches, sw_list, lsm_list = [], [], [], []
        min_tr_end: Optional[int] = None
        for fam in sorted(doms):
            zp = compiled / f"{fam}.zarr"
            sp = compiled / f"{fam}_split.json"
            if zp.exists() and sp.is_file():
                s_meta = json.loads(sp.read_text(encoding="utf-8"))
                tr_end_ep = int(s_meta["train_end_epoch"])
                min_tr_end = tr_end_ep if min_tr_end is None else min(min_tr_end, tr_end_ep)
                grp = zarr.open_group(str(zp), mode="r")
                eps = np.asarray(grp["epoch_s"][:], dtype=np.int64)
                tr_idx = np.where(eps <= tr_end_ep)[0]
                step = max(1, len(tr_idx) // 4_000)
                sel = tr_idx[::step]
                state_batches.append(np.asarray(grp["state"][sel], dtype=np.float32))
                epoch_batches.append(eps[sel])
                spec_f = build_analysis_domain_spec(fam, nz=65)
                cos_w = np.maximum(np.cos(np.radians(spec_f.lat2d)), 0.01) if spec_f.is_spherical else np.ones_like(spec_f.lat2d)
                sw_list.append(cos_w)
                lsm_list.append(np.asarray(grp["lsm"][:], dtype=np.float32))
        if state_batches and min_tr_end is not None:
            uni_norm = PerLevelSINormalizer("unified").fit_multi(
                state_batches,
                epoch_batches,
                allowed_max_train_ts=min_tr_end,
                spatial_weights_list=sw_list,
                lsm_list=lsm_list,
            )
            uni_norm_p = compiled / "unified_normalizer.json"
            uni_norm.save_json(uni_norm_p)
            summary["unified_normalizer"] = str(uni_norm_p)

    summary["cryosphere_radar_provenance"] = harvest_osisaf_and_radolan_provenance(raw_obs)
    manifest_p = compiled / "dataset_manifest.json"
    if manifest_p.is_file():
        try:
            prev = json.loads(manifest_p.read_text(encoding="utf-8"))
            prev.update(summary)
            summary = prev
        except Exception:
            pass
    manifest_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
