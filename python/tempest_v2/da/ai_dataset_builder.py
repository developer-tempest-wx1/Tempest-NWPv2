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
    C_STATE,
    ChronologicalSplitSpec,
    PerLevelSINormalizer,
    VAR2D_IDX,
    VAR3D_SLICES,
    build_analysis_domain_spec,
    build_chronological_splits,
    resolve_domain_family,
)
from tempest_v2.ic_builder import _fill_nan_nearest, _q_from_dewpoint_pa, build_domain_static_fields
from tempest_v2.ingest_knmi_observations import KNMI_STATIONS
from tempest_v2.projection import DomainSpec, GRAVITY_M_S2, R_D, get_domain_spec

logger = logging.getLogger("tempest_v2.da.ai_dataset_builder")

DEFAULT_AI_DATA_ROOT = Path("/home/j_ord/AI/Tempest/ai_da_data")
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
    for extra_c in ("number", "expver"):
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

    client = cdsapi.Client(quiet=True, retry_max=5, sleep_max=30)
    client.retrieve(dataset, req, str(tmp_path))
    tmp_path.replace(out_path)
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
    hs_norm = np.asarray(hs_m, dtype=np.float32) / 2000.0
    lsm_f = np.clip(np.asarray(lsm, dtype=np.float32), 0.0, 1.0)
    lat_r = np.radians(np.asarray(spec.lat2d, dtype=np.float32))
    return np.stack([hs_norm, lsm_f, np.sin(lat_r), np.cos(lat_r)], axis=0).astype(np.float32)


def _write_compiled_zarr_and_wx1(
    compiled_dir: Path,
    domain_family: str,
    spec: DomainSpec,
    epochs_s: np.ndarray,
    states: np.ndarray,
    static_4: np.ndarray,
    hs_m: np.ndarray,
    lsm: np.ndarray,
    *,
    train_end_utc: Optional[str] = None,
    val_end_utc: Optional[str] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write compiled Zarr store, leak-free split JSON, Train-only normalizer JSON, and WX-1 sample."""
    compiled_dir.mkdir(parents=True, exist_ok=True)
    order = np.argsort(epochs_s)
    epochs_s = epochs_s[order].astype(np.int64)
    states = states[order].astype(np.float32)
    # Deduplicate identical timestamps if half-year boundaries overlap
    uniq_mask = np.concatenate([[True], np.diff(epochs_s) > 0])
    epochs_s = epochs_s[uniq_mask]
    states = states[uniq_mask]

    split = build_chronological_splits(
        epochs_s,
        min_buffer_days=14,
        min_val_days=365,
        train_end_utc=train_end_utc,
        val_end_utc=val_end_utc,
    )

    cos_w = np.maximum(np.cos(np.radians(spec.lat2d)), 0.01) if spec.is_spherical else np.ones_like(spec.lat2d)
    norm = PerLevelSINormalizer(domain_family=domain_family)
    norm.fit(
        states[split.train_idx],
        epochs_s[split.train_idx],
        allowed_max_train_ts=split.train_end_epoch,
        spatial_weights=cos_w,
        lsm=lsm,
    )

    zarr_path = compiled_dir / f"{domain_family}.zarr"
    grp = zarr.open_group(str(zarr_path), mode="w")
    t_len, c_len, ny, nx = states.shape
    chunk_t = min(32, max(1, t_len))
    z_st = grp.create_array("state", shape=(t_len, c_len, ny, nx), chunks=(chunk_t, c_len, ny, nx), dtype="float32")
    for t0 in range(0, t_len, 256):
        z_st[t0 : t0 + 256] = states[t0 : t0 + 256]
    grp.create_array("epoch_s", shape=(t_len,), chunks=(t_len,), dtype="int64")[:] = epochs_s
    grp.create_array("static", shape=(C_STATIC, ny, nx), chunks=(C_STATIC, ny, nx), dtype="float32")[:] = static_4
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
) -> Path:
    """Download one year of 6-hourly 1.5deg WB2 ERA5 surface fields over Europe (`45..60N, -12..18E`) to `.npz`."""
    out_p = raw_dir / f"wb2_240_sfc_eu_{yr}.npz"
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

            lat_mask = (lats >= 45.0) & (lats <= 60.0)
            lon_mask = (lons_180 >= -12.0) & (lons_180 <= 18.0)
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
            logger.warning("[lam_bnl_ns_de_2p5km] WB2 240x121 year %d attempt %d failed: %s", yr, attempt, exc)
            if attempt < 3:
                time.sleep(5 * attempt)
    raise RuntimeError(f"Failed downloading WB2 240x121 surface year {yr}: {last_exc}")


def build_era5_lam_dataset(
    data_root: Path = DEFAULT_AI_DATA_ROOT,
    *,
    wb2_years: Sequence[int] = tuple(range(2018, 2024)),
    force_recompile: bool = False,
    # Retained for API compatibility with optional callers
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    max_cds_workers: int = 1,
) -> Dict[str, Any]:
    """Assemble 5+ year 6-hourly European ERA5 on 64x64 LCC using zero-queue ARCO/WB2 (3D synoptic + 1.5deg terrain-adjusted surface)."""
    compiled_dir = data_root / "compiled"
    split_json = compiled_dir / "lam_bnl_ns_de_2p5km_split.json"
    zarr_p = compiled_dir / "lam_bnl_ns_de_2p5km.zarr"
    norm_p = compiled_dir / "lam_bnl_ns_de_2p5km_normalizer.json"
    if not force_recompile and zarr_p.exists() and split_json.is_file() and norm_p.is_file():
        logger.info("[lam_bnl_ns_de_2p5km] Reusing compiled Zarr at %s", zarr_p)
        return {
            "zarr_path": str(zarr_p),
            "normalizer_path": str(norm_p),
            "split_path": str(split_json),
            "split": json.loads(split_json.read_text(encoding="utf-8")),
        }

    years_eff = tuple(range(start_year, end_year + 1)) if (start_year is not None and end_year is not None) else tuple(wb2_years)
    raw_dir = data_root / "raw_era5_lam"
    raw_global_dir = data_root / "raw_era5_global"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_global_dir.mkdir(parents=True, exist_ok=True)

    spec_c = build_analysis_domain_spec("lam_bnl_ns_de_2p5km", nz=65)
    base_spec = get_domain_spec("lam_bnl_ns_de_2p5km", nz=65)
    hs_fine, ss_fine = build_domain_static_fields(base_spec)
    iy = np.round(np.linspace(0, base_spec.ny - 1, spec_c.ny)).astype(np.int64)
    ix = np.round(np.linspace(0, base_spec.nx - 1, spec_c.nx)).astype(np.int64)
    hs_c = hs_fine[np.ix_(iy, ix)].astype(np.float32)
    lsm_c = ss_fine["lsm"][np.ix_(iy, ix)].astype(np.float32)
    static_4 = _build_static_conditioning(spec_c, hs_c, lsm_c)

    # Reuse raw_era5_global/wb2_64x32_{yr}.npz for 3D synoptic fields, download WB2 240x121 European surface fields
    wb2_3d_files: Dict[int, Path] = {}
    wb2_sfc_files: Dict[int, Path] = {}
    logger.info("[lam_bnl_ns_de_2p5km] Fetching ARCO/WB2 240x121 Europe surface + 64x32 3D synoptic for %s...", list(years_eff))
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_sfc = {pool.submit(_fetch_wb2_240_surface_year, yr, raw_dir): yr for yr in years_eff}
        f_3d = {pool.submit(_fetch_wb2_global_zarr_year, yr, raw_global_dir): yr for yr in years_eff}
        for fut in as_completed(list(f_sfc.keys()) + list(f_3d.keys())):
            if fut in f_sfc:
                yr = f_sfc[fut]
                wb2_sfc_files[yr] = fut.result()
                logger.info("[lam_bnl_ns_de_2p5km] WB2 240x121 EU surface ready: %d", yr)
            else:
                yr = f_3d[fut]
                wb2_3d_files[yr] = fut.result()
                logger.info("[lam_bnl_ns_de_2p5km] WB2 64x32 3D synoptic ready: %d", yr)

    stencil_3d = None
    stencil_sfc = None
    hs_era5_c = None
    epoch_chunks: List[np.ndarray] = []
    state_chunks: List[np.ndarray] = []

    for yr in sorted(years_eff):
        with np.load(wb2_3d_files[yr]) as npz3, np.load(wb2_sfc_files[yr]) as npzs:
            ep3 = np.asarray(npz3["epoch_s"], dtype=np.int64)
            eps = np.asarray(npzs["epoch_s"], dtype=np.int64)
            common_ep, idx3, idxs = np.intersect1d(ep3, eps, return_indices=True)
            if common_ep.size == 0:
                continue
            if stencil_3d is None:
                stencil_3d = _precompute_bilinear_stencil(
                    npz3["lat"], npz3["lon"], spec_c.lat2d, spec_c.lon2d, periodic_lon=True
                )
            if stencil_sfc is None:
                stencil_sfc = _precompute_bilinear_stencil(
                    npzs["lat"], npzs["lon"], spec_c.lat2d, spec_c.lon2d, periodic_lon=False
                )
                z_sfc_raw = np.asarray(npzs["z_sfc"], dtype=np.float32)
                if z_sfc_raw.ndim == 3:
                    z_sfc_raw = z_sfc_raw[0]
                hs_era5_c = _apply_stencil(np.maximum(z_sfc_raw / np.float32(GRAVITY_M_S2), 0.0), stencil_sfc)

            nt = len(common_ep)
            st_arr = np.zeros((nt, C_STATE, spec_c.ny, spec_c.nx), dtype=np.float32)
            t3_src = np.asarray(npz3["t"][idx3], dtype=np.float32)
            q3_src = np.maximum(np.asarray(npz3["q"][idx3], dtype=np.float32), 1e-8)
            st_arr[:, VAR3D_SLICES["T"]] = _apply_stencil(t3_src, stencil_3d)
            st_arr[:, VAR3D_SLICES["u"]] = _apply_stencil(np.asarray(npz3["u"][idx3], dtype=np.float32), stencil_3d)
            st_arr[:, VAR3D_SLICES["v"]] = _apply_stencil(np.asarray(npz3["v"][idx3], dtype=np.float32), stencil_3d)
            st_arr[:, VAR3D_SLICES["qv"]] = np.maximum(_apply_stencil(q3_src, stencil_3d), 1e-8)
            qc_3d, qr_3d = _estimate_qc_qr_proxy(
                st_arr[:, VAR3D_SLICES["T"]],
                st_arr[:, VAR3D_SLICES["qv"]],
                _apply_stencil(np.asarray(npz3["tcc"][idx3], dtype=np.float32), stencil_3d),
                _apply_stencil(np.asarray(npz3["tp6"][idx3], dtype=np.float32), stencil_3d),
            )
            st_arr[:, VAR3D_SLICES["qc"]] = qc_3d
            st_arr[:, VAR3D_SLICES["qr"]] = qr_3d

            # 1.5deg European surface fields + hydrostatic & lapse-rate adjustment to LAM orography hs_c
            sp_i = _apply_stencil(np.asarray(npzs["sp"][idxs], dtype=np.float32), stencil_sfc)
            t2_i = _apply_stencil(np.asarray(npzs["t2m"][idxs], dtype=np.float32), stencil_sfc)
            d2_i = _apply_stencil(np.asarray(npzs["d2m"][idxs], dtype=np.float32), stencil_sfc)
            u10_i = _apply_stencil(np.asarray(npzs["u10"][idxs], dtype=np.float32), stencil_sfc)
            v10_i = _apply_stencil(np.asarray(npzs["v10"][idxs], dtype=np.float32), stencil_sfc)
            sst_raw = np.asarray(npzs["sst"][idxs], dtype=np.float32)
            t2_raw = np.asarray(npzs["t2m"][idxs], dtype=np.float32)
            sst_filled = np.where(np.isfinite(sst_raw), sst_raw, np.clip(t2_raw, 271.15, 310.0))
            sst_i = np.clip(_apply_stencil(sst_filled, stencil_sfc), 271.15, 310.0)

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

            epoch_chunks.append(common_ep)
            state_chunks.append(st_arr)
            logger.info("[lam_bnl_ns_de_2p5km] Assembled year %d (%d steps)", yr, nt)

    epochs_all = np.concatenate(epoch_chunks, axis=0)
    states_all = np.concatenate(state_chunks, axis=0)
    # 5.03 yrs (2018-01-01..2023-01-10): Train 2018..2020 (3 yrs), 14d buffer, Val 2021-01-15..2022-01-15 (4 seasons), 14d buffer, Test 2022-01-30..2023-01-10
    return _write_compiled_zarr_and_wx1(
        compiled_dir,
        "lam_bnl_ns_de_2p5km",
        spec_c,
        epochs_all,
        states_all,
        static_4,
        hs_c,
        lsm_c,
        train_end_utc="2020-12-31T18:00:00Z",
        val_end_utc="2022-01-15T18:00:00Z",
        extra_meta={"source": "ARCO/WB2 240x121 EU sfc + 64x32 3D synoptic -> LCC 64x64"},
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
    wb2_years: Sequence[int] = tuple(range(2018, 2024)),
    cds_extra_years: Sequence[int] = (),
    fetch_cds_extra: bool = False,
    force_recompile: bool = False,
) -> Dict[str, Any]:
    """Build 5+ year (2018-01-01..2023-01-10) 6-hourly global dataset on 32x64 grid from ARCO/WB2."""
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

    raw_dir = data_root / "raw_era5_global"
    raw_dir.mkdir(parents=True, exist_ok=True)
    spec_g = build_analysis_domain_spec("d1_global", nz=65)

    # 1. Fetch WeatherBench2 64x32 years in parallel (2 workers saturate 1.1 MB/s downlink cleanly)
    wb2_files: Dict[int, Path] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(_fetch_wb2_global_zarr_year, yr, raw_dir): yr for yr in wb2_years}
        for fut in as_completed(futs):
            yr = futs[fut]
            wb2_files[yr] = fut.result()
            logger.info("[d1_global] WB2 64x32 ready for year %d", yr)

    # 2. Optionally fetch CDS extra years sequentially at [5.625, 5.625] coarse global grid (+ clwc/crwc!)
    cds_yr_files: List[Tuple[int, List[Path], List[Path]]] = []
    if fetch_cds_extra and cds_extra_years:
        pl_vars_g = [
            "temperature",
            "u_component_of_wind",
            "v_component_of_wind",
            "specific_humidity",
            "specific_cloud_liquid_water_content",
            "specific_rain_water_content",
        ]
        sfc_vars_g = [
            "surface_pressure",
            "2m_temperature",
            "2m_dewpoint_temperature",
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
            "sea_surface_temperature",
            "skin_temperature",
        ]
        plev_strs = [str(int(round(p))) for p in AI_PLEV_HPA]
        pl_bimonths = [[f"{m:02d}", f"{m + 1:02d}"] for m in range(1, 13, 2)]
        sfc_halves = [[f"{m:02d}" for m in range(1, 7)], [f"{m:02d}" for m in range(7, 13)]]
        for yr in cds_extra_years:
            pl_paths: List[Path] = []
            sfc_paths: List[Path] = []
            try:
                for mos in pl_bimonths:
                    pl_paths.extend(
                        download_cds_era5_adaptive(
                            "reanalysis-era5-pressure-levels",
                            pl_vars_g,
                            yr,
                            mos,
                            raw_dir / "era5_glob_pl",
                            pressure_levels=plev_strs,
                            grid=[5.625, 5.625],
                        )
                    )
                for mos in sfc_halves:
                    sfc_paths.extend(
                        download_cds_era5_adaptive(
                            "reanalysis-era5-single-levels",
                            sfc_vars_g,
                            yr,
                            mos,
                            raw_dir / "era5_glob_sfc",
                            grid=[5.625, 5.625],
                        )
                    )
                if pl_paths and sfc_paths:
                    cds_yr_files.append((yr, pl_paths, sfc_paths))
                    logger.info("[d1_global] CDS 5.625deg ready for year %d", yr)
            except Exception as exc:
                logger.warning("[d1_global] CDS extra year %d skipped (%s); WB2 years still valid.", yr, exc)

    epoch_chunks: List[np.ndarray] = []
    state_chunks: List[np.ndarray] = []
    hs_g: Optional[np.ndarray] = None
    lsm_g: Optional[np.ndarray] = None

    for yr in sorted(wb2_files):
        with np.load(wb2_files[yr]) as npz:
            ep = np.asarray(npz["epoch_s"], dtype=np.int64)
            nt = len(ep)
            if hs_g is None:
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

            epoch_chunks.append(ep)
            state_chunks.append(st_arr)

    cds_stencil = None
    has_2025_cds = False
    for yr, pl_paths, sfc_paths in cds_yr_files:
        pl_dss = [_std_cds_coords(d) for p in pl_paths if p.is_file() for d in _open_cds_netcdf_or_zip(p)]
        sfc_dss = [_std_cds_coords(d) for p in sfc_paths if p.is_file() for d in _open_cds_netcdf_or_zip(p)]
        if not pl_dss or not sfc_dss:
            continue
        ds_pl = (xr.combine_by_coords(pl_dss, combine_attrs="override") if len(pl_dss) > 1 else pl_dss[0]).sel(level=list(AI_PLEV_HPA), method="nearest")
        ds_sfc = xr.combine_by_coords(sfc_dss, combine_attrs="override") if len(sfc_dss) > 1 else sfc_dss[0]
        common_t = np.intersect1d(ds_pl["time"].values, ds_sfc["time"].values)
        ds_pl = ds_pl.sel(time=common_t)
        ds_sfc = ds_sfc.sel(time=common_t)
        if cds_stencil is None:
            cds_stencil = _precompute_bilinear_stencil(
                ds_pl["latitude"].values,
                ds_pl["longitude"].values,
                spec_g.lat2d,
                spec_g.lon2d,
                periodic_lon=True,
            )
        nt = len(common_t)
        st_arr = np.zeros((nt, C_STATE, spec_g.ny, spec_g.nx), dtype=np.float32)
        for v_src, s_key in (("t", "T"), ("u", "u"), ("v", "v"), ("q", "qv"), ("clwc", "qc"), ("crwc", "qr")):
            st_arr[:, VAR3D_SLICES[s_key]] = _apply_stencil(np.asarray(ds_pl[v_src].values, dtype=np.float32), cds_stencil)
        for key in ("qv", "qc", "qr"):
            np.maximum(st_arr[:, VAR3D_SLICES[key]], 1e-8 if key == "qv" else 0.0, out=st_arr[:, VAR3D_SLICES[key]])
        sp_g = _apply_stencil(np.asarray(ds_sfc["sp"].values, dtype=np.float32), cds_stencil)
        t2_g = _apply_stencil(np.asarray(ds_sfc["t2m"].values, dtype=np.float32), cds_stencil)
        d2_g = _apply_stencil(np.asarray(ds_sfc["d2m"].values, dtype=np.float32), cds_stencil)
        sst_raw = np.asarray(ds_sfc["sst"].values, dtype=np.float32)
        skt_raw = np.asarray(ds_sfc["skt"].values, dtype=np.float32)
        sst_g = np.clip(_apply_stencil(np.where(np.isfinite(sst_raw), sst_raw, skt_raw), cds_stencil), 271.15, 310.0)
        st_arr[:, VAR2D_IDX["ps"]] = sp_g
        st_arr[:, VAR2D_IDX["t2m"]] = t2_g
        st_arr[:, VAR2D_IDX["q2m"]] = _q_from_dewpoint_pa(d2_g, sp_g, t_k=t2_g).astype(np.float32)
        st_arr[:, VAR2D_IDX["u10"]] = _apply_stencil(np.asarray(ds_sfc["u10"].values, dtype=np.float32), cds_stencil)
        st_arr[:, VAR2D_IDX["v10"]] = _apply_stencil(np.asarray(ds_sfc["v10"].values, dtype=np.float32), cds_stencil)
        st_arr[:, VAR2D_IDX["sst"]] = sst_g
        epoch_chunks.append(np.asarray(common_t, dtype="datetime64[s]").astype(np.int64))
        state_chunks.append(st_arr)
        if yr >= 2025:
            has_2025_cds = True

    assert hs_g is not None and lsm_g is not None
    static_4 = _build_static_conditioning(spec_g, hs_g, lsm_g)
    epochs_all = np.concatenate(epoch_chunks, axis=0)
    states_all = np.concatenate(state_chunks, axis=0)

    if has_2025_cds:
        tr_end, va_end = "2022-12-31T18:00:00Z", "2024-01-15T18:00:00Z"
    else:
        tr_end, va_end = "2020-12-31T18:00:00Z", "2022-01-15T18:00:00Z"

    return _write_compiled_zarr_and_wx1(
        compiled_dir,
        "d1_global",
        spec_g,
        epochs_all,
        states_all,
        static_4,
        hs_g,
        lsm_g,
        train_end_utc=tr_end,
        val_end_utc=va_end,
        extra_meta={"source": "WB2/ARCO-ERA5 64x32"},
    )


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
    min_year: int = 2016,
    max_year: int = 2026,
) -> pd.DataFrame:
    """Download & parse official KNMI hourly station archives (`cdn.knmi.nl`) for 6-hourly synoptic times."""
    kdir = raw_obs_dir / "knmi"
    kdir.mkdir(parents=True, exist_ok=True)
    cache_pq = kdir / "knmi_hourly_compiled.parquet"
    if cache_pq.is_file() and cache_pq.stat().st_size > 10_000:
        return pd.read_parquet(cache_pq)

    decades = ["2011-2020", "2021-2030"]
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
    min_year: int = 2016,
    max_year: int = 2026,
) -> pd.DataFrame:
    """Download & parse DWD CDC historical + recent hourly archives (TU, P0, FF)."""
    ddir = raw_obs_dir / "dwd"
    ddir.mkdir(parents=True, exist_ok=True)
    cache_pq = ddir / "dwd_cdc_hourly_compiled.parquet"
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


def harvest_cmems_marine_archive(
    raw_obs_dir: Path,
    *,
    bbox: Tuple[float, float, float, float] = (47.0, 58.0, -5.0, 13.0),
    years: Sequence[int] = tuple(range(2019, 2027)),
    tag: str = "lam",
) -> pd.DataFrame:
    """Fetch multi-year Copernicus Marine 013_030 (`history` + `monthly`) keeping raw `value_qc in {1,2,3,4}`."""
    cdir = raw_obs_dir / "cmems"
    cdir.mkdir(parents=True, exist_ok=True)
    cache_pq = cdir / f"cmems_013_030_{tag}_compiled.parquet"
    if cache_pq.is_file() and cache_pq.stat().st_size > 2_000:
        return pd.read_parquet(cache_pq)

    import copernicusmarine

    req_vars = ["TEMP", "ATMS", "DRYT", "DEWT", "WSPD", "WDIR"]
    windows: List[Tuple[str, str, str, str]] = []
    for yr in years:
        if yr <= 2025:
            windows.append((f"{yr}_h1", "history", f"{yr}-01-01T00:00:00", f"{yr}-06-30T23:59:59"))
            windows.append((f"{yr}_h2", "history", f"{yr}-07-01T00:00:00", f"{yr}-12-31T23:59:59"))
        else:
            windows.append((f"{yr}_m1", "monthly", f"{yr}-01-01T00:00:00", f"{yr}-06-30T23:59:59"))
            windows.append((f"{yr}_m2", "monthly", f"{yr}-07-01T00:00:00", f"{yr}-10-31T23:59:59"))

    def _fetch_win(w):
        wtag, part, s_dt, e_dt = w
        w_pq = cdir / f"cmems_raw_{tag}_{wtag}.parquet"
        if w_pq.is_file():
            return pd.read_parquet(w_pq)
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
            if df_w is None or len(df_w) == 0:
                return pd.DataFrame()
            df_w.to_parquet(w_pq, index=False)
            return df_w
        except Exception as exc:
            logger.warning("[obs/cmems] Window %s skipped: %s", wtag, exc)
            return pd.DataFrame()

    raw_dfs: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for df_w in pool.map(_fetch_win, windows):
            if df_w is not None and len(df_w) > 0:
                raw_dfs.append(df_w)

    if not raw_dfs:
        df_empty = _empty_obs_df()
        df_empty.to_parquet(cache_pq, index=False)
        return df_empty

    work = pd.concat(raw_dfs, ignore_index=True)
    work["qc_i"] = pd.to_numeric(work["value_qc"], errors="coerce")
    work = work[work["qc_i"].isin([1, 2, 3, 4])].copy()
    work["lat_f"] = pd.to_numeric(work["latitude"], errors="coerce")
    work["lon_f"] = pd.to_numeric(work["longitude"], errors="coerce")
    work["val_f"] = pd.to_numeric(work["value"], errors="coerce")
    t_parsed = pd.to_datetime(work["time"], utc=True, errors="coerce")
    work["ep_raw"] = (t_parsed - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    work = work[work["lat_f"].notna() & work["lon_f"].notna() & work["val_f"].notna() & work["ep_raw"].notna()].copy()
    # Snap to nearest 6-hourly synoptic window within +-90 min
    syn = np.round(work["ep_raw"].to_numpy(dtype=np.float64) / 21_600.0) * 21_600.0
    work["syn_ep"] = syn.astype(np.int64)
    work["dt_abs"] = np.abs(work["ep_raw"] - syn)
    work = work[work["dt_abs"] <= 5400.0].copy()
    work["lon_f"] = ((work["lon_f"] + 180.0) % 360.0) - 180.0
    work["var_s"] = work["variable"].astype(str)
    work["sid"] = "cmems_" + work["platform_id"].astype(str)
    work = work.sort_values("dt_abs").drop_duplicates(subset=["sid", "syn_ep", "var_s"], keep="first")

    rows: List[Dict[str, Any]] = []
    # Pair WSPD/WDIR cleanly
    w_df = work[work["var_s"].isin(["WSPD", "WDIR"])].pivot_table(
        index=["sid", "syn_ep", "lat_f", "lon_f"],
        columns="var_s",
        values=["val_f", "qc_i"],
        aggfunc="first",
    )
    if "WSPD" in w_df.columns.get_level_values(1) and "WDIR" in w_df.columns.get_level_values(1):
        for (sid, syn_ep, lat_f, lon_f), r in w_df.iterrows():
            ws = r[("val_f", "WSPD")]
            wd = r[("val_f", "WDIR")]
            qc_w = max(int(r[("qc_i", "WSPD")]), int(r[("qc_i", "WDIR")])) if (pd.notna(r[("qc_i", "WSPD")]) and pd.notna(r[("qc_i", "WDIR")])) else 4
            if pd.notna(ws) and pd.notna(wd) and 0.0 <= ws <= 75.0 and 0.0 <= wd <= 360.0:
                rad = math.radians(float(wd))
                rows.append({"epoch_s": int(syn_ep), "lat": float(lat_f), "lon": float(lon_f), "elev_m": 0.0, "pressure_pa": np.nan,
                             "var_type": "u_geo", "value": -float(ws) * math.sin(rad), "sigma_obs": 1.8, "provider": "cmems", "station_id": sid, "provider_qc": qc_w})
                rows.append({"epoch_s": int(syn_ep), "lat": float(lat_f), "lon": float(lon_f), "elev_m": 0.0, "pressure_pa": np.nan,
                             "var_type": "v_geo", "value": -float(ws) * math.cos(rad), "sigma_obs": 1.8, "provider": "cmems", "station_id": sid, "provider_qc": qc_w})

    for row in work[~work["var_s"].isin(["WSPD", "WDIR"])].itertuples(index=False):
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

    df_out = _finalize_obs_df(rows)
    df_out.to_parquet(cache_pq, index=False)
    logger.info("[obs/cmems_%s] Harvested %d rows (qc3/4=%d)", tag, len(df_out), int((df_out["provider_qc"] >= 3).sum()) if len(df_out) else 0)
    return df_out


def harvest_igra2_radiosondes(
    raw_obs_dir: Path,
    *,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    max_stations: int = 80,
    min_year: int = 2016,
    max_year: int = 2026,
    tag: str = "lam",
) -> pd.DataFrame:
    """Download & parse IGRA2 radiosondes at canonical pressure levels (`T_ua, qv, u_geo, v_geo`)."""
    idir = raw_obs_dir / "igra2"
    idir.mkdir(parents=True, exist_ok=True)
    cache_pq = idir / f"igra2_{tag}_compiled.parquet"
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
    years: Sequence[int] = tuple(range(2016, 2024)),
    lam_bbox: Tuple[float, float, float, float] = (47.0, 58.0, -5.0, 13.0),
    max_global_stations: int = 360,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stream WeatherBench2 monthly METAR Parquet (`00/06/12/18Z`) for both LAM and thinned global sets."""
    mdir = raw_obs_dir / "metar"
    mdir.mkdir(parents=True, exist_ok=True)
    lam_pq = mdir / "metar_lam_compiled.parquet"
    glob_pq = mdir / "metar_global_compiled.parquet"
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
    data_root: Path | str = DEFAULT_AI_DATA_ROOT,
    *,
    domains: Sequence[str] = ("lam_bnl_ns_de_2p5km", "d1_global"),
    include_metar: bool = True,
    include_cmems: bool = True,
    force_recompile: bool = False,
) -> Dict[str, Any]:
    """Orchestrate full multi-year real ERA5 + observation collection and leak-free compilation."""
    root = Path(data_root)
    raw_obs = root / "raw_obs"
    compiled = root / "compiled"
    raw_obs.mkdir(parents=True, exist_ok=True)
    compiled.mkdir(parents=True, exist_ok=True)

    doms = {resolve_domain_family(d) for d in domains}
    summary: Dict[str, Any] = {"data_root": str(root)}
    obs_years = tuple(range(2018, 2024))

    # Build Global ERA5 first (so d1_global training can start immediately in parallel with LAM download)
    if "d1_global" in doms:
        summary["d1_global"] = build_era5_global_dataset(root, wb2_years=obs_years, force_recompile=force_recompile)

    # Multi-year real observations (2018-2023 aligned to ERA5 span)
    df_knmi = harvest_knmi_hourly_archive(raw_obs, min_year=2018, max_year=2023)
    df_dwd = harvest_dwd_cdc_hourly_archive(raw_obs, min_year=2018, max_year=2023)

    if "d1_global" in doms:
        df_igra_glb = harvest_igra2_radiosondes(raw_obs, bbox=None, max_stations=96, min_year=2018, max_year=2023, tag="global")
        df_cmems_glb = (
            harvest_cmems_marine_archive(raw_obs, bbox=(35.0, 62.0, -45.0, 15.0), years=obs_years, tag="natl")
            if include_cmems
            else _empty_obs_df()
        )
    else:
        df_igra_glb, df_cmems_glb = _empty_obs_df(), _empty_obs_df()

    if "lam_bnl_ns_de_2p5km" in doms:
        df_cmems_lam = (
            harvest_cmems_marine_archive(raw_obs, bbox=(47.0, 58.0, -5.0, 13.0), years=obs_years, tag="lam")
            if include_cmems
            else _empty_obs_df()
        )
        df_igra_lam = harvest_igra2_radiosondes(raw_obs, bbox=(47.0, 58.0, -5.0, 13.0), max_stations=24, min_year=2018, max_year=2023, tag="lam")
    else:
        df_cmems_lam, df_igra_lam = _empty_obs_df(), _empty_obs_df()

    if include_metar:
        df_metar_lam, df_metar_glb = harvest_wb2_metar_archive(raw_obs, years=obs_years)
    else:
        df_metar_lam, df_metar_glb = _empty_obs_df(), _empty_obs_df()

    if "d1_global" in doms:
        glb_obs = pd.concat([df_igra_glb, df_cmems_glb, df_metar_glb, df_knmi, df_dwd], ignore_index=True)
        glb_obs = glb_obs.sort_values("epoch_s").reset_index(drop=True)
        obs_glb_pq = compiled / "obs_global.parquet"
        glb_obs.to_parquet(obs_glb_pq, index=False)
        _write_obs_sample_wx1(glb_obs, compiled / "obs_global_sample.wx1", "obs_global_sample")
        summary["obs_global"] = {
            "path": str(obs_glb_pq),
            "n_rows": int(len(glb_obs)),
            "by_provider": {str(k): int(v) for k, v in glb_obs["provider"].value_counts().to_dict().items()} if len(glb_obs) else {},
        }

    if "lam_bnl_ns_de_2p5km" in doms:
        summary["lam_bnl_ns_de_2p5km"] = build_era5_lam_dataset(root, wb2_years=obs_years, force_recompile=force_recompile)
        lam_obs = pd.concat([df_knmi, df_dwd, df_cmems_lam, df_igra_lam, df_metar_lam], ignore_index=True)
        lam_obs = lam_obs.sort_values("epoch_s").reset_index(drop=True)
        obs_lam_pq = compiled / "obs_lam.parquet"
        lam_obs.to_parquet(obs_lam_pq, index=False)
        _write_obs_sample_wx1(lam_obs, compiled / "obs_lam_sample.wx1", "obs_lam_sample")
        summary["obs_lam"] = {
            "path": str(obs_lam_pq),
            "n_rows": int(len(lam_obs)),
            "by_provider": {str(k): int(v) for k, v in lam_obs["provider"].value_counts().to_dict().items()} if len(lam_obs) else {},
        }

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
