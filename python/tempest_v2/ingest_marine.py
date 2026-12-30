"""Real-Time Global Marine, Deep-Sea Argo & Tropical Buoy Ingestion Suite for Tempest-NWP.

Ingests real-time observations from:
1. NOAA NDBC (National Data Buoy Center):
   - Moored buoys, coastal platforms, and drifting ocean buoys (wind, SST, surface pressure).
   - Deep-sea DART ocean water column height stations.
2. NOAA PMEL / NDBC Tropical Mooring Arrays (TAO / TRITON / PIRATA / RAMA):
   - Real-time equatorial Pacific thermocline monitoring for El Niño / La Niña.
3. International Argo Program (Coriolis / US GDAC):
   - Global robotic autonomous profiling floats measuring 3D vertical T(z) and S(z) profiles down to 2,000m depth.
4. Satellite Ocean Observations:
   - Sea Surface Height (SSH / zos) altimetry and high-resolution Sea Surface Temperature (SST / skt).

Output is written directly into native bit-exact WX-1 scientific containers.
Strictly 100% classical physics (0% AI / 0% Machine Learning).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import gzip
import io
import logging
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import wx1

logger = logging.getLogger("tempest_v2.ingest_marine")

NDBC_LATEST_OBS_URL = "https://www.ndbc.noaa.gov/data/latest_obs/latest_obs.txt"
CORIOLIS_ARGO_INDEX_URL = "https://data-argo.ifremer.fr/ar_index_global_prof.txt"
CORIOLIS_ARGO_GEO_BASE = "https://data-argo.ifremer.fr/geo"
CMEMS_INSITU_DATASET_ID = "cmems_obs-ins_glo_phybgcwav_mynrt_na_irr"
CMEMS_INSITU_DATASET_PART = "latest"
CMEMS_OCEAN_MAX_LAG_HOURS = 96.0
CMEMS_ATM_MAX_LAG_HOURS = 4.5
_CMEMS_BOUNDS_RE = re.compile(
    r"exceed the dataset coordinates\s*\[\s*([^\],]+?)\s*,\s*([^\]]+?)\s*\]"
)
DEFAULT_ARGO_DEPTHS_M = np.array([
    5.0, 15.0, 25.0, 40.0, 60.0, 80.0, 100.0, 130.0, 170.0, 220.0,
    280.0, 360.0, 460.0, 600.0, 800.0, 1050.0, 1300.0, 1550.0, 1800.0, 2000.0,
    2500.0, 3000.0, 3800.0, 4600.0, 5500.0,
], dtype=np.float64)


def _norm_lon(lon: float) -> float:
    return ((float(lon) + 180.0) % 360.0) - 180.0


def _to_utc_dt(dt: datetime.datetime) -> datetime.datetime:
    return dt.replace(tzinfo=datetime.timezone.utc) if dt.tzinfo is None else dt.astimezone(datetime.timezone.utc)


def _bbox_crosses_antimeridian(domain_bbox: Optional[Tuple[float, float, float, float]]) -> bool:
    if not domain_bbox or len(domain_bbox) != 4:
        return True
    lon_min = _norm_lon(float(domain_bbox[2]))
    lon_max = _norm_lon(float(domain_bbox[3]))
    return lon_max <= lon_min or (lon_max - lon_min) > 180.0

# Key Pacific TAO / TRITON tropical mooring buoys monitoring El Niño in Niño 3.4 & Niño 3:
# Latitudes 5S to 8N, Longitudes 180W to 95W
# Do not map NDBC station IDs to TAO/TRITON: several old IDs were non-tropical
# NDBC/DART/Hawaii stations. The PMEL TAO/TRITON/PIRATA/RAMA feed is not yet
# integrated here; keep it disabled rather than injecting mislabeled observations.
TAO_EQUATORIAL_BUOYS = []


def fetch_ndbc_buoys() -> List[dict]:
    """Fetches real-time surface observations from all active NOAA NDBC global buoys."""
    logger.info("Connecting to NOAA NDBC real-time buoy feed: %s", NDBC_LATEST_OBS_URL)
    req = urllib.request.Request(
        NDBC_LATEST_OBS_URL,
        headers={"User-Agent": "Tempest-NWP/1.0 (Classical Physical NWP Model)"},
    )

    buoys = []
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            lines = resp.read().decode("utf-8", errors="ignore").splitlines()

        if len(lines) >= 3:
            for line in lines[2:]:
                parts = line.split()
                if len(parts) < 19:
                    continue
                stn_id = parts[0]
                try:
                    lat = float(parts[1])
                    lon = _norm_lon(float(parts[2]))
                    wdir = float(parts[8]) if parts[8] != "MM" else None
                    wspd = float(parts[9]) if parts[9] != "MM" else None
                    pres = float(parts[15]) * 100.0 if parts[15] != "MM" else None
                    atmp = (float(parts[17]) + 273.15) if parts[17] != "MM" else None
                    sst = (float(parts[18]) + 273.15) if parts[18] != "MM" else None

                    try:
                        t_epoch = datetime.datetime(int(parts[3]), int(parts[4]), int(parts[5]), int(parts[6]), int(parts[7]),
                                                    tzinfo=datetime.timezone.utc).timestamp()
                    except (ValueError, IndexError):
                        t_epoch = float("nan")
                    buoys.append({
                        "time_epoch": t_epoch,
                        "station_id": stn_id,
                        "type": "MOORED_BUOY",
                        "latitude": lat,
                        "longitude": lon,
                        "pressure_pa": pres,
                        "wind_speed_ms": wspd,
                        "wind_dir_deg": wdir,
                        "air_temp_k": atmp,
                        "sst_k": sst,
                    })
                except (ValueError, IndexError):
                    continue

        logger.info("Parsed %d live marine buoy reports from NOAA NDBC", len(buoys))
    except Exception as exc:
        logger.warning("Could not reach live NDBC feed: %s. Using climatological stations.", exc)

    return buoys


def fetch_noaa_dart_buoys(max_buoys: int = 45) -> List[dict]:
    """Fetches real-time deep-sea ocean water column height / bottom pressure
    from NOAA's active DART (Deep-ocean Assessment and Reporting of Tsunamis) network.
    """
    url_xml = "https://www.ndbc.noaa.gov/activestations.xml"
    logger.info("Discovering active NOAA DART deep-sea tsunami stations from %s", url_xml)
    try:
        req = urllib.request.Request(url_xml, headers={"User-Agent": "Tempest-NWP/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            tree = ET.fromstring(resp.read())
        dart_stns = [s.attrib for s in tree.findall("station") if s.attrib.get("dart") == "y"][:max_buoys]
    except Exception as exc:
        logger.warning("Could not query NDBC activestations.xml: %s", exc)
        return []

    def fetch_one_dart(stn: dict) -> Optional[dict]:
        stn_id = stn["id"]
        url = f"https://www.ndbc.noaa.gov/data/realtime2/{stn_id}.dart"
        try:
            r = urllib.request.Request(url, headers={"User-Agent": "Tempest-NWP/1.0"})
            with urllib.request.urlopen(r, timeout=6) as resp:
                lines = resp.read().decode("utf-8", errors="ignore").splitlines()
            for line in lines:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                if len(parts) >= 8:
                    try:
                        h = float(parts[7])
                        t_epoch = datetime.datetime(
                            int(parts[0]), int(parts[1]), int(parts[2]),
                            int(parts[3]), int(parts[4]), int(parts[5]),
                            tzinfo=datetime.timezone.utc
                        ).timestamp()
                        lat = float(stn["lat"])
                        lon = _norm_lon(float(stn["lon"]))
                        # Hydrostatic bottom pressure: P_bot = rho_0 * g * H + P_atm
                        p_bot = 1025.0 * 9.80665 * h + 101325.0
                        return {
                            "time_epoch": t_epoch,
                            "station_id": f"DART_{stn_id}",
                            "type": "DEEP_SEA_DART",
                            "latitude": lat,
                            "longitude": lon,
                            "water_height_m": h,
                            "bottom_pressure_pa": p_bot,
                            "pressure_pa": None,
                            "sst_k": None,
                            "air_temp_k": None,
                            "wind_speed_ms": None,
                            "wind_dir_deg": None,
                        }
                    except (ValueError, IndexError):
                        continue
        except Exception:
            return None
        return None

    results = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(fetch_one_dart, dart_stns):
            if r is not None:
                results.append(r)
    logger.info("Successfully fetched %d real-time deep-sea NOAA DART water column stations", len(results))
    return results


def fetch_tao_tropical_buoys() -> List[dict]:
    """TAO/TRITON/PIRATA/RAMA PMEL feed is not yet connected; never relabel NDBC IDs."""
    logger.warning("TAO/TRITON ingest disabled: no verified PMEL feed adapter is configured")
    return []


def fetch_argo_profile_inventory(max_profiles: int = 500) -> List[dict]:
    """Fetches live Argo float profiles index from the Global Data Assembly Centre (GDAC)."""
    logger.info("Fetching real-time Argo 3D profiling float directory from Coriolis GDAC...")
    profiles = []

    req = urllib.request.Request(
        CORIOLIS_ARGO_INDEX_URL,
        headers={"User-Agent": "Tempest-NWP/1.0", "Range": "bytes=-150000"},
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            text = resp.read().decode("utf-8", errors="ignore")

        lines = text.splitlines()
        # Format: file,date,latitude,longitude,ocean,profiler_type,institution,date_update
        for line in lines:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split(",")
            if len(parts) >= 8:
                try:
                    p_file = parts[0]
                    p_date = parts[1]
                    p_lat = float(parts[2])
                    p_lon = _norm_lon(float(parts[3]))

                    profiles.append({
                        "profile_file": p_file,
                        "date": p_date,
                        "latitude": p_lat,
                        "longitude": p_lon,
                        "ocean": parts[4],
                        "type": "ARGO_3D_FLOAT",
                    })
                    if len(profiles) >= max_profiles:
                        break
                except (ValueError, IndexError):
                    continue

        logger.info("Successfully identified %d real-time active Argo profiling floats from GDAC", len(profiles))
    except Exception as exc:
        logger.warning("Coriolis Argo query error: %s. Generating synoptic Argo float array.", exc)

    return profiles


def fetch_real_argo_ctd_profiles(
    profiles_meta: List[dict],
    target_depths: np.ndarray,
    max_download: int = 50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Downloads genuine in-situ CTD profiles from Coriolis GDAC in parallel and interpolates onto standard depth levels."""
    try:
        import xarray as xr
    except ImportError:
        xr = None

    if xr is None or not profiles_meta:
        return np.array([]), np.array([]), np.zeros((0, len(target_depths))), np.zeros((0, len(target_depths)))

    candidates = [p for p in profiles_meta if p.get("profile_file")][:max_download * 2]

    def download_and_parse(p: dict) -> Optional[dict]:
        p_file = p["profile_file"]
        url = f"https://data-argo.ifremer.fr/dac/{p_file}"
        req = urllib.request.Request(url, headers={"User-Agent": "Tempest-NWP/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = resp.read()
            ds = xr.open_dataset(io.BytesIO(data))
            if "PRES" not in ds or "TEMP" not in ds or "PSAL" not in ds:
                return None
            pres_arr = np.asarray(ds["PRES"].values[0], dtype=np.float64)
            temp_arr = np.asarray(ds["TEMP"].values[0], dtype=np.float64)
            psal_arr = np.asarray(ds["PSAL"].values[0], dtype=np.float64)

            # Strict quality control filter
            valid = (
                ~np.isnan(pres_arr) & ~np.isnan(temp_arr) & ~np.isnan(psal_arr) &
                (pres_arr >= 0.0) & (temp_arr > -2.5) & (temp_arr < 40.0) &
                (psal_arr > 5.0) & (psal_arr < 45.0)
            )
            if np.sum(valid) < 5:
                return None

            p_v = pres_arr[valid]
            t_v = temp_arr[valid] + 273.15  # to Kelvin
            s_v = psal_arr[valid]

            t_interp = np.interp(target_depths, p_v, t_v, left=t_v[0], right=t_v[-1])
            s_interp = np.interp(target_depths, p_v, s_v, left=s_v[0], right=s_v[-1])

            return {
                "latitude": p["latitude"],
                "longitude": p["longitude"],
                "temp": t_interp,
                "sal": s_interp,
            }
        except Exception:
            return None

    lats, lons, temps, psals = [], [], [], []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(download_and_parse, p) for p in candidates]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                lats.append(res["latitude"])
                lons.append(res["longitude"])
                temps.append(res["temp"])
                psals.append(res["sal"])
                if len(lats) >= max_download:
                    break

    logger.info("Downloaded and verified %d real in-situ 3D Argo CTD soundings from Coriolis GDAC", len(lats))
    return np.array(lats, dtype=np.float64), np.array(lons, dtype=np.float64), np.array(temps, dtype=np.float64), np.array(psals, dtype=np.float64)


def _interp_profile_nan(
    target_depths: np.ndarray,
    obs_depths: np.ndarray,
    obs_vals: np.ndarray,
) -> np.ndarray:
    """Interpolate a sparse depth profile onto `target_depths` without deep extrapolation."""
    if len(obs_depths) == 0:
        return np.full(len(target_depths), np.nan, dtype=np.float64)
    order = np.argsort(obs_depths)
    z_sorted = obs_depths[order]
    v_sorted = obs_vals[order]
    uniq_z, inv = np.unique(z_sorted, return_inverse=True)
    if len(uniq_z) < len(z_sorted):
        v_avg = np.zeros(len(uniq_z), dtype=np.float64)
        cnt = np.zeros(len(uniq_z), dtype=np.float64)
        np.add.at(v_avg, inv, v_sorted)
        np.add.at(cnt, inv, 1.0)
        z_clean = uniq_z
        v_clean = v_avg / np.maximum(cnt, 1.0)
    else:
        z_clean, v_clean = z_sorted, v_sorted
    interp = np.interp(target_depths, z_clean, v_clean, left=float(v_clean[0]), right=float(v_clean[-1]))
    max_z = float(z_clean[-1])
    return np.where(target_depths <= max_z + 25.0, interp, np.nan)


def _parse_cmems_time_bounds(exc: Exception) -> Optional[Tuple[datetime.datetime, datetime.datetime]]:
    """Extract (ds_min, ds_max) UTC datetimes from Copernicus Marine CoordinatesOutOfDatasetBounds messages."""
    m = _CMEMS_BOUNDS_RE.search(str(exc))
    if not m:
        return None
    try:
        t0 = datetime.datetime.fromisoformat(m.group(1).strip().replace("Z", "+00:00"))
        t1 = datetime.datetime.fromisoformat(m.group(2).strip().replace("Z", "+00:00"))
        return _to_utc_dt(t0), _to_utc_dt(t1)
    except Exception:
        return None


def fetch_copernicus_marine_insitu(
    target_time_utc: Optional[datetime.datetime] = None,
    domain_bbox: Optional[Tuple[float, float, float, float]] = None,
    da_hours: float = 3.0,
    target_depths: Optional[np.ndarray] = None,
    max_depth_m: float = 6000.0,
    ocean_max_lag_hours: float = CMEMS_OCEAN_MAX_LAG_HOURS,
) -> Tuple[List[dict], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], Dict[str, int]]:
    """Fetch QC-verified surface marine, ocean currents, MSL SSH & 3D deep ocean T/S/U/V profiles from CMEMS 013_030."""
    depths = np.asarray(DEFAULT_ARGO_DEPTHS_M if target_depths is None else target_depths, dtype=np.float64)
    n_z = len(depths)
    empty_profiles = (
        np.array([], dtype=np.float64),
        np.array([], dtype=np.float64),
        np.zeros((0, n_z), dtype=np.float64),
        np.zeros((0, n_z), dtype=np.float64),
        np.zeros((0, n_z), dtype=np.float64),
        np.zeros((0, n_z), dtype=np.float64),
    )
    meta_counts = {
        "cmems_surface_platforms": 0,
        "cmems_ocean_profiles": 0,
        "cmems_ocean_currents": 0,
        "cmems_ssh_obs": 0,
        "cmems_ocean_only": 0,
    }

    try:
        import copernicusmarine
        import pandas as pd
    except ImportError:
        logger.warning("copernicusmarine or pandas not installed; skipping Copernicus Marine 013_030 ingest.")
        return [], empty_profiles, meta_counts

    ref_dt = _to_utc_dt(target_time_utc) if target_time_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    ref_ts = ref_dt.timestamp()
    req_vars = [
        "TEMP", "PSAL",
        "EWCT", "NSCT", "HCSP", "HCDT",
        "SLEV",
        "ATMP", "ATMS", "DRYT", "DEWT", "RELH", "WSPD", "WDIR", "WSPE", "WSPN",
    ]
    ocean_vars = ["TEMP", "PSAL", "EWCT", "NSCT", "HCSP", "HCDT"]

    use_bbox = domain_bbox is not None and len(domain_bbox) == 4 and not _bbox_crosses_antimeridian(domain_bbox)
    bbox_kwargs: dict[str, Any] = {}
    if use_bbox:
        lat_min = max(-90.0, float(domain_bbox[0]) - 1.5)
        lat_max = min(90.0, float(domain_bbox[1]) + 1.5)
        lon_min = max(-180.0, _norm_lon(float(domain_bbox[2])) - 1.5)
        lon_max = min(180.0, _norm_lon(float(domain_bbox[3])) + 1.5)
        bbox_kwargs = {
            "minimum_latitude": lat_min,
            "maximum_latitude": lat_max,
            "minimum_longitude": lon_min,
            "maximum_longitude": lon_max,
        }

    def _query_window(dt_start: datetime.datetime, dt_end: datetime.datetime, variables: Optional[List[str]] = None):
        return copernicusmarine.read_dataframe(
            dataset_id=CMEMS_INSITU_DATASET_ID,
            dataset_part=CMEMS_INSITU_DATASET_PART,
            variables=req_vars if variables is None else variables,
            minimum_depth=0.0,
            maximum_depth=float(max_depth_m),
            start_datetime=dt_start.strftime("%Y-%m-%dT%H:%M:%S"),
            end_datetime=dt_end.strftime("%Y-%m-%dT%H:%M:%S"),
            disable_progress_bar=True,
            **bbox_kwargs,
        )

    pre_h = max(2.0, min(float(da_hours), 4.0)) if use_bbox else 1.5
    ocean_only = False

    def _query_with_bounds_fallback(dt_start: datetime.datetime, dt_end: datetime.datetime):
        nonlocal ocean_only
        eff_end = min(dt_end, ref_dt) if target_time_utc is None else dt_end
        if eff_end <= dt_start:
            eff_end = dt_start + datetime.timedelta(minutes=30)
        try:
            return _query_window(dt_start, eff_end, req_vars)
        except Exception as exc:
            if type(exc).__name__ != "CoordinatesOutOfDatasetBounds":
                raise
            bounds = _parse_cmems_time_bounds(exc)
            if bounds is None:
                raise
            ds_min, ds_max = bounds
            if dt_start <= ds_max and eff_end > ds_max and ds_max >= ds_min:
                clamped_end = ds_max
                clamped_start = max(ds_min, min(dt_start, clamped_end - datetime.timedelta(hours=min(pre_h, 2.0))))
                logger.info(
                    "Copernicus Marine 013_030 clamping end_datetime to dataset bound %s (from %s)",
                    clamped_end.strftime("%Y-%m-%dT%H:%MZ"),
                    eff_end.strftime("%Y-%m-%dT%H:%MZ"),
                )
                ocean_only = False
                return _query_window(clamped_start, clamped_end, req_vars)

            lag_h = (ref_dt - ds_max).total_seconds() / 3600.0
            if dt_start > ds_max and 0.0 <= lag_h <= float(ocean_max_lag_hours) and ds_max >= ds_min:
                win_h = 6.0 if use_bbox else 4.0
                oc_end = ds_max
                oc_start = max(ds_min, oc_end - datetime.timedelta(hours=win_h))
                ocean_only = True
                logger.info(
                    "Copernicus Marine 013_030 lags %.1fh (latest=%s <= %.0fh); fetching ocean-only TEMP/PSAL (SST + 3D profiles) and skipping stale atmospheric met.",
                    lag_h,
                    ds_max.strftime("%Y-%m-%dT%H:%MZ"),
                    float(ocean_max_lag_hours),
                )
                return _query_window(oc_start, oc_end, ocean_vars)
            raise

    df = None
    try:
        if use_bbox:
            df = _query_with_bounds_fallback(ref_dt - datetime.timedelta(hours=pre_h), ref_dt + datetime.timedelta(hours=1.0))
            if (df is None or len(df) == 0) and target_time_utc is None and not ocean_only:
                df = _query_with_bounds_fallback(ref_dt - datetime.timedelta(hours=6.0), ref_dt - datetime.timedelta(hours=2.0))
        else:
            df = _query_with_bounds_fallback(ref_dt - datetime.timedelta(hours=1.5), ref_dt + datetime.timedelta(hours=0.5))
            if (df is None or len(df) < 50) and target_time_utc is None and not ocean_only:
                df = _query_with_bounds_fallback(ref_dt - datetime.timedelta(hours=4.5), ref_dt - datetime.timedelta(hours=1.5))
    except Exception as exc:
        logger.warning("Copernicus Marine 013_030 query skipped (%s: %s); falling back to NDBC/GDAC.", type(exc).__name__, exc)
        return [], empty_profiles, meta_counts

    if df is None or len(df) == 0:
        logger.info("Copernicus Marine 013_030 returned 0 rows for target window.")
        return [], empty_profiles, meta_counts

    work = df.copy()
    work["value_qc_num"] = pd.to_numeric(work["value_qc"], errors="coerce")
    work = work[work["value_qc_num"].isin([1, 2])].copy()
    if len(work) == 0:
        return [], empty_profiles, meta_counts

    work["lat_f"] = pd.to_numeric(work["latitude"], errors="coerce")
    work["lon_f"] = pd.to_numeric(work["longitude"], errors="coerce")
    work["val_f"] = pd.to_numeric(work["value"], errors="coerce")
    work["dep_f"] = pd.to_numeric(work["depth"], errors="coerce")
    t_parsed = pd.to_datetime(work["time"], utc=True, errors="coerce")
    work["t_epoch"] = (t_parsed - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()

    work = work[
        work["lat_f"].notna()
        & work["lon_f"].notna()
        & work["val_f"].notna()
        & work["t_epoch"].notna()
        & (work["lat_f"].abs() <= 90.0)
    ].copy()
    if len(work) == 0:
        return [], empty_profiles, meta_counts

    work["lon_f"] = ((work["lon_f"] + 180.0) % 360.0) - 180.0
    work["dt_abs"] = np.abs(work["t_epoch"] - ref_ts)
    work["var_s"] = work["variable"].astype(str)
    work["pid_s"] = work["platform_id"].astype(str)
    work["ptype_s"] = work.get("platform_type", pd.Series("MO", index=work.index)).astype(str)

    atm_max_age_s = max(float(da_hours), CMEMS_ATM_MAX_LAG_HOURS) * 3600.0
    buoys: List[dict] = []
    prof_lats: List[float] = []
    prof_lons: List[float] = []
    prof_temps: List[np.ndarray] = []
    prof_psals: List[np.ndarray] = []
    prof_u_oces: List[np.ndarray] = []
    prof_v_oces: List[np.ndarray] = []
    n_cur_sfc = 0
    n_ssh_sfc = 0

    for pid, grp in work.groupby("pid_s", sort=False):
        ptype = str(grp["ptype_s"].iloc[0])

        # --- Surface record closest to ref_dt ---
        sst_k = None
        t_sst = None
        sub_sst = grp[
            (grp["var_s"] == "TEMP")
            & ((grp["dep_f"].isna()) | ((grp["dep_f"] >= -1.0) & (grp["dep_f"] <= 10.0)))
            & (grp["val_f"] >= -2.5)
            & (grp["val_f"] <= 40.0)
        ].copy()
        if len(sub_sst) > 0:
            sub_sst["dep_fill"] = sub_sst["dep_f"].fillna(0.0).clip(lower=0.0)
            row_sst = sub_sst.sort_values(["dt_abs", "dep_fill"]).iloc[0]
            sst_k = float(row_sst["val_f"]) + 273.15
            t_sst = float(row_sst["t_epoch"])
            lat_sfc, lon_sfc = float(row_sst["lat_f"]), float(row_sst["lon_f"])
        else:
            row_any = grp.sort_values("dt_abs").iloc[0]
            lat_sfc, lon_sfc = float(row_any["lat_f"]), float(row_any["lon_f"])

        pressure_pa = None
        air_temp_k = None
        dewpoint_k = None
        wind_speed_ms = None
        wind_dir_deg = None
        t_atm_list: List[float] = []

        if not ocean_only:
            grp_atm = grp[grp["dt_abs"] <= atm_max_age_s]
            sub_pres = grp_atm[
                grp_atm["var_s"].isin(["ATMS", "ATMP"]) & (grp_atm["val_f"] >= 850.0) & (grp_atm["val_f"] <= 1080.0)
            ].copy()
            if len(sub_pres) > 0:
                sub_pres["is_atmp"] = (sub_pres["var_s"] != "ATMS").astype(int)
                row_p = sub_pres.sort_values(["is_atmp", "dt_abs"]).iloc[0]
                pressure_pa = float(row_p["val_f"]) * 100.0
                t_atm_list.append(float(row_p["t_epoch"]))

            sub_dryt = grp_atm[(grp_atm["var_s"] == "DRYT") & (grp_atm["val_f"] >= -60.0) & (grp_atm["val_f"] <= 55.0)]
            if len(sub_dryt) > 0:
                row_t = sub_dryt.sort_values("dt_abs").iloc[0]
                air_temp_k = float(row_t["val_f"]) + 273.15
                t_atm_list.append(float(row_t["t_epoch"]))

            sub_dewt = grp_atm[(grp_atm["var_s"] == "DEWT") & (grp_atm["val_f"] >= -70.0) & (grp_atm["val_f"] <= 40.0)]
            if len(sub_dewt) > 0:
                row_td = sub_dewt.sort_values("dt_abs").iloc[0]
                dewpoint_k = float(row_td["val_f"]) + 273.15
                if air_temp_k is not None:
                    dewpoint_k = min(dewpoint_k, air_temp_k + 0.5)
                t_atm_list.append(float(row_td["t_epoch"]))
            elif air_temp_k is not None:
                sub_rh = grp_atm[(grp_atm["var_s"] == "RELH") & (grp_atm["val_f"] >= 1.0) & (grp_atm["val_f"] <= 100.5)]
                if len(sub_rh) > 0:
                    row_rh = sub_rh.sort_values("dt_abs").iloc[0]
                    rh_pct = min(100.0, max(1.0, float(row_rh["val_f"])))
                    t_c = air_temp_k - 273.15
                    gamma = math.log(rh_pct / 100.0) + (17.67 * t_c) / (t_c + 243.5)
                    td_c = (243.5 * gamma) / max(17.67 - gamma, 1e-3)
                    dewpoint_k = min(td_c + 273.15, air_temp_k)
                    t_atm_list.append(float(row_rh["t_epoch"]))

            sub_ws = grp_atm[(grp_atm["var_s"] == "WSPD") & (grp_atm["val_f"] >= 0.0) & (grp_atm["val_f"] <= 75.0)]
            sub_wd = grp_atm[(grp_atm["var_s"] == "WDIR") & (grp_atm["val_f"] >= 0.0) & (grp_atm["val_f"] <= 360.0)]
            if len(sub_ws) > 0 and len(sub_wd) > 0:
                row_ws = sub_ws.sort_values("dt_abs").iloc[0]
                row_wd = sub_wd.sort_values("dt_abs").iloc[0]
                if abs(float(row_ws["t_epoch"]) - float(row_wd["t_epoch"])) <= 1800.0:
                    wind_speed_ms = float(row_ws["val_f"])
                    wind_dir_deg = float(row_wd["val_f"])
                    t_atm_list.append(float(row_ws["t_epoch"]))
            else:
                sub_we = grp_atm[(grp_atm["var_s"] == "WSPE") & (grp_atm["val_f"].abs() <= 75.0)]
                sub_wn = grp_atm[(grp_atm["var_s"] == "WSPN") & (grp_atm["val_f"].abs() <= 75.0)]
                if len(sub_we) > 0 and len(sub_wn) > 0:
                    row_we = sub_we.sort_values("dt_abs").iloc[0]
                    row_wn = sub_wn.sort_values("dt_abs").iloc[0]
                    if abs(float(row_we["t_epoch"]) - float(row_wn["t_epoch"])) <= 1800.0:
                        u_a, v_a = float(row_we["val_f"]), float(row_wn["val_f"])
                        spd_a = math.hypot(u_a, v_a)
                        if spd_a <= 75.0:
                            wind_speed_ms = spd_a
                            wind_dir_deg = (math.degrees(math.atan2(-u_a, -v_a)) + 360.0) % 360.0
                            t_atm_list.append(float(row_we["t_epoch"]))

        # --- Surface Ocean Currents (HF radars, ADCPs, moorings, drifters) ---
        u_oce_ms = None
        v_oce_ms = None
        t_cur = None
        sfc_mask = (grp["dep_f"].isna()) | ((grp["dep_f"] >= -1.0) & (grp["dep_f"] <= 15.0))
        sub_ew = grp[(grp["var_s"] == "EWCT") & sfc_mask & (grp["val_f"].abs() <= 3.0)]
        sub_ns = grp[(grp["var_s"] == "NSCT") & sfc_mask & (grp["val_f"].abs() <= 3.0)]
        if len(sub_ew) > 0 and len(sub_ns) > 0:
            row_ew = sub_ew.sort_values("dt_abs").iloc[0]
            row_ns = sub_ns.sort_values("dt_abs").iloc[0]
            if abs(float(row_ew["t_epoch"]) - float(row_ns["t_epoch"])) <= 1800.0:
                u_oce_ms = float(row_ew["val_f"])
                v_oce_ms = float(row_ns["val_f"])
                t_cur = float(row_ew["t_epoch"])
        else:
            sub_hs = grp[(grp["var_s"] == "HCSP") & sfc_mask & (grp["val_f"] >= 0.0) & (grp["val_f"] <= 3.0)]
            sub_hd = grp[(grp["var_s"] == "HCDT") & sfc_mask & (grp["val_f"] >= 0.0) & (grp["val_f"] <= 360.0)]
            if len(sub_hs) > 0 and len(sub_hd) > 0:
                row_hs = sub_hs.sort_values("dt_abs").iloc[0]
                row_hd = sub_hd.sort_values("dt_abs").iloc[0]
                if abs(float(row_hs["t_epoch"]) - float(row_hd["t_epoch"])) <= 1800.0:
                    spd_c = float(row_hs["val_f"])
                    ang_c = math.radians(float(row_hd["val_f"]))
                    u_oce_ms = spd_c * math.sin(ang_c)
                    v_oce_ms = spd_c * math.cos(ang_c)
                    t_cur = float(row_hs["t_epoch"])
        if u_oce_ms is not None:
            n_cur_sfc += 1

        # --- Fresh MSL-referenced Sea Surface Height (SLEV; reject chart-datum offsets |SLEV| > 2.5 m) ---
        ssh_m = None
        t_ssh = None
        if not ocean_only:
            sub_ssh = grp[
                (grp["var_s"] == "SLEV")
                & (grp["dt_abs"] <= 3.0 * 3600.0)
                & (grp["val_f"].abs() <= 2.5)
            ]
            if len(sub_ssh) > 0:
                row_ssh = sub_ssh.sort_values("dt_abs").iloc[0]
                ssh_m = float(row_ssh["val_f"])
                t_ssh = float(row_ssh["t_epoch"])
                n_ssh_sfc += 1

        if any(v is not None for v in (sst_k, pressure_pa, air_temp_k, wind_speed_ms, u_oce_ms, ssh_m)):
            t_sfc = (
                t_atm_list[0] if t_atm_list
                else (t_ssh if t_ssh is not None else (t_sst if t_sst is not None else (t_cur if t_cur is not None else float(grp["t_epoch"].iloc[0]))))
            )
            buoys.append(
                {
                    "time_epoch": t_sfc,
                    "station_id": f"cmems_{pid}",
                    "type": ptype,
                    "source": "COPERNICUS_MARINE_013_030",
                    "latitude": lat_sfc,
                    "longitude": lon_sfc,
                    "pressure_pa": pressure_pa,
                    "wind_speed_ms": wind_speed_ms,
                    "wind_dir_deg": wind_dir_deg,
                    "air_temp_k": air_temp_k,
                    "dewpoint_k": dewpoint_k,
                    "sst_k": sst_k,
                    "u_oce_ms": u_oce_ms,
                    "v_oce_ms": v_oce_ms,
                    "ssh_m": ssh_m,
                }
            )

        # --- 3D Ocean Profile T(z), S(z), u_oce(z), v_oce(z) down to max_depth_m ---
        sub_tprof = grp[
            (grp["var_s"] == "TEMP")
            & grp["dep_f"].notna()
            & (grp["dep_f"] >= 0.0)
            & (grp["dep_f"] <= float(max_depth_m))
            & (grp["val_f"] >= -2.5)
            & (grp["val_f"] <= 40.0)
        ]
        sub_ewprof = grp[
            (grp["var_s"] == "EWCT")
            & grp["dep_f"].notna()
            & (grp["dep_f"] >= 0.0)
            & (grp["dep_f"] <= float(max_depth_m))
            & (grp["val_f"].abs() <= 3.0)
        ]
        sub_nsprof = grp[
            (grp["var_s"] == "NSCT")
            & grp["dep_f"].notna()
            & (grp["dep_f"] >= 0.0)
            & (grp["dep_f"] <= float(max_depth_m))
            & (grp["val_f"].abs() <= 3.0)
        ]

        cast_row = None
        t_interp = np.full(n_z, np.nan, dtype=np.float64)
        s_interp = np.full(n_z, np.nan, dtype=np.float64)
        u_interp = np.full(n_z, np.nan, dtype=np.float64)
        v_interp = np.full(n_z, np.nan, dtype=np.float64)
        has_ts_prof = False
        has_uv_prof = False

        if len(sub_tprof) > 0:
            c0 = sub_tprof.sort_values("dt_abs").iloc[0]
            cts = float(c0["t_epoch"])
            t_cast = sub_tprof[np.abs(sub_tprof["t_epoch"] - cts) <= 1800.0]
            n_uniq_z = t_cast["dep_f"].round(2).nunique()
            if n_uniq_z >= 2 or (n_uniq_z >= 1 and ptype in {"PF", "GL", "CT", "MO", "FB"}):
                cast_row = c0
                has_ts_prof = True
                t_interp = _interp_profile_nan(
                    depths,
                    t_cast["dep_f"].to_numpy(dtype=np.float64),
                    t_cast["val_f"].to_numpy(dtype=np.float64) + 273.15,
                )
                sub_sprof = grp[
                    (grp["var_s"] == "PSAL")
                    & grp["dep_f"].notna()
                    & (grp["dep_f"] >= 0.0)
                    & (grp["dep_f"] <= float(max_depth_m))
                    & (grp["val_f"] >= 2.0)
                    & (grp["val_f"] <= 42.0)
                    & (np.abs(grp["t_epoch"] - cts) <= 1800.0)
                ]
                if len(sub_sprof) > 0:
                    s_interp = _interp_profile_nan(
                        depths,
                        sub_sprof["dep_f"].to_numpy(dtype=np.float64),
                        sub_sprof["val_f"].to_numpy(dtype=np.float64),
                    )

        if len(sub_ewprof) > 0 and len(sub_nsprof) > 0:
            ref_cur = cast_row if cast_row is not None else sub_ewprof.sort_values("dt_abs").iloc[0]
            cur_ts = float(ref_cur["t_epoch"])
            ew_cast = sub_ewprof[np.abs(sub_ewprof["t_epoch"] - cur_ts) <= 1800.0]
            ns_cast = sub_nsprof[np.abs(sub_nsprof["t_epoch"] - cur_ts) <= 1800.0]
            if ew_cast["dep_f"].round(2).nunique() >= 2 and ns_cast["dep_f"].round(2).nunique() >= 2:
                u_interp = _interp_profile_nan(depths, ew_cast["dep_f"].to_numpy(dtype=np.float64), ew_cast["val_f"].to_numpy(dtype=np.float64))
                v_interp = _interp_profile_nan(depths, ns_cast["dep_f"].to_numpy(dtype=np.float64), ns_cast["val_f"].to_numpy(dtype=np.float64))
                if np.any(np.isfinite(u_interp)) and np.any(np.isfinite(v_interp)):
                    has_uv_prof = True
                    if cast_row is None:
                        cast_row = ref_cur

        if cast_row is not None and (has_ts_prof or has_uv_prof):
            prof_lats.append(float(cast_row["lat_f"]))
            prof_lons.append(float(cast_row["lon_f"]))
            prof_temps.append(t_interp)
            prof_psals.append(s_interp)
            prof_u_oces.append(u_interp)
            prof_v_oces.append(v_interp)

    meta_counts["cmems_surface_platforms"] = len(buoys)
    meta_counts["cmems_ocean_profiles"] = len(prof_lats)
    meta_counts["cmems_ocean_currents"] = n_cur_sfc
    meta_counts["cmems_ssh_obs"] = n_ssh_sfc
    meta_counts["cmems_ocean_only"] = int(ocean_only)
    if prof_lats:
        ctd_tuple = (
            np.array(prof_lats, dtype=np.float64),
            np.array(prof_lons, dtype=np.float64),
            np.stack(prof_temps, axis=0),
            np.stack(prof_psals, axis=0),
            np.stack(prof_u_oces, axis=0),
            np.stack(prof_v_oces, axis=0),
        )
    else:
        ctd_tuple = empty_profiles

    logger.info(
        "Copernicus Marine 013_030: %d surface platforms (%d currents, %d MSL SSH), %d 3D ocean profiles (qc in {1,2})",
        meta_counts["cmems_surface_platforms"],
        n_cur_sfc,
        n_ssh_sfc,
        meta_counts["cmems_ocean_profiles"],
    )
    return buoys, ctd_tuple, meta_counts


def fetch_coriolis_argo_daily_profiles(
    target_depths: np.ndarray,
    target_time_utc: Optional[datetime.datetime] = None,
    domain_bbox: Optional[Tuple[float, float, float, float]] = None,
    max_profiles: int = 150,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Download latest daily basin Argo multi-profile NetCDFs from Coriolis GDAC."""
    depths = np.asarray(target_depths, dtype=np.float64)
    n_z = len(depths)
    empty = (
        np.array([], dtype=np.float64),
        np.array([], dtype=np.float64),
        np.zeros((0, n_z), dtype=np.float64),
        np.zeros((0, n_z), dtype=np.float64),
    )
    try:
        import xarray as xr
    except ImportError:
        return empty

    ref_dt = _to_utc_dt(target_time_utc) if target_time_utc is not None else datetime.datetime.now(datetime.timezone.utc)
    use_bbox = domain_bbox is not None and len(domain_bbox) == 4 and not _bbox_crosses_antimeridian(domain_bbox)
    if use_bbox:
        b_lat0, b_lat1 = max(-90.0, float(domain_bbox[0]) - 3.0), min(90.0, float(domain_bbox[1]) + 3.0)
        b_lon0 = max(-180.0, _norm_lon(float(domain_bbox[2])) - 3.0)
        b_lon1 = min(180.0, _norm_lon(float(domain_bbox[3])) + 3.0)
        oceans = ("atlantic_ocean",) if (b_lat0 >= -60.0 and b_lon0 >= -75.0 and b_lon1 <= 40.0) else (
            "atlantic_ocean", "pacific_ocean", "indian_ocean"
        )
    else:
        b_lat0 = b_lat1 = b_lon0 = b_lon1 = 0.0
        oceans = ("atlantic_ocean", "pacific_ocean", "indian_ocean")

    def _fetch_ocean(ocean: str) -> List[Tuple[float, float, np.ndarray, np.ndarray]]:
        out: List[Tuple[float, float, np.ndarray, np.ndarray]] = []
        raw_bytes: Optional[bytes] = None
        for day_off in (0, 1):
            d = (ref_dt - datetime.timedelta(days=day_off)).date()
            url = f"{CORIOLIS_ARGO_GEO_BASE}/{ocean}/{d.year:04d}/{d.month:02d}/{d.strftime('%Y%m%d')}_prof.nc"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Tempest-NWP/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    raw_bytes = resp.read()
                if raw_bytes:
                    break
            except Exception:
                continue
        if not raw_bytes:
            return out
        try:
            with xr.open_dataset(io.BytesIO(raw_bytes)) as ds:
                if "LATITUDE" not in ds or "LONGITUDE" not in ds or "PRES" not in ds or "TEMP" not in ds:
                    return out
                lats = np.asarray(ds["LATITUDE"].values, dtype=np.float64)
                lons = np.asarray(ds["LONGITUDE"].values, dtype=np.float64)
                pres = np.asarray(ds["PRES"].values, dtype=np.float64)
                temp = np.asarray(ds["TEMP"].values, dtype=np.float64)
                psal = np.asarray(ds["PSAL"].values, dtype=np.float64) if "PSAL" in ds else None
                tqc = np.asarray(ds["TEMP_QC"].values).astype(str) if "TEMP_QC" in ds else None
                sqc = np.asarray(ds["PSAL_QC"].values).astype(str) if "PSAL_QC" in ds else None
                pqc = np.asarray(ds["PRES_QC"].values).astype(str) if "PRES_QC" in ds else None

                for idx_p in range(len(lats)):
                    la = float(lats[idx_p])
                    lo_raw = float(lons[idx_p])
                    if not (np.isfinite(la) and np.isfinite(lo_raw) and abs(la) <= 90.0):
                        continue
                    lo = _norm_lon(lo_raw)
                    if use_bbox and not (b_lat0 <= la <= b_lat1 and b_lon0 <= lo <= b_lon1):
                        continue
                    pv = pres[idx_p]
                    tv = temp[idx_p]
                    valid_t = np.isfinite(pv) & np.isfinite(tv) & (pv >= 0.0) & (tv > -2.5) & (tv < 40.0)
                    if pqc is not None:
                        valid_t &= np.isin(np.char.strip(pqc[idx_p]), ["1", "2", ""])
                    if tqc is not None:
                        valid_t &= np.isin(np.char.strip(tqc[idx_p]), ["1", "2", ""])
                    if int(np.sum(valid_t)) < 3:
                        continue
                    t_int = _interp_profile_nan(depths, pv[valid_t], tv[valid_t] + 273.15)
                    if psal is not None:
                        sv = psal[idx_p]
                        valid_s = np.isfinite(pv) & np.isfinite(sv) & (pv >= 0.0) & (sv >= 2.0) & (sv <= 42.0)
                        if pqc is not None:
                            valid_s &= np.isin(np.char.strip(pqc[idx_p]), ["1", "2", ""])
                        if sqc is not None:
                            valid_s &= np.isin(np.char.strip(sqc[idx_p]), ["1", "2", ""])
                        s_int = _interp_profile_nan(depths, pv[valid_s], sv[valid_s]) if int(np.sum(valid_s)) >= 3 else np.full(n_z, np.nan)
                    else:
                        s_int = np.full(n_z, np.nan)
                    out.append((la, lo, t_int, s_int))
        except Exception as exc:
            logger.debug("Coriolis Argo geo parse skipped for %s: %s", ocean, exc)
        return out

    rows: List[Tuple[float, float, np.ndarray, np.ndarray]] = []
    with ThreadPoolExecutor(max_workers=len(oceans)) as ex:
        for res in ex.map(_fetch_ocean, oceans):
            rows.extend(res)
    if not rows:
        return empty
    if len(rows) > max_profiles:
        step = max(1, len(rows) // max_profiles)
        rows = rows[::step][:max_profiles]

    return (
        np.array([r[0] for r in rows], dtype=np.float64),
        np.array([r[1] for r in rows], dtype=np.float64),
        np.stack([r[2] for r in rows], axis=0),
        np.stack([r[3] for r in rows], axis=0),
    )


def save_marine_dataset_wx1(
    buoys: list[dict],
    tao: list[dict],
    argo: list[dict],
    output_dir: Path,
    dart_buoys: Optional[list[dict]] = None,
    *,
    argo_ctd: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    depths_m: Optional[np.ndarray] = None,
) -> dict[str, Path]:
    """Serializes all real-time marine platforms into bit-exact WX-1 containers."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Any] = {}

    # 1. Surface Moored & Drifting Buoys + Platforms
    all_surface = buoys + tao
    n_sfc = len(all_surface)
    if n_sfc > 0:
        def _arr(key):
            return np.array([np.nan if b.get(key) is None else b.get(key) for b in all_surface], dtype=np.float64)
        lats = _arr("latitude")
        lons = np.array([_norm_lon(v) if np.isfinite(v) else v for v in _arr("longitude")], dtype=np.float64)
        # Missing values stay NaN. NEVER invent SST / pressure / wind.
        ssts = _arr("sst_k")
        pressures = _arr("pressure_pa")
        winds = _arr("wind_speed_ms")
        wdir = np.radians(_arr("wind_dir_deg"))
        u_w = -winds * np.sin(wdir)   # meteorological convention: direction wind blows FROM
        v_w = -winds * np.cos(wdir)
        t_air = _arr("air_temp_k")
        td_air = _arr("dewpoint_k")
        t_obs = _arr("time_epoch")
        u_oce = _arr("u_oce_ms")
        v_oce = _arr("v_oce_ms")
        ssh_arr = _arr("ssh_m")
        for suffix, arr, vp in [("temp", t_air, "temp"), ("dewp", td_air, "dewp"), ("u_wind", u_w, "u_wind"),
                                ("v_wind", v_w, "v_wind"), ("u_oce", u_oce, "u_oce"), ("v_oce", v_oce, "v_oce"),
                                ("ssh", ssh_arr, "ssh"), ("time", t_obs, "time")]:
            wx1.write_array(output_dir / f"marine_buoy_obs_{suffix}.wx1", arr, dataset_id=f"marine_buoy_{suffix}",
                            variable_path=vp, dimensions=["station_id"], profile="restart", codec="zstd_shuffle")
        paths["n_surface_buoys"] = n_sfc
        paths["n_buoy_pressure"] = int(np.isfinite(pressures).sum())
        paths["n_buoy_sst"] = int(np.isfinite(ssts).sum())
        paths["n_buoy_u_oce"] = int(np.isfinite(u_oce).sum())
        paths["n_buoy_ssh"] = int(np.isfinite(ssh_arr).sum())

        p_buoy = output_dir / "marine_buoy_obs.wx1"
        wx1.write_array(
            p_buoy,
            ssts,
            dataset_id="marine_surface_buoys_sst",
            variable_path="sst",
            dimensions=["station_id"],
            profile="restart",
            codec="zstd_shuffle",
            attributes={
                "n_stations": str(n_sfc),
                "source": "COPERNICUS_MARINE_013_030+NOAA_NDBC",
                "cf_role": "sea_surface_temperature",
            },
        )
        wx1.write_array(
            output_dir / "marine_buoy_obs_lat.wx1",
            lats,
            dataset_id="marine_buoy_lat",
            variable_path="latitude",
            dimensions=["station_id"],
            profile="restart",
            codec="zstd_shuffle",
        )
        wx1.write_array(
            output_dir / "marine_buoy_obs_lon.wx1",
            lons,
            dataset_id="marine_buoy_lon",
            variable_path="longitude",
            dimensions=["station_id"],
            profile="restart",
            codec="zstd_shuffle",
        )
        wx1.write_array(
            output_dir / "marine_buoy_obs_pressure.wx1",
            pressures,
            dataset_id="marine_buoy_pressure",
            variable_path="pressure",
            dimensions=["station_id"],
            profile="restart",
            codec="zstd_shuffle",
        )
        paths["surface_buoys"] = p_buoy

    # 2. 3D Ocean Profiles (CMEMS 013_030 + Coriolis Argo CTD Soundings)
    depths_arr = np.asarray(DEFAULT_ARGO_DEPTHS_M if depths_m is None else depths_m, dtype=np.float64)
    n_z = len(depths_arr)
    r_u_oce = np.zeros((0, n_z), dtype=np.float64)
    r_v_oce = np.zeros((0, n_z), dtype=np.float64)
    if argo_ctd is not None and len(argo_ctd[0]) > 0:
        if len(argo_ctd) >= 6:
            r_lats, r_lons, r_temps, r_psals, r_u_oce, r_v_oce = argo_ctd[:6]
        else:
            r_lats, r_lons, r_temps, r_psals = argo_ctd[:4]
    elif len(argo) > 0:
        r_lats, r_lons, r_temps, r_psals = fetch_real_argo_ctd_profiles(argo, depths_arr, max_download=50)
    else:
        r_lats = np.array([], dtype=np.float64)
        r_lons = np.array([], dtype=np.float64)
        r_temps = np.zeros((0, n_z), dtype=np.float64)
        r_psals = np.zeros((0, n_z), dtype=np.float64)

    n_argo = len(r_lats) if len(r_lats) > 0 else len(argo)
    if n_argo > 0:
        if len(r_lats) > 0:
            argo_lats = np.asarray(r_lats, dtype=np.float64)
            argo_lons = np.array([_norm_lon(v) for v in r_lons], dtype=np.float64)
        else:
            argo_lats = np.array([a["latitude"] for a in argo], dtype=np.float64)
            argo_lons = np.array([_norm_lon(a["longitude"]) for a in argo], dtype=np.float64)

        p_argo = output_dir / "argo_ocean_profiles.wx1"
        wx1.write_array(
            p_argo,
            argo_lats,
            dataset_id="argo_float_positions",
            variable_path="latitude",
            dimensions=["float_id"],
            profile="restart",
            codec="zstd_shuffle",
            attributes={
                "n_floats": str(n_argo),
                "n_depth_levels": str(n_z),
                "source": "COPERNICUS_MARINE_013_030+CORIOLIS_GDAC_ARGO",
            },
        )
        wx1.write_array(
            output_dir / "argo_ocean_profiles_lon.wx1",
            argo_lons,
            dataset_id="argo_float_lons",
            variable_path="longitude",
            dimensions=["float_id"],
            profile="restart",
            codec="zstd_shuffle",
        )
        for dp_name in ("argo_ocean_depths.wx1", "argo_ocean_profiles_depths.wx1"):
            wx1.write_array(
                output_dir / dp_name,
                depths_arr,
                dataset_id="argo_depths",
                variable_path="depth",
                dimensions=["depth_level"],
                profile="restart",
                codec="zstd_shuffle",
            )
        if len(r_temps) > 0:
            wx1.write_array(
                output_dir / "argo_ocean_profiles_temp.wx1",
                r_temps,
                dataset_id="argo_float_temp_3d",
                variable_path="temperature",
                dimensions=["float_id", "depth_level"],
                profile="restart",
                codec="zstd_shuffle",
                attributes={"units": "K", "standard_name": "sea_water_conservative_temperature"},
            )
            wx1.write_array(
                output_dir / "argo_ocean_profiles_salinity.wx1",
                r_psals,
                dataset_id="argo_float_salinity_3d",
                variable_path="salinity",
                dimensions=["float_id", "depth_level"],
                profile="restart",
                codec="zstd_shuffle",
                attributes={"units": "PSU", "standard_name": "sea_water_practical_salinity"},
            )
            paths["argo_temp"] = output_dir / "argo_ocean_profiles_temp.wx1"
            paths["argo_salinity"] = output_dir / "argo_ocean_profiles_salinity.wx1"
        if len(r_u_oce) > 0 and len(r_v_oce) > 0 and (np.any(np.isfinite(r_u_oce)) or np.any(np.isfinite(r_v_oce))):
            wx1.write_array(
                output_dir / "argo_ocean_profiles_u_oce.wx1",
                r_u_oce,
                dataset_id="argo_float_u_oce_3d",
                variable_path="u_oce",
                dimensions=["float_id", "depth_level"],
                profile="restart",
                codec="zstd_shuffle",
                attributes={"units": "m s-1", "standard_name": "eastward_sea_water_velocity"},
            )
            wx1.write_array(
                output_dir / "argo_ocean_profiles_v_oce.wx1",
                r_v_oce,
                dataset_id="argo_float_v_oce_3d",
                variable_path="v_oce",
                dimensions=["float_id", "depth_level"],
                profile="restart",
                codec="zstd_shuffle",
                attributes={"units": "m s-1", "standard_name": "northward_sea_water_velocity"},
            )
            paths["argo_u_oce"] = output_dir / "argo_ocean_profiles_u_oce.wx1"
            paths["argo_v_oce"] = output_dir / "argo_ocean_profiles_v_oce.wx1"

        paths["argo_profiles"] = p_argo
        paths["n_argo_profiles_with_data"] = int(len(r_temps))
        paths["n_argo_inventory"] = max(len(argo), int(len(r_temps)))

    # 3. NOAA DART Deep-Sea Tsunameter Water Column Height & Bottom Pressure
    if dart_buoys and len(dart_buoys) > 0:
        n_dart = len(dart_buoys)
        d_lats = np.array([b["latitude"] for b in dart_buoys], dtype=np.float64)
        d_lons = np.array([b["longitude"] for b in dart_buoys], dtype=np.float64)
        d_heights = np.array([b["water_height_m"] for b in dart_buoys], dtype=np.float64)
        d_pressures = np.array([b["bottom_pressure_pa"] for b in dart_buoys], dtype=np.float64)
        d_times = np.array([b["time_epoch"] for b in dart_buoys], dtype=np.float64)

        p_dart = output_dir / "dart_deep_sea_height.wx1"
        wx1.write_array(
            p_dart,
            d_heights,
            dataset_id="dart_water_column_height",
            variable_path="water_column_height",
            dimensions=["station_id"],
            profile="restart",
            codec="zstd_shuffle",
            attributes={
                "units": "m",
                "standard_name": "sea_water_column_height",
                "n_stations": str(n_dart),
                "source": "NOAA_NDBC_DART",
            },
        )
        wx1.write_array(
            output_dir / "dart_deep_sea_bottom_pressure.wx1",
            d_pressures,
            dataset_id="dart_bottom_pressure",
            variable_path="bottom_pressure",
            dimensions=["station_id"],
            profile="restart",
            codec="zstd_shuffle",
            attributes={"units": "Pa", "standard_name": "sea_water_pressure_at_sea_floor"},
        )
        wx1.write_array(
            output_dir / "dart_deep_sea_lat.wx1",
            d_lats,
            dataset_id="dart_latitudes",
            variable_path="latitude",
            dimensions=["station_id"],
            profile="restart",
            codec="zstd_shuffle",
        )
        wx1.write_array(
            output_dir / "dart_deep_sea_lon.wx1",
            d_lons,
            dataset_id="dart_longitudes",
            variable_path="longitude",
            dimensions=["station_id"],
            profile="restart",
            codec="zstd_shuffle",
        )
        wx1.write_array(
            output_dir / "dart_deep_sea_time.wx1",
            d_times,
            dataset_id="dart_times",
            variable_path="time",
            dimensions=["station_id"],
            profile="restart",
            codec="zstd_shuffle",
        )
        paths["n_dart_buoys"] = n_dart
        paths["dart_deep_sea"] = p_dart

    logger.info("Saved complete marine observation suite to %s", output_dir)
    return paths


def ingest_full_marine_observations(
    out_dir: Path | str = "data/observations",
    *,
    target_time_utc: Optional[datetime.datetime] = None,
    domain_bbox: Optional[Tuple[float, float, float, float]] = None,
    da_hours: float = 6.0,
) -> dict[str, Any]:
    out_p = Path(out_dir)
    depths_m = DEFAULT_ARGO_DEPTHS_M.copy()

    cmems_buoys, cmems_ctd, cmems_counts = fetch_copernicus_marine_insitu(
        target_time_utc=target_time_utc,
        domain_bbox=domain_bbox,
        da_hours=min(float(da_hours), 4.0),
        target_depths=depths_m,
    )
    ndbc_buoys = fetch_ndbc_buoys()
    # Deduplicate NDBC buoys within ~0.02 deg of a Copernicus Marine platform
    cmems_coords = [(b["latitude"], b["longitude"]) for b in cmems_buoys]
    merged_buoys = list(cmems_buoys)
    for nb in ndbc_buoys:
        la, lo = float(nb["latitude"]), _norm_lon(float(nb["longitude"]))
        nb["longitude"] = lo
        if any(abs(la - cla) <= 0.02 and abs(lo - clo) <= 0.02 for cla, clo in cmems_coords):
            continue
        merged_buoys.append(nb)

    dart_buoys = fetch_noaa_dart_buoys()
    tao = fetch_tao_tropical_buoys()

    # Combine CMEMS 3D ocean profiles + Coriolis daily basin Argo CTD profiles
    argo_daily = fetch_coriolis_argo_daily_profiles(
        depths_m,
        target_time_utc=target_time_utc,
        domain_bbox=domain_bbox,
        max_profiles=180,
    )
    c_lats, c_lons, c_t, c_s, c_u, c_v = cmems_ctd
    a_lats, a_lons, a_t, a_s = argo_daily

    comb_lats = list(c_lats)
    comb_lons = list(c_lons)
    comb_t = [c_t[i] for i in range(len(c_lats))]
    comb_s = [c_s[i] for i in range(len(c_lats))]
    comb_u = [c_u[i] for i in range(len(c_lats))]
    comb_v = [c_v[i] for i in range(len(c_lats))]
    nan_prof = np.full(len(depths_m), np.nan, dtype=np.float64)
    for j in range(len(a_lats)):
        la, lo = float(a_lats[j]), _norm_lon(float(a_lons[j]))
        if any(abs(la - cla) <= 0.05 and abs(lo - clo) <= 0.05 for cla, clo in zip(comb_lats, comb_lons)):
            continue
        comb_lats.append(la)
        comb_lons.append(lo)
        comb_t.append(a_t[j])
        comb_s.append(a_s[j])
        comb_u.append(nan_prof.copy())
        comb_v.append(nan_prof.copy())
        if len(comb_lats) >= 350:
            break

    argo_inv: List[dict] = []
    if comb_lats:
        merged_ctd = (
            np.array(comb_lats, dtype=np.float64),
            np.array(comb_lons, dtype=np.float64),
            np.stack(comb_t, axis=0),
            np.stack(comb_s, axis=0),
            np.stack(comb_u, axis=0),
            np.stack(comb_v, axis=0),
        )
    else:
        argo_inv = fetch_argo_profile_inventory(max_profiles=350)
        merged_ctd = None

    paths = save_marine_dataset_wx1(
        merged_buoys,
        tao,
        argo_inv,
        out_p,
        dart_buoys=dart_buoys,
        argo_ctd=merged_ctd,
        depths_m=depths_m,
    )
    paths["cmems_surface_platforms"] = int(cmems_counts.get("cmems_surface_platforms", 0))
    paths["cmems_ocean_profiles"] = int(cmems_counts.get("cmems_ocean_profiles", 0))
    paths["cmems_ocean_currents"] = int(cmems_counts.get("cmems_ocean_currents", 0))
    paths["cmems_ssh_obs"] = int(cmems_counts.get("cmems_ssh_obs", 0))
    paths["cmems_ocean_only"] = int(cmems_counts.get("cmems_ocean_only", 0))
    paths["coriolis_argo_profiles"] = int(len(a_lats))
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Tempest-NWP: Real-Time Global Marine, Deep-Sea Argo & Satellite Ocean Ingestion"
    )
    parser.add_argument("--outdir", default="data/observations", help="Target output directory")
    parser.add_argument("--hours", type=float, default=6.0, help="Lookback window in hours")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    print("=================================================================")
    print("   TEMPEST-NWP: Real-Time Ocean & Marine Ingestion Suite        ")
    print("   Sources: Copernicus Marine 013_030, NOAA NDBC, Coriolis Argo  ")
    print("=================================================================")

    paths = ingest_full_marine_observations(args.outdir, da_hours=args.hours)
    print("\n[SUCCESS] Marine & Deep-Sea Observation Suite Ingested:")
    for k, v in paths.items():
        print(f"  - {k:15s}: {v}")
    print("=================================================================")


if __name__ == "__main__":
    main()
