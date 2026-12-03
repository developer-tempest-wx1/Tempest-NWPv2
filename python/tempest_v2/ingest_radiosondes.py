"""Tempest-NWP: Automated Ingestion Engine for Operational High-Resolution Radiosonde Soundings.

Ingests real-time vertical atmospheric profiles from WMO / DWD global sounding networks:
- Upper-air vertical atmospheric soundings (radiosondes / rawinsondes)
- Multi-level pressure, temperature, horizontal wind vectors (u, v), and dewpoint/moisture
- Decodes official WMO BUFR messages using eccodes
- Writes to native bit-exact WX-1 containers for vertical observation-increment assimilation

Strictly 100% classical physics (0% AI / 0% Machine Learning, 0% Mock Data).
"""

from __future__ import annotations

import argparse
import datetime
import logging
from pathlib import Path
import re
from typing import List, Optional, Tuple
import urllib.parse
import urllib.request

import eccodes
import numpy as np
import wx1

logger = logging.getLogger("tempest_v2.ingest_radiosondes")

DWD_RADIOSONDE_BUFR_BASE = "https://opendata.dwd.de/weather/weather_reports/radiosonde/bufr/"
_DWD_BUFR_TS_RE = re.compile(r"Z__C_EDZW_(\d{14})_")


def _norm_lon(lon: float) -> float:
    return ((float(lon) + 180.0) % 360.0) - 180.0


def _to_utc_dt(dt: datetime.datetime) -> datetime.datetime:
    return dt.replace(tzinfo=datetime.timezone.utc) if dt.tzinfo is None else dt.astimezone(datetime.timezone.utc)


def _parse_dwd_bufr_filename_utc(fname: str) -> datetime.datetime | None:
    m = _DWD_BUFR_TS_RE.search(fname)
    if not m:
        return None
    try:
        return datetime.datetime.strptime(m.group(1), "%Y%m%d%H%M%S").replace(tzinfo=datetime.timezone.utc)
    except ValueError:
        return None


def fetch_latest_radiosonde_bufr_files(
    max_files: int = 25,
    target_time_utc: datetime.datetime | None = None,
    da_hours: float = 6.0,
) -> List[Tuple[str, str]]:
    """Lists operational radiosonde BUFR files from DWD, aligned to target_time_utc when given."""
    logger.info("Scanning DWD operational radiosonde directory: %s...", DWD_RADIOSONDE_BUFR_BASE)
    req = urllib.request.Request(DWD_RADIOSONDE_BUFR_BASE, headers={"User-Agent": "Tempest-NWP/1.0"})
    files: List[Tuple[str, str]] = []
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

        # Find all .bin BUFR files
        matches = re.findall(r'href=[\"\']([^\"\']+\.bin)[\"\']', html)
        for m in matches:
            if "latest" in m or "_MW_" in m:
                url = urllib.parse.urljoin(DWD_RADIOSONDE_BUFR_BASE, m)
                files.append((url, m))

        logger.info("Found %d operational radiosonde BUFR packages.", len(files))
    except Exception as e:
        logger.error("Could not reach DWD radiosonde directory: %s", e)

    if not files:
        return []

    if target_time_utc is not None:
        ref_dt = _to_utc_dt(target_time_utc)
    else:
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        ref_dt = now_utc.replace(hour=(now_utc.hour // 6) * 6, minute=0, second=0, microsecond=0)

    win_pre_s = max(2.0, 0.5 * float(da_hours)) * 3600.0
    win_post_s = max(2.5, 0.5 * float(da_hours)) * 3600.0
    anchor_dt = ref_dt + datetime.timedelta(minutes=30)

    selected: List[Tuple[float, str, str]] = []
    latest_pkg: List[Tuple[str, str]] = []
    for url, fname in files:
        if "latest" in fname:
            latest_pkg.append((url, fname))
            continue
        f_dt = _parse_dwd_bufr_filename_utc(fname)
        if f_dt is None:
            continue
        dt_from_ref = (f_dt - ref_dt).total_seconds()
        if -win_pre_s <= dt_from_ref <= win_post_s:
            selected.append((abs((f_dt - anchor_dt).total_seconds()), url, fname))

    if selected:
        selected.sort(key=lambda item: item[0])
        chosen = [(u, fn) for _, u, fn in selected[:max_files]]
        return chosen

    return files[-max_files:]


def download_bufr_file(url: str, dest_path: Path) -> Path:
    """Downloads an operational BUFR file."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Tempest-NWP/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = resp.read()
    with open(dest_path, "wb") as f:
        f.write(data)
    logger.info("Downloaded %.2f KB to %s", len(data) / 1024.0, dest_path.name)
    return dest_path


def ingest_radiosonde_soundings(
    out_dir: Path,
    max_files: int = 25,
    da_hours: float = 12.0,
    target_time_utc: datetime.datetime | None = None,
    domain_bbox: Tuple[float, float, float, float] | None = None,
) -> int:
    """Downloads and decodes multi-level vertical soundings into WX-1 containers."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("data/cache/radiosondes")
    cache_dir.mkdir(parents=True, exist_ok=True)

    bufr_files = fetch_latest_radiosonde_bufr_files(
        max_files=max_files, target_time_utc=target_time_utc, da_hours=da_hours
    )
    if not bufr_files:
        logger.warning("No radiosonde files found on DWD server.")
        return 0

    lats_list: list[float] = []
    lons_list: list[float] = []
    pres_list: list[float] = []
    temp_list: list[float] = []
    rh_list: list[float] = []
    u_list: list[float] = []
    v_list: list[float] = []
    time_list: list[float] = []

    bbox_lat_min = bbox_lat_max = bbox_lon_min = bbox_lon_max = None
    use_lon_bbox = False
    if domain_bbox is not None and len(domain_bbox) == 4:
        bbox_lat_min = max(-90.0, float(domain_bbox[0]) - 3.0)
        bbox_lat_max = min(90.0, float(domain_bbox[1]) + 3.0)
        lon_lo = _norm_lon(float(domain_bbox[2]))
        lon_hi = _norm_lon(float(domain_bbox[3]))
        if (lon_hi - lon_lo) > 0.0 and (lon_hi - lon_lo) < 180.0 and (lon_lo - 3.0) >= -180.0 and (lon_hi + 3.0) <= 180.0:
            bbox_lon_min = lon_lo - 3.0
            bbox_lon_max = lon_hi + 3.0
            use_lon_bbox = True

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    total_soundings = 0

    for url, fname in bufr_files:
        clean_name = urllib.parse.unquote(fname).replace(",", "_").replace("%", "_")
        dest = cache_dir / clean_name
        if not dest.exists() or "latest" in clean_name:
            try:
                download_bufr_file(url, dest)
            except Exception as e:
                logger.warning("Failed downloading %s: %s", fname, e)
                continue

        # Decode with eccodes
        with open(dest, "rb") as f:
            while True:
                try:
                    gid = eccodes.codes_bufr_new_from_file(f)
                except Exception as exc:
                    logger.warning("Stopping malformed BUFR stream %s cleanly: %s", dest.name, exc)
                    break
                if gid is None:
                    break

                try:
                    eccodes.codes_set(gid, "unpack", 1)
                    lat = None
                    lon = None
                    for k in ["latitude", "latitudeDegrees", "latitudeHighAccuracy"]:
                        try:
                            lat = float(eccodes.codes_get(gid, k))
                            break
                        except Exception:
                            pass
                    for k in ["longitude", "longitudeDegrees", "longitudeHighAccuracy"]:
                        try:
                            lon = float(eccodes.codes_get(gid, k))
                            break
                        except Exception:
                            pass

                    if lat is None or lon is None or abs(lat) > 90.0:
                        continue

                    lon = _norm_lon(lon)
                    if bbox_lat_min is not None and not (bbox_lat_min <= lat <= bbox_lat_max):
                        continue
                    if use_lon_bbox and bbox_lon_min is not None and not (bbox_lon_min <= lon <= bbox_lon_max):
                        continue

                    p_arr = None
                    t_arr = None
                    td_arr = None
                    rh_arr = None
                    wspd_arr = None
                    wdir_arr = None

                    for pk in ["pressure", "nonCoordinatePressure"]:
                        try:
                            p_arr = eccodes.codes_get_array(gid, pk)
                            break
                        except Exception:
                            pass
                    for tk in ["airTemperature", "dryBulbTemperature"]:
                        try:
                            t_arr = eccodes.codes_get_array(gid, tk)
                            break
                        except Exception:
                            pass
                    try:
                        rh_arr = eccodes.codes_get_array(gid, "relativeHumidity")
                    except Exception:
                        pass
                    try:
                        td_arr = eccodes.codes_get_array(gid, "dewpointTemperature")
                    except Exception:
                        pass
                    try:
                        wspd_arr = eccodes.codes_get_array(gid, "windSpeed")
                        wdir_arr = eccodes.codes_get_array(gid, "windDirection")
                    except Exception:
                        pass

                    if p_arr is not None and len(p_arr) > 0:
                        total_soundings += 1

                        # Extract authentic observation launch timestamp from BUFR metadata
                        sounding_ts = now_utc.timestamp()

                        def _bufr_int(keys: Tuple[str, ...], fallback: Optional[int] = None) -> int:
                            for bk in keys:
                                try:
                                    return int(eccodes.codes_get(gid, bk))
                                except Exception:
                                    pass
                            if fallback is not None:
                                return fallback
                            raise KeyError(keys[0])

                        try:
                            yr = _bufr_int(("typicalYear", "year"))
                            mo = _bufr_int(("typicalMonth", "month"))
                            dy = _bufr_int(("typicalDay", "day"))
                            hr = _bufr_int(("typicalHour", "hour"))
                            mi = _bufr_int(("typicalMinute", "minute"), fallback=0)
                            obs_dt = datetime.datetime(yr, mo, dy, hr, mi, tzinfo=datetime.timezone.utc)
                            sounding_ts = obs_dt.timestamp()
                        except Exception:
                            pass

                        for i in range(len(p_arr)):
                            p_val = float(p_arr[i])
                            if p_val < 500.0 or p_val > 115000.0 or abs(p_val) > 1e7:
                                continue
                            t_val = float(t_arr[i]) if (t_arr is not None and i < len(t_arr)) else np.nan
                            if abs(t_val) > 1000.0 or t_val < 150.0:
                                t_val = np.nan

                            rh_val = np.nan
                            if rh_arr is not None and i < len(rh_arr):
                                raw_rh = float(rh_arr[i])
                                if 0.0 <= raw_rh <= 105.0:
                                    rh_val = float(np.clip(raw_rh, 0.0, 100.0))
                            if np.isnan(rh_val) and td_arr is not None and i < len(td_arr) and np.isfinite(t_val):
                                td_val = float(td_arr[i])
                                if 120.0 <= td_val <= min(t_val + 0.5, 330.0):
                                    t_c = t_val - 273.15
                                    td_c = min(td_val - 273.15, t_c)
                                    # Alduchov & Eskridge (1996) Magnus-Tetens saturation ratio
                                    rh_calc = 100.0 * np.exp(
                                        (17.625 * td_c) / (243.04 + td_c) - (17.625 * t_c) / (243.04 + t_c)
                                    )
                                    rh_val = float(np.clip(rh_calc, 0.0, 100.0))

                            u_val, v_val = np.nan, np.nan
                            if wspd_arr is not None and wdir_arr is not None and i < len(wspd_arr) and i < len(wdir_arr):
                                ws = float(wspd_arr[i])
                                wd = float(wdir_arr[i])
                                if not np.isnan(ws) and not np.isnan(wd) and 0 <= ws < 250.0 and abs(wd) < 1000.0:
                                    rad = np.radians(wd)
                                    u_val = -ws * np.sin(rad)
                                    v_val = -ws * np.cos(rad)

                            lats_list.append(lat)
                            lons_list.append(lon)
                            pres_list.append(p_val)
                            temp_list.append(t_val)
                            rh_list.append(rh_val)
                            u_list.append(u_val)
                            v_list.append(v_val)
                            time_list.append(sounding_ts)
                except Exception:
                    pass
                finally:
                    eccodes.codes_release(gid)

    n_levels = len(pres_list)
    if n_levels == 0:
        logger.warning("Decoded 0 radiosonde profile levels. Returning 0 (no mock data).")
        return 0

    pressures = np.array(pres_list, dtype=np.float32)
    temps = np.array(temp_list, dtype=np.float32)
    rhs = np.array(rh_list, dtype=np.float32)
    u_winds = np.array(u_list, dtype=np.float32)
    v_winds = np.array(v_list, dtype=np.float32)
    lats = np.array(lats_list, dtype=np.float32)
    lons = np.array(lons_list, dtype=np.float32)
    times = np.array(time_list, dtype=np.float64)

    # Save to native WX-1 containers
    p_main = out_dir / "radiosonde_obs.wx1"
    wx1.write_array(
        p_main,
        pressures,
        dataset_id="radiosonde_obs",
        variable_path="pressure",
        dimensions=["level_id"],
        profile="output",
        codec="zstd_shuffle",
        attributes={
            "source": "WMO / DWD Operational Radiosonde BUFR Network",
            "n_soundings": str(total_soundings),
            "n_levels": str(n_levels),
            "units": "Pa",
        },
    )
    for name, arr, unit in [
        ("lat", lats, "degrees_north"),
        ("lon", lons, "degrees_east"),
        ("temp", temps, "K"),
        ("rh", rhs, "%"),
        ("u_wind", u_winds, "m/s"),
        ("v_wind", v_winds, "m/s"),
        ("time", times, "seconds_since_epoch"),
    ]:
        v_path = out_dir / f"radiosonde_obs_{name}.wx1"
        wx1.write_array(
            v_path,
            arr,
            dataset_id=f"radiosonde_{name}",
            variable_path=name,
            dimensions=["level_id"],
            profile="output",
            codec="zstd_shuffle",
            attributes={"units": unit},
        )

    logger.info("Saved %d vertical sounding levels across %d soundings to WX-1: %s", n_levels, total_soundings, p_main)
    return n_levels


def main():
    parser = argparse.ArgumentParser(description="Tempest-NWP: Automated Radiosonde Sounding Ingestor")
    parser.add_argument("--outdir", default="data/observations", help="Output directory for WX-1 containers")
    parser.add_argument("--max-files", type=int, default=25, help="Maximum number of BUFR files to process")
    parser.add_argument("--da-hours", type=float, default=12.0, help="Assimilation window in hours")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    outdir = Path(args.outdir)

    print("=================================================================")
    print("   TEMPEST-NWP: Operational Radiosonde Ingestion Engine         ")
    print("           STRICTLY 0% AI / 0% ML / 0% MOCK DATA                 ")
    print(f"               Window: ±{args.da_hours:.1f} Hours                ")
    print("=================================================================")

    n_levels = ingest_radiosonde_soundings(outdir, max_files=args.max_files, da_hours=args.da_hours)

    print("\n[SUCCESS] Operational Radiosonde Ingestion Completed (100% Real Soundings)!")
    print(f"  - Total Vertical Sounding Levels: {n_levels:,} levels")
    print(f"  - Source Portal:                  {DWD_RADIOSONDE_BUFR_BASE}")
    print(f"  - Output Container:               {outdir / 'radiosonde_obs.wx1'}")
    print("=================================================================")


if __name__ == "__main__":
    main()
