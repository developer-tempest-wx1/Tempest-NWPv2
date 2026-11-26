"""Multi-Country & North Sea In-Situ Verification Engine for Tempest-NWP v2.

Strictly 100% deterministic classical verification (0% AI / 0% ML, 0% mock data):
- Collects open-access hourly observations across the `lam_bnl_ns_de_2p5km` domain:
  1. `knmi_hourly`: KNMI `hourly-in-situ-meteorological-observations` v1.0 (52 NL land + 14 North Sea platforms).
  2. `rmi_belgium`: Belgium RMI WFS (`synop:synop_data` + `aws:aws_1hour`, with hypsometric QFE->MSLP).
  3. `dwd_brightsky`: Germany DWD hourly observations via BrightSky API (`units=si`, solar J/m^2 -> W/m^2).
  4. `ogimet_synop`: WMO FM-12 (`AAXX`) SYNOP bulletins for UK, France, Denmark, Norway North Sea.
  5. `iem_metar`: IEM ASOS/METAR hourly network (UK, FR, DK, NL, NO + offshore helidecks).
- Extensible via `register_verification_provider(name, fn)` for custom user APIs.
- Deduplicates colocated stations per hour, excludes the outer LAM LBC Davies rim,
  scores regional Bias/RMSE/r/Skill Score vs ECMWF IFS 0.1° forecast and ECMWF IFS 0.1° step-0
  operational analysis (`Z500`, `T850`, `WSPD850`, `Q850`, `MSLP`, `T2m`), and renders domain maps.
"""

from __future__ import annotations

import csv
import datetime
import io
import json
import logging
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import wx1
import xarray as xr

from tempest_v2.knmi_verify import (
    _aggregate_upper_air_records,
    _align_rows_with_ifs,
    _auto_discover_ifs_dir,
    _build_knmi_station_row,
    _is_offshore_station,
    _knmi_vv_code_to_meters,
    _snap_hourly_utc,
    _summarize_matched_rows,
    _to_utc,
    _write_csv,
    compute_skill_score_vs_ifs,
    compute_upper_air_vs_era5,
    discover_forecast_wx1,
    discover_ifs_grib_by_valid_time,
    fetch_knmi_hourly_netcdf,
    fetch_knmi_hourly_validated_netcdf,
    load_knmi_stations,
    sample_ifs_grib_at_stations,
    sample_wx1_at_stations,
)
from tempest_v2.projection import DomainSpec, GRAVITY_M_S2, R_D, get_domain_spec

logger = logging.getLogger("tempest_v2.regional_verify")

USER_AGENT = "Tempest-NWP-RegionalVerify/2.0"

REGIONS: Tuple[str, ...] = (
    "NL_Land",
    "NorthSea_Offshore",
    "BE_Belgium",
    "DE_Germany",
    "UK_England",
    "FR_NorthFrance",
    "DK_Denmark",
    "Other",
)

DWD_CDC_STATIONS_URL = (
    "https://opendata.dwd.de/climate_environment/CDC/observations_germany/"
    "climate/hourly/air_temperature/recent/TU_Stundenwerte_Beschreibung_Stationen.txt"
)
BRIGHTSKY_WEATHER_URL = "https://api.brightsky.dev/weather"
RMI_SYNOP_WFS_URL = "https://opendata.meteo.be/service/synop/wfs"
RMI_AWS_WFS_URL = "https://opendata.meteo.be/service/aws/wfs"
NOAA_ISD_HISTORY_URL = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
OGIMET_SYNOP_URL = "https://www.ogimet.com/cgi-bin/getsynop"
IEM_GEOJSON_URL = "https://mesonet.agron.iastate.edu/geojson/network/{network}.geojson"
IEM_ASOS_CSV_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

_OFFSHORE_STATION_KEYWORDS = (
    "platform",
    "lichteiland",
    "euro",
    "ekofisk",
    "statfjord",
    "sleipner",
    "troll ",
    "heidrun",
    "oseberg",
    "gullfaks",
    "snorre",
    "draugen",
    "valhall",
    "lightship",
    "buoy",
)

ProviderFn = Callable[
    [datetime.datetime, datetime.datetime, DomainSpec, Path],
    List[Dict[str, Any]],
]
VERIFICATION_PROVIDERS: Dict[str, ProviderFn] = {}


def register_verification_provider(name: str, fn: ProviderFn) -> None:
    """Register a custom verification station provider returning normalized SI rows."""
    key = str(name).strip().lower()
    if not key:
        raise ValueError("Provider name cannot be empty")
    VERIFICATION_PROVIDERS[key] = fn


def _http_get_bytes(url: str, *, timeout_s: float = 25.0, retries: int = 2) -> bytes:
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 429 or exc.code >= 500:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _cached_bytes(
    cache_path: Path,
    url: str,
    *,
    timeout_s: float = 25.0,
    polite_delay_s: float = 0.0,
    min_bytes: int = 32,
) -> bytes:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.is_file() and cache_path.stat().st_size >= min_bytes:
        return cache_path.read_bytes()
    data = _http_get_bytes(url, timeout_s=timeout_s)
    tmp = cache_path.with_suffix(cache_path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(cache_path)
    if polite_delay_s > 0.0:
        time.sleep(polite_delay_s)
    return data


def _magnus_dewpoint_c(t_c: float, rh_pct: float) -> float:
    if not (math.isfinite(t_c) and math.isfinite(rh_pct) and rh_pct > 1.0):
        return float("nan")
    rh = min(100.0, max(1.0, float(rh_pct)))
    gamma = (17.625 * t_c) / (243.04 + t_c) + math.log(rh / 100.0)
    return float((243.04 * gamma) / max(1e-6, 17.625 - gamma))


def _magnus_rh_pct(t_c: float, td_c: float) -> float:
    if not (math.isfinite(t_c) and math.isfinite(td_c)):
        return float("nan")
    td = min(td_c, t_c)
    val = 100.0 * math.exp((17.625 * td) / (243.04 + td) - (17.625 * t_c) / (243.04 + t_c))
    return float(min(100.0, max(0.0, val)))


def _hypsometric_qfe_to_mslp_hpa(
    p_stn_hpa: float,
    elev_m: float,
    t_c: float,
    rh_pct: float = float("nan"),
) -> float:
    """Reduce station-level pressure (QFE) [hPa] hypsometrically to MSLP [hPa]."""
    if not (math.isfinite(p_stn_hpa) and 600.0 <= p_stn_hpa <= 1080.0 and math.isfinite(elev_m)):
        return float("nan")
    if abs(elev_m) < 0.5:
        return float(p_stn_hpa)
    t_k = (float(t_c) + 273.15) if math.isfinite(t_c) else 283.15
    e_hpa = 0.0
    if math.isfinite(t_c) and math.isfinite(rh_pct):
        es = 6.112 * math.exp((17.625 * t_c) / (243.04 + t_c))
        e_hpa = (min(100.0, max(0.0, rh_pct)) / 100.0) * es
    q_v = 0.622 * e_hpa / max(p_stn_hpa, 600.0)
    tv_mean = max(180.0, (t_k + 0.5 * 0.0065 * float(elev_m)) * (1.0 + 0.608 * q_v))
    return float(p_stn_hpa * math.exp((GRAVITY_M_S2 * float(elev_m)) / (R_D * tv_mean)))


def _qnh_inhg_to_mslp_hpa(qnh_inhg: float, elev_m: float, t_c: float, td_c: float = float("nan")) -> float:
    """Convert METAR altimeter setting (QNH inHg) to physical MSLP using observed station T/Td."""
    if not (math.isfinite(qnh_inhg) and 25.0 <= qnh_inhg <= 32.5):
        return float("nan")
    qnh_hpa = float(qnh_inhg) * 33.8638866667
    h = max(-50.0, min(4000.0, float(elev_m) if math.isfinite(elev_m) else 0.0))
    if abs(h) < 1.0 or not math.isfinite(t_c):
        return float(qnh_hpa)
    p_stn = qnh_hpa * ((1.0 - 2.25577e-5 * h) ** 5.25588)
    rh = _magnus_rh_pct(t_c, td_c) if math.isfinite(td_c) else 80.0
    return _hypsometric_qfe_to_mslp_hpa(p_stn, h, t_c, rh)


def classify_region(
    country_code: str,
    is_offshore: bool,
    station_id: str,
    station_name: str,
) -> Tuple[str, str, bool]:
    """Return `(country_iso2, region_key, is_offshore)` deterministically."""
    cc = str(country_code or "").strip().upper()
    alias = {"GB": "UK", "DA": "DK", "GM": "DE", "NL": "NL", "BE": "BE", "FR": "FR", "NO": "NO"}
    cc = alias.get(cc, cc)
    sname_l = str(station_name or "").lower()
    sid_u = str(station_id or "").upper()
    off = bool(
        is_offshore
        or _is_offshore_station(sid_u, sname_l)
        or any(kw in sname_l for kw in _OFFSHORE_STATION_KEYWORDS)
    )
    if not cc:
        if sid_u.startswith(("062", "063", "EH")):
            cc = "NL"
        elif sid_u.startswith(("064", "EB")):
            cc = "BE"
        elif sid_u.startswith(("03", "EG")):
            cc = "UK"
        elif sid_u.startswith(("10", "ED")) or (sid_u.isdigit() and len(sid_u) == 5 and int(sid_u) < 20000 and "DE" in sname_l):
            cc = "DE"
        elif sid_u.startswith(("07", "LF")):
            cc = "FR"
        elif sid_u.startswith(("060", "061", "EK")):
            cc = "DK"
        elif sid_u.startswith(("01", "EN")):
            cc = "NO"
    if off:
        return cc or "XX", "NorthSea_Offshore", True
    region_map = {
        "NL": "NL_Land",
        "BE": "BE_Belgium",
        "DE": "DE_Germany",
        "UK": "UK_England",
        "FR": "FR_NorthFrance",
        "DK": "DK_Denmark",
    }
    return cc or "XX", region_map.get(cc, "Other"), False


def _domain_latlon_bbox(spec: DomainSpec, pad_deg: float = 0.25) -> Tuple[float, float, float, float]:
    lat_min = float(spec.lat2d.min()) - float(pad_deg)
    lat_max = float(spec.lat2d.max()) + float(pad_deg)
    lon2d = ((np.asarray(spec.lon2d, dtype=np.float64) + 180.0) % 360.0) - 180.0
    lon_min = float(lon2d.min()) - float(pad_deg)
    lon_max = float(lon2d.max()) + float(pad_deg)
    return lat_min, lat_max, lon_min, lon_max


def _filter_inside_domain_margin(
    rows: Iterable[Dict[str, Any]],
    spec: DomainSpec,
    *,
    rim_margin_cells: int = 12,
) -> List[Dict[str, Any]]:
    if not spec.is_projected or spec.projection is None:
        return list(rows)
    mx = float(rim_margin_cells) * float(spec.dx_m)
    my = float(rim_margin_cells) * float(spec.dy_m)
    x0, x1 = float(spec.x_m[0]) + mx, float(spec.x_m[-1]) - mx
    y0, y1 = float(spec.y_m[0]) + my, float(spec.y_m[-1]) - my
    out: List[Dict[str, Any]] = []
    for r in rows:
        xm, ym = spec.projection.latlon_to_xy(float(r["lat"]), float(r["lon"]))
        if x0 <= float(xm) <= x1 and y0 <= float(ym) <= y1:
            out.append(r)
    return out


# ---------------------------------------------------------------------------
# Provider 1: KNMI Hourly In-Situ NetCDFs (NL land + 14 North Sea platforms)
# ---------------------------------------------------------------------------


def fetch_knmi_hourly_provider(
    start_utc: datetime.datetime,
    end_utc: datetime.datetime,
    spec: DomainSpec,
    cache_dir: Path,
    *,
    api_key: Optional[str] = None,
    prefer_validated: bool = False,
) -> List[Dict[str, Any]]:
    kdir = cache_dir / "knmi"
    out: List[Dict[str, Any]] = []
    cur = _snap_hourly_utc(_to_utc(start_utc)) or _to_utc(start_utc).replace(minute=0, second=0, microsecond=0)
    end_h = _snap_hourly_utc(_to_utc(end_utc)) or _to_utc(end_utc).replace(minute=0, second=0, microsecond=0)
    while cur <= end_h:
        p = (
            fetch_knmi_hourly_validated_netcdf(cur, kdir, api_key=api_key)
            if prefer_validated
            else fetch_knmi_hourly_netcdf(cur, kdir, api_key=api_key)
        )
        if p is None:
            p = (
                fetch_knmi_hourly_netcdf(cur, kdir, api_key=api_key)
                if prefer_validated
                else fetch_knmi_hourly_validated_netcdf(cur, kdir, api_key=api_key)
            )
        if p is not None:
            for r in load_knmi_stations(p):
                cc, reg, off = classify_region("NL", bool(r.get("is_offshore")), r["station_id"], r["station_name"])
                r["country"] = cc
                r["region"] = reg
                r["is_offshore"] = off
                r["provider"] = "knmi_hourly"
                out.append(r)
        cur += datetime.timedelta(hours=1)
    return _filter_inside_domain_margin(out, spec, rim_margin_cells=0)


# ---------------------------------------------------------------------------
# Provider 2: Belgium RMI/KMI WFS (synop:synop_data + aws:aws_1hour)
# ---------------------------------------------------------------------------


def _fetch_rmi_wfs_window(
    wfs_base: str,
    type_name: str,
    start_utc: datetime.datetime,
    end_utc: datetime.datetime,
    cache_path: Path,
) -> List[Dict[str, Any]]:
    """Fetch RMI WFS features across `[start_utc, end_utc]` in 6-hour slices (avoids 1000-row WFS cap)."""
    if cache_path.is_file() and cache_path.stat().st_size > 16:
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    features: List[Dict[str, Any]] = []
    cur = start_utc
    while cur <= end_utc:
        nxt = min(end_utc, cur + datetime.timedelta(hours=5, minutes=59))
        cql = f"timestamp >= '{cur:%Y-%m-%dT%H:%M:%SZ}' AND timestamp <= '{nxt:%Y-%m-%dT%H:%M:%SZ}'"
        qs = urllib.parse.urlencode(
            {
                "service": "WFS",
                "version": "2.0.0",
                "request": "GetFeature",
                "typeNames": type_name,
                "CQL_FILTER": cql,
                "outputFormat": "application/json",
            }
        )
        raw = _http_get_bytes(f"{wfs_base}?{qs}", timeout_s=25.0)
        features.extend(json.loads(raw.decode("utf-8")).get("features", []))
        cur = nxt + datetime.timedelta(minutes=1)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(features), encoding="utf-8")
    return features


def parse_rmi_belgium_payloads(
    synop_stations_gj: Dict[str, Any],
    synop_features: Sequence[Dict[str, Any]],
    aws_stations_gj: Dict[str, Any],
    aws_features: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Parse Belgium RMI SYNOP + AWS WFS JSON payloads into standardized SI rows."""
    syn_meta: Dict[str, Tuple[str, float, float, float]] = {}
    for feat in synop_stations_gj.get("features", []):
        props = feat.get("properties") or {}
        coords = (feat.get("geometry") or {}).get("coordinates") or []
        code = str(props.get("code") or "").strip()
        if not code or len(coords) < 2:
            continue
        sid = code.zfill(5) if code.isdigit() else code
        elev = float(props.get("altitude") or 0.0)
        syn_meta[code] = (str(props.get("name") or sid), float(coords[1]), float(coords[0]), elev)

    aws_meta: Dict[str, Tuple[str, float, float, float]] = {}
    for feat in aws_stations_gj.get("features", []):
        props = feat.get("properties") or {}
        coords = (feat.get("geometry") or {}).get("coordinates") or []
        code = str(props.get("code") or "").strip()
        if not code or len(coords) < 2:
            continue
        sid = code.zfill(5) if code.isdigit() else code
        elev = float(props.get("altitude") or 0.0)
        aws_meta[code] = (str(props.get("name") or sid), float(coords[1]), float(coords[0]), elev)

    def _flt(val: Any) -> float:
        return float(val) if val is not None else float("nan")

    # Collect AWS solar/MSLP supplement keyed by `(sid, valid_iso)`
    aws_rows_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    for feat in aws_features:
        props = feat.get("properties") or {}
        code = str(props.get("code") or "").strip()
        ts_raw = str(props.get("timestamp") or "").strip()
        if not code or not ts_raw:
            continue
        dt_u = _snap_hourly_utc(datetime.datetime.fromisoformat(ts_raw.replace("Z", "+00:00")))
        if dt_u is None:
            continue
        coords = (feat.get("geometry") or {}).get("coordinates") or []
        meta = aws_meta.get(code)
        sname = meta[0] if meta else code
        lat = float(coords[1]) if len(coords) >= 2 else (meta[1] if meta else float("nan"))
        lon = float(coords[0]) if len(coords) >= 2 else (meta[2] if meta else float("nan"))
        elev = meta[3] if meta else 0.0
        sid = code.zfill(5) if code.isdigit() else code

        t_c = _flt(props.get("temp_dry_shelter_avg"))
        rh_pct = _flt(props.get("humidity_rel_shelter_avg"))
        td_c = _magnus_dewpoint_c(t_c, rh_pct)
        p_qfe = _flt(props.get("pressure"))
        mslp_hpa = _hypsometric_qfe_to_mslp_hpa(p_qfe, elev, t_c, rh_pct)
        ws = _flt(props.get("wind_speed_10m"))
        gust = _flt(props.get("wind_gusts_speed"))
        pr = _flt(props.get("precip_quantity"))
        sw = _flt(props.get("short_wave_from_sky_avg"))
        row = _build_knmi_station_row(
            sid=sid,
            raw_name=sname,
            lat=lat,
            lon=lon,
            elev=elev,
            obs_dt=dt_u,
            t_raw=t_c,
            td_raw=td_c,
            rh_raw=rh_pct,
            p_raw=mslp_hpa,
            ws_raw=ws,
            wd_raw=float("nan"),
            gust_raw=gust,
            vis_v=float("nan"),
            precip_mmh=pr,
            precip_1h_mm=pr,
            sw_down_wm2=sw,
            tcc=float("nan"),
            obs_source="rmi_aws_1h",
        )
        if row is not None:
            row["country"] = "BE"
            row["region"] = "BE_Belgium"
            row["is_offshore"] = False
            row["provider"] = "rmi_belgium"
            aws_rows_by_key[(sid, dt_u.isoformat())] = row

    syn_seen: set[Tuple[str, str]] = set()
    for feat in synop_features:
        props = feat.get("properties") or {}
        code = str(props.get("code") or "").strip()
        ts_raw = str(props.get("timestamp") or "").strip()
        if not code or not ts_raw:
            continue
        dt_u = _snap_hourly_utc(datetime.datetime.fromisoformat(ts_raw.replace("Z", "+00:00")))
        if dt_u is None:
            continue
        coords = (feat.get("geometry") or {}).get("coordinates") or []
        meta = syn_meta.get(code)
        sname = meta[0] if meta else code
        lat = float(coords[1]) if len(coords) >= 2 else (meta[1] if meta else float("nan"))
        lon = float(coords[0]) if len(coords) >= 2 else (meta[2] if meta else float("nan"))
        elev = meta[3] if meta else 0.0
        sid = code.zfill(5) if code.isdigit() else code

        t_c = _flt(props.get("temp"))
        rh_pct = _flt(props.get("humidity_relative"))
        td_c = _magnus_dewpoint_c(t_c, rh_pct)
        mslp_hpa = _flt(props.get("pressure"))
        if not math.isfinite(mslp_hpa):
            mslp_hpa = _hypsometric_qfe_to_mslp_hpa(_flt(props.get("pressure_station_level")), elev, t_c, rh_pct)
        ws = _flt(props.get("wind_speed"))
        if math.isfinite(ws) and props.get("wind_speed_unit") in (3, 4):
            ws *= 0.514444
        wd = _flt(props.get("wind_direction"))
        gust = _flt(props.get("wind_peak_speed"))
        pr_range = props.get("precip_range")
        pr_qty = _flt(props.get("precip_quantity")) if pr_range in (None, 1, 5) else float("nan")
        cld_raw = _flt(props.get("cloudiness"))
        tcc = (cld_raw / 8.0) if (math.isfinite(cld_raw) and 0.0 <= cld_raw <= 8.0) else (
            (cld_raw / 100.0) if (math.isfinite(cld_raw) and 8.0 < cld_raw <= 100.0) else float("nan")
        )

        aws_match = aws_rows_by_key.get((sid, dt_u.isoformat()))
        sw = float(aws_match["sw_down_wm2"]) if aws_match is not None else float("nan")
        if not math.isfinite(mslp_hpa) and aws_match is not None:
            mslp_hpa = float(aws_match["mslp_hpa"])

        row = _build_knmi_station_row(
            sid=sid,
            raw_name=sname,
            lat=lat,
            lon=lon,
            elev=elev,
            obs_dt=dt_u,
            t_raw=t_c,
            td_raw=td_c,
            rh_raw=rh_pct,
            p_raw=mslp_hpa,
            ws_raw=ws,
            wd_raw=wd,
            gust_raw=gust,
            vis_v=float("nan"),
            precip_mmh=pr_qty,
            precip_1h_mm=pr_qty,
            sw_down_wm2=sw,
            tcc=tcc,
            obs_source="rmi_synop",
        )
        if row is not None:
            row["country"] = "BE"
            row["region"] = "BE_Belgium"
            row["is_offshore"] = False
            row["provider"] = "rmi_belgium"
            rows.append(row)
            syn_seen.add((sid, dt_u.isoformat()))

    for key, aws_row in aws_rows_by_key.items():
        if key not in syn_seen:
            rows.append(aws_row)
    return rows


def fetch_rmi_belgium_provider(
    start_utc: datetime.datetime,
    end_utc: datetime.datetime,
    spec: DomainSpec,
    cache_dir: Path,
) -> List[Dict[str, Any]]:
    bdir = cache_dir / "rmi_belgium"
    tag = f"{_to_utc(start_utc):%Y%m%d%H}_{_to_utc(end_utc):%Y%m%d%H}"
    syn_stns = json.loads(
        _cached_bytes(
            bdir / "synop_station.json",
            f"{RMI_SYNOP_WFS_URL}?service=WFS&version=2.0.0&request=GetFeature&typeNames=synop:synop_station&outputFormat=application/json",
        ).decode("utf-8")
    )
    aws_stns = json.loads(
        _cached_bytes(
            bdir / "aws_station.json",
            f"{RMI_AWS_WFS_URL}?service=WFS&version=2.0.0&request=GetFeature&typeNames=aws:aws_station&outputFormat=application/json",
        ).decode("utf-8")
    )
    syn_feats = _fetch_rmi_wfs_window(
        RMI_SYNOP_WFS_URL, "synop:synop_data", _to_utc(start_utc), _to_utc(end_utc), bdir / f"synop_data_{tag}.json"
    )
    aws_feats = _fetch_rmi_wfs_window(
        RMI_AWS_WFS_URL, "aws:aws_1hour", _to_utc(start_utc), _to_utc(end_utc), bdir / f"aws_1hour_{tag}.json"
    )
    return parse_rmi_belgium_payloads(syn_stns, syn_feats, aws_stns, aws_feats)


# ---------------------------------------------------------------------------
# Provider 3: Germany DWD via CDC Station List + BrightSky SI API
# ---------------------------------------------------------------------------


def parse_dwd_cdc_station_list(
    text: str,
    bbox: Tuple[float, float, float, float],
    *,
    min_end_yyyymmdd: int,
    thin_deg: float = 0.40,
    max_stations: int = 80,
) -> List[Dict[str, Any]]:
    """Select spatially well-distributed active DWD stations inside `bbox`."""
    lat_min, lat_max, lon_min, lon_max = bbox
    cands: List[Dict[str, Any]] = []
    for line in text.splitlines()[2:]:
        parts = line.split()
        if len(parts) < 8:
            continue
        try:
            sid = parts[0].zfill(5)
            beg_d = int(parts[1])
            end_d = int(parts[2])
            elev = float(parts[3])
            lat = float(parts[4])
            lon = float(parts[5])
        except ValueError:
            continue
        if end_d < int(min_end_yyyymmdd):
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue
        name = " ".join(parts[6:-1]) if len(parts) > 7 else parts[6]
        cands.append({"dwd_id": sid, "beg_d": beg_d, "end_d": end_d, "elev_m": elev, "lat": lat, "lon": lon, "name": name})

    # Keep longest-record station per `(lat//thin_deg, lon//thin_deg)` cell
    cell_best: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for c in cands:
        key = (math.floor(c["lat"] / thin_deg), math.floor(c["lon"] / thin_deg))
        prev = cell_best.get(key)
        if prev is None or c["beg_d"] < prev["beg_d"]:
            cell_best[key] = c
    selected = sorted(cell_best.values(), key=lambda x: x["dwd_id"])
    return selected[:max_stations]


def parse_brightsky_weather_payload(payload: Dict[str, Any], stn_meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Parse BrightSky `units=si` JSON payload into normalized SI station rows."""
    sources = {s["id"]: s for s in payload.get("sources", []) if isinstance(s, dict) and "id" in s}
    rows: List[Dict[str, Any]] = []
    for rec in payload.get("weather", []):
        ts_raw = str(rec.get("timestamp") or "").strip()
        if not ts_raw:
            continue
        dt_u = _snap_hourly_utc(datetime.datetime.fromisoformat(ts_raw.replace("Z", "+00:00")))
        if dt_u is None:
            continue
        src = sources.get(rec.get("source_id"), {})
        if src.get("observation_type") == "forecast":
            continue
        sid = str(src.get("dwd_station_id") or stn_meta["dwd_id"]).zfill(5)
        wmo_id = str(src.get("wmo_station_id") or sid).strip()
        t_k = rec.get("temperature")
        td_k = rec.get("dew_point")
        rh = rec.get("relative_humidity")
        p_pa = rec.get("pressure_msl")
        ws = rec.get("wind_speed")
        wd = rec.get("wind_direction")
        gust = rec.get("wind_gust_speed")
        vis = rec.get("visibility")
        pr = rec.get("precipitation")
        sol_jm2 = rec.get("solar")
        cld = rec.get("cloud_cover")

        sw_wm2 = (float(sol_jm2) / 3600.0) if (sol_jm2 is not None and 0.0 <= float(sol_jm2) <= 5.0e6) else float("nan")
        tcc = (float(cld) / 100.0) if (cld is not None and 0.0 <= float(cld) <= 100.0) else float("nan")
        row = _build_knmi_station_row(
            sid=wmo_id if (len(wmo_id) == 5 and wmo_id.isdigit()) else sid,
            raw_name=str(src.get("station_name") or stn_meta["name"]),
            lat=float(src.get("lat") or stn_meta["lat"]),
            lon=float(src.get("lon") or stn_meta["lon"]),
            elev=float(src.get("height") or stn_meta["elev_m"]),
            obs_dt=dt_u,
            t_raw=float(t_k) if t_k is not None else float("nan"),
            td_raw=float(td_k) if td_k is not None else float("nan"),
            rh_raw=float(rh) if rh is not None else float("nan"),
            p_raw=float(p_pa) if p_pa is not None else float("nan"),
            ws_raw=float(ws) if ws is not None else float("nan"),
            wd_raw=float(wd) if wd is not None else float("nan"),
            gust_raw=float(gust) if gust is not None else float("nan"),
            vis_v=float(vis) if vis is not None else float("nan"),
            precip_mmh=float(pr) if pr is not None else float("nan"),
            precip_1h_mm=float(pr) if pr is not None else float("nan"),
            sw_down_wm2=sw_wm2,
            tcc=tcc,
            obs_source="dwd_brightsky",
            reject_calm_dir=True,
        )
        if row is not None:
            row["country"] = "DE"
            row["region"] = "DE_Germany"
            row["is_offshore"] = False
            row["provider"] = "dwd_brightsky"
            rows.append(row)
    return rows


def fetch_dwd_brightsky_provider(
    start_utc: datetime.datetime,
    end_utc: datetime.datetime,
    spec: DomainSpec,
    cache_dir: Path,
    *,
    thin_deg: float = 0.40,
    max_stations: int = 80,
) -> List[Dict[str, Any]]:
    ddir = cache_dir / "dwd_brightsky"
    cdc_raw = _cached_bytes(ddir / "dwd_cdc_stations.txt", DWD_CDC_STATIONS_URL).decode("latin-1", errors="ignore")
    min_d = int((_to_utc(start_utc) - datetime.timedelta(days=2)).strftime("%Y%m%d"))
    bbox = _domain_latlon_bbox(spec, pad_deg=-0.1)
    stns = parse_dwd_cdc_station_list(cdc_raw, bbox, min_end_yyyymmdd=min_d, thin_deg=thin_deg, max_stations=max_stations)
    if not stns:
        return []
    tag = f"{_to_utc(start_utc):%Y%m%d%H}_{_to_utc(end_utc):%Y%m%d%H}"
    s_iso = f"{_to_utc(start_utc):%Y-%m-%dT%H:%M:%SZ}"
    e_iso = f"{_to_utc(end_utc):%Y-%m-%dT%H:%M:%SZ}"
    out: List[Dict[str, Any]] = []
    for meta in stns:
        sid = meta["dwd_id"]
        qs = urllib.parse.urlencode(
            {"dwd_station_id": sid, "date": s_iso, "last_date": e_iso, "units": "si"}
        )
        try:
            raw = _cached_bytes(
                ddir / f"bs_{sid}_{tag}.json",
                f"{BRIGHTSKY_WEATHER_URL}?{qs}",
                timeout_s=15.0,
                polite_delay_s=0.08,
            )
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            logger.debug("BrightSky station %s failed: %s", sid, exc)
            continue
        out.extend(parse_brightsky_weather_payload(payload, meta))
    return out


# ---------------------------------------------------------------------------
# Provider 4: WMO FM-12 (`AAXX`) SYNOP via OGIMET + NOAA ISD Catalog
# ---------------------------------------------------------------------------


def parse_isd_wmo_catalog(csv_text: str, bbox: Tuple[float, float, float, float], min_year: int) -> Dict[str, Dict[str, Any]]:
    """Build `{wmo5: {name, country, lat, lon, elev_m}}` inside `bbox` from NOAA `isd-history.csv`."""
    lat_min, lat_max, lon_min, lon_max = bbox
    min_end = f"{int(min_year):04d}0101"
    catalog: Dict[str, Dict[str, Any]] = {}
    reader = csv.DictReader(io.StringIO(csv_text))
    for r in reader:
        usaf = (r.get("USAF") or "").strip()
        if len(usaf) != 6 or not usaf.endswith("0") or not usaf[:5].isdigit():
            continue
        if (r.get("END") or "") < min_end:
            continue
        try:
            lat = float((r.get("LAT") or "").strip())
            lon = float((r.get("LON") or "").strip())
        except ValueError:
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue
        try:
            elev = float((r.get("ELEV(M)") or "0").strip())
        except ValueError:
            elev = 0.0
        wmo = usaf[:5]
        catalog[wmo] = {
            "wmo_id": wmo,
            "icao": (r.get("ICAO") or "").strip(),
            "name": (r.get("STATION NAME") or wmo).strip(),
            "country": (r.get("CTRY") or "").strip(),
            "lat": lat,
            "lon": lon,
            "elev_m": elev,
        }
    return catalog


def _signed_synop_val(grp: str) -> Optional[float]:
    if len(grp) != 5 or "/" in grp[1:]:
        return None
    if not grp[1:].isdigit():
        return None
    sign = -1.0 if grp[1] == "1" else (1.0 if grp[1] == "0" else None)
    if sign is None:
        return None
    return sign * float(grp[2:]) * 0.1


def decode_fm12_synop_report(
    wmo_id: str,
    obs_dt: datetime.datetime,
    aaxx_text: str,
    meta: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Decode one WMO FM-12 (`AAXX ...==`) SYNOP report into a normalized SI row."""
    clean = aaxx_text.replace("=", " ").strip()
    tokens = [t for t in clean.split() if t]
    if "NIL" in tokens or len(tokens) < 6:
        return None
    try:
        idx_aaxx = tokens.index("AAXX")
        yyggi = tokens[idx_aaxx + 1]
        iw = int(yyggi[4]) if len(yyggi) >= 5 and yyggi[4].isdigit() else 1
        stn_tok = tokens[idx_aaxx + 2]
        if stn_tok == wmo_id:
            pos = idx_aaxx + 3
        else:
            pos = idx_aaxx + 2
        if pos + 1 >= len(tokens):
            return None
        irixhvv = tokens[pos]
        nddff = tokens[pos + 1]
    except (ValueError, IndexError):
        return None

    ws_scale = 0.514444 if iw in (3, 4) else 1.0
    vis_v = float("nan")
    if len(irixhvv) == 5 and irixhvv[3:5].isdigit():
        vis_v = _knmi_vv_code_to_meters(float(int(irixhvv[3:5])))

    tcc = float("nan")
    wd = float("nan")
    ws = float("nan")
    extra_ws = False
    if len(nddff) == 5:
        if nddff[0].isdigit() and 0 <= int(nddff[0]) <= 8:
            tcc = int(nddff[0]) / 8.0
        if nddff[1:3].isdigit():
            d_val = int(nddff[1:3])
            if 0 <= d_val <= 36:
                wd = float(d_val * 10)
        if nddff[3:5].isdigit():
            ff = int(nddff[3:5])
            if ff == 99:
                extra_ws = True
            else:
                ws = ff * ws_scale

    # Split remaining body before and after section markers (`333`, `444`, `555`)
    rest = tokens[pos + 2 :]
    if extra_ws and rest and rest[0].startswith("00") and len(rest[0]) == 5 and rest[0][2:].isdigit():
        ws = int(rest[0][2:]) * ws_scale
        rest = rest[1:]

    sec1: List[str] = []
    sec3: List[str] = []
    in_sec = 1
    for tok in rest:
        if tok in ("333", "444", "555"):
            in_sec = int(tok[0])
            continue
        if in_sec == 1:
            sec1.append(tok)
        elif in_sec == 3:
            sec3.append(tok)

    t_c = td_c = rh_pct = mslp_hpa = p_stn_hpa = precip_1h = gust = float("nan")
    for tok in sec1:
        if len(tok) != 5 or not tok[1:].isdigit():
            continue
        if tok[0] == "1":
            v = _signed_synop_val(tok)
            if v is not None:
                t_c = v
        elif tok[0] == "2":
            if tok[:2] == "29" and "/" not in tok:
                rh_pct = float(int(tok[2:]))
            else:
                v = _signed_synop_val(tok)
                if v is not None:
                    td_c = v
        elif tok[0] == "3" and tok[1:].isdigit():
            p_raw = int(tok[1:]) * 0.1
            p_stn_hpa = p_raw if p_raw >= 500.0 else (1000.0 + p_raw)
        elif tok[0] == "4" and tok[1:].isdigit():
            p_raw = int(tok[1:]) * 0.1
            mslp_hpa = p_raw if p_raw >= 500.0 else (1000.0 + p_raw)
        elif tok[0] == "6" and tok[1:].isdigit():
            tr = int(tok[4])
            if tr == 5:  # strictly 1-hour accumulation period
                rrr = int(tok[1:4])
                if rrr <= 989:
                    precip_1h = float(rrr)
                elif rrr == 990:
                    precip_1h = 0.025
                else:
                    precip_1h = (rrr - 990) * 0.1

    for tok in sec3:
        if len(tok) == 5 and tok.startswith("911") and tok[3:5].isdigit():
            gust = int(tok[3:5]) * ws_scale

    if math.isfinite(t_c) and math.isfinite(td_c) and not math.isfinite(rh_pct):
        rh_pct = _magnus_rh_pct(t_c, td_c)
    elif math.isfinite(t_c) and math.isfinite(rh_pct) and not math.isfinite(td_c):
        td_c = _magnus_dewpoint_c(t_c, rh_pct)

    elev = float(meta.get("elev_m") or 0.0)
    if not math.isfinite(mslp_hpa) and math.isfinite(p_stn_hpa):
        mslp_hpa = _hypsometric_qfe_to_mslp_hpa(p_stn_hpa, elev, t_c, rh_pct)

    row = _build_knmi_station_row(
        sid=wmo_id,
        raw_name=str(meta.get("name") or wmo_id),
        lat=float(meta["lat"]),
        lon=float(meta["lon"]),
        elev=elev,
        obs_dt=obs_dt,
        t_raw=t_c,
        td_raw=td_c,
        rh_raw=rh_pct,
        p_raw=mslp_hpa,
        ws_raw=ws,
        wd_raw=wd,
        gust_raw=gust,
        vis_v=vis_v,
        precip_mmh=precip_1h,
        precip_1h_mm=precip_1h,
        sw_down_wm2=float("nan"),
        tcc=tcc,
        obs_source="ogimet_synop",
        reject_calm_dir=True,
    )
    if row is None:
        return None
    cc, reg, off = classify_region(str(meta.get("country") or ""), bool(row["is_offshore"]), wmo_id, str(meta.get("name") or ""))
    row["country"] = cc
    row["region"] = reg
    row["is_offshore"] = off
    row["provider"] = "ogimet_synop"
    return row


def fetch_ogimet_synop_provider(
    start_utc: datetime.datetime,
    end_utc: datetime.datetime,
    spec: DomainSpec,
    cache_dir: Path,
    *,
    blocks: Tuple[str, ...] = ("03", "07", "06", "01"),
) -> List[Dict[str, Any]]:
    odir = cache_dir / "ogimet_synop"
    cat_cache = odir / "wmo_isd_catalog.json"
    if cat_cache.is_file() and cat_cache.stat().st_size > 100:
        catalog = json.loads(cat_cache.read_text(encoding="utf-8"))
    else:
        csv_raw = _cached_bytes(odir / "isd-history.csv", NOAA_ISD_HISTORY_URL, timeout_s=45.0).decode("utf-8", errors="ignore")
        catalog = parse_isd_wmo_catalog(csv_raw, _domain_latlon_bbox(spec, pad_deg=0.5), _to_utc(start_utc).year - 2)
        cat_cache.write_text(json.dumps(catalog), encoding="utf-8")

    # Query OGIMET in <= 12h chunks per WMO block so responses never truncate
    out: List[Dict[str, Any]] = []
    cur_t = _to_utc(start_utc)
    end_t = _to_utc(end_utc)
    chunks: List[Tuple[datetime.datetime, datetime.datetime]] = []
    while cur_t <= end_t:
        nxt = min(end_t, cur_t + datetime.timedelta(hours=11))
        chunks.append((cur_t, nxt))
        cur_t = nxt + datetime.timedelta(hours=1)

    for block in blocks:
        for t0, t1 in chunks:
            b_str = t0.strftime("%Y%m%d%H00")
            e_str = t1.strftime("%Y%m%d%H00")
            url = f"{OGIMET_SYNOP_URL}?block={block}&begin={b_str}&end={e_str}"
            cfile = odir / f"synop_blk{block}_{b_str}_{e_str}.txt"
            try:
                txt = _cached_bytes(cfile, url, timeout_s=25.0, polite_delay_s=3.5).decode("utf-8", errors="ignore")
            except Exception as exc:
                logger.warning("OGIMET block=%s %s..%s failed: %s", block, b_str, e_str, exc)
                continue
            if "Quota exceeded" in txt or "<html" in txt[:200].lower():
                logger.warning("OGIMET returned HTML/rate-limit for block=%s %s; remove %s before retrying", block, b_str, cfile)
                cfile.unlink(missing_ok=True)
                continue
            for line in txt.splitlines():
                if not line or line.startswith("#") or "," not in line:
                    continue
                parts = line.split(",", 6)
                if len(parts) < 7:
                    continue
                wmo_id = parts[0].strip()
                meta = catalog.get(wmo_id)
                if meta is None:
                    continue
                try:
                    obs_dt = datetime.datetime(
                        int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5]),
                        tzinfo=datetime.timezone.utc,
                    )
                except ValueError:
                    continue
                snap = _snap_hourly_utc(obs_dt, tolerance_s=900.0)
                if snap is None:
                    continue
                row = decode_fm12_synop_report(wmo_id, snap, parts[6], meta)
                if row is not None:
                    out.append(row)
    return out


# ---------------------------------------------------------------------------
# Provider 5: Iowa Environmental Mesonet (IEM) ASOS/METAR Batched Networks
# ---------------------------------------------------------------------------


def parse_iem_asos_csv(
    csv_text: str,
    country_iso: str,
    *,
    station_names: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Parse batched IEM ASOS/METAR CSV into hourly snapped SI station rows."""
    names = station_names or {}

    def _f(v: str) -> float:
        s = (v or "").strip()
        if not s or s.upper() in ("M", "NA", "NULL", "NONE", "NAN"):
            return float("nan")
        try:
            return float(s)
        except ValueError:
            return float("nan")

    # Keep closest report within +-25 minutes to each exact UTC hour per station
    best_by_hour: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
    reader = csv.DictReader(io.StringIO(csv_text))
    for r in reader:
        sid = (r.get("station") or "").strip().upper()
        v_str = (r.get("valid") or "").strip()
        if not sid or not v_str:
            continue
        try:
            obs_dt = datetime.datetime.strptime(v_str[:16], "%Y-%m-%d %H:%M").replace(tzinfo=datetime.timezone.utc)
        except ValueError:
            continue
        snap = _snap_hourly_utc(obs_dt, tolerance_s=1500.0)
        if snap is None:
            continue
        dist_s = abs((obs_dt - snap).total_seconds())

        lat = _f(r.get("lat", ""))
        lon = _f(r.get("lon", ""))
        elev = _f(r.get("elevation", ""))
        t_c = _f(r.get("tmpc", ""))
        td_c = _f(r.get("dwpc", ""))
        rh_pct = _magnus_rh_pct(t_c, td_c)
        drct = _f(r.get("drct", ""))
        sknt = _f(r.get("sknt", ""))
        gust_kt = _f(r.get("gust", ""))
        ws = (sknt * 0.514444) if math.isfinite(sknt) else float("nan")
        gust = (gust_kt * 0.514444) if math.isfinite(gust_kt) else float("nan")
        mslp_hpa = _f(r.get("mslp", ""))
        if not math.isfinite(mslp_hpa):
            mslp_hpa = _qnh_inhg_to_mslp_hpa(_f(r.get("alti", "")), elev, t_c, td_c)
        vsby_mi = _f(r.get("vsby", ""))
        vis_m = (vsby_mi * 1609.344) if (math.isfinite(vsby_mi) and vsby_mi >= 0.0) else float("nan")
        p01m = _f(r.get("p01m", ""))

        sname = names.get(sid, sid)
        row = _build_knmi_station_row(
            sid=sid,
            raw_name=sname,
            lat=lat,
            lon=lon,
            elev=elev if math.isfinite(elev) else 0.0,
            obs_dt=snap,
            t_raw=t_c,
            td_raw=td_c,
            rh_raw=rh_pct,
            p_raw=mslp_hpa,
            ws_raw=ws,
            wd_raw=drct,
            gust_raw=gust,
            vis_v=vis_m,
            precip_mmh=p01m,
            precip_1h_mm=p01m,
            sw_down_wm2=float("nan"),
            tcc=float("nan"),
            obs_source="iem_metar",
            reject_calm_dir=True,
        )
        if row is None:
            continue
        cc, reg, off = classify_region(country_iso, bool(row["is_offshore"]), sid, sname)
        row["country"] = cc
        row["region"] = reg
        row["is_offshore"] = off
        row["provider"] = "iem_metar"
        hkey = (sid, snap.isoformat())
        prev = best_by_hour.get(hkey)
        if prev is None or dist_s < prev[0]:
            best_by_hour[hkey] = (dist_s, row)
    return [pair[1] for pair in best_by_hour.values()]


def fetch_iem_metar_provider(
    start_utc: datetime.datetime,
    end_utc: datetime.datetime,
    spec: DomainSpec,
    cache_dir: Path,
    *,
    networks: Tuple[Tuple[str, str], ...] = (
        ("GB__ASOS", "UK"),
        ("FR__ASOS", "FR"),
        ("DK__ASOS", "DK"),
        ("NO__ASOS", "NO"),
        ("NL__ASOS", "NL"),
        ("BE__ASOS", "BE"),
    ),
) -> List[Dict[str, Any]]:
    idir = cache_dir / "iem_metar"
    lat_min, lat_max, lon_min, lon_max = _domain_latlon_bbox(spec, pad_deg=0.2)
    t0 = _to_utc(start_utc)
    t1 = _to_utc(end_utc) + datetime.timedelta(days=1)
    out: List[Dict[str, Any]] = []
    for net, cc in networks:
        gj_raw = _cached_bytes(
            idir / f"{net}.geojson",
            IEM_GEOJSON_URL.format(network=net),
            timeout_s=20.0,
        )
        gj = json.loads(gj_raw.decode("utf-8"))
        stns: List[str] = []
        names: Dict[str, str] = {}
        for feat in gj.get("features", []):
            coords = (feat.get("geometry") or {}).get("coordinates") or []
            props = feat.get("properties") or {}
            sid = str(props.get("sid") or "").strip().upper()
            if not sid or len(coords) < 2:
                continue
            lon, lat = float(coords[0]), float(coords[1])
            if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
                stns.append(sid)
                names[sid] = str(props.get("sname") or sid)
        if not stns:
            continue
        params = [("station", s) for s in sorted(set(stns))] + [
            ("data", "tmpc,dwpc,drct,sknt,mslp,alti,gust,p01m,vsby"),
            ("year1", f"{t0.year}"),
            ("month1", f"{t0.month}"),
            ("day1", f"{t0.day}"),
            ("year2", f"{t1.year}"),
            ("month2", f"{t1.month}"),
            ("day2", f"{t1.day}"),
            ("tz", "Etc/UTC"),
            ("format", "onlycomma"),
            ("latlon", "yes"),
            ("elev", "yes"),
        ]
        url = f"{IEM_ASOS_CSV_URL}?{urllib.parse.urlencode(params)}"
        cfile = idir / f"asos_{net}_{t0:%Y%m%d}_{t1:%Y%m%d}.csv"
        try:
            csv_txt = _cached_bytes(cfile, url, timeout_s=45.0, polite_delay_s=2.5).decode("utf-8", errors="ignore")
        except Exception as exc:
            logger.warning("IEM ASOS fetch failed for %s: %s", net, exc)
            continue
        out.extend(parse_iem_asos_csv(csv_txt, cc, station_names=names))
    return out


# Register built-in providers in priority order
register_verification_provider("knmi_hourly", fetch_knmi_hourly_provider)
register_verification_provider("rmi_belgium", fetch_rmi_belgium_provider)
register_verification_provider("dwd_brightsky", fetch_dwd_brightsky_provider)
register_verification_provider("ogimet_synop", fetch_ogimet_synop_provider)
register_verification_provider("iem_metar", fetch_iem_metar_provider)


# ---------------------------------------------------------------------------
# Deduplication, ECMWF IFS Step-0 Analysis Loader & Regional Verification
# ---------------------------------------------------------------------------


_MERGE_FILL_FIELDS = (
    "t2m_c",
    "td2m_c",
    "rh_pct",
    "mslp_hpa",
    "ws10_ms",
    "wd10_deg",
    "u10_ms",
    "v10_ms",
    "gust10_ms",
    "vis_m",
    "precip_mmh",
    "precip_1h_mm",
    "sw_down_wm2",
    "tcc",
)


def deduplicate_hourly_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    provider_priority: Sequence[str] = ("knmi_hourly", "rmi_belgium", "dwd_brightsky", "ogimet_synop", "iem_metar"),
    match_radius_m: float = 3000.0,
) -> List[Dict[str, Any]]:
    """Merge duplicate stations per UTC hour by priority, gap-filling missing fields cleanly."""
    prio_rank = {p: idx for idx, p in enumerate(provider_priority)}
    ordered = sorted(
        rows,
        key=lambda r: (
            str(r.get("obs_time_utc") or ""),
            prio_rank.get(str(r.get("provider") or ""), 99),
            str(r.get("station_id") or ""),
        ),
    )
    kept_by_time: Dict[str, List[Dict[str, Any]]] = {}
    out: List[Dict[str, Any]] = []
    for r in ordered:
        t_key = str(r.get("obs_time_utc") or "")
        bucket = kept_by_time.setdefault(t_key, [])
        sid = str(r.get("station_id") or "").strip().upper()
        lat = float(r["lat"])
        lon = float(r["lon"])
        cos_lat = max(0.2, math.cos(math.radians(lat)))

        matched_primary: Optional[Dict[str, Any]] = None
        for existing in bucket:
            if existing["station_id"].upper() == sid and sid.isdigit():
                matched_primary = existing
                break
            d_y = (lat - float(existing["lat"])) * 111_195.0
            d_x = (lon - float(existing["lon"])) * 111_195.0 * cos_lat
            if math.hypot(d_x, d_y) <= match_radius_m:
                matched_primary = existing
                break

        if matched_primary is None:
            copy_r = dict(r)
            bucket.append(copy_r)
            out.append(copy_r)
        else:
            for fk in _MERGE_FILL_FIELDS:
                cur_v = matched_primary.get(fk, float("nan"))
                new_v = r.get(fk, float("nan"))
                if (cur_v is None or (isinstance(cur_v, float) and not math.isfinite(cur_v))) and (
                    new_v is not None and math.isfinite(float(new_v))
                ):
                    matched_primary[fk] = float(new_v)
    return out


def fetch_or_load_ifs_analysis_dataset(
    valid_dt: datetime.datetime,
    spec: DomainSpec,
    cache_dir: Path | str,
    *,
    source: str = "google",
    resol: str = "0p1",
) -> xr.Dataset:
    """Download/cache ECMWF IFS step-0 analysis and return cropped `xr.Dataset` for `compute_upper_air_vs_era5`."""
    from tempest_v2.ic_builder import _read_cfgrib_var_map
    from tempest_v2.ingest_ecmwf import download_ecmwf_data

    u_dt = _to_utc(valid_dt).replace(minute=0, second=0, microsecond=0)
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    sfc_p, pl_p = download_ecmwf_data(
        step=0,
        resol=resol,
        output_dir=cdir,
        levels=[1000, 925, 850, 700, 500],
        pl_vars=["u", "v", "t", "q", "gh"],
        sfc_vars=["msl", "2t", "2d", "10u", "10v"],
        include_soil=False,
        source=source,
        run_date=u_dt.strftime("%Y-%m-%d"),
        run_time=u_dt.hour,
        skip_existing=True,
    )
    return load_ifs_analysis_dataset(sfc_p, pl_p, spec=spec)


def load_ifs_analysis_dataset(
    sfc_grib: Path | str,
    pl_grib: Path | str,
    *,
    spec: Optional[DomainSpec] = None,
) -> xr.Dataset:
    """Build an in-memory `xr.Dataset` from ECMWF IFS step-0 GRIB2 files compatible with `compute_upper_air_vs_era5`."""
    from tempest_v2.ic_builder import _read_cfgrib_var_map

    smap = _read_cfgrib_var_map(Path(sfc_grib), use_cache=False)
    pmap = _read_cfgrib_var_map(Path(pl_grib), use_cache=False)
    t_da, lats, lons = pmap["t"]
    lvl_coord = next(c for c in ("isobaricInhPa", "level") if c in t_da.coords)
    levels = np.asarray(t_da.coords[lvl_coord].values, dtype=np.float64)

    la = np.asarray(lats, dtype=np.float64)
    lo = ((np.asarray(lons, dtype=np.float64) + 180.0) % 360.0) - 180.0
    if spec is not None:
        lat_min, lat_max, lon_min, lon_max = _domain_latlon_bbox(spec, pad_deg=1.0)
        lat_mask = (la >= lat_min) & (la <= lat_max)
        lon_mask = (lo >= lon_min) & (lo <= lon_max)
    else:
        lat_mask = np.ones_like(la, dtype=bool)
        lon_mask = np.ones_like(lo, dtype=bool)

    la_idx = np.nonzero(lat_mask)[0]
    lo_idx = np.nonzero(lon_mask)[0]
    la_sub = la[la_idx]
    lo_sub = lo[lo_idx]
    lon_order = np.argsort(lo_sub)
    lo_sub = lo_sub[lon_order]
    lo_idx_ord = lo_idx[lon_order]
    if la_sub[0] > la_sub[-1]:
        la_sub = la_sub[::-1]
        la_idx = la_idx[::-1]

    def _crop2(da: xr.DataArray) -> np.ndarray:
        arr = np.asarray(da.values, dtype=np.float32)
        while arr.ndim > 2:
            arr = arr[0]
        return arr[np.ix_(la_idx, lo_idx_ord)]

    def _crop3(da: xr.DataArray) -> np.ndarray:
        arr = np.asarray(da.values, dtype=np.float32)
        while arr.ndim > 3:
            arr = arr[0]
        return arr[:, la_idx, :][:, :, lo_idx_ord]

    data_vars: Dict[str, Any] = {}
    for sk, out_k in (("msl", "msl"), ("t2m", "t2m"), ("2t", "t2m")):
        if sk in smap and out_k not in data_vars:
            data_vars[out_k] = (("latitude", "longitude"), _crop2(smap[sk][0]))
    for pk in ("t", "gh", "z", "u", "v", "q"):
        if pk in pmap:
            data_vars[pk] = (("level", "latitude", "longitude"), _crop3(pmap[pk][0]))
    if "gh" not in data_vars and "z" in data_vars:
        dims, arr_z = data_vars["z"]
        data_vars["gh"] = (dims, (arr_z / np.float32(GRAVITY_M_S2)).astype(np.float32))
    if "z" not in data_vars and "gh" in data_vars:
        dims, arr_gh = data_vars["gh"]
        data_vars["z"] = (dims, (arr_gh * np.float32(GRAVITY_M_S2)).astype(np.float32))

    return xr.Dataset(
        data_vars=data_vars,
        coords={"level": levels, "latitude": la_sub, "longitude": lo_sub},
    )


def plot_regional_verification_map(
    out_png: Path | str,
    lead_h: float,
    valid_dt: datetime.datetime,
    spec: DomainSpec,
    grid: Dict[str, Any],
    matched_rows: Sequence[Dict[str, Any]],
    overall_stats: Dict[str, Any],
) -> Path:
    """Render a domain-wide 2x2 multi-country Cartopy map (T2m, MSLP+Wind, RH, Precip)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    use_cartopy = True
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except Exception:
        use_cartopy = False

    lat = grid["lat"]
    lon = grid["lon"]
    ext = [float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())]
    fig = plt.figure(figsize=(14.5, 11.5), dpi=140)
    proj_kw = {"subplot_kw": {"projection": ccrs.PlateCarree()}} if use_cartopy else {}
    xform = {"transform": ccrs.PlateCarree()} if use_cartopy else {}

    def _prep_ax(pos: int, title: str):
        ax = fig.add_subplot(2, 2, pos, **proj_kw.get("subplot_kw", {}))
        if use_cartopy:
            ax.set_extent(ext, crs=ccrs.PlateCarree())
            try:
                ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.75, edgecolor="#222222")
                ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.6, linestyle="--", edgecolor="#444444")
            except Exception:
                pass
        else:
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        return ax

    st_lon = np.array([r["lon"] for r in matched_rows], dtype=np.float64)
    st_lat = np.array([r["lat"] for r in matched_rows], dtype=np.float64)

    # Panel 1: 2m Temperature
    ax1 = _prep_ax(1, "2m Temperatuur (°C) — Tempest (vlak) vs Alle Stations (cirkels)")
    obs_t = np.array([r["t2m_c"] for r in matched_rows], dtype=np.float64)
    all_t = np.concatenate([grid["t2m_c"][np.isfinite(grid["t2m_c"])], obs_t[np.isfinite(obs_t)]])
    vmin_t = math.floor(float(np.min(all_t)) - 0.5) if all_t.size else -5.0
    vmax_t = math.ceil(float(np.max(all_t)) + 0.5) if all_t.size else 15.0
    if vmax_t <= vmin_t:
        vmax_t = vmin_t + 2.0
    pm1 = ax1.pcolormesh(lon, lat, grid["t2m_c"], cmap="RdYlBu_r", vmin=vmin_t, vmax=vmax_t, shading="auto", **xform)
    mt = np.isfinite(obs_t)
    if np.any(mt):
        ax1.scatter(st_lon[mt], st_lat[mt], c=obs_t[mt], cmap="RdYlBu_r", vmin=vmin_t, vmax=vmax_t, s=26, edgecolors="black", linewidths=0.6, zorder=5, **xform)
    fig.colorbar(pm1, ax=ax1, fraction=0.042, pad=0.03, label="°C")

    # Panel 2: MSLP & Wind
    ax2 = _prep_ax(2, "MSLP (hPa) & 10m Wind (m/s) — Tempest vs Land + Noordzee")
    ws_grid = np.hypot(grid["u10_geo"], grid["v10_geo"])
    vmax_w = max(14.0, float(np.nanpercentile(ws_grid, 98)))
    pm2 = ax2.pcolormesh(lon, lat, ws_grid, cmap="YlGnBu", vmin=0.0, vmax=vmax_w, shading="auto", **xform)
    pmin, pmax = math.floor(float(np.nanmin(grid["mslp_hpa"]))), math.ceil(float(np.nanmax(grid["mslp_hpa"])))
    if pmax > pmin:
        lvls = np.arange(pmin, pmax + 1, 2 if (pmax - pmin) > 16 else 1)
        cs = ax2.contour(lon, lat, grid["mslp_hpa"], levels=lvls, colors="black", linewidths=0.75, **xform)
        ax2.clabel(cs, fmt="%d", fontsize=7)
    obs_w = np.array([r["ws10_ms"] for r in matched_rows], dtype=np.float64)
    mw = np.isfinite(obs_w)
    if np.any(mw):
        ax2.scatter(st_lon[mw], st_lat[mw], c=obs_w[mw], cmap="YlGnBu", vmin=0.0, vmax=vmax_w, s=26, edgecolors="black", linewidths=0.6, zorder=5, **xform)
    fig.colorbar(pm2, ax=ax2, fraction=0.042, pad=0.03, label="m/s")

    # Panel 3: RH2m
    ax3 = _prep_ax(3, "Relatieve Vochtigheid 2m (%) — Model vs Stations")
    pm3 = ax3.pcolormesh(lon, lat, grid["rh_pct"], cmap="PuBu", vmin=50.0, vmax=100.0, shading="auto", **xform)
    obs_r = np.array([r["rh_pct"] for r in matched_rows], dtype=np.float64)
    mr = np.isfinite(obs_r)
    if np.any(mr):
        ax3.scatter(st_lon[mr], st_lat[mr], c=obs_r[mr], cmap="PuBu", vmin=50.0, vmax=100.0, s=26, edgecolors="black", linewidths=0.6, zorder=5, **xform)
    fig.colorbar(pm3, ax=ax3, fraction=0.042, pad=0.03, label="%")

    # Panel 4: Precipitation
    ax4 = _prep_ax(4, f"Neerslag ({matched_rows[0]['precip_unit'] if matched_rows else 'mm/u'}) — Model vs Stations")
    p_field = np.ma.masked_less(grid["precip_mmh"], 0.05)
    ax4.set_facecolor("#f3f4f6")
    pm4 = ax4.pcolormesh(lon, lat, p_field, cmap="turbo", vmin=0.0, vmax=15.0, shading="auto", **xform)
    obs_p = np.array([r.get("obs_precip_cmp", float("nan")) for r in matched_rows], dtype=np.float64)
    mp = np.isfinite(obs_p)
    if np.any(mp):
        ax4.scatter(st_lon[mp], st_lat[mp], c=obs_p[mp], cmap="turbo", vmin=0.0, vmax=15.0, s=28, edgecolors="black", linewidths=0.6, zorder=5, **xform)
    fig.colorbar(pm4, ax=ax4, fraction=0.042, pad=0.03, label="mm/u")

    s = overall_stats
    fig.suptitle(
        f"Tempest-NWP ({spec.name}) Multi-Country Verificatie | T+{lead_h:02.0f}h | Valid: {valid_dt:%Y-%m-%d %H:%MZ}\n"
        f"Stations={len(matched_rows)} | T2m bias {s['t2m']['bias']:+.2f} K (RMSE {s['t2m']['rmse']:.2f}) | "
        f"MSLP bias {s['mslp']['bias']:+.2f} hPa (RMSE {s['mslp']['rmse']:.2f}) | "
        f"Wind bias {s['ws10']['bias']:+.2f} m/s (RMSE {s['ws10']['rmse']:.2f})",
        fontsize=11,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.935))
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def verify_run_against_regional_stations(
    input_path: Path | str,
    *,
    outdir: Optional[Path | str] = None,
    obs_cache_dir: Optional[Path | str] = None,
    providers: Optional[Sequence[str]] = None,
    rim_margin_cells: int = 12,
    independent_after_hour: Optional[float] = None,
    max_lead_hours: Optional[float] = None,
    compare_ifs: bool = True,
    ifs_grib_dir: Optional[Path | str] = None,
    compare_ifs_analysis: bool = True,
    ifs_analysis_cache_dir: Optional[Path | str] = None,
    ifs_analysis_source: str = "google",
    make_maps: bool = True,
) -> Dict[str, Any]:
    """Run multi-country + North Sea surface and upper-air verification for a Tempest forecast directory."""
    items, manifest = discover_forecast_wx1(input_path)
    if max_lead_hours is not None:
        items = [it for it in items if it[0] <= float(max_lead_hours) + 1e-6]
    if not items:
        raise FileNotFoundError(f"No forecast_*_T+*h.wx1 files found under {input_path}")

    root = Path(input_path)
    run_base = root if (root / "manifest.json").is_file() else (root.parent if root.name in ("d1", "d2", "d3") else root)
    eff_outdir = Path(outdir) if outdir is not None else (run_base / "verification" / "regional")
    eff_outdir.mkdir(parents=True, exist_ok=True)
    eff_obs_cache = Path(obs_cache_dir) if obs_cache_dir is not None else (eff_outdir / "obs_cache")
    eff_anl_cache = Path(ifs_analysis_cache_dir) if ifs_analysis_cache_dir is not None else (eff_outdir / "ifs_analysis_cache")

    if independent_after_hour is None:
        has_da = bool(manifest and isinstance(manifest.get("da"), dict) and manifest["da"].get("var3d"))
        indep_h = 4.0 if has_da else 2.0
    else:
        indep_h = float(independent_after_hour)

    with wx1.open_dataset(items[0][2]) as ds0:
        domain_name = str(ds0.attrs.get("domain_name") or (manifest or {}).get("domain") or "lam_bnl_ns_de_2p5km").strip()
        nz_attr = int(ds0.attrs.get("nz") or (manifest or {}).get("nz") or 65)
    spec = get_domain_spec(domain_name, nz=nz_attr)

    t_start = _to_utc(items[0][1])
    t_end = _to_utc(items[-1][1])

    selected_providers = (
        [p.strip().lower() for p in providers if p.strip()]
        if providers is not None
        else list(VERIFICATION_PROVIDERS.keys())
    )
    raw_rows: List[Dict[str, Any]] = []
    provider_raw_counts: Dict[str, int] = {}
    for pname in selected_providers:
        fn = VERIFICATION_PROVIDERS.get(pname)
        if fn is None:
            raise ValueError(f"Unknown verification provider {pname!r}; registered: {list(VERIFICATION_PROVIDERS)}")
        try:
            fetched = fn(t_start, t_end, spec, eff_obs_cache)
            inside = _filter_inside_domain_margin(fetched, spec, rim_margin_cells=rim_margin_cells)
            provider_raw_counts[pname] = len(inside)
            raw_rows.extend(inside)
            logger.info("Provider %s fetched %d rows (%d inside rim margin)", pname, len(fetched), len(inside))
        except Exception as exc:
            logger.warning("Regional provider %s failed: %s", pname, exc)
            provider_raw_counts[pname] = 0

    dedup_rows = deduplicate_hourly_rows(raw_rows)
    rows_by_hour: Dict[str, List[Dict[str, Any]]] = {}
    for r in dedup_rows:
        obs_t = str(r.get("obs_time_utc") or "")
        if obs_t:
            dt_k = _to_utc(datetime.datetime.fromisoformat(obs_t.replace("Z", "+00:00"))).strftime("%Y-%m-%dT%H:%MZ")
            rows_by_hour.setdefault(dt_k, []).append(r)

    eff_ifs_dir = Path(ifs_grib_dir) if ifs_grib_dir is not None else (_auto_discover_ifs_dir(run_base, manifest) if compare_ifs else None)
    ifs_by_time = discover_ifs_grib_by_valid_time(eff_ifs_dir) if eff_ifs_dir is not None else {}

    all_pairs: List[Dict[str, Any]] = []
    indep_pairs: List[Dict[str, Any]] = []
    ifs_t_all: List[Dict[str, Any]] = []
    ifs_r_all: List[Dict[str, Any]] = []
    ifs_t_indep: List[Dict[str, Any]] = []
    ifs_r_indep: List[Dict[str, Any]] = []
    upper_air_recs: List[Dict[str, Any]] = []
    hourly_records: List[Dict[str, Any]] = []
    map_paths: List[Path] = []

    prev_tot_precip: Optional[np.ndarray] = None
    prev_precip_parts: Optional[Dict[str, np.ndarray]] = None
    prev_sw_down: Optional[np.ndarray] = None
    prev_lead_h: Optional[float] = None

    for lead_h, valid_dt, wx1_path in items:
        v_key = _to_utc(valid_dt).strftime("%Y-%m-%dT%H:%MZ")
        stns = rows_by_hour.get(v_key, [])
        dt_h = (lead_h - prev_lead_h) if (prev_lead_h is not None and lead_h > prev_lead_h) else 1.0
        had_prev = prev_tot_precip is not None
        matched, grid = sample_wx1_at_stations(
            wx1_path,
            stns,
            prev_total_precip=prev_tot_precip,
            prev_precip_parts=prev_precip_parts,
            prev_sw_down=prev_sw_down,
            average_sw_down=(lead_h > 0.0 and prev_sw_down is not None and abs(dt_h - 1.0) < 0.25),
            interval_h=dt_h,
        )
        prev_tot_precip = grid["tot_precip_mm"]
        prev_sw_down = grid.get("sw_down")
        prev_precip_parts = {
            "rain_acc": grid["rain_acc"],
            "snow_acc": grid["snow_acc"],
            "graupel_acc": grid["graupel_acc"],
        }
        if grid.get("lightning_acc") is not None:
            prev_precip_parts["lightning_acc"] = grid["lightning_acc"]
        prev_lead_h = lead_h

        for row in matched:
            row["lead_hours"] = lead_h
            row["valid_time_utc"] = valid_dt.isoformat()
            if had_prev and lead_h > 0.0 and abs(dt_h - 1.0) < 0.25 and math.isfinite(row.get("precip_1h_mm", float("nan"))):
                row["obs_precip_cmp"] = row["precip_1h_mm"]
                row["mod_precip_cmp"] = row["mod_precip_step_mm"]
                row["precip_unit"] = "mm/1h"
            else:
                row["obs_precip_cmp"] = row.get("precip_mmh", float("nan"))
                row["mod_precip_cmp"] = row["mod_precip_mmh"]
                row["precip_unit"] = "mm/u"

        is_indep = bool(lead_h + 1e-6 >= indep_h)
        all_pairs.extend(matched)
        if is_indep:
            indep_pairs.extend(matched)
        hr_stats = _summarize_matched_rows(matched)

        hr_rec: Dict[str, Any] = {
            "lead_hours": lead_h,
            "valid_time_utc": valid_dt.isoformat(),
            "independent": is_indep,
            "overall": hr_stats,
        }

        if compare_ifs and v_key in ifs_by_time and stns:
            ifs_matched = sample_ifs_grib_at_stations(ifs_by_time[v_key], stns)
            for ir in ifs_matched:
                ir["lead_hours"] = lead_h
                ir["valid_time_utc"] = valid_dt.isoformat()
            ta, ra = _align_rows_with_ifs(matched, ifs_matched)
            hr_rec["ifs"] = _summarize_matched_rows(ra)
            hr_rec["skill_vs_ifs"] = compute_skill_score_vs_ifs(_summarize_matched_rows(ta), hr_rec["ifs"])
            ifs_t_all.extend(ta)
            ifs_r_all.extend(ra)
            if is_indep:
                ifs_t_indep.extend(ta)
                ifs_r_indep.extend(ra)

        if compare_ifs_analysis and lead_h > 0.0 and valid_dt.hour in (0, 12):
            try:
                ds_anl = fetch_or_load_ifs_analysis_dataset(
                    valid_dt, spec, eff_anl_cache, source=ifs_analysis_source
                )
                try:
                    ua = compute_upper_air_vs_era5(wx1_path, ds_anl, rim_width=rim_margin_cells, valid_dt=valid_dt)
                    ua["lead_hours"] = lead_h
                    ua["valid_time_utc"] = valid_dt.isoformat()
                    upper_air_recs.append(ua)
                    hr_rec["ifs_analysis_upper_air"] = ua
                finally:
                    ds_anl.close()
            except Exception as exc:
                logger.warning("IFS analysis upper-air check failed at %s: %s", valid_dt.isoformat(), exc)

        hourly_records.append(hr_rec)

        if make_maps and matched and (abs(lead_h % 6.0) < 1e-4 or lead_h == items[-1][0]):
            tag = f"{int(round(lead_h)):03d}" if abs(lead_h - round(lead_h)) < 1e-4 else f"{lead_h:g}"
            mp = plot_regional_verification_map(
                eff_outdir / "maps" / f"regional_map_T+{tag}h.png",
                lead_h,
                valid_dt,
                spec,
                grid,
                matched,
                hr_stats,
            )
            map_paths.append(mp)

    def _by_region_summary(pair_rows: Sequence[Dict[str, Any]], ifs_t_rows: Sequence[Dict[str, Any]], ifs_r_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        out_r: Dict[str, Any] = {}
        for reg in (*REGIONS, "ALL_STATIONS", "ALL_LAND"):
            if reg == "ALL_STATIONS":
                sub = list(pair_rows)
                t_sub, r_sub = list(ifs_t_rows), list(ifs_r_rows)
            elif reg == "ALL_LAND":
                sub = [r for r in pair_rows if not r.get("is_offshore")]
                t_sub = [r for r in ifs_t_rows if not r.get("is_offshore")]
                r_sub = [r for r in ifs_r_rows if not r.get("is_offshore")]
            else:
                sub = [r for r in pair_rows if r.get("region") == reg]
                t_sub = [r for r in ifs_t_rows if r.get("region") == reg]
                r_sub = [r for r in ifs_r_rows if r.get("region") == reg]
            if not sub:
                continue
            blk = _summarize_matched_rows(sub)
            if t_sub and r_sub:
                ts_a = _summarize_matched_rows(t_sub)
                rs_a = _summarize_matched_rows(r_sub)
                blk["ifs"] = rs_a
                blk["skill_vs_ifs"] = compute_skill_score_vs_ifs(ts_a, rs_a)
            out_r[reg] = blk
        return out_r

    by_region_indep = _by_region_summary(indep_pairs, ifs_t_indep, ifs_r_indep)
    by_region_all = _by_region_summary(all_pairs, ifs_t_all, ifs_r_all)

    # Write regional CSV summary (independent window)
    reg_csv_rows: List[Dict[str, Any]] = []
    for reg, blk in by_region_indep.items():
        sk = blk.get("skill_vs_ifs") or {}
        reg_csv_rows.append(
            {
                "region": reg,
                "n_unique_stations": blk.get("n_unique_stations", blk["n_stations"]),
                "n_station_hours": blk["t2m"]["n"],
                "t2m_bias_k": round(blk["t2m"]["bias"], 3),
                "t2m_rmse_k": round(blk["t2m"]["rmse"], 3),
                "td2m_bias_k": round(blk["td2m"]["bias"], 3),
                "rh_bias_pct": round(blk["rh"]["bias"], 2),
                "mslp_bias_hpa": round(blk["mslp"]["bias"], 3),
                "mslp_rmse_hpa": round(blk["mslp"]["rmse"], 3),
                "ws10_bias_ms": round(blk["ws10"]["bias"], 3),
                "ws10_rmse_ms": round(blk["ws10"]["rmse"], 3),
                "wdir_mae_deg": round(blk["wdir"]["mae_deg"], 1),
                "gust10_bias_ms": round(blk["gust10"]["bias"], 3),
                "sw_down_bias_wm2": round(blk["sw_down"]["bias"], 1),
                "precip_bias_mmh": round(blk["precip"]["bias"], 3),
                "ss_t2m_vs_ifs": round(sk.get("t2m", {}).get("skill_score", float("nan")), 3),
                "ss_mslp_vs_ifs": round(sk.get("mslp", {}).get("skill_score", float("nan")), 3),
                "ss_ws10_vs_ifs": round(sk.get("ws10", {}).get("skill_score", float("nan")), 3),
            }
        )
    if reg_csv_rows:
        _write_csv(eff_outdir / "regional_verification_by_region.csv", reg_csv_rows, list(reg_csv_rows[0].keys()))

    hr_csv_rows = [
        {
            "lead_hours": r["lead_hours"],
            "valid_time_utc": r["valid_time_utc"],
            "independent": r["independent"],
            "n_stations": r["overall"]["n_stations"],
            "t2m_bias_k": round(r["overall"]["t2m"]["bias"], 3),
            "t2m_rmse_k": round(r["overall"]["t2m"]["rmse"], 3),
            "mslp_bias_hpa": round(r["overall"]["mslp"]["bias"], 3),
            "mslp_rmse_hpa": round(r["overall"]["mslp"]["rmse"], 3),
            "ws10_bias_ms": round(r["overall"]["ws10"]["bias"], 3),
            "ws10_rmse_ms": round(r["overall"]["ws10"]["rmse"], 3),
            "rh_bias_pct": round(r["overall"]["rh"]["bias"], 2),
        }
        for r in hourly_records
    ]
    if hr_csv_rows:
        _write_csv(eff_outdir / "regional_verification_hourly.csv", hr_csv_rows, list(hr_csv_rows[0].keys()))

    ts_png = _plot_regional_timeseries(eff_outdir / "regional_timeseries_by_region.png", hourly_records, by_region_indep, spec.name) if hourly_records else None

    summary: Dict[str, Any] = {
        "domain_name": spec.name,
        "rim_margin_cells": int(rim_margin_cells),
        "independent_after_hour": indep_h,
        "verified_hours": len(hourly_records),
        "providers_raw_counts": provider_raw_counts,
        "deduplicated_rows": len(dedup_rows),
        "independent_by_region": by_region_indep,
        "overall_by_region": by_region_all,
        "ifs_analysis_upper_air": {
            "overall": _aggregate_upper_air_records(upper_air_recs),
            "by_valid_time": upper_air_recs,
        },
        "hourly": hourly_records,
        "artifacts": {
            "summary_json": str(eff_outdir / "regional_verification_summary.json"),
            "region_csv": str(eff_outdir / "regional_verification_by_region.csv"),
            "hourly_csv": str(eff_outdir / "regional_verification_hourly.csv"),
            "timeseries_png": str(ts_png) if ts_png is not None else None,
            "map_pngs": [str(p) for p in map_paths],
        },
    }
    (eff_outdir / "regional_verification_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def _plot_regional_timeseries(
    out_png: Path,
    hourly_records: Sequence[Dict[str, Any]],
    by_region_indep: Dict[str, Any],
    domain_name: str,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    leads = np.array([r["lead_hours"] for r in hourly_records], dtype=np.float64)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=130)
    ax_list = axes.ravel()

    def _plot_metric(ax, key: str, title: str, ylabel: str) -> None:
        ax.axhline(0.0, color="black", linewidth=0.7)
        b = [r["overall"][key]["bias"] for r in hourly_records]
        rm = [r["overall"][key]["rmse"] for r in hourly_records]
        ax.plot(leads, b, "o-", label="Tempest Bias")
        ax.plot(leads, rm, "s--", label="Tempest RMSE")
        if any("ifs" in r for r in hourly_records):
            ib = [r["ifs"][key]["bias"] if "ifs" in r else float("nan") for r in hourly_records]
            irm = [r["ifs"][key]["rmse"] if "ifs" in r else float("nan") for r in hourly_records]
            ax.plot(leads, irm, "kD--", markersize=4.5, label="IFS 0.1° RMSE")
            ax.plot(leads, ib, "k:", alpha=0.7, label="IFS 0.1° Bias")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Lead (uur)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)

    _plot_metric(ax_list[0], "t2m", "2m Temperatuur (alle landen)", "K")
    _plot_metric(ax_list[1], "mslp", "MSLP (alle landen + Noordzee)", "hPa")
    _plot_metric(ax_list[2], "ws10", "10m Wind (alle landen + Noordzee)", "m/s")

    ax = ax_list[3]
    regs = [r for r in REGIONS if r in by_region_indep]
    if regs:
        x = np.arange(len(regs))
        w = 0.25
        ax.bar(x - w, [by_region_indep[r]["t2m"]["rmse"] for r in regs], width=w, label="T2m RMSE (K)")
        ax.bar(x, [by_region_indep[r]["mslp"]["rmse"] for r in regs], width=w, label="MSLP RMSE (hPa)")
        ax.bar(x + w, [by_region_indep[r]["ws10"]["rmse"] for r in regs], width=w, label="Wind RMSE (m/s)")
        ax.set_xticks(x)
        ax.set_xticklabels(regs, rotation=22, ha="right", fontsize=8.5)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
    ax.set_title("Onafhankelijke RMSE per Regio")

    fig.suptitle(f"Tempest-NWP ({domain_name}) — Multi-Country & Noordzee Verificatie", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
