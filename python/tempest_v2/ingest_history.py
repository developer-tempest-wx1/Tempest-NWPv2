"""Historie voor KNMI (archief per 10 min) en METAR (Iowa Environmental Mesonet, laatste 24 uur)."""
from __future__ import annotations

import csv
import datetime as dt
import io
import logging
import math
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import wx1

log = logging.getLogger("tempest_v2.ingest_history")
IEM = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
SUFFIXES = ("", "_lat", "_lon", "_elev", "_temp", "_u_wind", "_v_wind", "_time")


def hourly(start: dt.datetime, end: dt.datetime):
    end = min(end, dt.datetime.now(dt.timezone.utc))
    t = start
    while t <= end:
        yield t
        t += dt.timedelta(hours=1)


def ingest_knmi_window(out_dir, start, end) -> int:
    """Haalt per uur het KNMI-bestand op en voegt ze samen tot een knmi_insitu_obs."""
    from tempest_v2.ingest_knmi_observations import ingest_knmi_observations

    out = Path(out_dir)
    parts = {s: [] for s in SUFFIXES}
    with tempfile.TemporaryDirectory() as tmp:
        for i, t in enumerate(hourly(start, end)):
            d = Path(tmp) / str(i)
            d.mkdir()
            try:
                if not ingest_knmi_observations(d, da_hours=1.0, target_time_utc=t):
                    continue
                arrays = {}
                for s in SUFFIXES:
                    with wx1.open_dataset(d / f"knmi_insitu_obs{s}.wx1") as ds:
                        arrays[s] = np.asarray(ds[next(iter(ds.data_vars))].values).copy()
                for s in SUFFIXES:
                    parts[s].append(arrays[s])
            except Exception as e:
                log.warning("KNMI %s overgeslagen: %s", t, e)
    if not parts[""]:
        return 0
    out.mkdir(parents=True, exist_ok=True)
    for s in SUFFIXES:
        var = s.lstrip("_") or "pressure"
        wx1.write_array(out / f"knmi_insitu_obs{s}.wx1", np.concatenate(parts[s]), dataset_id=f"knmi_{var}",
                        variable_path=var, dimensions=["obs_id"], profile="output", codec="zstd_shuffle")
    return int(sum(len(a) for a in parts[""]))


def fetch_iem_metars(start: dt.datetime, end: dt.datetime, bbox=None):
    from tempest_v2.ingest_obs_global import AtmosphericObservation as Obs

    hours = math.ceil((dt.datetime.now(dt.timezone.utc) - start).total_seconds() / 3600.0)
    if hours > 24:
        log.warning("IEM zonder stationslijst gaat maximaal 24 uur terug; start %s is te oud", start)
        hours = 24
    query = [("data", v) for v in ("tmpf", "dwpf", "drct", "sknt", "mslp", "alti")]
    query += [("hours", max(1, hours)), ("latlon", "yes"), ("elev", "yes"), ("format", "onlycomma"), ("missing", "M")]
    req = urllib.request.Request(f"{IEM}?{urllib.parse.urlencode(query)}", headers={"User-Agent": "Tempest-NWP/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        text = r.read().decode("utf-8", errors="ignore")
    return parse_iem(text, start, end, bbox, Obs)


def parse_iem(text, start, end, bbox, Obs):
    def num(row, key):
        try:
            return float(row[key])
        except (KeyError, TypeError, ValueError):
            return None

    best = {}   # een melding per station per uur, dichtst bij het hele uur
    for row in csv.DictReader(line for line in io.StringIO(text) if not line.startswith("#")):
        try:
            t = dt.datetime.strptime(row["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc)
        except (KeyError, ValueError):
            continue
        lat, lon = num(row, "lat"), num(row, "lon")
        if lat is None or lon is None or not (start - dt.timedelta(minutes=30) <= t <= end + dt.timedelta(minutes=30)):
            continue
        if bbox and not (bbox[0] <= lat <= bbox[1] and bbox[2] <= lon <= bbox[3]):
            continue
        hour = int((t.timestamp() + 1800) // 3600)
        key, off = (row["station"], hour), abs(t.timestamp() - hour * 3600)
        if key not in best or off < best[key][0]:
            best[key] = (off, t, lat, lon, row)
    obs = []
    for _, t, lat, lon, row in best.values():
        tf, df, wd, ws = (num(row, k) for k in ("tmpf", "dwpf", "drct", "sknt"))
        mslp, alti = num(row, "mslp"), num(row, "alti")
        temp = None if tf is None else (tf - 32.0) / 1.8 + 273.15
        dewp = None if df is None else (df - 32.0) / 1.8 + 273.15
        pres = mslp * 100.0 if mslp is not None else (alti * 3386.389 if alti is not None else None)
        u = v = None
        if wd is not None and ws is not None and ws <= 150:
            u, v = -ws * 0.514444 * math.sin(math.radians(wd)), -ws * 0.514444 * math.cos(math.radians(wd))
        obs.append(Obs(station_id=row["station"], obs_type="METAR", latitude=lat, longitude=lon,
                       elevation_m=num(row, "elevation") or 0.0, pressure_pa=pres, temp_k=temp, dewpoint_k=dewp,
                       u_wind_ms=u, v_wind_ms=v, obs_time_epoch=t.timestamp()))
    return obs
