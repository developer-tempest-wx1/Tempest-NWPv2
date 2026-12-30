"""COSMIC-2 GNSS-RO (UCAR near-realtime wetPf2) -> upperair/gnssro_obs*.wx1.

Daggebonden archieven verschijnen rond 02:00 UTC de volgende dag, dus vooral voor hindcasts.
Let op: wetPf2 is een 1D-Var-retrieval met een modelachtergrond, geen onafhankelijke meting.
Dekking ongeveer 45Z-45N.
"""
from __future__ import annotations

import datetime as dt
import logging
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

logger = logging.getLogger("tempest_v2.ingest_cosmic2")
BASE = "https://data.cosmic.ucar.edu/gnss-ro/cosmic2/nrt/level2"
LEVELS_PA = np.array([850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 70, 50], float) * 100.0
_TIME = re.compile(r"\.(\d{4})\.(\d{3})\.(\d{2})\.(\d{2})\.")


def _read_profile(path: Path):
    import netCDF4

    m = _TIME.search(path.name)
    if not m:
        return None
    year, doy, hour, minute = map(int, m.groups())
    when = dt.datetime(year, 1, 1, hour, minute, tzinfo=dt.timezone.utc) + dt.timedelta(days=doy - 1)
    with netCDF4.Dataset(path) as ds:
        def arr(name):
            a = np.ma.filled(np.ma.asarray(ds[name][:], dtype=float), np.nan)
            a[a <= -998.0] = np.nan
            return np.atleast_1d(a)

        def pos(name):
            return arr(name) if name in ds.variables else np.atleast_1d(float(ds.getncattr(name)))

        p, t = arr("pres") * 100.0, arr("temp")   # mb -> Pa
        if np.nanmedian(t) < 150.0:               # graden C
            t = t + 273.15
        lat, lon = np.broadcast_to(pos("lat"), p.shape), np.broadcast_to(pos("lon"), p.shape)
    ok = np.isfinite(p) & np.isfinite(t) & np.isfinite(lat) & np.isfinite(lon)
    if ok.sum() < 10:
        return None
    order = np.argsort(p[ok])
    p, t, lat, lon = (a[ok][order] for a in (p, t, lat, lon))
    want = LEVELS_PA[(LEVELS_PA >= p[0]) & (LEVELS_PA <= p[-1])]
    lnp = np.log(p)
    return [(pa, float(np.interp(np.log(pa), lnp, t)), float(lat[np.argmin(np.abs(p - pa))]),
             float(lon[np.argmin(np.abs(p - pa))]), when.timestamp()) for pa in want]


def ingest_cosmic2(out_dir, start: dt.datetime, end: dt.datetime, cache="data/cache/cosmic2", max_profiles=3000) -> int:
    from tempest_v2 import ingest_sondehub as sh   # zelfde wx1-module als de rest

    rows = []
    day = start.date()
    while day <= end.date():
        doy = day.timetuple().tm_yday
        name = f"wetPf2_nrt_{day.year}_{doy:03d}.tar.gz"
        tar_path = Path(cache) / name
        try:
            if not tar_path.exists():
                tar_path.parent.mkdir(parents=True, exist_ok=True)
                part = tar_path.with_suffix(".part")
                with urllib.request.urlopen(f"{BASE}/{day.year}/{doy:03d}/{name}", timeout=60) as r, open(part, "wb") as f:
                    shutil.copyfileobj(r, f)
                part.rename(tar_path)
            tmp = Path(cache) / "profile.nc"
            with tarfile.open(tar_path) as tar:
                wanted = []
                for member in tar.getmembers():
                    m = _TIME.search(Path(member.name).name)
                    if member.isfile() and m:
                        y, d, h, mi = map(int, m.groups())
                        t = dt.datetime(y, 1, 1, h, mi, tzinfo=dt.timezone.utc) + dt.timedelta(days=d - 1)
                        if start <= t <= end:
                            wanted.append(member)
                for member in wanted[:: max(1, len(wanted) // max_profiles)]:
                    target = tmp.with_name(Path(member.name).name)
                    target.write_bytes(tar.extractfile(member).read())
                    try:
                        rows += _read_profile(target) or []
                    except Exception as e:
                        logger.debug("profiel overgeslagen: %s", e)
                    finally:
                        target.unlink(missing_ok=True)
        except Exception as e:
            logger.warning("COSMIC-2 %s niet beschikbaar: %s", day, e)
        day += dt.timedelta(days=1)
    if not rows:
        return 0
    cols = np.array(rows, dtype=np.float64).T
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for suffix, a, unit in (("", cols[0].astype(np.float32), "Pa"), ("_temp", cols[1].astype(np.float32), "K"),
                            ("_lat", cols[2].astype(np.float32), "degrees_north"),
                            ("_lon", cols[3].astype(np.float32), "degrees_east"),
                            ("_time", cols[4], "seconds_since_epoch")):
        var = suffix.lstrip("_") or "pressure"
        sh.wx1.write_array(out / f"gnssro_obs{suffix}.wx1", a, dataset_id=f"gnssro_{var}", variable_path=var,
                           dimensions=["level_id"], profile="output", codec="zstd_shuffle", attributes={"units": unit})
    return len(rows)
