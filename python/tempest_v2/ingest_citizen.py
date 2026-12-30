"""Consumentensensoren (Sensor.Community, optioneel Netatmo) met eigen QC en superobbing.

Netatmo: zet NETATMO_ACCESS_TOKEN. Zonder bbox wordt alleen Europa opgehaald (limiet op aantal verzoeken).
"""
import datetime as dt
import gzip
import json
import logging
import math
import os
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

from tempest_v2.ingest_obs_global import AtmosphericObservation, save_observations_wx1

log = logging.getLogger("tempest_v2.ingest_citizen")
LAPSE = 0.0065          # K/m


def _get(url, headers=None):
    req = urllib.request.Request(url, headers={"User-Agent": "Tempest-NWP/1.0", **(headers or {})})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read().decode("utf-8"))


def _num(x, lo, hi):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if lo <= v <= hi else None


def _inside(lat, lon, box):
    return box is None or (box[0] <= lat <= box[1] and box[2] <= lon <= box[3])


def _mslp(p_stn, elev, t_c):
    t = (t_c if t_c is not None else 10.0) + 273.15 + 0.5 * LAPSE * elev
    return p_stn * math.exp(9.80665 * elev / (287.05 * t))


def parse_sensor_community(data, box=None):
    """Voeg de sensoren per locatie samen; binnensensoren vallen af."""
    places = {}
    for e in data:
        loc = e.get("location", {})
        if str(loc.get("indoor", 0)) == "1":
            continue
        lat, lon = _num(loc.get("latitude"), -90, 90), _num(loc.get("longitude"), -180, 180)
        if lat is None or lon is None or not _inside(lat, lon, box):
            continue
        try:
            t = dt.datetime.strptime(e["timestamp"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()
        except (KeyError, ValueError):
            continue
        v = {d.get("value_type"): d.get("value") for d in e.get("sensordatavalues", [])}
        p = places.setdefault(loc.get("id", (lat, lon)), dict(
            lat=lat, lon=lon, elev=_num(loc.get("altitude"), -100, 4500), time=t))
        temp = _num(v.get("temperature"), -60, 55)
        rh = _num(v.get("humidity"), 1, 99.5)          # exact 100 is vaak een kapotte sensor
        if temp is not None:
            p["t"] = temp
            if rh is not None:
                a = 17.27 * temp / (237.7 + temp) + math.log(rh / 100)
                p["td"] = 237.7 * a / (17.27 - a)
        for key in ("pressure_at_sealevel", "pressure"):
            raw = _num(v.get(key), 500, 110000)
            if raw is None:
                continue
            pa = raw if raw > 2000 else raw * 100
            if key == "pressure":                       # stationsdruk: reduceren naar zeeniveau
                if p["elev"] is None:
                    continue
                pa = _mslp(pa, p["elev"], p.get("t"))
            if 92000 <= pa <= 106500:
                p["p"] = pa
                break
    return [p for p in places.values() if p["elev"] is not None and ("t" in p or "p" in p)]


def parse_netatmo(body):
    out = []
    for s in body:
        place = s.get("place", {})
        try:
            lon, lat = place["location"]
        except (KeyError, ValueError):
            continue
        p = dict(lat=lat, lon=lon, elev=_num(place.get("altitude"), -100, 4500), time=None)
        for m in s.get("measures", {}).values():
            if "res" in m:
                stamp, values = max(m["res"].items())
                for name, val in zip(m.get("type", []), values):
                    if name == "temperature" and _num(val, -60, 55) is not None:
                        p["t"], p["time"] = float(val), float(stamp)
                    elif name == "humidity" and _num(val, 1, 99.5) is not None:
                        p["rh"] = float(val)
                    elif name == "pressure" and _num(val, 920, 1065) is not None:
                        p["p"] = float(val) * 100          # al herleid tot zeeniveau
                        p["time"] = p["time"] or float(stamp)
        if "t" in p and "rh" in p:
            a = 17.27 * p["t"] / (237.7 + p["t"]) + math.log(p["rh"] / 100)
            p["td"] = 237.7 * a / (17.27 - a)
        # windmeters van particulieren hangen te laag en beschut: niet gebruiken
        if p["elev"] is not None and p["time"] and ("t" in p or "p" in p):
            out.append(p)
    return out


def fetch_netatmo(box, step=1.0, max_requests=400):
    token = os.environ.get("NETATMO_ACCESS_TOKEN")
    if not token:
        return []
    lat0, lat1, lon0, lon1 = box or (35.0, 71.0, -12.0, 32.0)
    n = math.ceil((lat1 - lat0) / step) * math.ceil((lon1 - lon0) / step)
    step *= max(1.0, math.sqrt(n / max_requests))
    stations = []
    for la in np.arange(lat0, lat1, step):
        for lo in np.arange(lon0, lon1, step):
            q = urllib.parse.urlencode(dict(lat_sw=la, lat_ne=min(la + step, 85), lon_sw=lo,
                                            lon_ne=min(lo + step, 180), filter="true"))
            try:
                stations += parse_netatmo(_get("https://api.netatmo.com/api/getpublicdata?" + q,
                                               {"Authorization": f"Bearer {token}"}).get("body", []))
            except Exception as e:
                log.warning("Netatmo gestopt: %s", e)
                return stations
            time.sleep(0.2)
    return stations


def _bins(items, deg):
    grid = defaultdict(list)
    for s in items:
        grid[int(math.floor(s["lat"] / deg)), int(math.floor(s["lon"] / deg))].append(s)
    return grid


def quality_control(stations, official=(), min_buddies=4):
    """Burencontrole binnen ~50 km (mediaan/MAD) en toets tegen officiele stations."""
    grid, ref = _bins(stations, 0.5), _bins(
        [dict(lat=o.latitude, lon=o.longitude, elev=o.elevation_m or 0.0,
              t=None if o.temp_k is None else o.temp_k - 273.15, p=o.pressure_pa) for o in official], 0.5)
    kept = []
    for s in stations:
        i, j = int(math.floor(s["lat"] / 0.5)), int(math.floor(s["lon"] / 0.5))
        cells = [(i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
        near = [n for c in cells for n in grid.get(c, ()) if n is not s]
        off = [n for c in cells for n in ref.get(c, ())]
        good = dict(s)
        for var, floor, off_max in (("t", 1.0, 4.0), ("p", 80.0, 250.0)):
            if var not in good:
                continue
            adj = (lambda x: x[var] + LAPSE * (x["elev"] - s["elev"])) if var == "t" else (lambda x: x[var])
            vals = np.array([adj(n) for n in near if var in n])
            bad = len(vals) < min_buddies
            if not bad:
                med = np.median(vals)
                mad = max(floor, 1.4826 * np.median(np.abs(vals - med)))
                bad = abs(s[var] - med) > 3 * mad
            refs = [adj(n) for n in off if n.get(var) is not None]
            if refs and abs(s[var] - np.median(refs)) > off_max:
                bad = True
            if bad:
                good.pop(var)
                if var == "t":
                    good.pop("td", None)
        if "t" in good or "p" in good:
            kept.append(good)
    return kept


def superob(stations, deg):
    """Een mediaanwaarneming per roostercel, zodat steden de analyse niet domineren."""
    out = []
    for (i, j), group in _bins(stations, deg).items():
        med = lambda k: float(np.median([g[k] for g in group if k in g])) if any(k in g for g in group) else None
        t, td, p = med("t"), med("td"), med("p")
        out.append(AtmosphericObservation(
            station_id=f"CIT_{i}_{j}", obs_type="CITIZEN", latitude=med("lat"), longitude=med("lon"),
            elevation_m=med("elev"), pressure_pa=p, temp_k=None if t is None else t + 273.15,
            dewpoint_k=None if td is None else td + 273.15, u_wind_ms=None, v_wind_ms=None,
            obs_time_epoch=med("time")))
    return out


ARCHIVE = Path("data/cache/citizen")


def _fetch_and_store(domain_bbox):
    """Live ophalen en als momentopname bewaren, zodat latere runs historie hebben."""
    stations = []
    try:
        stations += parse_sensor_community(_get("https://data.sensor.community/static/v2/data.json"), domain_bbox)
    except Exception as e:
        log.warning("Sensor.Community mislukt: %s", e)
    stations += fetch_netatmo(domain_bbox)
    if stations:
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M")
        region = "global" if domain_bbox is None else "_".join(f"{x:.0f}" for x in domain_bbox)
        with gzip.open(ARCHIVE / f"{stamp}_{region}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(stations, f)
    return stations


def _from_archive(target, window_h, domain_bbox):
    """Stations uit de momentopname die het dichtst bij target ligt (binnen het venster)."""
    best = None
    for path in ARCHIVE.glob("*.json.gz"):
        t = dt.datetime.strptime(path.name[:12], "%Y%m%d%H%M").replace(tzinfo=dt.timezone.utc).timestamp()
        if abs(t - target) <= window_h * 3600 and (best is None or abs(t - target) < best[0]):
            best = (abs(t - target), path)
    if best is None:
        return []
    with gzip.open(best[1], "rt", encoding="utf-8") as f:
        return [s for s in json.load(f) if _inside(s["lat"], s["lon"], domain_bbox)]


def ingest_citizen(out_dir, official=(), domain_bbox=None, target_time_utc=None, window_h=0.75, times=None):
    """times: lijst analysetijden (4D-Var: een per uur); anders alleen target_time_utc."""
    now = time.time()
    times = times or [target_time_utc or dt.datetime.now(dt.timezone.utc)]
    deg = float(os.environ.get("TEMPEST_SUPEROB_DEG", "0.25" if domain_bbox is None else "0.05"))
    live, obs = None, []
    for when in times:
        target = when.timestamp()
        is_live = abs(now - target) <= window_h * 3600
        if is_live:
            live = _fetch_and_store(domain_bbox) if live is None else live
            stations = live
        else:
            stations = _from_archive(target, window_h, domain_bbox)
        stations = [s for s in stations if abs(s["time"] - target) <= window_h * 3600]
        if not stations:
            continue
        checked = quality_control(stations, official if is_live else ())
        part = superob(checked, deg)
        log.info("Consumentensensoren %s: %d ruw, %d na QC, %d superobs",
                 when.strftime("%H:%MZ"), len(stations), len(checked), len(part))
        obs += part
    if not obs:
        log.warning("Geen consumentensensoren voor dit tijdstip (niet live en niets in %s)", ARCHIVE)
        return 0
    save_observations_wx1(obs, Path(out_dir) / "citizen_obs.wx1")
    return len(obs)


if __name__ == "__main__":   # bv. elk uur via cron: python -m tempest_v2.ingest_citizen
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log.info("%d stations opgeslagen", len(_fetch_and_store(None)))
