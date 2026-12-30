#!/usr/bin/env python3
"""ATMS-stralingen (NOAA-21) -> temperatuurprofielen met een 1D-Var, voor de Tempest 3D-Var.

Stralingsoperator: torchMWRT (GPL-3.0, afgeleid van PyRTlib); Jacobiaan via autograd.
Alleen onbewolkte oceaanpunten, kanalen 6-10 (temperatuur, ~700 tot ~90 hPa).

PYTHONPATH=python python scripts/atms_radiance.py --sfc data/raw_ecmwf/..sfc..grib2 --pl data/raw_ecmwf/..pl..grib2
"""
import argparse
import datetime as dt
import logging
import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger("atms")
BUCKETS = {s: f"https://noaa-nesdis-{s}-pds.s3.amazonaws.com" for s in ("n21", "n20", "snpp")}
CHANNELS = [6, 7, 8, 9, 10]
FREQS = [53.481, 53.711, 54.40, 54.94, 55.50, 57.290344]       # kanaal 6 heeft twee zijbanden
SIGMA_O = np.array([0.5, 0.4, 0.4, 0.4, 0.5])                   # instrumentruis + modelfout [K]
Z = np.concatenate([np.arange(0, 25000, 500.0), np.arange(25000, 60001, 2500.0)])
OUT_HPA = [500, 300, 200, 100, 70]


def std_atmosphere(z):
    return np.interp(z, [0, 11000, 20000, 32000, 47000, 51000, 60000], [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 245.45])


def column(p_hpa, gh, t, q):
    """Modelprofiel (druk aflopend) naar het vaste hoogterooster; boven het model standaardatmosfeer."""
    order = np.argsort(gh)
    p_hpa, gh, t, q = p_hpa[order], gh[order], t[order], q[order]
    above = Z > gh[-1]
    tz = np.interp(Z, gh, t)
    weight = np.exp(-(Z[above] - gh[-1]) / 8000.0)
    tz[above] = std_atmosphere(Z[above]) + (t[-1] - std_atmosphere(gh[-1])) * weight
    lnp = np.interp(Z, gh, np.log(p_hpa))
    lnp[above] = np.log(p_hpa[-1]) - 9.80665 * (Z[above] - gh[-1]) / (287.05 * 0.5 * (tz[above] + t[-1]))
    qz = np.interp(Z, gh, np.maximum(q, 1e-7))
    qz[above] = 3e-6
    return np.exp(lnp), tz, qz


def forward(tk, p, q, zenith, device="cpu"):
    """Helderheidstemperatuur [profiel, kanaal]; differentieerbaar naar tk. Een kijkhoek per aanroep."""
    from torchMWRT import AtmProfile, RTModel
    class Model(RTModel):
        # torchMWRT 0.2.3: oppervlaktetemperatuur mist vanuit een satelliet de frequentie-as bij meer profielen
        def _tk2b_mod(self, hvk, t):
            if t.dim() == hvk.dim() - 1 and t.shape == hvk.shape[:-1]:
                t = t.unsqueeze(-1)
            return super()._tk2b_mod(hvk, t)

    model = Model(freqs=FREQS, angles=[90.0 - float(zenith)], absmdl="R24", from_sat=True, device=device)
    height = torch.as_tensor(Z, dtype=tk.dtype, device=device)
    emis = torch.tensor(0.6, dtype=tk.dtype, device=device)           # oceaan
    out = model.execute(AtmProfile(temperature=tk, height=height, pressure=p, q=q, emissivity=emis))
    tb = out["tbtotal"].reshape(tk.shape[0], len(FREQS))
    return torch.cat([tb[:, :2].mean(1, keepdim=True), tb[:, 2:]], 1)


def forward_and_jacobian(t, p, q, zenith, device="cpu", chunk=64):
    tb, jac = [], []
    for a in range(0, len(t), chunk):
        s = slice(a, a + chunk)
        tk = torch.tensor(t[s], dtype=torch.float64, device=device, requires_grad=True)
        y = forward(tk, torch.tensor(p[s], device=device), torch.tensor(q[s], device=device), zenith, device)
        k = [torch.autograd.grad(y[:, c].sum(), tk, retain_graph=True)[0] for c in range(len(CHANNELS))]
        tb.append(y.detach().cpu().numpy())
        jac.append(torch.stack(k, 1).cpu().numpy())
    return np.concatenate(tb), np.concatenate(jac)


def background_cov():
    sig = np.where(Z < 20000, 1.2, 2.0)
    return np.outer(sig, sig) * np.exp(-(((Z[:, None] - Z[None, :]) / 3000.0) ** 2))


def retrieve(tb_obs, tb_bg, t_bg, p, q, zenith, device="cpu", iterations=2):
    """Gauss-Newton in waarnemingsruimte: dx = B K^T (K B K^T + R)^-1 (y - H(x) + K dx)."""
    B, R = background_cov(), np.diag(SIGMA_O ** 2)
    x = t_bg.copy()
    for _ in range(iterations):
        hx, K = forward_and_jacobian(x, p, q, zenith, device)
        for i in range(len(x)):
            bkt = B @ K[i].T
            d = tb_obs[i] - hx[i] + K[i] @ (x[i] - t_bg[i])
            x[i] = t_bg[i] + bkt @ np.linalg.solve(K[i] @ bkt + R, d)
    return x


def cloud_liquid(tb23, tb31, zenith):
    """Vloeibaar water boven zee [kg/m2] (Weng et al. 2003)."""
    mu = np.cos(np.radians(zenith))
    with np.errstate(invalid="ignore"):
        return mu * (8.240 - (2.622 - 1.846 * mu) * mu + 0.754 * np.log(285 - tb23) - 2.265 * np.log(285 - tb31))


def s3_keys(s3, prefix):
    keys, token = [], ""
    ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
    while True:
        url = f"{s3}/?list-type=2&prefix={prefix}{token}"
        root = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
        keys += [k.text for k in root.iter(ns + "Key")]
        nxt = root.find(ns + "NextContinuationToken")
        if nxt is None:
            return keys
        token = "&continuation-token=" + urllib.request.quote(nxt.text, safe="")


def granules(s3, when, window_h, max_granules):
    """[(sdr_key, geo_key)] rond het analysetijdstip."""
    pat = re.compile(r"_d(\d{8})_t(\d{6})\d_e\d{7}_b\d+")
    found = {}
    for day in sorted({(when + dt.timedelta(hours=h)).date() for h in (-window_h, window_h)}):
        for kind, folder in enumerate(("ATMS-SDR", "ATMS-SDR-GEO")):
            for key in s3_keys(s3, f"{folder}/{day:%Y/%m/%d}/"):
                m = pat.search(key)
                if not m:
                    continue
                t = dt.datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)
                if abs((t - when).total_seconds()) <= window_h * 3600:
                    found.setdefault(m[0], [None, None, t])[kind] = key
    pairs = sorted((v[2], v[0], v[1]) for v in found.values() if v[0] and v[1])
    step = max(1, len(pairs) // max_granules)
    return [(t, sdr, geo) for t, sdr, geo in pairs[::step]]


def read_granule(sdr_path, geo_path):
    import netCDF4
    with netCDF4.Dataset(sdr_path) as s, netCDF4.Dataset(geo_path) as g:
        d = s["All_Data"]["ATMS-SDR_All"]
        d.set_auto_maskandscale(False)
        raw = d["BrightnessTemperature"][:]
        fac = d["BrightnessTemperatureFactors"][:]
        tb = np.where(raw < 65528, raw * fac[0] + fac[1], np.nan)
        e = g["All_Data"]["ATMS-SDR-GEO_All"]
        e.set_auto_maskandscale(False)
        lat, lon, zen = (np.asarray(e[n][:], float) for n in ("Latitude", "Longitude", "SatelliteZenithAngle"))
    return tb.reshape(-1, 22), lat.ravel(), lon.ravel(), zen.ravel()


class Background:
    """IFS-GRIB (regulier rooster) als achtergrond voor de 1D-Var."""

    def __init__(self, sfc_path, pl_path):
        import eccodes as ec
        self.fields, self.time = {}, None
        for path in (sfc_path, pl_path):
            with open(path, "rb") as f:
                while (h := ec.codes_grib_new_from_file(f)) is not None:
                    name, level = ec.codes_get(h, "shortName"), ec.codes_get(h, "level")
                    if name in ("t", "q", "gh", "lsm"):
                        lat, lon = ec.codes_get_array(h, "latitudes"), ec.codes_get_array(h, "longitudes") % 360
                        order = np.lexsort((np.round(lon, 3), np.round(lat, 3)))
                        self.lats, self.lons = np.unique(np.round(lat, 3)), np.unique(np.round(lon, 3))
                        self.fields[name, level] = ec.codes_get_values(h)[order].reshape(len(self.lats), len(self.lons))
                        date, hour = ec.codes_get(h, "validityDate"), ec.codes_get(h, "validityTime") // 100
                        self.time = dt.datetime.strptime(f"{date}{hour:02d}", "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
                    ec.codes_release(h)
        self.levels = np.array(sorted({lv for n, lv in self.fields if n == "t"} & {lv for n, lv in self.fields if n == "gh"}), float)
        self.lsm = next(v for (n, _), v in self.fields.items() if n == "lsm")

    def index(self, lat, lon):
        dy, dx = self.lats[1] - self.lats[0], self.lons[1] - self.lons[0]
        return (np.clip(np.rint((lat - self.lats[0]) / dy).astype(int), 0, len(self.lats) - 1),
                np.rint((lon % 360 - self.lons[0]) / dx).astype(int) % len(self.lons))

    def profiles(self, j, i):
        def get(n, lv):
            return self.fields.get((n, int(lv)), np.zeros_like(self.lsm))
        out = [column(self.levels, *(np.array([get(n, lv)[a, b] for lv in self.levels]) for n in ("gh", "t", "q")))
               for a, b in zip(j, i)]
        return tuple(np.stack(v) for v in zip(*out))


def select(tb, lat, lon, zen, time, bg, deg=2.0, max_columns=1100):
    """Zee, |breedte| < 55, weinig wolkenwater; een punt per cel van deg graden."""
    j, i = bg.index(lat, lon)
    ok = (np.isfinite(tb[:, :10]).all(1) & (np.abs(lat) < 55) & (zen < 50) & (bg.lsm[j, i] < 0.01)
          & (cloud_liquid(tb[:, 0], tb[:, 1], zen) < 0.05))
    idx = np.flatnonzero(ok)
    cells = np.floor(np.stack([lat[idx], lon[idx]], 1) / deg).astype(int)
    idx = idx[np.unique(cells, axis=0, return_index=True)[1]]
    if len(idx) > max_columns:
        idx = idx[np.linspace(0, len(idx) - 1, max_columns).astype(int)]
    return idx


def run(tb, lat, lon, zen, time, bg, device="cpu"):
    """Geeft (indices, p, t_achtergrond, t_analyse) terug voor de gekozen punten."""
    idx = select(tb, lat, lon, zen, time, bg)
    if len(idx) == 0:
        return idx, None, None, None
    p, t, q = bg.profiles(*bg.index(lat[idx], lon[idx]))
    y = tb[idx][:, [c - 1 for c in CHANNELS]]
    zbin = (np.round(zen[idx] / 5) * 5).astype(int)
    hx = np.zeros_like(y)
    for z in np.unique(zbin):
        m = zbin == z
        hx[m] = forward_and_jacobian(t[m], p[m], q[m], z, device)[0]
    omb = y - hx
    bias = np.zeros_like(omb) + np.median(omb, 0)                     # biascorrectie per kanaal en hoek
    for z in np.unique(zbin):
        if (zbin == z).sum() >= 50:
            bias[zbin == z] = np.median(omb[zbin == z], 0)
    log.info("mediaan O-B per kanaal [K]: %s", np.round(np.median(omb, 0), 2))
    y = y - bias
    keep = (np.abs(y - hx) < 3.0).all(1)
    ta = t.copy()
    for z in np.unique(zbin[keep]):
        m = keep & (zbin == z)
        ta[m] = retrieve(y[m], hx[m], t[m], p[m], q[m], z, device)
    return idx[keep], p[keep], t[keep], ta[keep]


def to_obs(sat, idx, p, ta, lat, lon, time):
    from tempest_v2.ingest_obs_global import AtmosphericObservation as Obs
    obs = []
    for n, i in enumerate(idx):
        for hpa in OUT_HPA:
            temp = float(np.interp(np.log(hpa), np.log(p[n][::-1]), ta[n][::-1]))
            obs.append(Obs(f"ATMS_{sat}_{i}", "ATMS_1DVAR", float(lat[i]), float(lon[i]), 0.0, hpa * 100.0, temp,
                           None, None, None, float(time[i])))
    return obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sfc", required=True)
    ap.add_argument("--pl", required=True)
    ap.add_argument("--obs-dir", default="data/observations")
    ap.add_argument("--window-hours", type=float, default=3.0)
    ap.add_argument("--max-granules", type=int, default=300, help="per satelliet")
    ap.add_argument("--satellites", nargs="+", choices=list(BUCKETS), default=["n21", "n20"])
    ap.add_argument("--run-folder", type=Path, help="observatiemap van deze run")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from tempest_v2.ingest_obs_global import save_observations_wx1

    bg = Background(args.sfc, args.pl)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    obs = []
    for sat in args.satellites:
        s3 = BUCKETS[sat]
        cache = Path("data/cache/atms") / sat
        cache.mkdir(parents=True, exist_ok=True)
        parts = []
        try:
            found = granules(s3, bg.time, args.window_hours, args.max_granules)
        except Exception as e:
            log.warning("%s overgeslagen: %s", sat, e)
            continue
        for t, sdr, geo in found:
            try:
                paths = []
                for key in (sdr, geo):
                    path = cache / Path(key).name
                    if not path.exists():
                        path.with_suffix(".part").write_bytes(urllib.request.urlopen(f"{s3}/{key}", timeout=120).read())
                        path.with_suffix(".part").rename(path)
                    paths.append(path)
                tb, lat, lon, zen = read_granule(*paths)
                parts.append((tb, lat, lon, zen, np.full(len(lat), t.timestamp())))
            except Exception as e:
                log.warning("granule overgeslagen: %s", e)
        if not parts:
            log.warning("%s: geen data rond dit tijdstip", sat)
            continue
        tb, lat, lon, zen, time = (np.concatenate(v) for v in zip(*parts))
        idx, p, _, ta = run(tb, lat, lon, zen, time, bg, device)   # biascorrectie per satelliet
        new = to_obs(sat, idx, p, ta, lat, lon, time) if len(idx) else []
        log.info("%s: %d granules, %d profielen, %d waarden", sat, len(parts), len(idx), len(new))
        obs += new
    if not obs:
        raise SystemExit("Geen ATMS-waarnemingen gemaakt.")
    out = (args.run_folder or Path(args.obs_dir) / f"{bg.time:%Y%m%d_%H%M}Z") / "upperair"
    out.mkdir(parents=True, exist_ok=True)
    save_observations_wx1(obs, out / "atms_tretr.wx1")
    log.info("%d ATMS-temperatuurwaarnemingen -> %s", len(obs), out)


if __name__ == "__main__":
    main()
