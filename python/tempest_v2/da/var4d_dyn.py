"""Lineair model (TL) en exacte adjoint voor de 4D-Var, naar de dynamica van Tempest (nh_core.cu).

Per substap: advectie (periodiek, groter interval), Coriolis, horizontale drukgradient + divergentiedemping,
HEVI (verticaal impliciete w/pi-solver, zelfde coefficienten als nh_acoustic_vert_implicit_kernel),
en vereenvoudigde fysica: grenslaagdiffusie, oppervlaktewrijving en grootschalige condensatie.
Niet in TL/AD: straling, convectie, microfysica, bodem, oceaan, terreinmetriek.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from tempest_v2.projection import CP_D, GRAVITY_M_S2 as G, R_D
from tempest_v2.da.var4d import AdvectionModel

LV, BETA = 2.5e6, 0.55


def _derivative(ny, nx, d, axis, periodic):
    """Gecentreerd verschil; d = effectieve roosterafstand (ny, nx)."""
    idx = np.arange(ny * nx).reshape(ny, nx)
    if axis == 1:
        hi = np.roll(idx, -1, 1) if periodic else idx[:, np.minimum(np.arange(nx) + 1, nx - 1)]
        lo = np.roll(idx, 1, 1) if periodic else idx[:, np.maximum(np.arange(nx) - 1, 0)]
    else:
        hi, lo = idx[np.minimum(np.arange(ny) + 1, ny - 1)], idx[np.maximum(np.arange(ny) - 1, 0)]
    c = (0.5 / d).ravel()
    n = ny * nx
    return sparse.csr_matrix((np.concatenate([c, -c]), (np.tile(idx.ravel(), 2), np.concatenate([hi.ravel(), lo.ravel()]))), (n, n))


def _thomas(a, b, c, r):
    """Los tridiagonaal (a onder, b diagonaal, c boven) op langs as 0."""
    n = len(b)
    cp, x = np.empty_like(b), np.empty_like(r)
    cp[0] = c[0] / b[0]
    x[0] = r[0] / b[0]
    for k in range(1, n):
        den = b[k] - a[k] * cp[k - 1]
        cp[k] = c[k] / den
        x[k] = (r[k] - a[k] * x[k - 1]) / den
    for k in range(n - 2, -1, -1):
        x[k] -= cp[k] * x[k + 1]
    return x


def _thomas_t(a, b, c, r):
    """Zelfde matrix, getransponeerd."""
    at, ct = np.zeros_like(a), np.zeros_like(c)
    at[1:], ct[:-1] = c[:-1], a[1:]
    return _thomas(at, b, ct, r)


class LinearDynamics:
    KEYS = ("u", "v", "theta_p", "pi_p", "qv")

    def __init__(self, spec, hop, bg, slot_sec: float):
        nz, ny, nx = hop.theta_bar.shape
        self.nz, self.ny, self.nx, n = nz, ny, nx, ny * nx
        flat = lambda a: np.asarray(a, dtype=np.float64).reshape(len(a), n)
        periodic = bool(spec.is_periodic_lon)
        dy = float(spec.dy_m)
        dx = np.maximum(spec.dx_m / np.maximum(spec.map_factor, 0.05), 0.5 * dy)   # poolfilter
        self.Dx = _derivative(ny, nx, dx, 1, periodic)
        self.Dy = _derivative(ny, nx, np.full((ny, nx), dy), 0, periodic)

        thb, pib = flat(hop.theta_bar), flat(hop.pi_bar)
        z_s, z_w = flat(hop.z_s), flat(hop.z_w)
        cs = float(np.sqrt(1.4 * R_D * np.max(flat(hop.t_bg))))
        dmin = float(min(dx.min(), dy))
        self.nsub = max(1, int(np.ceil(slot_sec / (0.7 * dmin / cs))))
        dt = self.dt = slot_sec / self.nsub
        self.adv_every = max(1, min(self.nsub, int(round(1800.0 / dt))))
        adv_dt = dt * self.adv_every
        self.adv = AdvectionModel(bg["u"], bg["v"], np.maximum(spec.dx_m / np.maximum(spec.map_factor, 0.05), 100.0),
                                  dy, adv_dt, periodic)
        self.adv_w = AdvectionModel(bg["u"][1:], bg["v"][1:], np.maximum(spec.dx_m / np.maximum(spec.map_factor, 0.05), 100.0),
                                    dy, adv_dt, periodic)

        f = np.asarray(spec.coriolis_f, dtype=np.float64).ravel()
        self.cos, self.sin = np.cos(f * dt), np.sin(f * dt)
        self.cpth = CP_D * flat(hop.theta_bg)
        self.nu = 0.04 * dmin ** 2 / dt

        # HEVI-coefficienten
        dz = np.maximum(np.diff(z_w, axis=0), 1.0)
        c_ac = (R_D / (CP_D - R_D)) * pib
        grav = G / (2.0 * CP_D * thb)
        self.c_ac, self.ap, self.am = c_ac, c_ac / dz - grav, c_ac / dz + grav
        dzw = np.maximum(z_s[1:] - z_s[:-1], 1.0)
        self.wt = dz[:-1] / (dz[:-1] + dz[1:])
        thw = (1 - self.wt) * thb[:-1] + self.wt * thb[1:]
        self.pw = dt * CP_D * thw / dzw
        self.gth = G / thb
        k2 = self.pw * dt * BETA ** 2
        self.A, self.C = -k2 * self.am[:-1], -k2 * self.ap[1:]
        self.B = 1.0 + k2 * (self.am[1:] + self.ap[:-1])
        self.A[0], self.C[-1] = 0.0, 0.0
        dthdz = np.zeros_like(thb)
        dthdz[1:-1] = (thb[2:] - thb[:-2]) / (z_s[2:] - z_s[:-2])
        dthdz[0], dthdz[-1] = dthdz[1], dthdz[-2]
        self.dthdz = dthdz

        # Grenslaag: K = l^2 |dU/dz| onder ~3 km, plus oppervlaktewrijving
        u, v = flat(bg["u"]), flat(bg["v"])
        zagl = z_s - z_w[0]
        shear = np.hypot(np.diff(u, axis=0), np.diff(v, axis=0)) / dzw
        zi = np.maximum(0.5 * (zagl[1:] + zagl[:-1]), 1.0)
        mix = 0.4 * zi / (1.0 + 0.4 * zi / 100.0)
        K = np.where(zi < 3000.0, np.minimum(mix ** 2 * shear, 50.0), 0.1)
        lo, up = np.zeros_like(thb), np.zeros_like(thb)
        up[:-1] = -dt * K / (dzw * dz[:-1])
        lo[1:] = -dt * K / (dzw * dz[1:])
        self.lo, self.up, self.diag = lo, up, 1.0 - lo - up
        self.diag_uv = self.diag.copy()
        self.diag_uv[0] += dt * 1.5e-3 * np.hypot(u[0], v[0]) / dz[0]

        # Condensatie waar de achtergrond (bijna) verzadigd is
        t, p, q = flat(hop.t_bg), flat(hop.p_bg), flat(hop.qv_bg)
        es = np.minimum(611.2 * np.exp(17.62 * (t - 273.15) / (t - 30.03)), 0.5 * p)
        qs = 0.622 * es / (p - 0.378 * es)
        gam = LV * qs / (461.5 * t ** 2)
        sat = (q > 0.98 * qs) & (p > 2.0e4)
        self.a = np.where(sat, min(1.0, dt / 1800.0) / (1.0 + LV * gam / CP_D), 0.0)
        self.gp, self.gt = gam * flat(hop.pi_bg), gam * flat(hop.theta_bg)
        self.h = LV / (CP_D * flat(hop.pi_bg))
        p0 = p[0]
        self.dps = p0 / (0.2857 * pib[0])

    # --- verticale bouwstenen (w op de nz-1 binnenvlakken) ---
    def _V(self, w):
        o = np.zeros((self.nz, w.shape[1]))
        o[:-1] += self.ap[:-1] * w
        o[1:] -= self.am[1:] * w
        return o

    def _VT(self, x):
        return self.ap[:-1] * x[:-1] - self.am[1:] * x[1:]

    def _interp(self, x):
        return (1 - self.wt) * x[:-1] + self.wt * x[1:]

    def _interp_t(self, y):
        o = np.zeros((self.nz, y.shape[1]))
        o[:-1] += (1 - self.wt) * y
        o[1:] += self.wt * y
        return o

    def _hop(self, D, x):
        return (D @ x.T).T

    # --- een substap vooruit ---
    def _fwd(self, u, v, th, pi, q, w):
        dt, b = self.dt, BETA
        u, v = self.cos * u + self.sin * v, -self.sin * u + self.cos * v
        u, v = u - dt * self.cpth * self._hop(self.Dx, pi), v - dt * self.cpth * self._hop(self.Dy, pi)
        d = self._hop(self.Dx, u) + self._hop(self.Dy, v)
        u, v = u + dt * self.nu * self._hop(self.Dx, d), v + dt * self.nu * self._hop(self.Dy, d)
        D = self._hop(self.Dx, u) + self._hop(self.Dy, v)
        Vw = self._V(w)
        P = pi - b * dt * self.c_ac * D - b * (1 - b) * dt * Vw
        r = w + dt * self._interp(self.gth * th + 0.61 * G * q) - self.pw * (P[1:] - P[:-1])
        wn = _thomas(self.A, self.B, self.C, r)
        pi = pi - dt * self.c_ac * D - dt * (1 - b) * Vw - dt * b * self._V(wn)
        wavg = np.zeros_like(th)
        wavg[:-1] += 0.5 * wn
        wavg[1:] += 0.5 * wn
        th = th - dt * self.dthdz * wavg
        u, v = _thomas(self.lo, self.diag_uv, self.up, u), _thomas(self.lo, self.diag_uv, self.up, v)
        th, q = _thomas(self.lo, self.diag, self.up, th), _thomas(self.lo, self.diag, self.up, q)
        c = self.a * (q - self.gp * th - self.gt * pi)
        return u, v, th + self.h * c, pi, q - c, wn

    # --- exacte getransponeerde van _fwd ---
    def _adj(self, u, v, th, pi, q, w):
        dt, b = self.dt, BETA
        lc = self.h * th - q
        q, th, pi = q + self.a * lc, th - self.a * self.gp * lc, pi - self.a * self.gt * lc
        th, q = _thomas_t(self.lo, self.diag, self.up, th), _thomas_t(self.lo, self.diag, self.up, q)
        u, v = _thomas_t(self.lo, self.diag_uv, self.up, u), _thomas_t(self.lo, self.diag_uv, self.up, v)
        s = -dt * self.dthdz * th
        w = w + 0.5 * (s[:-1] + s[1:])
        aD = -dt * self.c_ac * pi
        aw = -dt * (1 - b) * self._VT(pi)
        w = w - dt * b * self._VT(pi)
        ar = _thomas_t(self.A, self.B, self.C, w)
        aw = aw + ar
        ab = dt * self._interp_t(ar)
        th, q = th + self.gth * ab, q + 0.61 * G * ab
        pr = self.pw * ar
        aP = np.zeros_like(pi)
        aP[1:] -= pr
        aP[:-1] += pr
        pi = pi + aP
        aD = aD - b * dt * self.c_ac * aP
        aw = aw - b * (1 - b) * dt * self._VT(aP)
        u, v = u + self._hop(self.Dx.T, aD), v + self._hop(self.Dy.T, aD)
        d = dt * self.nu * (self._hop(self.Dx.T, u) + self._hop(self.Dy.T, v))
        u, v = u + self._hop(self.Dx.T, d), v + self._hop(self.Dy.T, d)
        pi = pi - dt * (self._hop(self.Dx.T, self.cpth * u) + self._hop(self.Dy.T, self.cpth * v))
        u, v = self.cos * u - self.sin * v, self.sin * u + self.cos * v
        return u, v, th, pi, q, aw

    def _unpack(self, fields):
        n = self.ny * self.nx
        s = [np.asarray(fields[k], dtype=np.float64).reshape(self.nz, n) for k in self.KEYS]
        w = fields.get("w")
        s.append(np.zeros((self.nz - 1, n)) if w is None else w.reshape(self.nz - 1, n))
        return s

    def _pack(self, fields, s):
        out = dict(fields)
        for k, a in zip(self.KEYS, s):
            out[k] = a.reshape(self.nz, self.ny, self.nx)
        out["w"] = s[5].reshape(self.nz - 1, self.ny, self.nx)
        return out

    def _advect(self, s, adjoint):
        shape = lambda a: a.reshape(len(a), self.ny, self.nx)
        out = [self.adv._apply(shape(a), adjoint).reshape(a.shape) for a in s[:5]]
        out.append(self.adv_w._apply(shape(s[5]), adjoint).reshape(s[5].shape))
        return out

    def step(self, fields):
        """Een tijdslot vooruit."""
        s = self._unpack(fields)
        pi0 = s[3][0].copy()
        for i in range(self.nsub):
            if i % self.adv_every == 0:
                s = self._advect(s, False)
            s = self._fwd(*s)
        out = self._pack(fields, s)
        if "ps" in fields:
            out["ps"] = fields["ps"] + (self.dps * (s[3][0] - pi0)).reshape(self.ny, self.nx)
        return out

    def step_adjoint(self, fields):
        s = self._unpack(fields)
        ps = None
        if "ps" in fields:
            ps = self.dps * np.asarray(fields["ps"], dtype=np.float64).ravel()
            s[3] = s[3].copy()
            s[3][0] += ps
        for i in range(self.nsub - 1, -1, -1):
            s = self._adj(*s)
            if i % self.adv_every == 0:
                s = self._advect(s, True)
        if ps is not None:
            s = list(s)
            s[3] = s[3].copy()
            s[3][0] -= ps
        return self._pack(fields, s)
