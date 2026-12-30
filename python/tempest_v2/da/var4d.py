"""Incrementele sterke-constraint 4D-Var met een vereenvoudigd lineair model.

M = var4d_dyn.LinearDynamics (standaard) of alleen advectie (TEMPEST_4DVAR_TLM=advection).
De achtergrondbaan komt uit een Tempest-forecast, met advectie als terugval.
Het increment geldt aan het begin van het venster.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from tempest_v2.da.var3d import VarStateVec

ADVECTED = ("u", "v", "theta_p", "pi_p", "qv", "ps")


def window_from_env() -> Optional[Tuple[float, float]]:
    """(vensterlengte_s, slot_s) als 4D-Var actief is, anders None."""
    hours = os.environ.get("TEMPEST_4DVAR_WINDOW_H")
    if not hours:
        return None
    return float(hours) * 3600.0, float(os.environ.get("TEMPEST_4DVAR_SLOT_MIN", "60")) * 60.0


class AdvectionModel:
    def __init__(self, u, v, dx_m, dy_m: float, dt_sec: float, periodic: bool = False):
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        nz, ny, nx = u.shape
        self.shape = (ny, nx)
        jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        dx = np.broadcast_to(np.asarray(dx_m, dtype=np.float64), (ny, nx))
        self.idx = np.empty((nz, ny * nx, 4), dtype=np.int32)
        self.w = np.empty((nz, ny * nx, 4), dtype=np.float32)
        for k in range(nz):
            x = ii - u[k] * dt_sec / dx
            x = np.mod(x, nx) if periodic else np.clip(x, 0, nx - 1)
            y = np.clip(jj - v[k] * dt_sec / dy_m, 0, ny - 1)
            i0, j0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
            fx, fy = x - i0, y - j0
            i0 %= nx
            i1 = (i0 + 1) % nx if periodic else np.minimum(i0 + 1, nx - 1)
            j1 = np.minimum(j0 + 1, ny - 1)
            corners = ((j0, i0, (1 - fy) * (1 - fx)), (j0, i1, (1 - fy) * fx),
                       (j1, i0, fy * (1 - fx)), (j1, i1, fy * fx))
            for c, (j, i, wt) in enumerate(corners):
                self.idx[k, :, c] = (j * nx + i).ravel()
                self.w[k, :, c] = wt.ravel()

    def _apply(self, a: np.ndarray, adjoint: bool) -> np.ndarray:
        n = self.shape[0] * self.shape[1]
        levels = a[None] if a.ndim == 2 else a
        out = np.empty(levels.shape, dtype=np.float64)
        for k in range(levels.shape[0]):
            flat = levels[k].reshape(n)
            if adjoint:
                r = np.bincount(self.idx[k].ravel(), weights=(self.w[k] * flat[:, None]).ravel(), minlength=n)
            else:
                r = np.sum(self.w[k] * flat[self.idx[k]], axis=1)
            out[k] = r.reshape(self.shape)
        return out[0] if a.ndim == 2 else out

    def step(self, fields: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return {k: self._apply(v, False) if k in ADVECTED else v for k, v in fields.items()}

    def step_adjoint(self, fields: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return {k: self._apply(v, True) if k in ADVECTED else v for k, v in fields.items()}


class FourDObsOperator:
    """Zelfde interface als VarObservationOperator, met H_k M_k per tijdslot."""

    def __init__(self, hop, model, window_sec: float, slot_sec: float, background_model=None):
        self.hop, self.model, self.slot_sec = hop, model, float(slot_sec)
        self.bg_model = background_model or model
        self.n = max(1, int(round(window_sec / slot_sec)))

    def __getattr__(self, name):
        return getattr(self.hop, name)

    def _slots(self, observations) -> List[List[int]]:
        groups: List[List[int]] = [[] for _ in range(self.n + 1)]
        for i, o in enumerate(observations):
            groups[min(self.n, max(0, int(round(o.time_offset_sec / self.slot_sec))))].append(i)
        return groups

    def prepare_observations(self, observations):
        return self.hop.prepare_observations(observations)

    def trajectory(self, background: Dict[str, np.ndarray]):
        states = [background]
        for _ in range(self.n):
            states.append({k: np.asarray(v, dtype=np.float32) for k, v in self.bg_model.step(states[-1]).items()})
        return {k * self.slot_sec: s for k, s in enumerate(states)}

    def evaluate_h_4d(self, trajectory, observations):
        out = np.zeros(len(observations))
        for k, ids in enumerate(self._slots(observations)):
            if ids:
                out[ids] = self.hop.evaluate_h(trajectory[k * self.slot_sec], [observations[i] for i in ids])
        return out

    def evaluate_linear_h(self, dx: VarStateVec, observations):
        out = np.zeros(len(observations))
        x = dx.fields
        for k, ids in enumerate(self._slots(observations)):
            if ids:
                out[ids] = self.hop.evaluate_linear_h(VarStateVec(x), [observations[i] for i in ids])
            if k < self.n:
                x = self.model.step(x)
        return out

    def apply_adjoint_ht(self, dy, observations, template_fields):
        groups = self._slots(observations)
        lam = VarStateVec.zeros_like(template_fields)
        for k in range(self.n, -1, -1):
            if k < self.n:
                lam = VarStateVec(self.model.step_adjoint(lam.fields))
            ids = groups[k]
            if ids:
                lam.axpy(1.0, self.hop.apply_adjoint_ht(np.asarray(dy)[ids], [observations[i] for i in ids], template_fields))
        return lam
