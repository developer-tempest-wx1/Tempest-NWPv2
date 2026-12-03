"""4-Layer Quality Control + Trainable AI Quality Control Network (`AIQualityControlNet`).

Combines four sequential & learned defense layers for Tempest-NWP opt-in DA:
1. Layer 1: Provider QC flags (`value_qc in {1, 2}` / DWD QN / MADIS DD) & strict SI physical bounds.
2. Layer 2: First-guess background departure check `|y - H(x_b)| / sqrt(sigma_b^2 + sigma_o^2)`.
3. Layer 3: MET Norway TITAN geostatistical buddy check + spherical 3D KD-tree spatial innovation stats.
4. Layer 4: Trained `AIQualityControlNet` predicting gross-error probability `p_gross` and
   heteroscedastic observation error inflation `log_infl` from multi-source geophysical context,
   feeding calibrated weights directly into Huber-VarQC and `AI4DVarSolver`.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from tempest_v2.da.var3d import VarObservation, VarObservationOperator
from tempest_v2.projection import EARTH_RADIUS_M, DomainSpec
from tempest_v2.titan_qc import run_titan_buddy_check

QC_VAR_TYPES: Tuple[str, ...] = (
    "ps",
    "t2m",
    "qv2m",
    "u_geo",
    "v_geo",
    "theta_p",
    "qv",
    "sst",
    "ztd",
)
_QC_VAR_INDEX: Dict[str, int] = {vt: i for i, vt in enumerate(QC_VAR_TYPES)}
_QC_VAR_CANON: Dict[str, str] = {
    "td2m": "qv2m",
    "theta": "theta_p",
    "T_ua": "theta_p",
    "u": "u_geo",
    "v": "v_geo",
}
F_QC: int = 28

_DEFAULT_SIGMA_B: Dict[str, float] = {
    "ps": 120.0,
    "t2m": 1.3,
    "qv2m": 1.2e-3,
    "u_geo": 2.5,
    "v_geo": 2.5,
    "theta_p": 1.4,
    "T_ua": 1.4,
    "qv": 1.2e-3,
    "sst": 0.6,
    "ztd": 0.025,
}

_PHYSICAL_SI_BOUNDS: Dict[str, Tuple[float, float]] = {
    "ps": (45_000.0, 108_500.0),
    "t2m": (185.0, 335.0),
    "qv2m": (0.0, 0.045),
    "theta_p": (-85.0, 160.0),
    "T_ua": (165.0, 340.0),
    "qv": (0.0, 0.045),
    "u_geo": (-135.0, 135.0),
    "v_geo": (-135.0, 135.0),
    "sst": (271.0, 310.0),
    "ztd": (1.4, 3.1),
}

_TITAN_TYPE_MAP: Dict[str, str] = {
    "t2m": "t2m",
    "ps": "psfc",
    "u_geo": "u10m",
    "v_geo": "v10m",
    "sst": "sst",
}


def _canon_var_type(vtype: str) -> str:
    return _QC_VAR_CANON.get(vtype, vtype)


def _latlon_to_ecef_m(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    phi = np.radians(lats)
    lam = np.radians(lons)
    cos_p = np.cos(phi)
    return EARTH_RADIUS_M * np.column_stack([cos_p * np.cos(lam), cos_p * np.sin(lam), np.sin(phi)])


def _provider_qc_score(obs: VarObservation) -> Tuple[float, bool]:
    """Return `(normalized_qc_feature, layer1_provider_pass)` from `obs.meta`."""
    raw = obs.meta.get("value_qc", obs.meta.get("provider_qc"))
    if raw is None:
        return 0.25, True
    try:
        code = int(round(float(raw)))
    except (TypeError, ValueError):
        return 0.5, True
    if code == 1:
        return 0.0, True
    if code == 2:
        return 0.25, True
    if code in (3, 4):
        return 1.0, False
    return 0.75, False


def _grad_magnitude_2d(field: np.ndarray, dx_m: float, dy_m: float) -> np.ndarray:
    arr = np.asarray(field, dtype=np.float64)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return np.zeros_like(arr)
    gy, gx = np.gradient(arr, max(float(dy_m), 1.0), max(float(dx_m), 1.0))
    return np.hypot(gx, gy)


@dataclass
class QCExtractionResult:
    """Outputs of the deterministic 3-layer QC + feature extraction stage."""

    features: np.ndarray        # (N, 28) float32
    layer1_pass: np.ndarray     # (N,) bool (provider QC + SI bounds)
    layer2_pass: np.ndarray     # (N,) bool (first-guess innovation gate)
    layer3_pass: np.ndarray     # (N,) bool (TITAN buddy check)
    layer13_pass: np.ndarray    # (N,) bool (layer1 & layer2 & layer3)
    d: np.ndarray               # (N,) float64 y - H(xb)
    z_bg: np.ndarray            # (N,) float64 d / sigma_tot
    sigma_tot: np.ndarray       # (N,) float64 sqrt(sigma_b^2 + sigma_o^2)
    titan_stats: Dict[str, Any]


def extract_obs_qc_features(
    observations: Sequence[VarObservation],
    h_xb: np.ndarray,
    bg_state: Dict[str, np.ndarray],
    spec: DomainSpec,
    hs_m: np.ndarray,
    lsm: np.ndarray,
    valid_time_utc: Optional[datetime.datetime] = None,
    *,
    bg_sigma_map: Optional[Dict[str, float]] = None,
    max_bg_sigma: float = 8.0,
    run_titan: bool = True,
) -> QCExtractionResult:
    """Extract `(N, 28)` QC features and deterministic Layers 1-3 masks in strict SI units."""
    n = len(observations)
    if n == 0:
        return QCExtractionResult(
            features=np.zeros((0, F_QC), dtype=np.float32),
            layer1_pass=np.zeros(0, dtype=bool),
            layer2_pass=np.zeros(0, dtype=bool),
            layer3_pass=np.zeros(0, dtype=bool),
            layer13_pass=np.zeros(0, dtype=bool),
            d=np.zeros(0, dtype=np.float64),
            z_bg=np.zeros(0, dtype=np.float64),
            sigma_tot=np.zeros(0, dtype=np.float64),
            titan_stats={},
        )

    sb_map = dict(_DEFAULT_SIGMA_B)
    if bg_sigma_map:
        sb_map.update(bg_sigma_map)

    h_arr = np.asarray(h_xb, dtype=np.float64)
    hs_arr = np.asarray(hs_m, dtype=np.float64)
    lsm_arr = np.asarray(lsm, dtype=np.float64)

    # Precompute 2D background horizontal gradient norms for meteorological storm-front awareness
    grad_norms: Dict[str, np.ndarray] = {}
    if "ps" in bg_state:
        grad_norms["ps"] = _grad_magnitude_2d(bg_state["ps"], spec.dx_m, spec.dy_m) * 100_000.0 / sb_map["ps"]
    if "theta_p" in bg_state:
        grad_norms["t2m"] = _grad_magnitude_2d(bg_state["theta_p"][0], spec.dx_m, spec.dy_m) * 50_000.0 / sb_map["t2m"]
        k_mid = min(bg_state["theta_p"].shape[0] - 1, max(0, bg_state["theta_p"].shape[0] // 3))
        grad_norms["theta_p"] = _grad_magnitude_2d(bg_state["theta_p"][k_mid], spec.dx_m, spec.dy_m) * 100_000.0 / sb_map["theta_p"]
    if "u" in bg_state and "v" in bg_state:
        spd0 = np.hypot(bg_state["u"][0], bg_state["v"][0])
        grad_norms["u_geo"] = _grad_magnitude_2d(spd0, spec.dx_m, spec.dy_m) * 50_000.0 / sb_map["u_geo"]
        grad_norms["v_geo"] = grad_norms["u_geo"]
    if "qv" in bg_state:
        grad_norms["qv2m"] = _grad_magnitude_2d(bg_state["qv"][0], spec.dx_m, spec.dy_m) * 50_000.0 / sb_map["qv2m"]
        grad_norms["qv"] = grad_norms["qv2m"]
    if "sst" in bg_state:
        grad_norms["sst"] = _grad_magnitude_2d(bg_state["sst"], spec.dx_m, spec.dy_m) * 50_000.0 / sb_map["sst"]

    y_vals = np.array([float(o.value) for o in observations], dtype=np.float64)
    lats = np.array([float(o.lat) for o in observations], dtype=np.float64)
    lons = np.array([float(o.lon) for o in observations], dtype=np.float64)
    alts = np.array([float(o.alt_m) for o in observations], dtype=np.float64)
    t_offs = np.array([float(o.time_offset_sec) for o in observations], dtype=np.float64)
    var_canons = [_canon_var_type(o.var_type) for o in observations]
    s_o = np.sqrt(np.maximum(np.array([float(o.error_variance) for o in observations], dtype=np.float64), 1e-10))
    s_b = np.array([sb_map.get(vt, 1.0) for vt in var_canons], dtype=np.float64)
    sigma_tot = np.sqrt(s_b * s_b + s_o * s_o)

    d = np.where(np.isfinite(y_vals) & np.isfinite(h_arr), y_vals - h_arr, 0.0)
    z_bg = d / np.maximum(sigma_tot, 1e-9)

    layer1_pass = np.zeros(n, dtype=bool)
    layer2_pass = np.zeros(n, dtype=bool)
    layer3_pass = np.ones(n, dtype=bool)
    prov_feat = np.zeros(n, dtype=np.float64)

    for idx, obs in enumerate(observations):
        vt = var_canons[idx]
        p_feat, p_ok = _provider_qc_score(obs)
        prov_feat[idx] = p_feat
        lo, hi = _PHYSICAL_SI_BOUNDS.get(obs.var_type, _PHYSICAL_SI_BOUNDS.get(vt, (-1e9, 1e9)))
        val_ok = math.isfinite(y_vals[idx]) and (lo <= y_vals[idx] <= hi)
        coord_ok = math.isfinite(lats[idx]) and math.isfinite(lons[idx]) and abs(lats[idx]) <= 90.0
        layer1_pass[idx] = bool(obs.valid and p_ok and val_ok and coord_ok)
        layer2_pass[idx] = bool(
            layer1_pass[idx] and math.isfinite(h_arr[idx]) and math.isfinite(z_bg[idx]) and abs(z_bg[idx]) <= max_bg_sigma
        )

    # Layer 3: TITAN buddy check + continuous spatial neighbor statistics per var_type
    titan_flag = np.ones(n, dtype=np.float64)
    n_buddies = np.zeros(n, dtype=np.float64)
    nearest_km = np.full(n, 250.0, dtype=np.float64)
    buddy_med_z = np.zeros(n, dtype=np.float64)
    buddy_resid_z = np.zeros(n, dtype=np.float64)
    buddy_mad_z = np.full(n, 1.0, dtype=np.float64)
    titan_stats: Dict[str, Any] = {}

    buddy_radius_m = min(200_000.0, max(65_000.0, 2.5 * float(spec.dx_m)))
    ecef_all = _latlon_to_ecef_m(np.where(np.isfinite(lats), lats, 0.0), np.where(np.isfinite(lons), lons, 0.0))

    by_type: Dict[str, List[int]] = {}
    for idx, vt in enumerate(var_canons):
        if layer1_pass[idx]:
            by_type.setdefault(vt, []).append(idx)

    for vt, idxs_list in by_type.items():
        idxs = np.asarray(idxs_list, dtype=np.int64)
        m_cnt = len(idxs)
        if run_titan and vt in _TITAN_TYPE_MAP and m_cnt >= 4:
            elevs_v = np.where(np.isfinite(alts[idxs]), alts[idxs], 0.0)
            if vt == "ps":
                # Convert station ps to approximate MSLP for elevation-consistent TITAN check
                vals_titan = y_vals[idxs] * np.exp(9.80665 * elevs_v / (287.058 * 285.0))
                elevs_titan = np.zeros_like(elevs_v)
            else:
                vals_titan = y_vals[idxs]
                elevs_titan = elevs_v
            t_pass, t_st = run_titan_buddy_check(
                lats[idxs],
                lons[idxs],
                elevs_titan,
                vals_titan,
                var_type=_TITAN_TYPE_MAP[vt],
                custom_config={"radius_m": max(50_000.0, buddy_radius_m)},
            )
            titan_flag[idxs] = t_pass.astype(np.float64)
            layer3_pass[idxs] &= t_pass
            titan_stats[vt] = t_st

        if m_cnt < 2:
            continue

        pts = ecef_all[idxs]
        tree = cKDTree(pts)
        # Query within buddy_radius_m (chord distance ~ geodesic distance at < 250 km)
        nbr_lists = tree.query_ball_point(pts, r=buddy_radius_m)
        p_sub = np.array(
            [
                float(observations[i].pressure_pa) if (observations[i].pressure_pa is not None and observations[i].pressure_pa > 0) else -1.0
                for i in idxs
            ],
            dtype=np.float64,
        )
        z_sub = z_bg[idxs]
        alt_sub = alts[idxs]
        is_upper = vt in ("theta_p", "qv")

        for loc_i, orig_i in enumerate(idxs):
            cand = np.asarray([j for j in nbr_lists[loc_i] if j != loc_i], dtype=np.int64)
            if cand.size == 0:
                continue
            if is_upper and p_sub[loc_i] > 0.0:
                valid_p = (p_sub[cand] > 0.0) & (np.abs(np.log(p_sub[cand] / p_sub[loc_i])) <= 0.25)
                cand = cand[valid_p]
            else:
                valid_alt = np.abs(alt_sub[cand] - alt_sub[loc_i]) <= 500.0
                cand = cand[valid_alt]
            if cand.size == 0:
                continue

            dists_km = np.linalg.norm(pts[cand] - pts[loc_i], axis=1) / 1000.0
            n_buddies[orig_i] = float(cand.size)
            nearest_km[orig_i] = float(np.min(dists_km))

            # Use neighbors that pass Layer 2 (not gross outliers) when available
            clean_cand = cand[np.abs(z_sub[cand]) <= max_bg_sigma]
            use_cand = clean_cand if clean_cand.size > 0 else cand
            zb_nbr = z_sub[use_cand]
            med = float(np.median(zb_nbr))
            mad = float(1.4826 * np.median(np.abs(zb_nbr - med)))
            mad_eff = max(mad, 0.5)
            buddy_med_z[orig_i] = med
            buddy_mad_z[orig_i] = mad_eff
            buddy_resid_z[orig_i] = (z_bg[orig_i] - med) / mad_eff

    # Cross-variable co-located context at the same station_id
    station_abs_z: Dict[str, List[float]] = {}
    for idx, obs in enumerate(observations):
        if layer1_pass[idx]:
            station_abs_z.setdefault(obs.station_id, []).append(abs(float(z_bg[idx])))

    coloc_cross_z = np.zeros(n, dtype=np.float64)
    for idx, obs in enumerate(observations):
        vals_s = station_abs_z.get(obs.station_id)
        if vals_s and len(vals_s) > 1:
            tot = sum(vals_s) - (abs(float(z_bg[idx])) if layer1_pass[idx] else 0.0)
            coloc_cross_z[idx] = tot / float(len(vals_s) - 1)
        else:
            coloc_cross_z[idx] = abs(float(buddy_med_z[idx]))

    if valid_time_utc is not None:
        dt_u = valid_time_utc.astimezone(datetime.timezone.utc) if valid_time_utc.tzinfo else valid_time_utc.replace(tzinfo=datetime.timezone.utc)
        doy = float(dt_u.timetuple().tm_yday) + (dt_u.hour + dt_u.minute / 60.0) / 24.0
    else:
        doy = 180.0
    phase = 2.0 * math.pi * (doy / 365.2422)
    sin_doy = math.sin(phase)
    cos_doy = math.cos(phase)

    features = np.zeros((n, F_QC), dtype=np.float32)
    for idx, obs in enumerate(observations):
        vt = var_canons[idx]
        v_i = _QC_VAR_INDEX.get(vt)
        if v_i is not None:
            features[idx, v_i] = 1.0

        z_i = float(z_bg[idx]) if math.isfinite(z_bg[idx]) else 0.0
        features[idx, 9] = np.clip(z_i / 10.0, -3.0, 3.0)
        features[idx, 10] = np.clip(abs(z_i) / 5.0, 0.0, 3.0)
        features[idx, 11] = math.log1p(min(abs(z_i), 50.0))
        features[idx, 12] = math.log1p(min(s_o[idx] / max(s_b[idx], 1e-9), 50.0))
        features[idx, 13] = prov_feat[idx]
        features[idx, 14] = titan_flag[idx]
        features[idx, 15] = math.log1p(n_buddies[idx]) / 4.0
        features[idx, 16] = min(nearest_km[idx], 250.0) / 250.0
        features[idx, 17] = np.clip(buddy_med_z[idx] / 5.0, -3.0, 3.0)
        features[idx, 18] = np.clip(buddy_resid_z[idx] / 5.0, -3.0, 3.0)
        features[idx, 19] = min(buddy_mad_z[idx], 5.0) / 5.0

        hw = obs.h_weights
        if not hw and math.isfinite(lats[idx]) and math.isfinite(lons[idx]) and spec.ny >= 2 and spec.nx >= 2:
            if spec.is_projected and spec.projection is not None:
                ox, oy = spec.projection.latlon_to_xy(lats[idx], lons[idx])
                fx = (float(ox) - float(spec.x_m[0])) / max(float(spec.x_m[1] - spec.x_m[0]), 1.0)
                fy = (float(oy) - float(spec.y_m[0])) / max(float(spec.y_m[1] - spec.y_m[0]), 1.0)
                if -0.5 <= fx <= spec.nx - 0.5 and -0.5 <= fy <= spec.ny - 0.5:
                    fx = float(np.clip(fx, 0.0, spec.nx - 1.000001))
                    fy = float(np.clip(fy, 0.0, spec.ny - 1.000001))
                    i0, i1 = int(math.floor(fx)), min(int(math.floor(fx)) + 1, spec.nx - 1)
                    j0, j1 = int(math.floor(fy)), min(int(math.floor(fy)) + 1, spec.ny - 1)
                    wx, wy = fx - i0, fy - j0
                    hw = [
                        (j0, i0, (1.0 - wy) * (1.0 - wx)),
                        (j0, i1, (1.0 - wy) * wx),
                        (j1, i0, wy * (1.0 - wx)),
                        (j1, i1, wy * wx),
                    ]
            else:
                lon_v = float(lons[idx]) % 360.0 if float(spec.x_m[-1]) > 180.0 else (((float(lons[idx]) + 180.0) % 360.0) - 180.0)
                dx_g = float(spec.x_m[1] - spec.x_m[0])
                dy_g = float(spec.y_m[1] - spec.y_m[0])
                fy = float(np.clip((lats[idx] - float(spec.y_m[0])) / dy_g, 0.0, spec.ny - 1.000001))
                j0, j1 = int(math.floor(fy)), min(int(math.floor(fy)) + 1, spec.ny - 1)
                wy = fy - j0
                fx = (lon_v - float(spec.x_m[0])) / dx_g
                if spec.is_periodic_lon:
                    fx = fx % float(spec.nx)
                    i0, i1 = int(math.floor(fx)) % spec.nx, (int(math.floor(fx)) + 1) % spec.nx
                    wx = fx - math.floor(fx)
                else:
                    fx = float(np.clip(fx, 0.0, spec.nx - 1.000001))
                    i0, i1 = int(math.floor(fx)), min(int(math.floor(fx)) + 1, spec.nx - 1)
                    wx = fx - i0
                hw = [
                    (j0, i0, (1.0 - wy) * (1.0 - wx)),
                    (j0, i1, (1.0 - wy) * wx),
                    (j1, i0, wy * (1.0 - wx)),
                    (j1, i1, wy * wx),
                ]
        if hw:
            hs_int = sum(w * float(hs_arr[j, i]) for j, i, w in hw)
            lsm_int = sum(w * float(lsm_arr[j, i]) for j, i, w in hw)
            g_arr = grad_norms.get(vt)
            g_int = sum(w * float(g_arr[j, i]) for j, i, w in hw) if g_arr is not None else 0.0
        else:
            hs_int = 0.0
            lsm_int = 0.5
            g_int = 0.0

        features[idx, 20] = min(g_int, 5.0) / 5.0
        features[idx, 21] = np.clip((alts[idx] - hs_int) / 500.0, -3.0, 3.0)
        features[idx, 22] = np.clip(lsm_int, 0.0, 1.0)
        p_pa = float(obs.pressure_pa) if (obs.pressure_pa is not None and obs.pressure_pa > 0.0) else 101_325.0
        features[idx, 23] = np.clip(math.log(max(p_pa, 1000.0) / 101_325.0) / 2.5, -2.0, 1.0)
        features[idx, 24] = np.clip(t_offs[idx] / 10_800.0, -2.0, 2.0)
        features[idx, 25] = np.clip(coloc_cross_z[idx] / 5.0, 0.0, 3.0)
        features[idx, 26] = sin_doy
        features[idx, 27] = cos_doy

    layer13_pass = layer1_pass & layer2_pass & layer3_pass
    return QCExtractionResult(
        features=features,
        layer1_pass=layer1_pass,
        layer2_pass=layer2_pass,
        layer3_pass=layer3_pass,
        layer13_pass=layer13_pass,
        d=d,
        z_bg=z_bg,
        sigma_tot=sigma_tot,
        titan_stats=titan_stats,
    )


def build_ai_qc_model(
    in_features: int = F_QC,
    hidden_dim: int = 192,
    n_blocks: int = 4,
    dropout: float = 0.1,
):
    """Construct `AIQualityControlNet` lazily importing PyTorch."""
    import torch
    import torch.nn as nn

    class _ResMLPBlock(nn.Module):
        def __init__(self, dim: int, p_drop: float):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, dim)
            self.act = nn.SiLU()
            self.drop = nn.Dropout(p_drop)
            self.fc2 = nn.Linear(dim, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc1(self.norm(x))
            h = self.drop(self.act(h))
            h = self.fc2(h)
            return x + h

    class AIQualityControlNet(nn.Module):
        """Learned 4th-layer QC predicting gross outlier logits and heteroscedastic error inflation."""

        def __init__(
            self,
            in_dim: int = F_QC,
            hid_dim: int = 192,
            num_blocks: int = 4,
            p_drop: float = 0.1,
        ):
            super().__init__()
            self.in_dim = int(in_dim)
            self.hid_dim = int(hid_dim)
            self.num_blocks = int(num_blocks)
            self.p_drop = float(p_drop)
            self.in_proj = nn.Linear(self.in_dim, self.hid_dim)
            self.blocks = nn.ModuleList([_ResMLPBlock(self.hid_dim, self.p_drop) for _ in range(self.num_blocks)])
            self.out_norm = nn.LayerNorm(self.hid_dim)
            self.head_gross = nn.Linear(self.hid_dim, 1)
            self.head_infl = nn.Linear(self.hid_dim, 1)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            h = self.in_proj(x)
            for blk in self.blocks:
                h = blk(h)
            h = self.out_norm(h)
            gross_logit = self.head_gross(h).squeeze(-1)
            # Bounded log_infl in [-0.30, 1.90] (error scale multiplier in [0.74, 6.69])
            log_infl = 1.1 * torch.tanh(self.head_infl(h).squeeze(-1)) + 0.8
            return gross_logit, log_infl

        def compute_weights(
            self,
            features: torch.Tensor,
            layer13_pass: torch.Tensor,
            p_reject: float = 0.65,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            gross_logit, log_infl = self.forward(features)
            p_gross = torch.sigmoid(gross_logit)
            keep = (p_gross < float(p_reject)) & layer13_pass.bool()
            w = (1.0 - p_gross) * torch.exp(-2.0 * log_infl) * keep.to(p_gross.dtype)
            w = torch.clamp(w, min=0.0, max=1.5)
            return w, p_gross, log_infl

    return AIQualityControlNet(in_features, hidden_dim, n_blocks, dropout)


def save_ai_qc_checkpoint(
    path: Path | str,
    model,
    *,
    domain_family: str,
    val_metrics: Optional[Dict[str, Any]] = None,
    split_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    import torch

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "domain_family": domain_family,
        "qc_config": {
            "in_features": int(model.in_dim),
            "hidden_dim": int(model.hid_dim),
            "n_blocks": int(model.num_blocks),
            "dropout": float(model.p_drop),
        },
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "val_metrics": val_metrics or {},
        "split_metadata": split_metadata or {},
    }
    torch.save(payload, p)
    return p


def load_ai_qc_model(path: Path | str, device: str = "cpu"):
    import torch

    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    # Support both standalone qc checkpoint and bundled ai_4dvar checkpoint
    if "qc_config" in ckpt and "state_dict" in ckpt:
        cfg = ckpt["qc_config"]
        sd = ckpt["state_dict"]
    elif "ai_qc_config" in ckpt and "ai_qc_state_dict" in ckpt:
        cfg = ckpt["ai_qc_config"]
        sd = ckpt["ai_qc_state_dict"]
    else:
        raise KeyError(f"Checkpoint {path} does not contain AI-QC weights.")

    model = build_ai_qc_model(**cfg)
    model.load_state_dict(sd)
    model.to(device)
    model.eval()
    return model, ckpt


def apply_ai_qc_to_observations(
    observations: List[VarObservation],
    hop: VarObservationOperator,
    bg_state: Dict[str, np.ndarray],
    spec: DomainSpec,
    hs_m: np.ndarray,
    lsm: np.ndarray,
    *,
    valid_time_utc: Optional[datetime.datetime] = None,
    trajectory: Optional[Dict[float, Dict[str, np.ndarray]]] = None,
    qc_checkpoint_path: Optional[Path | str] = None,
    qc_model=None,
    device: str = "auto",
    p_reject: float = 0.65,
    max_bg_sigma: float = 8.0,
) -> Tuple[List[VarObservation], QCExtractionResult, Dict[str, Any]]:
    """Run 4-layer QC + `AIQualityControlNet` on prepared observations, mutating `valid`/`error_variance`/`meta`."""
    import torch

    obs_prep = hop.prepare_observations(list(observations))
    if not obs_prep:
        empty_qc = extract_obs_qc_features(obs_prep, np.zeros(0), bg_state, spec, hs_m, lsm, valid_time_utc)
        return obs_prep, empty_qc, {"total": 0, "accepted": 0, "rejected": 0}

    h_xb = hop.evaluate_h_4d(trajectory, obs_prep) if trajectory else hop.evaluate_h(bg_state, obs_prep)
    qc_res = extract_obs_qc_features(
        obs_prep,
        h_xb,
        bg_state,
        spec,
        hs_m,
        lsm,
        valid_time_utc=valid_time_utc,
        max_bg_sigma=max_bg_sigma,
        run_titan=True,
    )

    if qc_model is None:
        if qc_checkpoint_path is None:
            raise ValueError("Provide either `qc_model` or `qc_checkpoint_path` for AI-QC.")
        eff_dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        qc_model, _ = load_ai_qc_model(qc_checkpoint_path, device=eff_dev)

    model_dev = next(qc_model.parameters()).device
    qc_model.eval()
    with torch.inference_mode():
        feat_t = torch.from_numpy(qc_res.features).to(model_dev)
        l13_t = torch.from_numpy(qc_res.layer13_pass).to(model_dev)
        w_t, p_gross_t, log_infl_t = qc_model.compute_weights(feat_t, l13_t, p_reject=p_reject)
        w_np = w_t.detach().cpu().numpy().astype(np.float64)
        pg_np = p_gross_t.detach().cpu().numpy().astype(np.float64)
        li_np = log_infl_t.detach().cpu().numpy().astype(np.float64)

    n_acc = 0
    n_rej_l13 = int(np.count_nonzero(~qc_res.layer13_pass))
    n_rej_ai = 0
    for idx, obs in enumerate(obs_prep):
        obs.meta["ai_qc_weight"] = float(w_np[idx])
        obs.meta["ai_qc_p_gross"] = float(pg_np[idx])
        obs.meta["ai_qc_log_infl"] = float(li_np[idx])
        obs.meta["ai_qc_layer13_pass"] = bool(qc_res.layer13_pass[idx])
        if w_np[idx] <= 0.0 or not qc_res.layer13_pass[idx]:
            if qc_res.layer13_pass[idx]:
                n_rej_ai += 1
            obs.valid = False
        else:
            n_acc += 1
            # Scale error variance consistently so classical Huber-VarQC & AI 4D-Var agree
            obs.error_variance = float(obs.error_variance) / max(float(w_np[idx]), 1e-3)
            obs.meta["ai_qc_var_scaled"] = True

    stats = {
        "total": len(obs_prep),
        "accepted": n_acc,
        "rejected_layer13": n_rej_l13,
        "rejected_ai_net": n_rej_ai,
        "mean_weight_accepted": float(np.mean(w_np[w_np > 0.0])) if np.any(w_np > 0.0) else 0.0,
    }
    return obs_prep, qc_res, stats
