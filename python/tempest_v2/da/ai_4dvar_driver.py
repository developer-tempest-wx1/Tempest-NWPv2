"""Operational Bridge & Inference Driver for Opt-In AI 4D-Var DA + AI-QC in Tempest-NWP.

Strictly behind explicit opt-in flags (`--da-engine ai_4dvar`, `--ai-qc`) so default
classical Tempest runs never import PyTorch and remain 100% unchanged.

Handles:
1. Lazy PyTorch model loading & explicit RTX 3060 BF16 inference with full VRAM cleanup.
2. Coordinate-exact coarse<->fine mapping for both projected LAM (`lam_bnl_ns_de_2p5km`)
   and periodic spherical global (`d1_global`) Tempest grids.
3. Geographic <-> LCC grid-relative wind rotation and `ln(p)` vertical remapping.
4. 4-layer QC + `AIQualityControlNet` outlier gating & calibrated weighting.
5. `AI4DVarSolver` unrolled 4D inference, PerLevelSI denormalization with moisture
   positivity, discrete hydrostatic Exner balance, hard physical increment bounds,
   staggered U/V update, IAU tendencies, land-surface OI, OSI-SAF sea ice, and Radar LHN.
"""

from __future__ import annotations

import datetime
import gc
import logging
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tempest_v2.da.ai_normalizer import (
    AI_PLEV_PA,
    C_STATIC,
    C_STATIC_UNIFIED,
    C_STATE,
    CHANNEL_MAX_VALS,
    CHANNEL_MIN_VALS,
    N_AI_PLEV,
    VAR2D_IDX,
    VAR3D_SLICES,
    build_analysis_domain_spec,
    build_dynamic_analysis_spec,
    build_static_conditioning,
    resolve_domain_family,
)
from tempest_v2.da.balance import BalanceOperator
from tempest_v2.da.var3d import (
    Var3DResult,
    VarObservation,
    VarObservationOperator,
    compute_iau_tendencies,
)
from tempest_v2.projection import GRAVITY_M_S2, KAPPA, P0_PA, R_D, DomainSpec, VerticalGrid

logger = logging.getLogger("tempest_v2.da.ai_4dvar_driver")
DEFAULT_AI_CKPT_ROOT = Path("/home/j_ord/AI/Tempest/ai_da_checkpoints")
ALT_AI_CKPT_ROOT = Path("/mnt/d/AI/weer-ai/Tempest/ai_da_checkpoints")
_LN_AI_PLEV = np.log(np.array(AI_PLEV_PA, dtype=np.float64))


def resolve_ai_da_checkpoint(
    spec_or_name: DomainSpec | str,
    explicit_path: Optional[Path | str] = None,
) -> Path:
    """Resolve explicit, unified, or legacy per-family `.pt` checkpoint path for AI 4D-Var DA."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit AI 4D-Var checkpoint not found: {p}")
        return p
    name = spec_or_name.name if isinstance(spec_or_name, DomainSpec) else str(spec_or_name)
    fam = resolve_domain_family(name)
    candidates = [
        DEFAULT_AI_CKPT_ROOT / "unified" / "ai_4dvar_best.pt",
        ALT_AI_CKPT_ROOT / "unified" / "ai_4dvar_best.pt",
        DEFAULT_AI_CKPT_ROOT / fam / "ai_4dvar_best.pt",
        ALT_AI_CKPT_ROOT / fam / "ai_4dvar_best.pt",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Default AI 4D-Var checkpoint not found for domain '{name}' (family '{fam}'): checked unified & family roots "
        f"under {DEFAULT_AI_CKPT_ROOT} and {ALT_AI_CKPT_ROOT}. Train it with scripts/train_ai_da.py or pass --ai-da-checkpoint <path>."
    )


def resolve_ai_qc_checkpoint(
    spec_or_name: DomainSpec | str,
    explicit_qc_path: Optional[Path | str] = None,
    explicit_da_path: Optional[Path | str] = None,
) -> Path:
    """Resolve explicit, unified, or legacy per-family `.pt` checkpoint path containing AI-QC weights."""
    if explicit_qc_path is not None:
        p = Path(explicit_qc_path)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit AI-QC checkpoint not found: {p}")
        return p
    if explicit_da_path is not None and Path(explicit_da_path).is_file():
        return Path(explicit_da_path)
    name = spec_or_name.name if isinstance(spec_or_name, DomainSpec) else str(spec_or_name)
    fam = resolve_domain_family(name)
    candidates = [
        DEFAULT_AI_CKPT_ROOT / "unified" / "ai_qc_best.pt",
        DEFAULT_AI_CKPT_ROOT / "unified" / "ai_4dvar_best.pt",
        ALT_AI_CKPT_ROOT / "unified" / "ai_qc_best.pt",
        ALT_AI_CKPT_ROOT / "unified" / "ai_4dvar_best.pt",
        DEFAULT_AI_CKPT_ROOT / fam / "ai_qc_best.pt",
        DEFAULT_AI_CKPT_ROOT / fam / "ai_4dvar_best.pt",
        ALT_AI_CKPT_ROOT / fam / "ai_qc_best.pt",
        ALT_AI_CKPT_ROOT / fam / "ai_4dvar_best.pt",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Default AI-QC checkpoint not found for domain '{name}' (family '{fam}') under {DEFAULT_AI_CKPT_ROOT} or {ALT_AI_CKPT_ROOT}."
    )


def _compute_bilinear_map_1d(
    src_coords: np.ndarray,
    tgt_coords: np.ndarray,
    *,
    periodic: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(idx0, idx1, weight)` mapping 1D monotone `src_coords` onto `tgt_coords`."""
    n_src = len(src_coords)
    if n_src <= 1:
        z = np.zeros(len(tgt_coords), dtype=np.int64)
        return z, z, np.zeros(len(tgt_coords), dtype=np.float32)

    if periodic:
        dx = float(src_coords[1] - src_coords[0])
        fx = np.mod((tgt_coords - float(src_coords[0])) / dx, float(n_src))
        i0 = np.floor(fx).astype(np.int64) % n_src
        i1 = (i0 + 1) % n_src
        w = (fx - np.floor(fx)).astype(np.float32)
        return i0, i1, w

    fx = np.interp(tgt_coords, src_coords, np.arange(n_src, dtype=np.float64))
    fx = np.clip(fx, 0.0, float(n_src) - 1.000001)
    i0 = np.floor(fx).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_src - 1)
    w = (fx - i0).astype(np.float32)
    return i0, i1, w


def _grid_mapping(
    src_spec: DomainSpec,
    tgt_spec: DomainSpec,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute separable `(j0, j1, wy, i0, i1, wx)` mapping `src_spec` onto `tgt_spec`."""
    if src_spec.is_projected and tgt_spec.is_projected:
        jy0, jy1, wy = _compute_bilinear_map_1d(src_spec.y_m, tgt_spec.y_m, periodic=False)
        ix0, ix1, wx = _compute_bilinear_map_1d(src_spec.x_m, tgt_spec.x_m, periodic=False)
        return jy0, jy1, wy, ix0, ix1, wx

    # Spherical equiangular grids (normalize longitudes to [0, 360) if source uses 0..360 else [-180, 180))
    tgt_x = np.asarray(tgt_spec.x_m, dtype=np.float64)
    if float(src_spec.x_m[-1]) > 180.0:
        tgt_x = np.mod(tgt_x, 360.0)
    else:
        tgt_x = ((tgt_x + 180.0) % 360.0) - 180.0

    src_x = np.asarray(src_spec.x_m, dtype=np.float64)
    if float(src_spec.x_m[-1]) <= 180.0:
        src_x = np.unwrap(np.radians(src_x)) * (180.0 / math.pi)
        tgt_x_u = tgt_x.copy()
    else:
        tgt_x_u = tgt_x

    jy0, jy1, wy = _compute_bilinear_map_1d(src_spec.y_m, tgt_spec.y_m, periodic=False)
    ix0, ix1, wx = _compute_bilinear_map_1d(src_x, tgt_x_u, periodic=bool(src_spec.is_periodic_lon))
    return jy0, jy1, wy, ix0, ix1, wx


def _resample_2d(
    arr: np.ndarray,
    jy0: np.ndarray,
    jy1: np.ndarray,
    wy: np.ndarray,
    ix0: np.ndarray,
    ix1: np.ndarray,
    wx: np.ndarray,
) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    r = (1.0 - wy)[:, None] * a[jy0, :] + wy[:, None] * a[jy1, :]
    return ((1.0 - wx)[None, :] * r[:, ix0] + wx[None, :] * r[:, ix1]).astype(np.float32)


def _resample_3d(
    arr: np.ndarray,
    jy0: np.ndarray,
    jy1: np.ndarray,
    wy: np.ndarray,
    ix0: np.ndarray,
    ix1: np.ndarray,
    wx: np.ndarray,
) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    r = (1.0 - wy)[None, :, None] * a[:, jy0, :] + wy[None, :, None] * a[:, jy1, :]
    return ((1.0 - wx)[None, None, :] * r[:, :, ix0] + wx[None, None, :] * r[:, :, ix1]).astype(np.float32)


def _unstagger_sample_coarse_uv(
    u_st: np.ndarray,
    v_st: np.ndarray,
    spec: DomainSpec,
    jy0: np.ndarray,
    jy1: np.ndarray,
    wy: np.ndarray,
    ix0: np.ndarray,
    ix1: np.ndarray,
    wx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Memory-frugal cell-centered wind resampling (handles staggered & periodic fine grids)."""
    if u_st.shape[2] == spec.nx + 1:
        # Interpolate staggered u at coarse cell centers cleanly: average u[..., j, i] and u[..., j, i+1] at ix0/ix1
        u_r0 = (1.0 - wy)[None, :, None] * u_st[:, jy0, :] + wy[None, :, None] * u_st[:, jy1, :]
        u_c0 = 0.5 * (u_r0[:, :, ix0] + u_r0[:, :, np.minimum(ix0 + 1, u_st.shape[2] - 1)])
        u_c1 = 0.5 * (u_r0[:, :, ix1] + u_r0[:, :, np.minimum(ix1 + 1, u_st.shape[2] - 1)])
        u_c = ((1.0 - wx)[None, None, :] * u_c0 + wx[None, None, :] * u_c1).astype(np.float32)
    else:
        u_c = _resample_3d(u_st, jy0, jy1, wy, ix0, ix1, wx)

    if v_st.shape[1] == spec.ny + 1:
        v_jy0 = 0.5 * (v_st[:, jy0, :] + v_st[:, np.minimum(jy0 + 1, v_st.shape[1] - 1), :])
        v_jy1 = 0.5 * (v_st[:, jy1, :] + v_st[:, np.minimum(jy1 + 1, v_st.shape[1] - 1), :])
        v_r = (1.0 - wy)[None, :, None] * v_jy0 + wy[None, :, None] * v_jy1
        v_c = ((1.0 - wx)[None, None, :] * v_r[:, :, ix0] + wx[None, None, :] * v_r[:, :, ix1]).astype(np.float32)
    else:
        v_c = _resample_3d(v_st, jy0, jy1, wy, ix0, ix1, wx)
    return u_c, v_c


def _interp_vertical_lnp_to_plev(
    field_3d: np.ndarray,
    ln_p_col: np.ndarray,
    target_lnp: np.ndarray,
) -> np.ndarray:
    """Vectorized vertical `ln(p)` interpolation from `(nz, ny, nx)` -> `(n_plev, ny, nx)`."""
    nz, ny, nx = field_3d.shape
    n_p = len(target_lnp)
    f_flat = field_3d.reshape(nz, ny * nx)
    lp_flat = ln_p_col.reshape(nz, ny * nx)
    out = np.empty((n_p, ny * nx), dtype=np.float32)

    if nz == 1:
        out[:] = f_flat[0:1]
        return out.reshape(n_p, ny, nx)

    for m_i, tlp in enumerate(target_lnp):
        # lp_flat[:, c] is descending with k (k=0 highest pressure / largest ln_p)
        above = lp_flat <= tlp  # True above target level
        # First index where ln_p <= tlp
        k1 = np.argmax(above, axis=0)
        all_high = ~np.any(above, axis=0)  # all model levels at lower ln_p? impossible unless top > target
        all_below = k1 == 0  # ground pressure already lower than tlp (subterranean / high elevation)
        k1 = np.where(all_high, nz - 1, k1)
        k0 = np.maximum(0, k1 - 1)
        lp0 = np.take_along_axis(lp_flat, k0[None, :], axis=0)[0]
        lp1 = np.take_along_axis(lp_flat, k1[None, :], axis=0)[0]
        v0 = np.take_along_axis(f_flat, k0[None, :], axis=0)[0]
        v1 = np.take_along_axis(f_flat, k1[None, :], axis=0)[0]
        denom = np.where(np.abs(lp1 - lp0) > 1e-6, lp1 - lp0, -1.0)
        w = np.clip((tlp - lp0) / denom, 0.0, 1.0)
        w = np.where(all_below | all_high, 0.0, w)
        val = (1.0 - w) * v0 + w * v1
        val = np.where(all_below, f_flat[0], val)
        val = np.where(all_high, f_flat[-1], val)
        out[m_i] = val.astype(np.float32)

    return out.reshape(n_p, ny, nx)


def _interp_vertical_plev_to_model(
    plev_3d: np.ndarray,
    target_lnp: np.ndarray,
    model_ln_p: np.ndarray,
) -> np.ndarray:
    """Vectorized vertical `ln(p)` interpolation from `(n_plev, ny, nx)` -> `(nz, ny, nx)`."""
    n_p, ny, nx = plev_3d.shape
    nz = model_ln_p.shape[0]
    p_flat = plev_3d.reshape(n_p, ny * nx)
    mp_flat = model_ln_p.reshape(nz, ny * nx)
    # Linear position in descending `target_lnp` (1000 hPa idx 0 -> 100 hPa idx n_p - 1)
    # Map via ascending `-target_lnp`
    asc_nlp = -target_lnp
    pos = np.interp(-mp_flat, asc_nlp, np.arange(n_p, dtype=np.float64))
    pos = np.clip(pos, 0.0, float(n_p) - 1.000001)
    l0 = np.floor(pos).astype(np.int64)
    l1 = np.minimum(l0 + 1, n_p - 1)
    wl = (pos - l0).astype(np.float32)
    cols = np.arange(ny * nx, dtype=np.int64)[None, :]
    v0 = p_flat[l0, cols]
    v1 = p_flat[l1, cols]
    return ((1.0 - wl) * v0 + wl * v1).astype(np.float32).reshape(nz, ny, nx)


def _tempest_state_to_66ch_coarse(
    c_spec: DomainSpec,
    spec: DomainSpec,
    state_3d: Dict[str, np.ndarray],
    surf_state: Dict[str, np.ndarray],
    hs_c: np.ndarray,
    f2c_map: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    theta_sfc_ref: float = 288.15,
    p_sfc_ref: float = 101_325.0,
    n_ref_hz: float = 0.01,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extract memory-frugal 66-ch SI tensor `(66, ny_c, nx_c)` + thermodynamic/rotation context."""
    jy0, jy1, wy, ix0, ix1, wx = f2c_map
    th_p_c = _resample_3d(state_3d["theta_p"], jy0, jy1, wy, ix0, ix1, wx)
    pi_p_c = _resample_3d(state_3d["pi_p"], jy0, jy1, wy, ix0, ix1, wx)
    qv_c = np.maximum(_resample_3d(state_3d["qv"], jy0, jy1, wy, ix0, ix1, wx), 1e-8)
    qc_c = np.maximum(_resample_3d(state_3d["qc"], jy0, jy1, wy, ix0, ix1, wx), 0.0) if "qc" in state_3d else np.zeros_like(qv_c)
    qr_c = np.maximum(_resample_3d(state_3d["qr"], jy0, jy1, wy, ix0, ix1, wx), 0.0) if "qr" in state_3d else np.zeros_like(qv_c)
    u_g_c, v_g_c = _unstagger_sample_coarse_uv(state_3d["u"], state_3d["v"], spec, jy0, jy1, wy, ix0, ix1, wx)

    # Rotate LCC grid-relative wind -> geographic (east/north) wind expected by the 66-ch AI model
    if c_spec.is_projected and c_spec.projection is not None:
        gamma = np.asarray(c_spec.projection.wind_rotation_angle_rad(c_spec.lon2d), dtype=np.float64)[None, :, :]
        cg = np.cos(gamma)
        sg = np.sin(gamma)
        u_geo_c = (u_g_c * cg + v_g_c * sg).astype(np.float32)
        v_geo_c = (-u_g_c * sg + v_g_c * cg).astype(np.float32)
    else:
        cg = np.ones((1, c_spec.ny, c_spec.nx), dtype=np.float64)
        sg = np.zeros((1, c_spec.ny, c_spec.nx), dtype=np.float64)
        u_geo_c = u_g_c
        v_geo_c = v_g_c

    _, z_s_c, _ = c_spec.vertical.heights_3d(hs_c.astype(np.float64))
    ref_c = VerticalGrid.reference_state(
        z_s_c, theta_sfc_k=theta_sfc_ref, p_sfc_pa=p_sfc_ref, brunt_vaisala_hz=n_ref_hz
    )
    th_full_c = ref_c["theta_bar"] + th_p_c.astype(np.float64)
    pi_full_c = np.maximum(1e-4, ref_c["pi_bar"] + pi_p_c.astype(np.float64))
    t_full_c = th_full_c * pi_full_c
    p_full_c = P0_PA * np.power(pi_full_c, 1.0 / KAPPA)
    ln_p_c = np.log(np.maximum(p_full_c, 1.0))

    out = np.zeros((C_STATE, c_spec.ny, c_spec.nx), dtype=np.float32)
    out[VAR3D_SLICES["T"]] = _interp_vertical_lnp_to_plev(t_full_c.astype(np.float32), ln_p_c, _LN_AI_PLEV)
    out[VAR3D_SLICES["u"]] = _interp_vertical_lnp_to_plev(u_geo_c, ln_p_c, _LN_AI_PLEV)
    out[VAR3D_SLICES["v"]] = _interp_vertical_lnp_to_plev(v_geo_c, ln_p_c, _LN_AI_PLEV)
    out[VAR3D_SLICES["qv"]] = np.clip(_interp_vertical_lnp_to_plev(qv_c, ln_p_c, _LN_AI_PLEV), 1e-8, 0.04)
    out[VAR3D_SLICES["qc"]] = np.clip(_interp_vertical_lnp_to_plev(qc_c, ln_p_c, _LN_AI_PLEV), 0.0, 0.015)
    out[VAR3D_SLICES["qr"]] = np.clip(_interp_vertical_lnp_to_plev(qr_c, ln_p_c, _LN_AI_PLEV), 0.0, 0.015)

    tv0 = np.maximum(160.0, t_full_c[0] * (1.0 + 0.608 * qv_c[0]))
    dz0 = np.maximum(0.0, z_s_c[0] - hs_c.astype(np.float64))
    ps_c = (p_full_c[0] * np.exp((GRAVITY_M_S2 * dz0) / (R_D * tv0))).astype(np.float32)
    out[VAR2D_IDX["ps"]] = np.clip(ps_c, 40_000.0, 109_000.0)
    out[VAR2D_IDX["t2m"]] = np.clip(t_full_c[0] + 0.0065 * dz0, 180.0, 340.0).astype(np.float32)
    out[VAR2D_IDX["q2m"]] = np.clip(qv_c[0], 1e-8, 0.04).astype(np.float32)
    out[VAR2D_IDX["u10"]] = u_geo_c[0]
    out[VAR2D_IDX["v10"]] = v_geo_c[0]

    if "sst_bulk" in surf_state:
        sst_c = _resample_2d(surf_state["sst_bulk"], jy0, jy1, wy, ix0, ix1, wx)
    else:
        sst_c = np.clip(out[VAR2D_IDX["t2m"]], 271.15, 310.0)
    out[VAR2D_IDX["sst"]] = np.clip(sst_c, 271.15, 310.0)

    ctx = {
        "u_g_c": u_g_c,
        "v_g_c": v_g_c,
        "th_p_c": th_p_c,
        "pi_p_c": pi_p_c,
        "qv_c": qv_c,
        "ps_c": ps_c,
        "sst_c": out[VAR2D_IDX["sst"]].copy(),
        "z_s_c": z_s_c,
        "pi_full_c": pi_full_c.astype(np.float32),
        "ln_p_c": ln_p_c,
        "cos_gamma": cg[0],
        "sin_gamma": sg[0],
    }
    return out, ctx


def _advect_66ch(state66: np.ndarray, c_spec: DomainSpec, dt_sec: float) -> np.ndarray:
    """Short +/-dt_sec advective trajectory extrapolation on the coarse 66-ch state."""
    if c_spec.ny < 3 or c_spec.nx < 3 or abs(dt_sec) < 1.0:
        return state66.copy()
    out = state66.copy()
    dx_eff = np.maximum(float(c_spec.dx_m) / np.maximum(c_spec.map_factor, 0.1), 1000.0)
    dy_eff = max(float(c_spec.dy_m), 1000.0)
    dt_eff = 0.55 * float(dt_sec)

    def _adv(arr: np.ndarray, u_vel: np.ndarray, v_vel: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float64)
        if c_spec.is_periodic_lon:
            dax = 0.5 * (np.roll(a, -1, axis=-1) - np.roll(a, 1, axis=-1)) / dx_eff
        else:
            dax = np.gradient(a, axis=-1) / dx_eff
        day = np.gradient(a, dy_eff, axis=-2)
        cap = 0.35 * np.maximum(np.std(a, axis=(-2, -1), keepdims=True), 1e-4)
        return (a + np.clip(-dt_eff * (u_vel * dax + v_vel * day), -cap, cap)).astype(np.float32)

    u3 = state66[VAR3D_SLICES["u"]].astype(np.float64)
    v3 = state66[VAR3D_SLICES["v"]].astype(np.float64)
    for k3 in ("T", "u", "v", "qv"):
        sl = VAR3D_SLICES[k3]
        out[sl] = _adv(state66[sl], u3, v3)
    out[VAR3D_SLICES["qv"]] = np.clip(out[VAR3D_SLICES["qv"]], 1e-8, 0.04)

    u10 = state66[VAR2D_IDX["u10"]].astype(np.float64)
    v10 = state66[VAR2D_IDX["v10"]].astype(np.float64)
    for k2 in ("ps", "t2m", "q2m", "u10", "v10"):
        i2 = VAR2D_IDX[k2]
        out[i2] = _adv(state66[i2], u10, v10)
    out[VAR2D_IDX["q2m"]] = np.clip(out[VAR2D_IDX["q2m"]], 1e-8, 0.04)
    return out


def _stagger_inc_and_apply(
    ana_state: Dict[str, np.ndarray],
    spec: DomainSpec,
    key: str,
    inc_f: np.ndarray,
    *,
    lo_bound: float,
    hi_bound: float,
    iau_forcing: Optional[Dict[str, np.ndarray]],
    inv_tau: np.float32,
) -> None:
    if key == "u" and ana_state["u"].shape[2] == spec.nx + 1:
        inc_st = np.empty_like(ana_state["u"], dtype=np.float32)
        inc_st[:, :, 1:-1] = 0.5 * (inc_f[:, :, :-1] + inc_f[:, :, 1:])
        inc_st[:, :, 0] = 0.5 * (inc_f[:, :, -1] + inc_f[:, :, 0]) if spec.is_periodic_lon else inc_f[:, :, 0]
        inc_st[:, :, -1] = inc_st[:, :, 0] if spec.is_periodic_lon else inc_f[:, :, -1]
    elif key == "v" and ana_state["v"].shape[1] == spec.ny + 1:
        inc_st = np.empty_like(ana_state["v"], dtype=np.float32)
        inc_st[:, 1:-1, :] = 0.5 * (inc_f[:, :-1, :] + inc_f[:, 1:, :])
        inc_st[:, 0, :] = inc_f[:, 0, :]
        inc_st[:, -1, :] = inc_f[:, -1, :]
    else:
        inc_st = inc_f

    ana_state[key] = np.clip(ana_state[key] + inc_st, lo_bound, hi_bound).astype(np.float32)
    if iau_forcing is not None:
        iau_forcing[key] = (inc_st * inv_tau).astype(np.float32)


def run_domain_ai_4dvar(
    spec: DomainSpec,
    state_3d: Dict[str, np.ndarray],
    surf_state: Dict[str, np.ndarray],
    hs_m: np.ndarray,
    lsm: np.ndarray,
    obs_list: List[VarObservation],
    *,
    theta_sfc_ref: float = 288.15,
    p_sfc_ref: float = 101_325.0,
    n_ref_hz: float = 0.01,
    iau_tau_sec: float = 900.0,
    trajectory: Optional[Dict[float, Dict[str, np.ndarray]]] = None,
    obs_dir: Optional[Path | str] = None,
    radar_rain_rate_mm_h: Optional[np.ndarray] = None,
    model_rain_rate_mm_h: Optional[np.ndarray] = None,
    compute_iau: bool = True,
    huber_varqc_delta: float = 3.0,
    enable_ai_qc: bool = True,
    ai_da_checkpoint: Optional[Path | str] = None,
    ai_qc_checkpoint: Optional[Path | str] = None,
    ai_da_device: str = "auto",
    ai_da_blend: float = 1.0,
    valid_time_utc: Optional[datetime.datetime] = None,
    # Optional direct in-memory model injection for unit tests / benchmarking reuse
    _preloaded_bundle: Optional[Tuple[Any, Any, Any]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]], Var3DResult]:
    """Run opt-in AI 4D-Var + 4-layer AI-QC analysis returning `(ana_state, ana_surf, iau_forcing, Var3DResult)`."""
    import torch
    from tempest_v2.da.ai_4dvar import load_ai_da_checkpoint, splat_observations_to_4d_grid
    from tempest_v2.da.ai_qc import apply_ai_qc_to_observations, load_ai_qc_model
    from tempest_v2.verification import _apply_surface_cryosphere_and_lhn

    t0_da = time.perf_counter()
    hs = np.asarray(hs_m, dtype=np.float64)
    lsm_arr = np.asarray(lsm, dtype=np.float64)

    eff_dev = ("cuda" if torch.cuda.is_available() else "cpu") if ai_da_device == "auto" else str(ai_da_device)
    ai_model = None
    normalizer = None
    qc_model = None

    try:
        if _preloaded_bundle is not None:
            ai_model, normalizer, qc_model = _preloaded_bundle
            ai_model = ai_model.to(eff_dev).eval()
            if qc_model is not None:
                qc_model = qc_model.to(eff_dev).eval()
        else:
            ckpt_p = resolve_ai_da_checkpoint(spec, ai_da_checkpoint)
            ai_model, normalizer, qc_model, _ = load_ai_da_checkpoint(ckpt_p, device=eff_dev)
            if enable_ai_qc and ai_qc_checkpoint is not None:
                qc_model, _ = load_ai_qc_model(resolve_ai_qc_checkpoint(spec, ai_qc_checkpoint, ckpt_p), device=eff_dev)

        is_unified = int(getattr(ai_model, "static_channels", C_STATIC)) == C_STATIC_UNIFIED
        if is_unified:
            c_spec = build_dynamic_analysis_spec(spec, nz=spec.nz)
        else:
            fam = resolve_domain_family(spec.name)
            c_spec = build_analysis_domain_spec(fam, nz=spec.nz)
        f2c_map = _grid_mapping(spec, c_spec)
        c2f_map = _grid_mapping(c_spec, spec)
        jy0, jy1, wy, ix0, ix1, wx = f2c_map
        fj0, fj1, fwy, fi0, fi1, fwx = c2f_map

        hs_c = _resample_2d(hs, jy0, jy1, wy, ix0, ix1, wx)
        lsm_c = np.clip(_resample_2d(lsm_arr, jy0, jy1, wy, ix0, ix1, wx), 0.0, 1.0)
        static_in = build_static_conditioning(c_spec, hs_c, lsm_c, unified=is_unified)

        bg_66_t0, ctx_c = _tempest_state_to_66ch_coarse(
            c_spec,
            spec,
            state_3d,
            surf_state,
            hs_c,
            f2c_map,
            theta_sfc_ref=theta_sfc_ref,
            p_sfc_ref=p_sfc_ref,
            n_ref_hz=n_ref_hz,
        )

        c_bg: Dict[str, np.ndarray] = {
            "u": ctx_c["u_g_c"],
            "v": ctx_c["v_g_c"],
            "theta_p": ctx_c["th_p_c"],
            "pi_p": ctx_c["pi_p_c"],
            "qv": ctx_c["qv_c"],
            "ps": ctx_c["ps_c"],
        }
        if "sst_bulk" in surf_state:
            c_bg["sst"] = ctx_c["sst_c"]

        # Build coarse 4D background trajectory [t0 - dt, t0, t0 + dt]
        if trajectory and len(trajectory) >= 2:
            t_keys = sorted(trajectory.keys())
            st_prev, _ = _tempest_state_to_66ch_coarse(
                c_spec, spec, trajectory[t_keys[0]], surf_state, hs_c, f2c_map,
                theta_sfc_ref=theta_sfc_ref, p_sfc_ref=p_sfc_ref, n_ref_hz=n_ref_hz,
            )
            st_next, _ = _tempest_state_to_66ch_coarse(
                c_spec, spec, trajectory[t_keys[-1]], surf_state, hs_c, f2c_map,
                theta_sfc_ref=theta_sfc_ref, p_sfc_ref=p_sfc_ref, n_ref_hz=n_ref_hz,
            )
            bg_66_4d = np.stack([st_prev, bg_66_t0, st_next], axis=0).astype(np.float32)
            half_win_s = max(abs(float(t_keys[-1])), abs(float(t_keys[0])), 3600.0)
        else:
            half_win_s = 21_600.0
            bg_66_4d = np.stack(
                [
                    _advect_66ch(bg_66_t0, c_spec, -half_win_s),
                    bg_66_t0,
                    _advect_66ch(bg_66_t0, c_spec, +half_win_s),
                ],
                axis=0,
            ).astype(np.float32)

        c_hop = VarObservationOperator(
            c_spec, hs_c.astype(np.float64), c_bg, theta_sfc_ref=theta_sfc_ref, p_sfc_ref=p_sfc_ref, n_ref_hz=n_ref_hz
        )

        c_traj = None
        if trajectory and len(trajectory) >= 2:
            c_traj = {}
            for tk, tst in trajectory.items():
                ug_t, vg_t = _unstagger_sample_coarse_uv(tst["u"], tst["v"], spec, jy0, jy1, wy, ix0, ix1, wx)
                c_traj[float(tk)] = {
                    "u": ug_t,
                    "v": vg_t,
                    "theta_p": _resample_3d(tst["theta_p"], jy0, jy1, wy, ix0, ix1, wx),
                    "pi_p": _resample_3d(tst["pi_p"], jy0, jy1, wy, ix0, ix1, wx),
                    "qv": np.maximum(_resample_3d(tst["qv"], jy0, jy1, wy, ix0, ix1, wx), 1e-8),
                    "ps": c_bg["ps"],
                }

        eff_dt = valid_time_utc or datetime.datetime.now(datetime.timezone.utc)
        if enable_ai_qc and qc_model is not None and obs_list:
            obs_prep, _qc_res, qc_stats = apply_ai_qc_to_observations(
                list(obs_list),
                c_hop,
                c_bg,
                c_spec,
                hs_c.astype(np.float64),
                lsm_c.astype(np.float64),
                valid_time_utc=eff_dt,
                trajectory=c_traj,
                qc_model=qc_model,
                device=eff_dev,
            )
            logger.info(
                "[%s][AI-QC] total=%d accepted=%d rejected_l13=%d rejected_ai=%d",
                spec.name,
                qc_stats.get("total", 0),
                qc_stats.get("accepted", 0),
                qc_stats.get("rejected_layer13", 0),
                qc_stats.get("rejected_ai_net", 0),
            )
        else:
            obs_prep = c_hop.prepare_observations(list(obs_list))

        valid_obs = [o for o in obs_prep if o.valid]
        if not valid_obs:
            iau_zero = None
            if compute_iau:
                iau_zero = {k: np.zeros_like(state_3d[k], dtype=np.float32) for k in ("u", "v", "w", "theta_p", "pi_p") if k in state_3d}
            res_empty = Var3DResult(
                analysis_increments={},
                initial_cost_j0=0.0,
                final_cost_j=0.0,
                cost_j_b=0.0,
                cost_j_o=0.0,
                iterations=0,
                converged=True,
            )
            ana_s = {k: v.copy() for k, v in state_3d.items()}
            ana_sf = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in surf_state.items()}
            return ana_s, ana_sf, iau_zero, res_empty

        h_xb = c_hop.evaluate_h_4d(c_traj, obs_prep) if c_traj else c_hop.evaluate_h(c_bg, obs_prep)
        y_obs = np.array([float(o.value) for o in obs_prep], dtype=np.float64)
        d_vec = np.where([o.valid for o in obs_prep], y_obs - h_xb, 0.0)
        r_inv = np.array(
            [
                (1.0 / max(1e-9, float(o.error_variance))) if o.valid else 0.0
                for o in obs_prep
            ],
            dtype=np.float64,
        )
        z_init = np.abs(d_vec) * np.sqrt(np.maximum(r_inv, 0.0))
        huber_w = np.where(z_init > huber_varqc_delta, huber_varqc_delta / np.maximum(z_init, 1e-9), 1.0)
        r_inv_eff = r_inv * huber_w
        j0_cost = float(0.5 * np.sum(r_inv_eff * d_vec * d_vec))

        innov_4d, prec_4d = splat_observations_to_4d_grid(
            obs_prep,
            d_vec,
            r_inv_eff,
            c_spec,
            normalizer.std,
            bg_state_phys=bg_66_t0,
            half_win_sec=half_win_s,
        )

        ep_0 = int(round(eff_dt.timestamp()))
        dt_slot = int(round(half_win_s))
        eps_3 = np.array([ep_0 - dt_slot, ep_0, ep_0 + dt_slot], dtype=np.int64)
        bg_norm_4d = normalizer.normalize_np(bg_66_4d, eps_3)

        with torch.inference_mode():
            bg_t = torch.from_numpy(bg_norm_4d).unsqueeze(0).to(eff_dev)
            inn_t = torch.from_numpy(innov_4d).unsqueeze(0).to(eff_dev)
            pre_t = torch.from_numpy(prec_4d).unsqueeze(0).to(eff_dev)
            sta_t = torch.from_numpy(static_in).unsqueeze(0).to(eff_dev)
            use_amp = str(eff_dev).startswith("cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                dx_norm_t = ai_model(bg_t, inn_t, pre_t, sta_t, periodic_lon=bool(c_spec.is_periodic_lon))
            dx_norm_np = dx_norm_t.squeeze(0).detach().float().cpu().numpy()

        ana_norm_66 = bg_norm_4d[1] + dx_norm_np
        ana_phys_66 = normalizer.denormalize_np(ana_norm_66, np.array([ep_0], dtype=np.int64))
        dx_66 = float(ai_da_blend) * (ana_phys_66 - bg_66_t0)

        # Map 66-ch increments onto Tempest coarse (nz, ny_c, nx_c) with surface BL blending
        z_agl_c = np.maximum(0.0, ctx_c["z_s_c"] - hs_c.astype(np.float64)[None, :, :])
        w_t = (0.70 * np.exp(-z_agl_c / 150.0)).astype(np.float32)
        w_uv = (0.70 * np.exp(-z_agl_c / 120.0)).astype(np.float32)

        dT_plev = _interp_vertical_plev_to_model(dx_66[VAR3D_SLICES["T"]], _LN_AI_PLEV, ctx_c["ln_p_c"])
        dT_c = dT_plev * (1.0 - w_t) + dx_66[VAR2D_IDX["t2m"]][None, :, :] * w_t
        dtheta_p_c = np.clip(dT_c / np.maximum(ctx_c["pi_full_c"], 0.2), -12.0, 12.0).astype(np.float32)

        du_geo_p = _interp_vertical_plev_to_model(dx_66[VAR3D_SLICES["u"]], _LN_AI_PLEV, ctx_c["ln_p_c"])
        dv_geo_p = _interp_vertical_plev_to_model(dx_66[VAR3D_SLICES["v"]], _LN_AI_PLEV, ctx_c["ln_p_c"])
        du_geo_c = du_geo_p * (1.0 - w_uv) + dx_66[VAR2D_IDX["u10"]][None, :, :] * w_uv
        dv_geo_c = dv_geo_p * (1.0 - w_uv) + dx_66[VAR2D_IDX["v10"]][None, :, :] * w_uv

        cg = ctx_c["cos_gamma"][None, :, :]
        sg = ctx_c["sin_gamma"][None, :, :]
        du_c = np.clip(du_geo_c * cg - dv_geo_c * sg, -25.0, 25.0).astype(np.float32)
        dv_c = np.clip(du_geo_c * sg + dv_geo_c * cg, -25.0, 25.0).astype(np.float32)

        dqv_p = _interp_vertical_plev_to_model(dx_66[VAR3D_SLICES["qv"]], _LN_AI_PLEV, ctx_c["ln_p_c"])
        dqv_c = (dqv_p * (1.0 - w_t) + dx_66[VAR2D_IDX["q2m"]][None, :, :] * w_t).astype(np.float32)
        dqc_c = _interp_vertical_plev_to_model(dx_66[VAR3D_SLICES["qc"]], _LN_AI_PLEV, ctx_c["ln_p_c"])
        dqr_c = _interp_vertical_plev_to_model(dx_66[VAR3D_SLICES["qr"]], _LN_AI_PLEV, ctx_c["ln_p_c"])
        dps_c = np.clip(dx_66[VAR2D_IDX["ps"]], -2500.0, 2500.0).astype(np.float32)

        # Discrete hydrostatic Exner balance consistent with Tempest compressible Euler solver
        bal_hyd = BalanceOperator(
            c_spec,
            hs_c.astype(np.float64),
            theta_sfc_ref=theta_sfc_ref,
            p_sfc_ref=p_sfc_ref,
            n_ref_hz=n_ref_hz,
            alpha_hyd=1.0,
            alpha_geo=0.0,
        )
        dpi_p_c = np.clip(bal_hyd.forward({"ps": dps_c, "theta_p": dtheta_p_c})["pi_p"], -0.004, 0.004).astype(np.float32)

        # Evaluate analysis obs fit on coarse grid for accurate Jf telemetry
        ana_c_bg = {
            "u": c_bg["u"] + du_c,
            "v": c_bg["v"] + dv_c,
            "theta_p": c_bg["theta_p"] + dtheta_p_c,
            "pi_p": c_bg["pi_p"] + dpi_p_c,
            "qv": np.clip(c_bg["qv"] + dqv_c, 1e-8, 0.04).astype(np.float32),
            "ps": np.clip(c_bg["ps"] + dps_c, 40_000.0, 109_000.0).astype(np.float32),
        }
        if "sst" in c_bg:
            ana_c_bg["sst"] = np.clip(c_bg["sst"] + dx_66[VAR2D_IDX["sst"]], 271.15, 310.0).astype(np.float32)

        h_xa = c_hop.evaluate_h(ana_c_bg, obs_prep)
        d_xa = np.where([o.valid for o in obs_prep], y_obs - h_xa, 0.0)
        j_o_final = float(0.5 * np.sum(r_inv_eff * d_xa * d_xa))
        j_b_reg = float(0.05 * np.mean(dx_norm_np * dx_norm_np) * len(valid_obs))

        # Memory-frugal separable prolongation to Tempest native grid (one variable at a time)
        ana_state = {k: v.copy() for k, v in state_3d.items()}
        inv_tau = np.float32(1.0 / max(1.0, float(iau_tau_sec)))
        iau_forcing: Optional[Dict[str, np.ndarray]] = {} if compute_iau else None

        _stagger_inc_and_apply(
            ana_state, spec, "u", _resample_3d(du_c, fj0, fj1, fwy, fi0, fi1, fwx),
            lo_bound=-150.0, hi_bound=150.0, iau_forcing=iau_forcing, inv_tau=inv_tau,
        )
        _stagger_inc_and_apply(
            ana_state, spec, "v", _resample_3d(dv_c, fj0, fj1, fwy, fi0, fi1, fwx),
            lo_bound=-150.0, hi_bound=150.0, iau_forcing=iau_forcing, inv_tau=inv_tau,
        )
        _stagger_inc_and_apply(
            ana_state, spec, "theta_p", _resample_3d(dtheta_p_c, fj0, fj1, fwy, fi0, fi1, fwx),
            lo_bound=-80.0, hi_bound=160.0, iau_forcing=iau_forcing, inv_tau=inv_tau,
        )
        _stagger_inc_and_apply(
            ana_state, spec, "pi_p", _resample_3d(dpi_p_c, fj0, fj1, fwy, fi0, fi1, fwx),
            lo_bound=-0.95, hi_bound=0.5, iau_forcing=iau_forcing, inv_tau=inv_tau,
        )
        if iau_forcing is not None and "w" in ana_state:
            iau_forcing["w"] = np.zeros_like(ana_state["w"], dtype=np.float32)

        ana_state["qv"] = np.clip(
            ana_state["qv"] + _resample_3d(dqv_c, fj0, fj1, fwy, fi0, fi1, fwx), 1e-8, 0.04
        ).astype(np.float32)
        if "qc" in ana_state and np.any(dqc_c):
            ana_state["qc"] = np.clip(
                ana_state["qc"] + _resample_3d(dqc_c, fj0, fj1, fwy, fi0, fi1, fwx), 0.0, 0.015
            ).astype(np.float32)
        if "qr" in ana_state and np.any(dqr_c):
            ana_state["qr"] = np.clip(
                ana_state["qr"] + _resample_3d(dqr_c, fj0, fj1, fwy, fi0, fi1, fwx), 0.0, 0.015
            ).astype(np.float32)

        sst_updated: Optional[np.ndarray] = None
        if "sst_bulk" in surf_state:
            dsst_f = _resample_2d(np.clip(dx_66[VAR2D_IDX["sst"]], -5.0, 5.0), fj0, fj1, fwy, fi0, fi1, fwx)
            sst_bg = np.asarray(surf_state["sst_bulk"], dtype=np.float32)
            # Only apply SST increment over ocean grid cells (lsm < 0.5)
            ocean_m = lsm_arr < 0.5
            sst_updated = np.where(ocean_m, np.clip(sst_bg + dsst_f, 271.15, 310.0), sst_bg).astype(np.float32)

        ana_surf = _apply_surface_cryosphere_and_lhn(
            spec,
            state_3d,
            ana_state,
            surf_state,
            hs,
            lsm_arr,
            sst_updated=sst_updated,
            iau_forcing=iau_forcing,
            obs_dir=obs_dir,
            radar_rain_rate_mm_h=radar_rain_rate_mm_h,
            model_rain_rate_mm_h=model_rain_rate_mm_h,
            theta_sfc_ref=theta_sfc_ref,
            p_sfc_ref=p_sfc_ref,
            n_ref_hz=n_ref_hz,
            iau_tau_sec=iau_tau_sec,
        )

        finite_ok = bool(
            np.all(np.isfinite(ana_state["theta_p"]))
            and np.all(np.isfinite(ana_state["qv"]))
            and np.all(ana_state["qv"] >= 0.0)
        )
        res = Var3DResult(
            analysis_increments={
                "u": du_c,
                "v": dv_c,
                "theta_p": dtheta_p_c,
                "pi_p": dpi_p_c,
                "qv": dqv_c,
                "ps": dps_c,
            },
            initial_cost_j0=j0_cost,
            final_cost_j=j_o_final + j_b_reg,
            cost_j_b=j_b_reg,
            cost_j_o=j_o_final,
            iterations=int(getattr(ai_model, "n_iters", 4)),
            converged=finite_ok,
        )
        logger.info(
            "[%s] AI 4D-Var done in %.2fs | Jo0=%.2f -> Jo=%.2f | obs_valid=%d | blend=%.2f | iau=%s",
            spec.name,
            time.perf_counter() - t0_da,
            j0_cost,
            j_o_final,
            len(valid_obs),
            float(ai_da_blend),
            iau_forcing is not None,
        )
        return ana_state, ana_surf, iau_forcing, res
    finally:
        del ai_model, qc_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
