"""Unrolled 4DVarNet AI 4D-Var Data Assimilation Architecture (`AI4DVarSolver`).

Implements an end-to-end differentiable variational solver unrolling K=4 preconditioned
iterations minimizing:
  J(dx) = J_b(dx | x_b, dx_b/dt, static) + J_o^{Huber}(H_4D(x_b + dx) - y)

Features:
- Exact 4D adjoint observation splatting (`splat_observations_to_4d_grid`, `splat_arrays_to_4d_grid`)
  mapping multi-source SI observations onto 3 temporal slots x 66 channels (10 levels + 6 surface),
  supporting both projected LAM (`lam_bnl_ns_de_2p5km`) and periodic spherical (`d1_global`) grids.
- Embedded Huber-VarQC observation gradient damping.
- Flow-dependent prior UNet (`FlowDependentPriorUNet`) conditioned on 4D background trajectories and
  static terrain/land-sea/latitude fields, using periodic longitudinal padding on global grids.
- ConvGRU variational gradient step with gradient checkpointing (`torch.utils.checkpoint`).
- Structural zero-observation identity gate (`prec == 0 -> dx == 0`) and portable `.pt` checkpointing.
"""

from __future__ import annotations

import datetime
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from tempest_v2.da.ai_normalizer import (
    AI_PLEV_PA,
    C_STATIC,
    C_STATE,
    CHANNEL_IS_LOG1P,
    CHANNEL_LOG_SCALES,
    N_AI_PLEV,
    VAR2D_IDX,
    VAR3D_SLICES,
)
from tempest_v2.da.var3d import VarObservation
from tempest_v2.projection import DomainSpec, KAPPA

_LN_AI_PLEV = np.log(np.array(AI_PLEV_PA, dtype=np.float64))


def _bilinear_indices_4d(
    lat: float,
    lon: float,
    spec: DomainSpec,
) -> Optional[Tuple[int, int, int, int, float, float]]:
    ny, nx = spec.ny, spec.nx
    if spec.is_projected and spec.projection is not None:
        ox, oy = spec.projection.latlon_to_xy(lat, lon)
        dx = float(spec.x_m[1] - spec.x_m[0]) if nx > 1 else spec.dx_m
        dy = float(spec.y_m[1] - spec.y_m[0]) if ny > 1 else spec.dy_m
        fx = (float(ox) - float(spec.x_m[0])) / dx
        fy = (float(oy) - float(spec.y_m[0])) / dy
        if fx < -0.5 or fx > (nx - 0.5) or fy < -0.5 or fy > (ny - 0.5):
            return None
        fx = float(np.clip(fx, 0.0, nx - 1.000001))
        fy = float(np.clip(fy, 0.0, ny - 1.000001))
        i0 = int(math.floor(fx))
        j0 = int(math.floor(fy))
        return j0, min(j0 + 1, ny - 1), i0, min(i0 + 1, nx - 1), fy - j0, fx - i0

    # Spherical equiangular grid (periodic longitude)
    lon_val = float(lon) % 360.0 if float(spec.x_m[-1]) > 180.0 else (((float(lon) + 180.0) % 360.0) - 180.0)
    dx = float(spec.x_m[1] - spec.x_m[0]) if nx > 1 else 5.625
    dy = float(spec.y_m[1] - spec.y_m[0]) if ny > 1 else 5.625
    fy = (float(lat) - float(spec.y_m[0])) / dy
    fy = float(np.clip(fy, 0.0, ny - 1.000001))
    j0 = int(math.floor(fy))
    j1 = min(j0 + 1, ny - 1)
    wy = fy - j0

    fx = (lon_val - float(spec.x_m[0])) / dx
    if spec.is_periodic_lon:
        fx = fx % float(nx)
        i0 = int(math.floor(fx)) % nx
        i1 = (i0 + 1) % nx
        wx = fx - math.floor(fx)
    else:
        if fx < -0.5 or fx > (nx - 0.5):
            return None
        fx = float(np.clip(fx, 0.0, nx - 1.000001))
        i0 = int(math.floor(fx))
        i1 = min(i0 + 1, nx - 1)
        wx = fx - i0
    return j0, j1, i0, i1, wy, wx


def _temporal_weights(t_off_sec: float, half_win_sec: float) -> Tuple[Tuple[int, float], ...]:
    tau = float(np.clip(float(t_off_sec) / max(float(half_win_sec), 1.0), -1.0, 1.0))
    if tau <= 0.0:
        w0 = -tau
        return ((0, w0), (1, 1.0 - w0))
    w2 = tau
    return ((1, 1.0 - w2), (2, w2))


def _vertical_plev_weights(pressure_pa: Optional[float]) -> Tuple[Tuple[int, float], ...]:
    if pressure_pa is None or pressure_pa <= 0.0:
        return ((0, 1.0),)
    ln_p = math.log(max(float(pressure_pa), 1000.0))
    # _LN_AI_PLEV is descending: 1000 hPa (idx 0) -> 100 hPa (idx 9)
    pos = float(np.interp(-ln_p, -_LN_AI_PLEV, np.arange(N_AI_PLEV, dtype=np.float64)))
    pos = float(np.clip(pos, 0.0, N_AI_PLEV - 1.000001))
    k0 = int(math.floor(pos))
    k1 = min(k0 + 1, N_AI_PLEV - 1)
    wk = pos - k0
    if k0 == k1 or wk < 1e-6:
        return ((k0, 1.0),)
    return ((k0, 1.0 - wk), (k1, wk))


def splat_observations_to_4d_grid(
    observations: Sequence[VarObservation],
    innovations: np.ndarray,
    r_inv_eff: np.ndarray,
    spec: DomainSpec,
    channel_std: np.ndarray,
    *,
    bg_state_phys: Optional[np.ndarray] = None,
    half_win_sec: float = 10_800.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Splat variable-length `VarObservation` innovations onto `(3, 66, H, W)` normalized `innov` & `prec` tensors."""
    ny, nx = spec.ny, spec.nx
    innov_grid = np.zeros((3, C_STATE, ny, nx), dtype=np.float32)
    prec_grid = np.zeros((3, C_STATE, ny, nx), dtype=np.float32)
    std_arr = np.asarray(channel_std, dtype=np.float64)

    for idx, obs in enumerate(observations):
        if not obs.valid:
            continue
        ri = float(r_inv_eff[idx])
        d_val = float(innovations[idx])
        if not (math.isfinite(ri) and ri > 0.0 and math.isfinite(d_val)):
            continue
        b_idx = _bilinear_indices_4d(obs.lat, obs.lon, spec)
        if b_idx is None:
            continue
        j0, j1, i0, i1, wy, wx = b_idx
        h_wts = (
            (j0, i0, (1.0 - wy) * (1.0 - wx)),
            (j0, i1, (1.0 - wy) * wx),
            (j1, i0, wy * (1.0 - wx)),
            (j1, i1, wy * wx),
        )
        t_wts = _temporal_weights(obs.time_offset_sec, half_win_sec)
        vt = obs.var_type

        if vt == "ztd":
            # Distribute GNSS ZTD onto ps (hydrostatic) and lower-tropospheric qv (1000..400 hPa)
            zhd_dps = float(obs.meta.get("zhd_dps", 2.2768e-5))
            if zhd_dps > 0.0:
                c_ps = VAR2D_IDX["ps"]
                j_ps = 1.0 / max(std_arr[c_ps], 1.0)
                # Partition ~55% signal to wet column moisture, ~45% to ps if wet sensitivity available
                has_zwd = "zwd_dqv" in obs.meta
                w_ps = 0.35 if has_zwd else 1.0
                d_ps = (w_ps * d_val / zhd_dps) * j_ps
                ri_ps = (ri * (zhd_dps ** 2)) / max(j_ps * j_ps, 1e-12)
                for t_i, wt in t_wts:
                    for j, i, wh in h_wts:
                        w_tot = wt * wh
                        innov_grid[t_i, c_ps, j, i] += np.float32(w_tot * ri_ps * d_ps)
                        prec_grid[t_i, c_ps, j, i] += np.float32(w_tot * ri_ps)
                if has_zwd:
                    # Column-mean wet refractivity sensitivity across lowest 6 pressure levels (1000..500 hPa)
                    k_wet = (0, 1, 2, 3, 4, 5)
                    dqv_sens = 2.0  # ~2 m per 1 kg/kg column-mean qv proxy
                    for k_l in k_wet:
                        c_q = VAR3D_SLICES["qv"].start + k_l
                        q_bg = float(bg_state_phys[c_q, j0, i0]) if bg_state_phys is not None else 5.0e-3
                        j_q = 1.0 / max((CHANNEL_LOG_SCALES[c_q] + max(q_bg, 0.0)) * std_arr[c_q], 1e-6)
                        d_q = ((0.65 / len(k_wet)) * d_val / dqv_sens) * j_q
                        ri_q = (ri * (dqv_sens ** 2)) / max(j_q * j_q, 1e-12)
                        for t_i, wt in t_wts:
                            for j, i, wh in h_wts:
                                w_tot = wt * wh
                                innov_grid[t_i, c_q, j, i] += np.float32(w_tot * ri_q * d_q)
                                prec_grid[t_i, c_q, j, i] += np.float32(w_tot * ri_q)
            continue

        # Map observation variable type to state channel(s) and SI->physical temperature conversion
        ch_wts: List[Tuple[int, float, float]] = []  # (channel_idx, vert_wt, phys_scale)
        is_upper = obs.pressure_pa is not None and obs.pressure_pa > 0.0
        if vt == "ps":
            ch_wts.append((VAR2D_IDX["ps"], 1.0, 1.0))
        elif vt == "t2m":
            ch_wts.append((VAR2D_IDX["t2m"], 1.0, 1.0))
        elif vt in ("qv2m", "td2m"):
            ch_wts.append((VAR2D_IDX["q2m"], 1.0, 1.0))
        elif vt == "sst":
            ch_wts.append((VAR2D_IDX["sst"], 1.0, 1.0))
        elif vt in ("u_geo", "u") and not is_upper:
            ch_wts.append((VAR2D_IDX["u10"], 1.0, 1.0))
        elif vt in ("v_geo", "v") and not is_upper:
            ch_wts.append((VAR2D_IDX["v10"], 1.0, 1.0))
        elif vt in ("T_ua", "theta_p", "theta"):
            p_eff = obs.pressure_pa if is_upper else 100_000.0
            scale_t = ((float(p_eff) / 100_000.0) ** KAPPA) if vt in ("theta_p", "theta") else 1.0
            for k_l, wk in _vertical_plev_weights(p_eff):
                ch_wts.append((VAR3D_SLICES["T"].start + k_l, wk, scale_t))
        elif vt in ("u_geo", "u") and is_upper:
            for k_l, wk in _vertical_plev_weights(obs.pressure_pa):
                ch_wts.append((VAR3D_SLICES["u"].start + k_l, wk, 1.0))
        elif vt in ("v_geo", "v") and is_upper:
            for k_l, wk in _vertical_plev_weights(obs.pressure_pa):
                ch_wts.append((VAR3D_SLICES["v"].start + k_l, wk, 1.0))
        elif vt == "qv":
            p_eff = obs.pressure_pa if is_upper else 100_000.0
            for k_l, wk in _vertical_plev_weights(p_eff):
                ch_wts.append((VAR3D_SLICES["qv"].start + k_l, wk, 1.0))

        for c_idx, wk, p_scale in ch_wts:
            d_phys = d_val * p_scale
            ri_phys = ri / max(p_scale * p_scale, 1e-12)
            if CHANNEL_IS_LOG1P[c_idx]:
                q_bg = float(bg_state_phys[c_idx, j0, i0]) if bg_state_phys is not None else 4.0e-3
                jac = 1.0 / max((CHANNEL_LOG_SCALES[c_idx] + max(q_bg, 0.0)) * std_arr[c_idx], 1e-8)
            else:
                jac = 1.0 / max(std_arr[c_idx], 1e-8)
            d_norm = float(np.clip(d_phys * jac, -12.0, 12.0))
            ri_norm = float(np.clip(ri_phys / max(jac * jac, 1e-12), 0.0, 100.0))

            for t_i, wt in t_wts:
                for j, i, wh in h_wts:
                    w_tot = wt * wk * wh
                    if w_tot > 0.0:
                        innov_grid[t_i, c_idx, j, i] += np.float32(w_tot * ri_norm * d_norm)
                        prec_grid[t_i, c_idx, j, i] += np.float32(w_tot * ri_norm)

    return innov_grid, prec_grid


def splat_arrays_to_4d_grid(
    lats: np.ndarray,
    lons: np.ndarray,
    pressures_pa: np.ndarray,
    t_offs_sec: np.ndarray,
    var_types: Sequence[str],
    innovations: np.ndarray,
    r_inv_eff: np.ndarray,
    spec: DomainSpec,
    channel_std: np.ndarray,
    bg_state_phys: Optional[np.ndarray] = None,
    *,
    half_win_sec: float = 21_600.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast array-backed observation splatting for training/evaluation batches."""
    obs_seq = [
        VarObservation(
            station_id=f"o_{k}",
            var_type=str(var_types[k]),
            lat=float(lats[k]),
            lon=float(lons[k]),
            pressure_pa=float(pressures_pa[k]) if math.isfinite(float(pressures_pa[k])) and pressures_pa[k] > 0 else None,
            value=0.0,
            error_variance=1.0,
            time_offset_sec=float(t_offs_sec[k]),
            valid=True,
        )
        for k in range(len(var_types))
    ]
    return splat_observations_to_4d_grid(
        obs_seq,
        innovations,
        r_inv_eff,
        spec,
        channel_std,
        bg_state_phys=bg_state_phys,
        half_win_sec=half_win_sec,
    )


def build_ai_4dvar_model(
    *,
    state_channels: int = C_STATE,
    static_channels: int = C_STATIC,
    base_ch: int = 64,
    n_iters: int = 4,
    huber_delta: float = 3.0,
    is_periodic_lon: bool = False,
    grad_checkpoint: bool = True,
):
    """Construct unrolled 4DVarNet `AI4DVarSolver` lazily importing PyTorch."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as _ckpt

    class _PadConv2d(nn.Module):
        def __init__(
            self,
            in_ch: int,
            out_ch: int,
            kernel_size: int = 3,
            periodic_lon: bool = False,
            bias: bool = True,
        ):
            super().__init__()
            self.pad = kernel_size // 2
            self.periodic_lon = bool(periodic_lon)
            self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=0, bias=bias)

        def forward(self, x: torch.Tensor, periodic_lon: Optional[bool] = None) -> torch.Tensor:
            if self.pad == 0:
                return self.conv(x)
            p = self.pad
            use_per = self.periodic_lon if periodic_lon is None else bool(periodic_lon)
            if use_per:
                x = F.pad(x, (p, p, 0, 0), mode="circular")
                x = F.pad(x, (0, 0, p, p), mode="replicate")
            else:
                x = F.pad(x, (p, p, p, p), mode="replicate")
            return self.conv(x)

    class _ConvNeXtSEBlock(nn.Module):
        def __init__(self, dim: int, periodic_lon: bool):
            super().__init__()
            self.conv1 = _PadConv2d(dim, dim, 3, periodic_lon=periodic_lon)
            n_grp = math.gcd(8, dim) or 1
            self.norm = nn.GroupNorm(n_grp, dim)
            self.pw1 = nn.Conv2d(dim, dim * 2, 1)
            self.act = nn.GELU()
            self.pw2 = nn.Conv2d(dim * 2, dim, 1)
            se_hid = max(8, dim // 4)
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(dim, se_hid, 1),
                nn.SiLU(),
                nn.Conv2d(se_hid, dim, 1),
                nn.Sigmoid(),
            )
            self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), 0.2))

        def forward(self, x: torch.Tensor, periodic_lon: Optional[bool] = None) -> torch.Tensor:
            h = self.conv1(x, periodic_lon=periodic_lon)
            h = self.norm(h)
            h = self.pw2(self.act(self.pw1(h)))
            h = h * self.se(h)
            return x + self.gamma * h

    def _run_blocks(blocks: nn.ModuleList, x: torch.Tensor, periodic_lon: Optional[bool]) -> torch.Tensor:
        for blk in blocks:
            x = blk(x, periodic_lon=periodic_lon)
        return x

    class FlowDependentPriorUNet(nn.Module):
        """3-scale flow-dependent background error covariance / prior operator Phi(dx; x_b, dx_b/dt, static)."""

        def __init__(self, state_ch: int, cond_ch: int, base: int, periodic_lon: bool):
            super().__init__()
            in_tot = state_ch + cond_ch
            c1, c2, c3 = base, (base * 3) // 2, base * 2

            self.stem = _PadConv2d(in_tot, c1, 3, periodic_lon=periodic_lon)
            self.enc1 = nn.ModuleList([_ConvNeXtSEBlock(c1, periodic_lon), _ConvNeXtSEBlock(c1, periodic_lon)])

            self.down1 = nn.Conv2d(c1, c2, 2, stride=2)
            self.enc2 = nn.ModuleList([_ConvNeXtSEBlock(c2, periodic_lon), _ConvNeXtSEBlock(c2, periodic_lon)])

            self.down2 = nn.Conv2d(c2, c3, 2, stride=2)
            self.bot = nn.ModuleList([_ConvNeXtSEBlock(c3, periodic_lon), _ConvNeXtSEBlock(c3, periodic_lon)])

            self.up2 = nn.Conv2d(c3 + c2, c2, 1)
            self.dec2 = nn.ModuleList([_ConvNeXtSEBlock(c2, periodic_lon), _ConvNeXtSEBlock(c2, periodic_lon)])

            self.up1 = nn.Conv2d(c2 + c1, c1, 1)
            self.dec1 = nn.ModuleList([_ConvNeXtSEBlock(c1, periodic_lon), _ConvNeXtSEBlock(c1, periodic_lon)])
            self.head = _PadConv2d(c1, state_ch, 3, periodic_lon=periodic_lon)

        def forward(
            self,
            dx: torch.Tensor,
            cond: torch.Tensor,
            periodic_lon: Optional[bool] = None,
        ) -> torch.Tensor:
            h1 = _run_blocks(self.enc1, self.stem(torch.cat([dx, cond], dim=1), periodic_lon=periodic_lon), periodic_lon)
            h2 = _run_blocks(self.enc2, self.down1(h1), periodic_lon)
            hb = _run_blocks(self.bot, self.down2(h2), periodic_lon)

            u2 = F.interpolate(hb, size=h2.shape[-2:], mode="bilinear", align_corners=False)
            d2 = _run_blocks(self.dec2, self.up2(torch.cat([u2, h2], dim=1)), periodic_lon)

            u1 = F.interpolate(d2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
            d1 = _run_blocks(self.dec1, self.up1(torch.cat([u1, h1], dim=1)), periodic_lon)
            return self.head(d1, periodic_lon=periodic_lon)

    class _ConvGRUGradStep(nn.Module):
        def __init__(self, state_ch: int, static_ch: int, hid_ch: int, periodic_lon: bool):
            super().__init__()
            in_ch = state_ch * 3 + static_ch  # g_o_agg + g_b + obs_density + static
            self.in_proj = _PadConv2d(in_ch, hid_ch, 3, periodic_lon=periodic_lon)
            self.conv_zr = _PadConv2d(hid_ch * 2, hid_ch * 2, 3, periodic_lon=periodic_lon)
            self.conv_h = _PadConv2d(hid_ch * 2, hid_ch, 3, periodic_lon=periodic_lon)
            self.step_out = _PadConv2d(hid_ch, state_ch, 3, periodic_lon=periodic_lon)

        def forward(
            self,
            g_o: torch.Tensor,
            g_b: torch.Tensor,
            obs_dens: torch.Tensor,
            static: torch.Tensor,
            h_prev: torch.Tensor,
            periodic_lon: Optional[bool] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            x_in = F.gelu(self.in_proj(torch.cat([g_o, g_b, obs_dens, static], dim=1), periodic_lon=periodic_lon))
            z, r = torch.chunk(
                torch.sigmoid(self.conv_zr(torch.cat([x_in, h_prev], dim=1), periodic_lon=periodic_lon)),
                2,
                dim=1,
            )
            h_tilde = torch.tanh(self.conv_h(torch.cat([x_in, r * h_prev], dim=1), periodic_lon=periodic_lon))
            h_new = (1.0 - z) * h_prev + z * h_tilde
            delta = self.step_out(h_new, periodic_lon=periodic_lon)
            return delta, h_new

    class AI4DVarSolver(nn.Module):
        """End-to-end differentiable Unrolled 4DVarNet solver for Tempest-NWP opt-in DA."""

        def __init__(self):
            super().__init__()
            self.state_channels = int(state_channels)
            self.static_channels = int(static_channels)
            self.base_ch = int(base_ch)
            self.n_iters = int(n_iters)
            self.huber_delta = float(huber_delta)
            self.is_periodic_lon = bool(is_periodic_lon)
            self.grad_checkpoint = bool(grad_checkpoint)

            # Conditioning: bg_t0, bg_dt_prev, bg_dt_next, static -> 3*C_STATE + C_STATIC
            cond_ch = self.state_channels * 3 + self.static_channels
            self.prior_unet = FlowDependentPriorUNet(
                self.state_channels, cond_ch, self.base_ch, self.is_periodic_lon
            )
            # 4D temporal observation projection across (t=-1, t=0, t=+1) -> t=0 gradient & density
            self.obs_time_mix = nn.Conv2d(self.state_channels * 3, self.state_channels, 1, groups=1)
            self.dens_time_mix = nn.Conv2d(self.state_channels * 3, self.state_channels, 1, groups=1)
            self.grad_step = _ConvGRUGradStep(
                self.state_channels, self.static_channels, self.base_ch, self.is_periodic_lon
            )
            self.raw_step_scale = nn.Parameter(torch.full((self.n_iters,), -0.5))

        def _one_iter(
            self,
            dx: torch.Tensor,
            h_state: torch.Tensor,
            cond: torch.Tensor,
            innov_4d: torch.Tensor,
            prec_4d: torch.Tensor,
            obs_dens: torch.Tensor,
            static: torch.Tensor,
            step_idx: int,
            periodic_lon: Optional[bool] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            # 1. Observation-space Huber-VarQC variational gradient across 3 time slots
            dx_3 = dx.unsqueeze(1).expand(-1, 3, -1, -1, -1)
            res = prec_4d * dx_3 - innov_4d
            hd = self.huber_delta
            g_o_4d = res / torch.sqrt(1.0 + (res / hd) ** 2)
            b_sz, t_w, c_s, h_dim, w_dim = g_o_4d.shape
            g_o_agg = self.obs_time_mix(g_o_4d.reshape(b_sz, t_w * c_s, h_dim, w_dim))

            # 2. Flow-dependent 4D prior gradient g_b = dx - Phi_theta(dx; x_b, dx_b/dt, static)
            g_b = dx - self.prior_unet(dx, cond, periodic_lon=periodic_lon)

            # 3. Preconditioned ConvGRU gradient step
            delta, h_new = self.grad_step(g_o_agg, g_b, obs_dens, static, h_state, periodic_lon=periodic_lon)
            alpha = F.softplus(self.raw_step_scale[step_idx])
            dx_new = torch.clamp(dx + alpha * delta, -8.0, 8.0)
            return dx_new, h_new

        def forward(
            self,
            bg_norm_4d: torch.Tensor,   # (B, 3, C_STATE, H, W) normalized [t_prev, t0, t_next]
            innov_4d: torch.Tensor,     # (B, 3, C_STATE, H, W)
            prec_4d: torch.Tensor,      # (B, 3, C_STATE, H, W)
            static: torch.Tensor,       # (B, C_STATIC, H, W)
            periodic_lon: Optional[bool] = None,
        ) -> torch.Tensor:
            b_sz, t_w, c_s, h_dim, w_dim = bg_norm_4d.shape
            bg_t0 = bg_norm_4d[:, 1]
            dt_prev = bg_norm_4d[:, 0] - bg_t0
            dt_next = bg_norm_4d[:, 2] - bg_t0
            cond = torch.cat([bg_t0, dt_prev, dt_next, static], dim=1)

            obs_dens = self.dens_time_mix(torch.log1p(torch.clamp(prec_4d, min=0.0)).reshape(b_sz, t_w * c_s, h_dim, w_dim))

            dx = torch.zeros_like(bg_t0)
            h_state = torch.zeros(b_sz, self.base_ch, h_dim, w_dim, device=bg_t0.device, dtype=bg_t0.dtype)
            use_per = self.is_periodic_lon if periodic_lon is None else bool(periodic_lon)

            use_ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
            for k in range(self.n_iters):
                if use_ckpt:
                    dx, h_state = _ckpt(
                        self._one_iter,
                        dx,
                        h_state,
                        cond,
                        innov_4d,
                        prec_4d,
                        obs_dens,
                        static,
                        k,
                        use_per,
                        use_reentrant=False,
                    )
                else:
                    dx, h_state = self._one_iter(dx, h_state, cond, innov_4d, prec_4d, obs_dens, static, k, use_per)

            # Structural zero-observation identity gate: zero observations -> exact zero increment
            has_obs = (prec_4d.sum(dim=(1, 2, 3, 4), keepdim=False) > 0.0).to(dx.dtype).view(b_sz, 1, 1, 1)
            return dx * has_obs

    return AI4DVarSolver()


def save_ai_da_checkpoint(
    path: Path | str,
    *,
    domain_family: str,
    model,
    normalizer_dict: Dict[str, Any],
    ai_qc_model=None,
    split_metadata: Optional[Dict[str, Any]] = None,
    train_metrics: Optional[Dict[str, Any]] = None,
    val_metrics: Optional[Dict[str, Any]] = None,
    git_commit: str = "unknown",
) -> Path:
    """Save portable bundled `.pt` checkpoint containing EMA 4D-Var weights, AI-QC weights, and Train normalizer."""
    import torch

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "format": "tempest_ai_4dvar_v1",
        "domain_family": str(domain_family),
        "saved_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": str(git_commit),
        "model_config": {
            "state_channels": int(model.state_channels),
            "static_channels": int(model.static_channels),
            "base_ch": int(model.base_ch),
            "n_iters": int(model.n_iters),
            "huber_delta": float(model.huber_delta),
            "is_periodic_lon": bool(model.is_periodic_lon),
            "grad_checkpoint": False,
        },
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "normalizer_dict": normalizer_dict,
        "split_metadata": split_metadata or {},
        "train_metrics": train_metrics or {},
        "val_metrics": val_metrics or {},
    }
    if ai_qc_model is not None:
        payload["ai_qc_config"] = {
            "in_features": int(ai_qc_model.in_dim),
            "hidden_dim": int(ai_qc_model.hid_dim),
            "n_blocks": int(ai_qc_model.num_blocks),
            "dropout": float(ai_qc_model.p_drop),
        }
        payload["ai_qc_state_dict"] = {k: v.detach().cpu() for k, v in ai_qc_model.state_dict().items()}

    torch.save(payload, p)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    p.with_suffix(".sha256").write_text(f"{sha}  {p.name}\n", encoding="utf-8")
    return p


def load_ai_da_checkpoint(
    path: Path | str,
    device: str = "cpu",
):
    """Load portable `.pt` AI 4D-Var checkpoint -> `(model, normalizer, ai_qc_model_or_None, ckpt_meta)`."""
    import torch
    from tempest_v2.da.ai_normalizer import PerLevelSINormalizer
    from tempest_v2.da.ai_qc import build_ai_qc_model

    p = Path(path)
    ckpt = torch.load(p, map_location=device, weights_only=False)
    mcfg = dict(ckpt["model_config"])
    mcfg["grad_checkpoint"] = False
    model = build_ai_4dvar_model(**mcfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    normalizer = PerLevelSINormalizer.from_dict(ckpt["normalizer_dict"])

    qc_model = None
    if "ai_qc_config" in ckpt and "ai_qc_state_dict" in ckpt:
        qc_model = build_ai_qc_model(**ckpt["ai_qc_config"])
        qc_model.load_state_dict(ckpt["ai_qc_state_dict"])
        qc_model.to(device)
        qc_model.eval()

    return model, normalizer, qc_model, ckpt
