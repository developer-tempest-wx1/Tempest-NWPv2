"""Unit and GPU physics tests for Spoor A: canopy dew reservoir, fog deposition, Shuell MSLP, and visibility calibration."""

from __future__ import annotations

import numpy as np
import pytest

from tempest_v2.cuda_bridge import NonHydrostaticGPUSolver, cuda_vram_info
from tempest_v2.diagnostics import compute_synoptic_convective_2d
from tempest_v2.projection import (
    CP_D,
    GRAVITY_M_S2,
    KAPPA,
    P0_PA,
    R_D,
    LCCProjection,
    VerticalGrid,
    _make_lcc_domain,
)
from tempest_v2.verification import compute_mslp_pa, compute_surface_pressure_pa


def _require_cuda() -> None:
    try:
        free_b, _ = cuda_vram_info()
    except Exception as exc:
        pytest.skip(f"CUDA unavailable: {exc}")
    if free_b < 256 * 1024 * 1024:
        pytest.skip(f"Insufficient CUDA VRAM ({free_b} B)")


def _qsat_water(t_k: np.ndarray | float, p_pa: np.ndarray | float) -> np.ndarray | float:
    t = np.clip(t_k, 173.15, 373.15)
    es = 611.21 * np.exp(17.502 * (t - 273.15) / (t - 32.19))
    p = np.maximum(p_pa, 100.0)
    ec = np.minimum(es, 0.90 * p)
    return (0.62198 * ec) / np.maximum(p - 0.37802 * ec, 100.0)


def test_gpu_canopy_dew_reservoir_accumulates_and_reevaporates() -> None:
    """Verify nocturnal dew accumulates into canopy_water and re-evaporates at morning sun with boosted LHF/q2m."""
    _require_cuda()
    vgrid = VerticalGrid(nz=48, z_top_m=20_000.0, stretch_power=1.5)
    ny, nx = 2, 4
    hs = np.zeros((ny, nx), dtype=np.float64)

    # Phase 1: Clear winter night (dew deposition onto cold skin from moist k=0)
    solver = NonHydrostaticGPUSolver(
        vgrid,
        dx_m=2500.0,
        dy_m=2500.0,
        hs_m=hs,
        has_moist=True,
        has_physics=True,
        theta_sfc_k=275.0,
        p_sfc_pa=102_500.0,
        n_ref_s=0.011,
    )
    try:
        sstatic = solver.default_surface_static(
            lat_deg=51.0, lon_deg=4.5, lsm=1.0, soil_type=9.0, albedo_base=0.18, z0m_base=0.25, veg_frac=0.70
        )
        solver.set_surface_static(sstatic)
        solver.set_physics_config(
            enable_microphysics=0,
            enable_pbl=0,
            enable_radiation=1,
            enable_surface=1,
            rad_interval_s=300.0,
            julian_day=327.0,
            utc_seconds=0.0,
            cy46_physics=1,
        )
        st = solver.empty_state()
        st["u"][:] = 2.0
        _, z_s, _ = vgrid.heights_3d(hs)
        ref = VerticalGrid.reference_state(z_s, theta_sfc_k=275.0, p_sfc_pa=102_500.0, brunt_vaisala_hz=0.011)
        st["qv"][:] = 0.98 * _qsat_water(ref["t_bar"], ref["p_bar"])
        solver.upload_state(st)

        sf0 = solver.empty_surface_state()
        sf0["t_skin"].fill(270.0)
        sf0["soil_t"][:].fill(274.0)
        sf0["soil_m"][:].fill(0.28)
        sf0["canopy_water"].fill(0.0)
        solver.upload_surface(sf0)

        solver.step_physics(dt_s=60.0, n_steps=30)
        sf_night = solver.download_surface()
        assert np.all(np.isfinite(sf_night["canopy_water"]))
        assert float(sf_night["lhf"].mean()) < -1.0, f"Expected dew condensation lhf < -1, got {sf_night['lhf'].mean():.2f}"
        assert float(sf_night["canopy_water"].mean()) > 1.0e-4, (
            f"Expected nocturnal dew accumulation > 1e-4 kg/m^2, got {sf_night['canopy_water'].mean():.6f}"
        )
    finally:
        solver.close()

    # Phase 2: Morning sun re-evaporation comparison (pre-wetted canopy vs dry canopy)
    def _run_morning(init_canopy: float) -> dict[str, np.ndarray]:
        slv = NonHydrostaticGPUSolver(
            vgrid,
            dx_m=2500.0,
            dy_m=2500.0,
            hs_m=hs,
            has_moist=True,
            has_physics=True,
            theta_sfc_k=273.5,
            p_sfc_pa=102_500.0,
            n_ref_s=0.011,
        )
        try:
            slv.set_surface_static(
                slv.default_surface_static(
                    lat_deg=51.0, lon_deg=4.5, lsm=1.0, soil_type=9.0, albedo_base=0.18, z0m_base=0.25, veg_frac=0.70
                )
            )
            slv.set_physics_config(
                enable_microphysics=0,
                enable_pbl=0,
                enable_radiation=1,
                enable_surface=1,
                rad_interval_s=300.0,
                julian_day=327.0,
                utc_seconds=11.5 * 3600.0,
                cy46_physics=1,
            )
            st_m = slv.empty_state()
            st_m["u"][:] = 3.0
            _, z_m, _ = vgrid.heights_3d(hs)
            ref_m = VerticalGrid.reference_state(z_m, theta_sfc_k=273.5, p_sfc_pa=102_500.0, brunt_vaisala_hz=0.011)
            st_m["qv"][:] = 0.65 * _qsat_water(ref_m["t_bar"], ref_m["p_bar"])
            slv.upload_state(st_m)

            sf_m = slv.empty_surface_state()
            sf_m["t_skin"].fill(276.0)
            sf_m["soil_t"][:].fill(273.8)
            sf_m["soil_m"][:].fill(0.28)
            sf_m["canopy_water"].fill(init_canopy)
            slv.upload_surface(sf_m)
            slv.step_physics(dt_s=60.0, n_steps=15)
            return slv.download_surface()
        finally:
            slv.close()

    sf_wet = _run_morning(0.15)
    sf_dry = _run_morning(0.0)
    assert np.all(np.isfinite(sf_wet["canopy_water"]))
    assert float(sf_wet["canopy_water"].mean()) < 0.15, "Canopy dew reservoir should deplete during daytime evaporation"
    assert float(sf_wet["lhf"].mean()) > float(sf_dry["lhf"].mean()) + 5.0
    assert float(sf_wet["q2m"].mean()) > float(sf_dry["q2m"].mean()) + 1.0e-4


def test_gpu_fog_vegetative_deposition_drains_k0_qc() -> None:
    """Verify lowest-level fog droplet deposition drains k=0 qc faster over land than sea and conserves water mass."""
    _require_cuda()
    vgrid = VerticalGrid(nz=65, z_top_m=22_000.0, stretch_power=2.0)
    ny, nx = 2, 4
    hs = np.zeros((ny, nx), dtype=np.float64)
    _, z_s, _ = vgrid.heights_3d(hs)
    z_w, _, _ = vgrid.heights_3d(hs)
    dz = np.diff(z_w, axis=0)

    solver = NonHydrostaticGPUSolver(
        vgrid,
        dx_m=2500.0,
        dy_m=2500.0,
        hs_m=hs,
        has_moist=True,
        has_physics=True,
        theta_sfc_k=276.0,
        p_sfc_pa=102_000.0,
        n_ref_s=0.011,
    )
    try:
        lsm_arr = np.zeros((ny, nx), dtype=np.float32)
        lsm_arr[:, :2] = 1.0  # Left half land, right half sea
        z0_arr = np.where(lsm_arr >= 0.5, 0.35, 1.0e-4).astype(np.float32)
        sstatic = solver.default_surface_static(lat_deg=52.1, lon_deg=5.2, lsm=lsm_arr, z0m_base=z0_arr)
        solver.set_surface_static(sstatic)
        solver.set_physics_config(
            enable_microphysics=1,
            enable_pbl=0,
            enable_radiation=0,
            enable_surface=0,
            cy46_physics=1,
        )
        ref = VerticalGrid.reference_state(z_s, theta_sfc_k=276.0, p_sfc_pa=102_000.0, brunt_vaisala_hz=0.011)
        st = solver.empty_state()
        st["qv"][:] = _qsat_water(ref["t_bar"], ref["p_bar"])
        st["qc"][0, :, :] = 1.5e-4
        solver.upload_state(st)

        sf = solver.empty_surface_state()
        sf["ustar"].fill(0.15)
        solver.upload_surface(sf)

        col_w0 = np.sum(ref["rho_bar"] * (st["qv"] + st["qc"]) * dz, axis=0)
        solver.step_physics(dt_s=60.0, n_steps=20)
        st_end = solver.download_state()
        sf_end = solver.download_surface()

        qc0_land = float(st_end["qc"][0, :, :2].mean())
        qc0_sea = float(st_end["qc"][0, :, 2:].mean())
        rain_land = float(sf_end["rain_acc"][:, :2].mean())
        rain_sea = float(sf_end["rain_acc"][:, 2:].mean())
        assert qc0_land < qc0_sea * 0.75, f"Expected land deposition qc0 ({qc0_land:.3e}) < 0.75 * sea ({qc0_sea:.3e})"
        assert rain_land > rain_sea * 1.15 and rain_land > rain_sea + 1.0e-4, (
            f"Expected land fog deposition ({rain_land:.6f}) > 1.15 * sea ({rain_sea:.6f})"
        )

        col_w1 = (
            np.sum(
                ref["rho_bar"]
                * (st_end["qv"] + st_end["qc"] + st_end["qr"] + st_end["qi"] + st_end["qs"] + st_end["qg"])
                * dz,
                axis=0,
            )
            + sf_end["rain_acc"]
            + sf_end["snow_acc"]
            + sf_end["graupel_acc"]
        )
        assert float(np.max(np.abs(col_w1 - col_w0))) < 5.0e-3
    finally:
        solver.close()


def test_shuell_mslp_eliminates_cold_inversion_hill_spike() -> None:
    """Verify WMO/IFS Shuell MSLP removes nocturnal inversion spike over 400 m hills and matches ps at hs=0."""
    ny, nx = 4, 4
    vgrid = VerticalGrid(nz=65, z_top_m=22_000.0, stretch_power=1.35, terrain_decay_power=2.5)
    spec = _make_lcc_domain("shuell_mslp_test", ny=ny, nx=nx, dx_m=2500.0, projection=LCCProjection(), vertical=vgrid)

    mslp_true_pa = 102_500.0
    t_msl_k = 280.0
    gamma = 0.0065
    qv_const = 0.004

    def _build_state(hs_val: float, inv_k: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        hs = np.full((ny, nx), hs_val, dtype=np.float64)
        _, z_s, _ = vgrid.heights_3d(hs)
        z_agl = z_s - hs[None, :, :]
        # Free-troposphere temperature and surface-inversion anomaly below ~100 m AGL
        tv_free = (t_msl_k - gamma * z_s) * (1.0 + 0.608 * qv_const)
        tv_prof = tv_free - inv_k * np.exp(-z_agl / 40.0)
        # Hydrostatic surface pressure at hs for free-atmosphere column from z_ref (~180 m) downward
        exponent = GRAVITY_M_S2 / (R_D * gamma)
        p_sfc_true = mslp_true_pa * ((t_msl_k - gamma * hs_val) / t_msl_k) ** exponent
        p_prof = np.empty_like(z_s)
        p_prof[0] = p_sfc_true * np.exp(-GRAVITY_M_S2 * z_agl[0] / (R_D * 0.5 * (tv_prof[0] + tv_prof[0])))
        for k in range(1, vgrid.nz):
            dz_mid = z_s[k] - z_s[k - 1]
            p_prof[k] = p_prof[k - 1] * np.exp(-GRAVITY_M_S2 * dz_mid / (R_D * 0.5 * (tv_prof[k] + tv_prof[k - 1])))

        t_prof = tv_prof / (1.0 + 0.608 * qv_const)
        pi_tot = np.power(p_prof / P0_PA, KAPPA)
        th_tot = t_prof / pi_tot
        ref = VerticalGrid.reference_state(z_s, theta_sfc_k=288.15, p_sfc_pa=101_325.0, brunt_vaisala_hz=0.01)
        state = {
            "theta_p": (th_tot - ref["theta_bar"]).astype(np.float32),
            "pi_p": (pi_tot - ref["pi_bar"]).astype(np.float32),
            "qv": np.full_like(z_s, qv_const, dtype=np.float32),
        }
        return hs, state

    hs_sea, st_sea = _build_state(0.0, 0.0)
    mslp_sea = float(compute_mslp_pa(spec, hs_sea, st_sea).mean())
    ps_sea = float(compute_surface_pressure_pa(spec, hs_sea, st_sea).mean())
    assert abs(mslp_sea - ps_sea) < 1.0
    assert abs(mslp_sea - mslp_true_pa) < 5.0

    hs_hill, st_hill = _build_state(400.0, 6.0)
    mslp_hill = float(compute_mslp_pa(spec, hs_hill, st_hill).mean())
    assert abs(mslp_hill - mslp_true_pa) < 40.0, f"Hill MSLP bias too large under 6K inversion: {(mslp_hill - mslp_true_pa)/100:+.2f} hPa"


def test_visibility_no_97pct_mist_false_alarm() -> None:
    """Verify humid mist (RH=97.5%, qc=0) stays > 2000 m while resolved fog (qc=0.15 g/kg) drops < 1000 m."""
    ny, nx = 4, 4
    vgrid = VerticalGrid(nz=65, z_top_m=22_000.0, stretch_power=1.35)
    spec = _make_lcc_domain("vis_calib_test", ny=ny, nx=nx, dx_m=2500.0, projection=LCCProjection(), vertical=vgrid)
    hs = np.zeros((ny, nx), dtype=np.float64)
    _, z_s, _ = vgrid.heights_3d(hs)
    ref = VerticalGrid.reference_state(z_s, theta_sfc_k=276.0, p_sfc_pa=102_000.0, brunt_vaisala_hz=0.01)

    def _vis(rh_pct: float, wspd: float, inv_k: float, qc0: float) -> float:
        t_prof = np.full(vgrid.nz, 276.0, dtype=np.float64)
        t_prof[:4] += inv_k
        thp = (t_prof[:, None, None] / ref["pi_bar"]) - ref["theta_bar"]
        st = {
            "u": np.full((vgrid.nz, ny, nx + 1), wspd, dtype=np.float32),
            "v": np.zeros((vgrid.nz, ny + 1, nx), dtype=np.float32),
            "theta_p": np.broadcast_to(thp, (vgrid.nz, ny, nx)).astype(np.float32).copy(),
            "pi_p": np.zeros((vgrid.nz, ny, nx), dtype=np.float32),
            "qv": np.full((vgrid.nz, ny, nx), 0.0045, dtype=np.float32),
            "qc": np.zeros((vgrid.nz, ny, nx), dtype=np.float32),
            "qr": np.zeros((vgrid.nz, ny, nx), dtype=np.float32),
            "qi": np.zeros((vgrid.nz, ny, nx), dtype=np.float32),
            "qs": np.zeros((vgrid.nz, ny, nx), dtype=np.float32),
            "qg": np.zeros((vgrid.nz, ny, nx), dtype=np.float32),
        }
        st["qc"][0] = qc0
        p0 = float(ref["p_bar"][0, 0, 0])
        sf = {
            "t2m": np.full((ny, nx), 276.0, dtype=np.float32),
            "q2m": np.full((ny, nx), (rh_pct / 100.0) * float(_qsat_water(276.0, p0)), dtype=np.float32),
            "u10m": np.full((ny, nx), wspd, dtype=np.float32),
            "v10m": np.zeros((ny, nx), dtype=np.float32),
            "ustar": np.full((ny, nx), 0.1, dtype=np.float32),
        }
        return float(np.mean(compute_synoptic_convective_2d(spec, hs, st, sf, theta_sfc_ref=276.0, p_sfc_ref=102_000.0)["vis_m"]))

    assert _vis(97.5, 2.0, 0.7, 0.0) > 2000.0
    assert _vis(99.5, 1.0, 1.0, 1.5e-4) < 1000.0
    assert _vis(98.8, 1.0, 3.0, 0.0) < 1000.0
