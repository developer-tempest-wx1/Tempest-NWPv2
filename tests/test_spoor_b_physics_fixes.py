"""Unit and GPU physics tests for Spoor B: root-zone ET, forest snowpack, vis_fog_m, psaci, CDNC, WMO 10m wind, and COARE Ri cap."""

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
    LCCProjection,
    VerticalGrid,
    _make_lcc_domain,
)

_C_SOIL_DZ = np.array([0.07, 0.21, 0.72, 1.89], dtype=np.float64)
_LV0 = 2.501e6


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


def _qsat_ice(t_k: np.ndarray | float, p_pa: np.ndarray | float) -> np.ndarray | float:
    t = np.clip(t_k, 150.0, 273.15)
    es = 611.21 * np.exp(22.587 * (t - 273.15) / (t + 0.7))
    p = np.maximum(p_pa, 100.0)
    ec = np.minimum(es, 0.90 * p)
    return (0.62198 * ec) / np.maximum(p - 0.37802 * ec, 100.0)


def test_gpu_root_zone_evapotranspiration_sustains_heatwave_lhf() -> None:
    """Verify dry topsoil + moist root zone sustains daytime LHF and extracts transpiration across layers 0..2."""
    _require_cuda()
    vgrid = VerticalGrid(nz=48, z_top_m=20_000.0, stretch_power=1.35)
    ny, nx = 2, 4
    hs = np.zeros((ny, nx), dtype=np.float64)

    def _run_soil_col(deep_moist: float) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float]:
        solver = NonHydrostaticGPUSolver(
            vgrid,
            dx_m=2500.0,
            dy_m=2500.0,
            hs_m=hs,
            has_moist=True,
            has_physics=True,
            theta_sfc_k=305.0,
            p_sfc_pa=101_500.0,
            n_ref_s=0.011,
        )
        try:
            solver.set_surface_static(
                solver.default_surface_static(
                    lat_deg=52.1, lon_deg=5.2, lsm=1.0, soil_type=9.0, albedo_base=0.18, z0m_base=0.25, veg_frac=0.80
                )
            )
            solver.set_physics_config(
                enable_microphysics=0,
                enable_pbl=1,
                enable_radiation=1,
                enable_surface=1,
                rad_interval_s=300.0,
                julian_day=206.0,
                utc_seconds=13.0 * 3600.0,
                cy46_physics=1,
            )
            st = solver.empty_state()
            st["u"][:] = 4.0
            _, z_s, _ = vgrid.heights_3d(hs)
            ref = VerticalGrid.reference_state(z_s, theta_sfc_k=305.0, p_sfc_pa=101_500.0, brunt_vaisala_hz=0.011)
            st["qv"][:] = 0.35 * _qsat_water(ref["t_bar"], ref["p_bar"])
            solver.upload_state(st)

            sf0 = solver.empty_surface_state()
            sf0["t_skin"].fill(309.0)
            sf0["soil_t"][0].fill(304.0)
            sf0["soil_t"][1].fill(297.0)
            sf0["soil_t"][2].fill(291.0)
            sf0["soil_t"][3].fill(288.0)
            # Loam soil_type=9 (th_fc=0.283, th_wilt=0.119): dry topsoil 0.125 across all runs
            sf0["soil_m"][0].fill(0.125)
            sf0["soil_m"][1].fill(deep_moist)
            sf0["soil_m"][2].fill(deep_moist)
            sf0["soil_m"][3].fill(0.220)
            soil_m_init = sf0["soil_m"].astype(np.float64).copy()
            solver.upload_surface(sf0)

            lhf_sum = 0.0
            n_steps = 30
            dt_s = 60.0
            for _ in range(n_steps):
                solver.step_physics(dt_s=dt_s, n_steps=1)
                sf_cur = solver.download_surface()
                lhf_sum += float(sf_cur["lhf"].mean()) * dt_s

            sf_end = solver.download_surface()
            return sf_end, {"init_m": soil_m_init}, lhf_sum / _LV0
        finally:
            solver.close()

    sf_dry, _, _ = _run_soil_col(0.125)
    sf_root, meta_root, evap_kgm2 = _run_soil_col(0.275)

    assert float(sf_root["lhf"].mean()) > float(sf_dry["lhf"].mean()) + 50.0, (
        f"Expected root-zone LHF boost: root={sf_root['lhf'].mean():.1f}, dry={sf_dry['lhf'].mean():.1f}"
    )
    assert float(sf_root["t_skin"].mean()) < float(sf_dry["t_skin"].mean()) - 0.5
    # Verify root extraction actually draws water from deeper layers 1 and 2
    sm_init = meta_root["init_m"]
    sm_end = sf_root["soil_m"].astype(np.float64)
    assert float(sm_end[1].mean()) < float(sm_init[1].mean()) - 1.0e-4
    assert float(sm_end[2].mean()) < float(sm_init[2].mean()) - 1.0e-5
    # Soil column moisture balance matches cumulative surface evaporation (drainage is negligible at ms3=0.220)
    soil_loss_kgm2 = float(np.sum((sm_init[:, 0, 0] - sm_end.mean(axis=(1, 2))) * _C_SOIL_DZ * 1000.0))
    assert abs(soil_loss_kgm2 - evap_kgm2) / max(evap_kgm2, 1e-6) < 0.05, (
        f"Soil water imbalance: loss={soil_loss_kgm2:.4f}, evap={evap_kgm2:.4f}"
    )


def test_gpu_snowpack_forest_roughness_and_albedo_prevent_runaway_cooling() -> None:
    """Verify forested snow maintains higher ustar and warmer Tskin than open smooth snow, while snow insulates vs bare soil."""
    _require_cuda()
    vgrid = VerticalGrid(nz=48, z_top_m=20_000.0, stretch_power=1.35)
    ny, nx = 2, 6
    hs = np.zeros((ny, nx), dtype=np.float64)

    def _run_snow_case(utc_seconds: float) -> dict[str, np.ndarray]:
        solver = NonHydrostaticGPUSolver(
            vgrid,
            dx_m=2500.0,
            dy_m=2500.0,
            hs_m=hs,
            bc_x=1,
            bc_y=1,
            has_moist=True,
            has_physics=True,
            theta_sfc_k=267.0,
            p_sfc_pa=102_000.0,
            n_ref_s=0.011,
        )
        try:
            z0m_arr = np.full((ny, nx), 0.05, dtype=np.float32)
            z0m_arr[:, 0:2] = 0.45  # Forested snowpack (Arcen/Deelen-like)
            alb_arr = np.full((ny, nx), 0.20, dtype=np.float32)
            alb_arr[:, 0:2] = 0.14  # Lower forest albedo -> alb_sfc stays near 0.30 under snow
            sstatic = solver.default_surface_static(
                lat_deg=51.8, lon_deg=5.8, lsm=1.0, soil_type=12.0, albedo_base=alb_arr, z0m_base=z0m_arr, veg_frac=0.80
            )
            solver.set_surface_static(sstatic)
            solver.set_physics_config(
                enable_microphysics=0,
                enable_pbl=1,
                enable_radiation=1,
                enable_surface=1,
                rad_interval_s=300.0,
                julian_day=40.0,
                utc_seconds=utc_seconds,
                cy46_physics=1,
            )
            st = solver.empty_state()
            st["u"][:] = 5.0
            st["qv"][:] = 0.0018
            solver.upload_state(st)

            sf = solver.empty_surface_state()
            sf["t_skin"].fill(266.0)
            sf["soil_t"][:].fill(272.0)
            sf["soil_m"][:].fill(0.25)
            sf["snow_swe"][:, 0:4] = 18.0  # Forest [0:2] & open grass [2:4] snowpack
            sf["snow_swe"][:, 4:6] = 0.0   # Open snow-free control [4:6]
            solver.upload_surface(sf)

            solver.step_physics(dt_s=60.0, n_steps=25)
            return solver.download_surface()
        finally:
            solver.close()

    sf_night = _run_snow_case(utc_seconds=0.0)
    sf_day = _run_snow_case(utc_seconds=12.0 * 3600.0)

    ustar_forest = float(sf_night["ustar"][:, 0:2].mean())
    ustar_open = float(sf_night["ustar"][:, 2:4].mean())
    tsk_forest_n = float(sf_night["t_skin"][:, 0:2].mean())
    tsk_open_n = float(sf_night["t_skin"][:, 2:4].mean())
    tsk_bare_n = float(sf_night["t_skin"][:, 4:6].mean())
    tsk_forest_d = float(sf_day["t_skin"][:, 0:2].mean())
    tsk_open_d = float(sf_day["t_skin"][:, 2:4].mean())

    assert ustar_forest > ustar_open * 1.20, f"Forest snow ustar ({ustar_forest:.3f}) should remain > 1.2x open snow ({ustar_open:.3f})"
    assert tsk_forest_n > tsk_open_n + 1.0, f"Forest snow nocturnal Tsk ({tsk_forest_n:.2f}) should avoid runaway cooling vs open ({tsk_open_n:.2f})"
    assert tsk_open_n < tsk_bare_n - 1.0, f"Open snowpack ({tsk_open_n:.2f}) should still insulate vs bare soil ({tsk_bare_n:.2f})"
    assert tsk_forest_d > tsk_open_d + 0.4, f"Forest lower snow albedo should warm daytime canopy ({tsk_forest_d:.2f} vs {tsk_open_d:.2f})"


def test_gpu_wmo_open_terrain_10m_wind_and_coare_stable_rimax() -> None:
    """Verify WMO open-terrain 10m wind exposure preserves surface drag, and marine Ri<=1.5 & z/L<=1.5 prevent heatwave decoupling."""
    _require_cuda()
    vgrid = VerticalGrid(nz=48, z_top_m=20_000.0, stretch_power=1.35)
    ny, nx = 2, 4
    hs = np.zeros((ny, nx), dtype=np.float64)

    # 1. Land WMO open-terrain 10m wind vs rough gridcell PBL momentum drag
    solver = NonHydrostaticGPUSolver(
        vgrid,
        dx_m=2500.0,
        dy_m=2500.0,
        hs_m=hs,
        bc_x=1,
        bc_y=1,
        has_moist=True,
        has_physics=True,
        theta_sfc_k=284.0,
        p_sfc_pa=101_000.0,
        n_ref_s=0.011,
    )
    try:
        z0m_arr = np.full((ny, nx), 0.03, dtype=np.float32)
        z0m_arr[:, :2] = 0.35
        solver.set_surface_static(
            solver.default_surface_static(lat_deg=52.1, lon_deg=5.2, lsm=1.0, z0m_base=z0m_arr, veg_frac=0.70)
        )
        solver.set_physics_config(enable_microphysics=0, enable_pbl=1, enable_radiation=0, enable_surface=1, cy46_physics=1)
        st = solver.empty_state()
        st["u"][:] = 10.0
        st["qv"][:] = 0.006
        solver.upload_state(st)
        sf = solver.empty_surface_state()
        sf["t_skin"].fill(284.0)
        sf["soil_t"][:].fill(284.0)
        solver.upload_surface(sf)
        solver.step_physics(dt_s=10.0, n_steps=1)
        sf_1 = solver.download_surface()
        w10_rough = float(np.hypot(sf_1["u10m"][:, :2], sf_1["v10m"][:, :2]).mean())
        ust_rough = float(sf_1["ustar"][:, :2].mean())
        ust_smooth = float(sf_1["ustar"][:, 2:].mean())

        solver.step_physics(dt_s=60.0, n_steps=20)
        st_end = solver.download_state()
        u_c0 = 0.5 * (st_end["u"][0, :, :-1] + st_end["u"][0, :, 1:])
        u0_rough = float(u_c0[:, :2].mean())
        u0_smooth = float(u_c0[:, 2:].mean())

        assert w10_rough > 6.0, f"WMO open-terrain 10m wind over z0m=0.35 should exceed 6 m/s, got {w10_rough:.2f}"
        assert ust_rough > ust_smooth * 1.25, "Real gridcell ustar must remain strictly higher over rough terrain"
        assert u0_rough < u0_smooth - 0.05, "Surface momentum drag in PBL must use real z0m_v, decelerating k=0 more over forest"
    finally:
        solver.close()

    # 2. Marine stable COARE Ri cap (cy46=1) prevents excessive decoupling under hot offshore advection
    def _run_marine(cy46: int) -> dict[str, np.ndarray]:
        slv = NonHydrostaticGPUSolver(
            vgrid,
            dx_m=2500.0,
            dy_m=2500.0,
            hs_m=hs,
            bc_x=1,
            bc_y=1,
            has_moist=True,
            has_physics=True,
            theta_sfc_k=306.0,
            p_sfc_pa=101_325.0,
            n_ref_s=0.011,
        )
        try:
            slv.set_surface_static(slv.default_surface_static(lat_deg=53.0, lon_deg=3.5, lsm=0.0))
            slv.set_physics_config(enable_microphysics=0, enable_pbl=0, enable_radiation=0, enable_surface=1, cy46_physics=cy46)
            st_m = slv.empty_state()
            st_m["u"][:] = 5.0
            st_m["qv"][:] = 0.009
            slv.upload_state(st_m)
            sf_m = slv.empty_surface_state()
            sf_m["sst_bulk"].fill(292.0)
            sf_m["t_skin"].fill(292.0)
            slv.upload_surface(sf_m)
            slv.step_physics(dt_s=60.0, n_steps=5)
            return slv.download_surface()
        finally:
            slv.close()

    sf_uncap = _run_marine(0)
    sf_cap = _run_marine(1)
    w10_uncap = float(np.hypot(sf_uncap["u10m"], sf_uncap["v10m"]).mean())
    w10_cap = float(np.hypot(sf_cap["u10m"], sf_cap["v10m"]).mean())
    assert float(sf_cap["ustar"].mean()) > float(sf_uncap["ustar"].mean()) * 1.15
    assert w10_cap > w10_uncap * 1.05
    assert float(sf_cap["shf"].mean()) < float(sf_uncap["shf"].mean()) - 2.0
    assert float(sf_cap["t2m"].mean()) < float(sf_uncap["t2m"].mean()) - 0.1


def test_gpu_snow_scavenges_cloud_ice_and_conserves_water() -> None:
    """Verify psaci snow-ice collection depletes cloud ice qi without breaking exact water mass conservation."""
    _require_cuda()
    vgrid = VerticalGrid(nz=32, z_top_m=15_000.0, stretch_power=1.2)
    ny, nx = 4, 4
    hs = np.zeros((ny, nx), dtype=np.float64)
    _, z_s, _ = vgrid.heights_3d(hs)
    ref = VerticalGrid.reference_state(z_s, theta_sfc_k=288.15, p_sfc_pa=101_325.0, brunt_vaisala_hz=0.01)

    def _run_snow_ice(qs_init: float) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        s = NonHydrostaticGPUSolver(vgrid, dx_m=2500.0, dy_m=2500.0, hs_m=hs, has_moist=True, has_physics=True)
        try:
            s.set_surface_static(s.default_surface_static(lsm=1.0))
            s.set_physics_config(enable_microphysics=1, enable_pbl=0, enable_radiation=0, enable_surface=0, cy46_physics=1)
            st = s.empty_state()
            t_col = 265.15
            sl = slice(4, 14)
            st["theta_p"][sl] = (t_col / ref["pi_bar"][sl] - ref["theta_bar"][sl]).astype(np.float32)
            st["qv"][sl] = _qsat_ice(np.full_like(ref["p_bar"][sl], t_col), ref["p_bar"][sl]).astype(np.float32)
            st["qi"][sl] = 1.5e-4
            st["qs"][sl] = qs_init
            q_before = sum(st[k].astype(np.float64) for k in s.SPECIES)
            m0 = s.tracer_mass(q_before)
            s.upload_state(st)
            s.upload_surface(s.empty_surface_state())
            s.step_physics(dt_s=30.0, n_steps=20)
            out = s.download_state()
            sf = s.download_surface()
            q_after = sum(out[k].astype(np.float64) for k in s.SPECIES)
            m1 = s.tracer_mass(q_after) + float(np.sum((sf["rain_acc"] + sf["snow_acc"] + sf["graupel_acc"]) * (2500.0**2)))
            assert abs(m1 - m0) / max(m0, 1e-12) < 1.0e-4
            return out, sf
        finally:
            s.close()

    out_nosnow, _ = _run_snow_ice(0.0)
    out_snow, _ = _run_snow_ice(8.0e-4)
    assert float(out_snow["qi"].sum()) < 0.70 * float(out_nosnow["qi"].sum()), (
        f"Expected snow psaci scavenging qi: snow={out_snow['qi'].sum():.3e}, nosnow={out_nosnow['qi'].sum():.3e}"
    )


def test_vis_fog_m_separates_blizzard_snow_from_radiation_fog() -> None:
    """Verify vis_fog_m ignores blizzard falling snow while flagging true liquid radiation fog and calm ice fog."""
    ny, nx = 4, 4
    vgrid = VerticalGrid(nz=65, z_top_m=22_000.0, stretch_power=1.35)
    spec = _make_lcc_domain("vis_fog_split_test", ny=ny, nx=nx, dx_m=2500.0, projection=LCCProjection(), vertical=vgrid)
    hs = np.zeros((ny, nx), dtype=np.float64)
    _, z_s, _ = vgrid.heights_3d(hs)
    ref = VerticalGrid.reference_state(z_s, theta_sfc_k=276.0, p_sfc_pa=102_000.0, brunt_vaisala_hz=0.01)

    def _eval_vis(*, t_k: float, rh_pct: float, wspd: float, qc0: float = 0.0, qi0: float = 0.0, qs0: float = 0.0):
        t_prof = np.full(vgrid.nz, t_k, dtype=np.float64)
        thp = (t_prof[:, None, None] / ref["pi_bar"]) - ref["theta_bar"]
        st = {
            "u": np.full((vgrid.nz, ny, nx + 1), wspd, dtype=np.float32),
            "v": np.zeros((vgrid.nz, ny + 1, nx), dtype=np.float32),
            "theta_p": np.broadcast_to(thp, (vgrid.nz, ny, nx)).astype(np.float32).copy(),
            "pi_p": np.zeros((vgrid.nz, ny, nx), dtype=np.float32),
            "qv": np.full((vgrid.nz, ny, nx), 0.003, dtype=np.float32),
            "qc": np.zeros((vgrid.nz, ny, nx), dtype=np.float32),
            "qr": np.zeros((vgrid.nz, ny, nx), dtype=np.float32),
            "qi": np.zeros((vgrid.nz, ny, nx), dtype=np.float32),
            "qs": np.zeros((vgrid.nz, ny, nx), dtype=np.float32),
            "qg": np.zeros((vgrid.nz, ny, nx), dtype=np.float32),
        }
        st["qc"][0] = qc0
        st["qi"][0] = qi0
        st["qs"][0] = qs0
        p0 = float(ref["p_bar"][0, 0, 0])
        sf = {
            "t2m": np.full((ny, nx), t_k, dtype=np.float32),
            "q2m": np.full((ny, nx), (rh_pct / 100.0) * float(_qsat_water(t_k, p0)), dtype=np.float32),
            "u10m": np.full((ny, nx), wspd, dtype=np.float32),
            "v10m": np.zeros((ny, nx), dtype=np.float32),
            "ustar": np.full((ny, nx), 0.1, dtype=np.float32),
        }
        out = compute_synoptic_convective_2d(spec, hs, st, sf, theta_sfc_ref=276.0, p_sfc_ref=102_000.0)
        return float(np.mean(out["vis_m"])), float(np.mean(out["vis_fog_m"]))

    # 1. Darcy-like snowstorm (-4 C, heavy qs+qi, wspd=10 m/s, qc=0): snow limits total vis_m, NOT fog vis_fog_m
    vm_snow, vfog_snow = _eval_vis(t_k=269.15, rh_pct=96.0, wspd=10.0, qi0=8.0e-5, qs0=2.0e-4)
    assert vm_snow < 1000.0 and vfog_snow > 3000.0, f"Blizzard should stay out of vis_fog_m: vis_m={vm_snow:.0f}, vis_fog_m={vfog_snow:.0f}"

    # 2. Radiation fog (qc0=1.5e-4, RH=99%, calm): both vis_m and vis_fog_m drop < 1000 m
    vm_fog, vfog_fog = _eval_vis(t_k=276.15, rh_pct=99.0, wspd=1.2, qc0=1.5e-4)
    assert vm_fog < 1000.0 and vfog_fog < 1000.0

    # 3. Calm Arctic/continental ice fog (-15 C, qi0=2.5e-5, qs0=0, wspd=1.5 m/s): both < 1000 m
    vm_ice, vfog_ice = _eval_vis(t_k=258.15, rh_pct=90.0, wspd=1.5, qi0=2.5e-5)
    assert vm_ice < 1000.0 and vfog_ice < 1000.0


def test_gpu_fog_k0_cdnc_and_subgrid_qsub_optics() -> None:
    """Verify k=0 fog retains strong SW attenuation & cy46 LW thin-fog reduction, and boosted q_sub cools SW aloft."""
    _require_cuda()
    vgrid = VerticalGrid(nz=40, z_top_m=22_000.0, stretch_power=1.35)
    spec = _make_lcc_domain("rad_spoorb_test", ny=4, nx=4, dx_m=2500.0, projection=LCCProjection(), vertical=vgrid)
    hs = np.zeros((spec.ny, spec.nx), dtype=np.float64)
    _, z_s, _ = vgrid.heights_3d(hs)
    ref = VerticalGrid.reference_state(z_s, theta_sfc_k=278.0, p_sfc_pa=101_325.0, brunt_vaisala_hz=0.011)
    qs_w = _qsat_water(ref["t_bar"], ref["p_bar"])

    def _run_rad(qv_1d: np.ndarray, qc_k0: float, cy46: int) -> dict[str, np.ndarray]:
        s = NonHydrostaticGPUSolver(
            vgrid, dx_m=2500.0, dy_m=2500.0, hs_m=hs, has_moist=True, has_physics=True,
            theta_sfc_k=278.0, p_sfc_pa=101_325.0, n_ref_s=0.011,
        )
        try:
            s.set_surface_static(s.default_surface_static(lat_deg=52.1, lon_deg=5.2, lsm=1.0))
            st = s.empty_state()
            st["qv"] = np.broadcast_to(qv_1d, st["qv"].shape).astype(np.float32).copy()
            st["qc"][0] = qc_k0
            s.upload_state(st)
            sf = s.empty_surface_state()
            sf["t_skin"].fill(278.0)
            s.upload_surface(sf)
            s.set_physics_config(
                enable_microphysics=1, enable_pbl=0, enable_radiation=1, enable_surface=0,
                julian_day=172.0, utc_seconds=12.0 * 3600.0, cy46_physics=cy46,
            )
            s.step_physics(dt_s=12.0, n_steps=1)
            return s.download_surface()
        finally:
            s.close()

    qv_dry = 0.40 * qs_w
    qv_fog = qv_dry.copy()
    qv_fog[0] = qs_w[0]  # Saturated k=0 fog so saturation adjustment preserves qc[0]
    qv_aloft = np.where((z_s >= 400.0) & (z_s <= 1500.0), 0.95 * qs_w, qv_dry)
    sf_dry = _run_rad(qv_dry, 0.0, 1)
    sf_fog_c1 = _run_rad(qv_fog, 2.0e-4, 1)
    sf_fog_c0 = _run_rad(qv_fog, 2.0e-4, 0)
    sf_sub = _run_rad(qv_aloft, 0.0, 1)

    assert float(sf_fog_c1["sw_down"].mean()) < 0.80 * float(sf_dry["sw_down"].mean())
    assert float(sf_fog_c1["lw_down"].mean()) < float(sf_fog_c0["lw_down"].mean())
    assert float(sf_sub["sw_down"].mean()) < 0.88 * float(sf_dry["sw_down"].mean())
