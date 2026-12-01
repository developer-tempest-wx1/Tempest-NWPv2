"""Unit and GPU verification tests for Spoor C physics and sub-km nested LAMs (0% AI / 0% ML)."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import wx1
import xarray as xr
from tempest_v2.cuda_bridge import NonHydrostaticGPUSolver, cuda_vram_info
from tempest_v2.diagnostics import compute_synoptic_convective_2d
from tempest_v2.knmi_verify import _KNMI_PLATFORM_HEIGHTS_M, sample_wx1_at_stations
from tempest_v2.projection import VerticalGrid, get_domain_spec


def _require_cuda() -> None:
    try:
        free_b, _ = cuda_vram_info()
    except Exception as exc:
        pytest.skip(f"CUDA unavailable: {exc}")
    if free_b < 256 * 1024 * 1024:
        pytest.skip(f"Insufficient CUDA VRAM ({free_b} B)")


def test_gpu_snow_tile7_sublimation_resistance_and_frost_deposition() -> None:
    """Tile 7 sub-canopy resistance (67/220 s/m) + Noah-MP 50 s/m suppress snow sublimation without choking frost deposition."""
    _require_cuda()
    vgrid = VerticalGrid(nz=32, z_top_m=15_000.0, stretch_power=1.35)
    ny, nx = 2, 4
    hs = np.zeros((ny, nx), dtype=np.float64)

    def _run_snow(qv_init: float) -> Dict[str, np.ndarray]:
        slv = NonHydrostaticGPUSolver(
            vgrid,
            dx_m=2500.0,
            dy_m=2500.0,
            hs_m=hs,
            bc_x=1,
            bc_y=1,
            has_moist=True,
            has_physics=True,
            theta_sfc_k=271.0,
            p_sfc_pa=101_325.0,
            n_ref_s=0.011,
        )
        try:
            z0_arr = np.full((ny, nx), 0.05, dtype=np.float32)
            z0_arr[:, 2:] = 0.65
            veg_arr = np.full((ny, nx), 0.15, dtype=np.float32)
            veg_arr[:, 2:] = 0.85
            slv.set_surface_static(
                slv.default_surface_static(
                    lat_deg=52.1, lon_deg=5.2, lsm=1.0, z0m_base=z0_arr, veg_frac=veg_arr
                )
            )
            slv.set_physics_config(
                enable_microphysics=0, enable_pbl=0, enable_radiation=0, enable_surface=1, cy46_physics=1
            )
            st = slv.empty_state()
            st["u"][:] = 4.0
            st["qv"][:] = qv_init
            slv.upload_state(st)
            sf = slv.empty_surface_state()
            sf["sw_down"].fill(0.0)
            sf["lw_down"].fill(305.0)
            sf["snow_swe"].fill(40.0)
            sf["t_skin"].fill(271.0)
            sf["soil_t"][:].fill(272.0)
            slv.upload_surface(sf)
            slv.step_physics(dt_s=30.0, n_steps=4)
            return slv.download_surface()
        finally:
            slv.close()

    # 1. Sublimation regime (dry air qv=0.0012 < qsat_ice~0.0033): Tile 7 limits q_sk_eff & sublimation LHF over forest
    sf_sub = _run_snow(0.0012)
    lhf_open = float(sf_sub["lhf"][:, :2].mean())
    lhf_forest = float(sf_sub["lhf"][:, 2:].mean())
    q2m_open = float(sf_sub["q2m"][:, :2].mean())
    q2m_forest = float(sf_sub["q2m"][:, 2:].mean())
    assert 0.0 < lhf_open < 40.0 and 0.0 < lhf_forest < 40.0, (
        f"Snow sublimation resistance should cap LHF: open={lhf_open:.2f}, forest={lhf_forest:.2f}"
    )
    assert q2m_forest < q2m_open, (
        f"Tile 7 resistance must keep forest q2m ({q2m_forest:.6f}) below open ({q2m_open:.6f}) despite higher z0/Tskin"
    )

    # 2. Frost deposition regime (qv=0.0055 > qsat_ice~0.0033): negative LHF stays active (beta=1.0)
    sf_frost = _run_snow(0.0055)
    assert float(sf_frost["lhf"].mean()) < -5.0, (
        f"Supersaturated air over cold snow must allow frost deposition (LHF < -5 W/m2), got {float(sf_frost['lhf'].mean()):.2f}"
    )


def test_gpu_orography_gated_wmo_10m_wind_and_forest_gust_cap() -> None:
    """WMO 10m wind uses 0.03m over flat NL and shelters steep relief; gust10m caps forest u* double-counting."""
    _require_cuda()
    vgrid = VerticalGrid(nz=48, z_top_m=20_000.0, stretch_power=1.35)
    ny, nx = 4, 8
    # Same cell elevation (hs=10m) at (1,1) [flat neighbors=10m] and (1,5) [flanked by 50m walls -> dh_loc=40m]
    hs = np.full((ny, nx), 10.0, dtype=np.float64)
    hs[:, 4] = 50.0
    hs[:, 6] = 50.0
    slv = NonHydrostaticGPUSolver(
        vgrid,
        dx_m=2500.0,
        dy_m=2500.0,
        hs_m=hs,
        bc_x=1,
        bc_y=1,
        has_moist=True,
        has_physics=True,
        theta_sfc_k=285.0,
        p_sfc_pa=101_000.0,
        n_ref_s=0.011,
    )
    try:
        slv.set_surface_static(
            slv.default_surface_static(lat_deg=51.5, lon_deg=5.5, lsm=1.0, z0m_base=0.50, veg_frac=0.75)
        )
        slv.set_physics_config(
            enable_microphysics=0, enable_pbl=0, enable_radiation=0, enable_surface=1, cy46_physics=1
        )
        st = slv.empty_state()
        st["u"][:] = 12.0
        st["qv"][:] = 0.006
        slv.upload_state(st)
        sf = slv.empty_surface_state()
        sf["t_skin"].fill(285.0)
        sf["soil_t"][:].fill(285.0)
        slv.upload_surface(sf)
        slv.step_physics(dt_s=10.0, n_steps=2)
        out = slv.download_surface()
        w10_flat = float(np.hypot(out["u10m"][1:3, 1], out["v10m"][1:3, 1]).mean())
        w10_hill = float(np.hypot(out["u10m"][1:3, 5], out["v10m"][1:3, 5]).mean())
        assert w10_flat > w10_hill + 0.5, (
            f"Flat WMO 10m wind ({w10_flat:.2f}) should exceed orography-sheltered hill wind ({w10_hill:.2f})"
        )
    finally:
        slv.close()

    # gust10m forest u* cap check in diagnostics.py
    spec = get_domain_spec("d3_nl_2p5km", nz=16)
    nz_s, ny_s, nx_s = 16, 4, 4
    sub_spec = spec.__class__(
        name="mini_gust",
        nx=nx_s,
        ny=ny_s,
        dx_m=2500.0,
        dy_m=2500.0,
        lat2d=spec.lat2d[:ny_s, :nx_s],
        lon2d=spec.lon2d[:ny_s, :nx_s],
        x_m=spec.x_m[:nx_s],
        y_m=spec.y_m[:ny_s],
        map_factor=spec.map_factor[:ny_s, :nx_s],
        coriolis_f=spec.coriolis_f[:ny_s, :nx_s],
        vertical=spec.vertical,
        projection=spec.projection,
        is_projected=spec.is_projected,
        is_periodic_lon=False,
    )
    hs_s = np.zeros((ny_s, nx_s), dtype=np.float32)

    def _diag_gust(ust_val: float) -> float:
        st_d = {
            "u": np.full((nz_s, ny_s, nx_s + 1), 14.0, dtype=np.float32),
            "v": np.zeros((nz_s, ny_s + 1, nx_s), dtype=np.float32),
            "w": np.zeros((nz_s + 1, ny_s, nx_s), dtype=np.float32),
            "theta_p": np.zeros((nz_s, ny_s, nx_s), dtype=np.float32),
            "pi_p": np.zeros((nz_s, ny_s, nx_s), dtype=np.float32),
            "qv": np.full((nz_s, ny_s, nx_s), 0.005, dtype=np.float32),
            "qc": np.zeros((nz_s, ny_s, nx_s), dtype=np.float32),
            "qr": np.zeros((nz_s, ny_s, nx_s), dtype=np.float32),
            "qi": np.zeros((nz_s, ny_s, nx_s), dtype=np.float32),
            "qs": np.zeros((nz_s, ny_s, nx_s), dtype=np.float32),
            "qg": np.zeros((nz_s, ny_s, nx_s), dtype=np.float32),
        }
        sf_d = {
            "t2m": np.full((ny_s, nx_s), 283.0, dtype=np.float32),
            "q2m": np.full((ny_s, nx_s), 0.005, dtype=np.float32),
            "u10m": np.full((ny_s, nx_s), 14.0, dtype=np.float32),
            "v10m": np.zeros((ny_s, nx_s), dtype=np.float32),
            "ustar": np.full((ny_s, nx_s), ust_val, dtype=np.float32),
            "shf": np.zeros((ny_s, nx_s), dtype=np.float32),
            "lhf": np.zeros((ny_s, nx_s), dtype=np.float32),
        }
        return float(compute_synoptic_convective_2d(sub_spec, hs_s, st_d, sf_d)["gust10m"].mean())

    g_low = _diag_gust(0.90)
    g_at_cap = _diag_gust(1.445)
    g_forest_excess = _diag_gust(2.10)
    assert g_at_cap > g_low + 0.5
    assert abs(g_forest_excess - g_at_cap) < 0.05, "Excessive forest u* above 1.5*u*_WMO must be capped in gust10m"


def test_gpu_cy46_cdnc_land_vs_sea_and_katata_turb_gate() -> None:
    """Continental land k=0 CDNC preserves qc=0.36 g/kg fog better than cleaner sea; calm u*<0.10 gates Katata impaction."""
    _require_cuda()
    vgrid = VerticalGrid(nz=65, z_top_m=22_000.0, stretch_power=2.0)
    ny, nx = 2, 4
    hs = np.zeros((ny, nx), dtype=np.float64)
    _, z_s, _ = vgrid.heights_3d(hs)
    ref = VerticalGrid.reference_state(z_s, theta_sfc_k=276.0, p_sfc_pa=102_000.0, brunt_vaisala_hz=0.011)
    t = np.clip(ref["t_bar"], 173.15, 373.15)
    es = 611.21 * np.exp(17.502 * (t - 273.15) / (t - 32.19))
    qsat_ref = (0.62198 * es / np.maximum(ref["p_bar"] - 0.378 * es, 50.0)).astype(np.float32)

    def _run_fog(lsm_val: float, ustar_val: float) -> tuple[float, float]:
        slv = NonHydrostaticGPUSolver(
            vgrid,
            dx_m=2500.0,
            dy_m=2500.0,
            hs_m=hs,
            bc_x=1,
            bc_y=1,
            has_moist=True,
            has_physics=True,
            theta_sfc_k=276.0,
            p_sfc_pa=102_000.0,
            n_ref_s=0.011,
        )
        try:
            slv.set_surface_static(
                slv.default_surface_static(lat_deg=52.1, lon_deg=5.2, lsm=lsm_val, z0m_base=0.40)
            )
            slv.set_physics_config(
                enable_microphysics=1, enable_pbl=0, enable_radiation=0, enable_surface=0, cy46_physics=1
            )
            st = slv.empty_state()
            st["qv"][:] = qsat_ref
            # Saturated lower layer with 0.36 g/kg cloud water (between sea qc0~0.31 and land qc0~0.44 g/kg)
            st["qc"][0] = 3.6e-4
            slv.upload_state(st)
            sf = slv.empty_surface_state()
            sf["ustar"].fill(ustar_val)
            slv.upload_surface(sf)
            slv.step_physics(dt_s=60.0, n_steps=8)
            st_out = slv.download_state()
            sf_out = slv.download_surface()
            return float(st_out["qc"][0].mean()), float(sf_out["rain_acc"].mean())
        finally:
            slv.close()

    qc_land_calm, rain_land_calm = _run_fog(1.0, 0.04)
    qc_land_windy, _ = _run_fog(1.0, 0.25)
    qc_sea_calm, rain_sea_calm = _run_fog(0.0, 0.04)
    assert qc_land_calm > qc_land_windy * 1.15, (
        f"Turbulence-gated Katata impaction should retain calm land fog ({qc_land_calm:.2e}) vs windy ({qc_land_windy:.2e})"
    )
    assert qc_land_calm > qc_sea_calm and rain_sea_calm >= rain_land_calm, (
        f"Land k=0 CDNC should resist drizzle autoconversion at 0.36 g/kg vs sea: qc land={qc_land_calm:.2e}, sea={qc_sea_calm:.2e}"
    )


def test_cy50r1_visibility_blizzard_fog_gate_and_snow_coeff() -> None:
    """Verify blizzard snow gates vis_fog_m cleanly while Cy50r1 beta_s=4.0 & radiation fog vis_fog_m remain intact."""
    spec = get_domain_spec("d3_nl_2p5km", nz=16)
    nz_s, ny_s, nx_s = 16, 4, 4
    sub_spec = spec.__class__(
        name="mini_vis",
        nx=nx_s,
        ny=ny_s,
        dx_m=2500.0,
        dy_m=2500.0,
        lat2d=spec.lat2d[:ny_s, :nx_s],
        lon2d=spec.lon2d[:ny_s, :nx_s],
        x_m=spec.x_m[:nx_s],
        y_m=spec.y_m[:ny_s],
        map_factor=spec.map_factor[:ny_s, :nx_s],
        coriolis_f=spec.coriolis_f[:ny_s, :nx_s],
        vertical=spec.vertical,
        projection=spec.projection,
        is_projected=spec.is_projected,
        is_periodic_lon=False,
    )
    hs_s = np.zeros((ny_s, nx_s), dtype=np.float32)

    def _eval_vis(*, u10: float, t2m: float, qc0: float, qs0: float) -> tuple[float, float]:
        st = {
            "u": np.full((nz_s, ny_s, nx_s + 1), u10, dtype=np.float32),
            "v": np.zeros((nz_s, ny_s + 1, nx_s), dtype=np.float32),
            "w": np.zeros((nz_s + 1, ny_s, nx_s), dtype=np.float32),
            "theta_p": np.full((nz_s, ny_s, nx_s), t2m - 288.15, dtype=np.float32),
            "pi_p": np.zeros((nz_s, ny_s, nx_s), dtype=np.float32),
            "qv": np.full((nz_s, ny_s, nx_s), 0.003, dtype=np.float32),
            "qc": np.zeros((nz_s, ny_s, nx_s), dtype=np.float32),
            "qr": np.zeros((nz_s, ny_s, nx_s), dtype=np.float32),
            "qi": np.zeros((nz_s, ny_s, nx_s), dtype=np.float32),
            "qs": np.zeros((nz_s, ny_s, nx_s), dtype=np.float32),
            "qg": np.zeros((nz_s, ny_s, nx_s), dtype=np.float32),
        }
        st["qc"][0] = qc0
        st["qs"][0] = qs0
        sf = {
            "t2m": np.full((ny_s, nx_s), t2m, dtype=np.float32),
            "q2m": np.full((ny_s, nx_s), 0.003, dtype=np.float32),
            "u10m": np.full((ny_s, nx_s), u10, dtype=np.float32),
            "v10m": np.zeros((ny_s, nx_s), dtype=np.float32),
            "ustar": np.full((ny_s, nx_s), 0.25, dtype=np.float32),
            "shf": np.zeros((ny_s, nx_s), dtype=np.float32),
            "lhf": np.zeros((ny_s, nx_s), dtype=np.float32),
        }
        diag = compute_synoptic_convective_2d(sub_spec, hs_s, st, sf)
        return float(diag["vis_m"].mean()), float(diag["vis_fog_m"].mean())

    # Darcy blizzard: strong wind + falling snow + trace supercooled cloud -> low total vis_m, NO false fog alarm
    vis_bliz, fog_bliz = _eval_vis(u10=12.0, t2m=271.5, qc0=8.0e-5, qs0=1.2e-4)
    assert vis_bliz < 4000.0 and fog_bliz > 2500.0

    # Winter radiation fog: calm wind + no snow + dense low qc -> vis_fog_m < 1000 m
    _, fog_rad = _eval_vis(u10=1.5, t2m=271.5, qc0=2.0e-4, qs0=0.0)
    assert fog_rad < 1000.0


def test_knmi_verify_offshore_platform_height_diag(tmp_path: Path) -> None:
    """Verify Borgers et al. (2024) platform deck height matching populates mod_t_plat_c & mod_ws_plat10_ms."""
    assert "06252" in _KNMI_PLATFORM_HEIGHTS_M
    ny, nx = 4, 4
    lat2d = np.linspace(52.8, 53.5, ny)[:, None] * np.ones((ny, nx))
    lon2d = np.ones((ny, nx)) * np.linspace(2.8, 3.6, nx)[None, :]
    t_coord = np.array([np.datetime64(int(datetime.datetime(2019, 7, 25, 12, 0, tzinfo=datetime.timezone.utc).timestamp()), "s")], dtype="datetime64[s]")
    plev = np.array([100_000.0, 92_500.0], dtype=np.float32)

    ds = xr.Dataset(
        data_vars={
            "t2m": (("y", "x"), np.full((ny, nx), 291.15, dtype=np.float32)),  # 18 C
            "q2m": (("y", "x"), np.full((ny, nx), 0.011, dtype=np.float32)),
            "u10m_geo": (("y", "x"), np.full((ny, nx), 8.0, dtype=np.float32)),
            "v10m_geo": (("y", "x"), np.zeros((ny, nx), dtype=np.float32)),
            "ps": (("y", "x"), np.full((ny, nx), 101_500.0, dtype=np.float32)),
            "mslp": (("y", "x"), np.full((ny, nx), 101_500.0, dtype=np.float32)),
            "rain_acc": (("y", "x"), np.zeros((ny, nx), dtype=np.float32)),
            "snow_acc": (("y", "x"), np.zeros((ny, nx), dtype=np.float32)),
            "graupel_acc": (("y", "x"), np.zeros((ny, nx), dtype=np.float32)),
            "sw_down": (("y", "x"), np.full((ny, nx), 600.0, dtype=np.float32)),
            "tcc": (("y", "x"), np.zeros((ny, nx), dtype=np.float32)),
            "vis_m": (("y", "x"), np.full((ny, nx), 20_000.0, dtype=np.float32)),
            "vis_fog_m": (("y", "x"), np.full((ny, nx), 20_000.0, dtype=np.float32)),
            "gust10m": (("y", "x"), np.full((ny, nx), 10.0, dtype=np.float32)),
            "t_pl": (("plev", "y", "x"), np.stack([np.full((ny, nx), 297.15), np.full((ny, nx), 295.15)]).astype(np.float32)),  # 24 C at 1000 hPa
            "u_pl": (("plev", "y", "x"), np.full((2, ny, nx), 14.0, dtype=np.float32)),
            "v_pl": (("plev", "y", "x"), np.zeros((2, ny, nx), dtype=np.float32)),
            "gh_pl": (("plev", "y", "x"), np.stack([np.full((ny, nx), 125.0), np.full((ny, nx), 780.0)]).astype(np.float32)),
            "lat": (("y", "x"), lat2d.astype(np.float32)),
            "lon": (("y", "x"), lon2d.astype(np.float32)),
        },
        coords={
            "time": ("time", t_coord),
            "plev": ("plev", plev),
            "y": ("y", np.arange(ny, dtype=np.float64) * 2500.0),
            "x": ("x", np.arange(nx, dtype=np.float64) * 2500.0),
        },
        attrs={"domain_name": "synthetic_test"},
    )
    wx1_p = tmp_path / "synth_platform.wx1"
    wx1.write_dataset(wx1_p, ds, dataset_id="synth_plat", codec="zstd_shuffle")

    stations = [
        {"station_id": "06252", "station_name": "K13-A", "lat": 53.217, "lon": 3.219, "is_offshore": True},
        {"station_id": "06260", "station_name": "De Bilt", "lat": 53.100, "lon": 3.100, "is_offshore": False},
    ]
    matched, _ = sample_wx1_at_stations(wx1_p, stations)
    by_id = {r["station_id"]: r for r in matched}
    p_row = by_id["06252"]
    assert 18.0 < p_row["mod_t_plat_c"] < 24.0
    assert p_row["platform_z_wind_m"] == 74.0 and p_row["platform_z_temp_m"] == 35.0
    assert np.isfinite(p_row["mod_ws_plat10_ms"])
    assert "mod_t_plat_c" not in by_id["06260"]


def test_subkm_lam_presets_tiling_and_relocation() -> None:
    """Verify 500m, 100m, and 50m Benelux/W-DE/N-FR/NorthSea presets, VRAM tiling <=4.45 GiB, and relocation safety."""
    from tempest_v2.cuda_bridge import plan_horizontal_tiling
    from tempest_v2.projection import resolve_lam_dt_physics

    expected = [
        ("lam_bnl_ns_de_fr_500m", 1080, 1080, 500.0, 2.0, 10, (2, 2)),
        ("lam_bnl_500m_fast", 512, 512, 500.0, 2.0, 10, (1, 1)),
        ("lam_bnl_100m", 512, 512, 100.0, 0.5, 10, (1, 1)),
        ("lam_bnl_50m", 512, 512, 50.0, 0.25, 10, (1, 1)),
    ]
    max_budget = int(4.45 * (1024**3))
    for name, ny, nx, dx, dt_exp, ph_exp, tiles_exp in expected:
        sp = get_domain_spec(name, nz=65)
        assert (sp.ny, sp.nx, sp.dx_m, sp.dy_m) == (ny, nx, dx, dx)
        dt_got, ph_got = resolve_lam_dt_physics(sp)
        assert (dt_got, ph_got) == (dt_exp, ph_exp)
        ty, tx, tile_b = plan_horizontal_tiling(sp.nz, sp.ny, sp.nx, moist=True, has_lbc=True, has_physics=True)
        assert (ty, tx) == tiles_exp
        assert tile_b <= max_budget

    # Check aliases and relocated coordinate tags preserve small CFL dt
    assert get_domain_spec("lam_500m", nz=65).name == "lam_bnl_ns_de_fr_500m"
    assert get_domain_spec("lam_100m", nz=65).name == "lam_bnl_100m"
    assert get_domain_spec("lam_50m", nz=65).name == "lam_bnl_50m"

    sp_rel = get_domain_spec("lam_bnl_100m", nz=65, center_lat_deg=51.22, center_lon_deg=4.40)
    assert sp_rel.name == "lam_bnl_100m_51p22N_4p40E"
    assert abs(float(sp_rel.lat2d[sp_rel.ny // 2, sp_rel.nx // 2]) - 51.22) < 0.01
    assert abs(float(sp_rel.lon2d[sp_rel.ny // 2, sp_rel.nx // 2]) - 4.40) < 0.01
    assert resolve_lam_dt_physics(sp_rel) == (0.5, 10)


def test_nested_parent_wx1_bbox_guard_and_gpu_smoke(tmp_path: Path) -> None:
    """Verify parent-WX1 -> child nesting enforces bbox containment and runs a 16x16 GPU nested forecast cleanly."""
    _require_cuda()
    import json
    from tempest_v2.ic_builder import _empty_surface_state_for_spec
    from tempest_v2.projection import LCCProjection, _make_lcc_domain
    from tempest_v2.runner import (
        prepare_parent_wx1_ic_and_lbc,
        run_nested_child_lam_pipeline,
        write_forecast_wx1,
    )

    vgrid = VerticalGrid(nz=16, z_top_m=18_000.0, stretch_power=1.4)
    proj = LCCProjection(lat1_deg=50.0, lat2_deg=54.0, lat0_deg=52.0, lon0_deg=5.0)
    parent_spec = _make_lcc_domain(
        "mini_parent_2p5km",
        ny=16,
        nx=16,
        dx_m=2500.0,
        projection=proj,
        vertical=vgrid,
        center_lat_deg=52.0,
        center_lon_deg=5.0,
    )
    parent_hs = np.zeros((16, 16), dtype=np.float64)
    st_p = {
        "u": np.full((16, 16, 17), 8.0, dtype=np.float32),
        "v": np.full((16, 17, 16), 2.0, dtype=np.float32),
        "w": np.zeros((17, 16, 16), dtype=np.float32),
        "theta_p": np.zeros((16, 16, 16), dtype=np.float32),
        "pi_p": np.zeros((16, 16, 16), dtype=np.float32),
        "qv": np.full((16, 16, 16), 0.006, dtype=np.float32),
        "qc": np.zeros((16, 16, 16), dtype=np.float32),
        "qr": np.zeros((16, 16, 16), dtype=np.float32),
        "qi": np.zeros((16, 16, 16), dtype=np.float32),
        "qs": np.zeros((16, 16, 16), dtype=np.float32),
        "qg": np.zeros((16, 16, 16), dtype=np.float32),
    }
    sf_p = _empty_surface_state_for_spec(parent_spec)
    sf_p["t2m"].fill(286.0)
    sf_p["t_skin"].fill(286.0)
    sf_p["soil_t"].fill(286.0)
    sf_p["u10m"].fill(5.0)
    sf_p["v10m"].fill(1.0)

    parent_dir = tmp_path / "parent_run"
    d3_dir = parent_dir / "d3"
    t0 = datetime.datetime(2024, 6, 1, 0, 0, tzinfo=datetime.timezone.utc)
    p0 = write_forecast_wx1(d3_dir / "forecast_mini_parent_T+000h.wx1", t0, 0.0, parent_spec, parent_hs, st_p, sf_p)
    t1 = t0 + datetime.timedelta(hours=1)
    p1 = write_forecast_wx1(d3_dir / "forecast_mini_parent_T+001h.wx1", t1, 1.0, parent_spec, parent_hs, st_p, sf_p)
    (parent_dir / "manifest.json").write_text(
        json.dumps({"domain": parent_spec.name, "lam": {"output_paths": [str(p0), str(p1)]}}),
        encoding="utf-8",
    )

    slv_tmp = NonHydrostaticGPUSolver(
        vgrid, dx_m=500.0, dy_m=500.0, hs_m=np.zeros((16, 16)), bc_x=1, bc_y=1, has_moist=True, has_physics=True
    )
    try:
        child_static = slv_tmp.default_surface_static(lat_deg=52.0, lon_deg=5.0, lsm=1.0)
    finally:
        slv_tmp.close()

    # 1. Out-of-bounds child raises clear ValueError
    oob_child = _make_lcc_domain(
        "mini_oob_5km", ny=16, nx=16, dx_m=5000.0, projection=proj, vertical=vgrid, center_lat_deg=52.0, center_lon_deg=5.0
    )
    with pytest.raises(ValueError, match="outside parent bbox"):
        prepare_parent_wx1_ic_and_lbc(
            parent_dir,
            oob_child,
            np.zeros((16, 16), dtype=np.float64),
            child_static,
            tmp_path / "lbc_oob",
            forecast_hours=1.0,
        )

    # 2. Contained 500m child runs GPU forecast nested directly from parent WX-1 files
    child_spec = _make_lcc_domain(
        "mini_child_500m", ny=16, nx=16, dx_m=500.0, projection=proj, vertical=vgrid, center_lat_deg=52.0, center_lon_deg=5.0
    )
    child_run_dir = tmp_path / "child_500m_run"
    summary = run_nested_child_lam_pipeline(
        parent_dir,
        lam_spec=child_spec,
        forecast_hours=0.1,
        nz=16,
        dt_s=2.0,
        physics_every=5,
        run_dir=child_run_dir,
        lam_static=(np.zeros((16, 16), dtype=np.float64), child_static),
        enable_ocean_si3=False,
        show_progress=False,
        log_steps=False,
        cy46_physics=True,
        pbl_last=True,
    )
    mf = json.loads(Path(summary["manifest_path"]).read_text(encoding="utf-8"))
    assert mf["mode"] == "lam_nested" and mf["ic_source"] == "parent_wx1"
    outs = summary["lam"]["output_paths"]
    assert len(outs) >= 1 and Path(outs[0]).is_file()
    with wx1.open_dataset(outs[0]) as ds_out:
        t2m_vals = np.asarray(ds_out["t2m"].values, dtype=np.float64)
        assert np.all(np.isfinite(t2m_vals)) and 270.0 < float(t2m_vals.mean()) < 305.0



def test_brabant_and_biesbosch_50m_presets_and_edge_margins():
    from tempest_v2.cuda_bridge import DEFAULT_MAX_VRAM_BYTES, plan_horizontal_tiling
    from tempest_v2.projection import resolve_lam_dt_physics

    expected = [
        ("lam_nl_500m", ("heel_nl_500m", "nl_only_500m"), (700, 620), 500.0, 2.0, 10),
        ("lam_brabant_250m", ("brabant_250m", "noord_brabant_250m"), (440, 680), 250.0, 1.0, 10),
        ("lam_brabant_200m", ("brabant_200m", "noord_brabant_200m"), (550, 850), 200.0, 0.8, 10),
        ("lam_brabant_100m", ("brabant_100m", "noord_brabant_100m"), (1100, 1700), 100.0, 0.5, 10),
        (
            "lam_brabant_biesbosch_50m",
            ("brabant_biesbosch_50m", "biesbosch_50m", "biesbosch_breda_tilburg_50m"),
            (1080, 1000),
            50.0,
            0.25,
            10,
        ),
    ]

    specs = {}
    for canonical, aliases, (ny_exp, nx_exp), dx_exp, dt_exp, phys_exp in expected:
        spec = get_domain_spec(canonical, nz=65)
        specs[canonical] = spec
        assert spec.name == canonical
        assert (spec.ny, spec.nx, spec.nz) == (ny_exp, nx_exp, 65)
        assert spec.dx_m == pytest.approx(dx_exp)

        dt_resolved, phys_resolved = resolve_lam_dt_physics(spec)
        assert dt_resolved == pytest.approx(dt_exp)
        assert phys_resolved == phys_exp

        nt_y, nt_x, est_bytes = plan_horizontal_tiling(
            65, spec.ny, spec.nx, moist=True, has_lbc=True, has_physics=True
        )
        assert nt_y >= 1 and nt_x >= 1
        assert est_bytes <= DEFAULT_MAX_VRAM_BYTES

        for alias in aliases:
            alias_spec = get_domain_spec(alias, nz=65)
            assert alias_spec.name == canonical
            assert (alias_spec.ny, alias_spec.nx) == (ny_exp, nx_exp)

    # All regional sub-km presets must sit strictly inside d3_nl_2p5km;
    # the 50 m Biesbosch-Tilburg-Breda domain must also sit inside lam_brabant_250m.
    nl_parent = get_domain_spec("d3_nl_2p5km", nz=65)
    for canonical, spec in specs.items():
        px, py = nl_parent.projection.latlon_to_xy(nl_parent.lat2d, nl_parent.lon2d)
        cx, cy = nl_parent.projection.latlon_to_xy(spec.lat2d, spec.lon2d)
        assert float(cx.min()) > float(px.min()) + nl_parent.dx_m, canonical
        assert float(cx.max()) < float(px.max()) - nl_parent.dx_m, canonical
        assert float(cy.min()) > float(py.min()) + nl_parent.dx_m, canonical
        assert float(cy.max()) < float(py.max()) - nl_parent.dx_m, canonical

    brabant_250m = specs["lam_brabant_250m"]
    biesbosch_50m = specs["lam_brabant_biesbosch_50m"]
    bx_p, by_p = brabant_250m.projection.latlon_to_xy(brabant_250m.lat2d, brabant_250m.lon2d)
    bx_c, by_c = brabant_250m.projection.latlon_to_xy(biesbosch_50m.lat2d, biesbosch_50m.lon2d)
    assert float(bx_c.min()) > float(bx_p.min()) + 5000.0
    assert float(bx_c.max()) < float(bx_p.max()) - 5000.0
    assert float(by_c.min()) > float(by_p.min()) + 5000.0
    assert float(by_c.max()) < float(by_p.max()) - 5000.0

    # Every requested place in Biesbosch/Geertruidenberg/Made/Breda/Hulten/Tilburg/Goirle/Hilvarenbeek
    # must lie at least 5.0 km inside the outer edge (LBC relaxation rim = 16 * 50 m = 0.80 km).
    gx_m, gy_m = biesbosch_50m.projection.latlon_to_xy(biesbosch_50m.lat2d, biesbosch_50m.lon2d)
    targets = {
        "Biesbosch_NW_Dordtse": (51.830, 4.650),
        "Biesbosch_NO_Werkendam": (51.810, 4.860),
        "Geertruidenberg": (51.701, 4.860),
        "Made": (51.679, 4.793),
        "Breda_west_Prinsenbeek": (51.590, 4.700),
        "Hulten_Gilze_Rijen": (51.566, 4.933),
        "Tilburg_oost_Berkel_Enschot": (51.575, 5.150),
        "Goirle_zuid": (51.500, 5.060),
        "Hilvarenbeek_ZO_Esbeek": (51.445, 5.200),
    }
    lbc_rim_km = 16.0 * biesbosch_50m.dx_m / 1000.0
    assert lbc_rim_km == pytest.approx(0.80)
    for place, (lat_p, lon_p) in targets.items():
        px_m, py_m = biesbosch_50m.projection.latlon_to_xy(np.array([lat_p]), np.array([lon_p]))
        margin_km = min(
            float(px_m[0]) - float(gx_m.min()),
            float(gx_m.max()) - float(px_m[0]),
            float(py_m[0]) - float(gy_m.min()),
            float(gy_m.max()) - float(py_m[0]),
        ) / 1000.0
        assert margin_km >= 5.0, f"{place} edge margin {margin_km:.2f} km < 5.0 km"
