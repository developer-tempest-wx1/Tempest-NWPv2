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
