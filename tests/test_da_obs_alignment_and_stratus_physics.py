"""Verification tests for cycle-aligned live KNMI/DWD/METAR ingestion, MSLP loading,
ECMWF tclw/tciw cloud condensate initialization, and HARATU moist N2 + cloud-top LW TKE.
"""

from __future__ import annotations

import datetime
import io
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

import wx1

from tempest_v2.cuda_bridge import NonHydrostaticGPUSolver
from tempest_v2.ic_builder import _distribute_ecmwf_column_condensate
from tempest_v2.ingest_dwd_poi import ingest_dwd_poi_observations
from tempest_v2.ingest_knmi_observations import (
    KNMI_OPEN_DATA_ANONYMOUS_KEY,
    _parse_knmi_filename_utc,
    fetch_latest_knmi_file_url,
    get_knmi_api_key,
)
from tempest_v2.ingest_obs_global import AtmosphericObservation, save_observations_wx1
from tempest_v2.projection import KAPPA, P0_PA, R_D, VerticalGrid, get_domain_spec
from tempest_v2.verification import load_station_obs_wx1


def _fake_http_response(payload: bytes):
    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    return _Resp(payload)


def test_knmi_target_cycle_selection_and_public_fallback(monkeypatch, tmp_path):
    assert _parse_knmi_filename_utc("KMDS__OPER_P___10M_OBS_L2_202612030000.nc") == datetime.datetime(
        2026, 12, 3, 0, 0, tzinfo=datetime.timezone.utc
    )

    monkeypatch.delenv("KNMI_API_KEY", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "nohome"))
    monkeypatch.chdir(tmp_path)
    assert get_knmi_api_key(allow_anonymous_fallback=True) == KNMI_OPEN_DATA_ANONYMOUS_KEY
    assert get_knmi_api_key(allow_anonymous_fallback=False) is None

    mock_files = {
        "files": [
            {"filename": "KMDS__OPER_P___10M_OBS_L2_202612030240.nc"},
            {"filename": "KMDS__OPER_P___10M_OBS_L2_202612030130.nc"},
            {"filename": "KMDS__OPER_P___10M_OBS_L2_202612030000.nc"},
            {"filename": "KMDS__OPER_P___10M_OBS_L2_202612022350.nc"},
        ]
    }
    requested_urls = []

    def _fake_urlopen(req, timeout=12):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        requested_urls.append(url)
        if url.endswith("/url"):
            fname = url.split("/files/")[1].split("/url")[0]
            return _fake_http_response(json.dumps({"temporaryDownloadUrl": f"https://dl.example/{fname}"}).encode())
        return _fake_http_response(json.dumps(mock_files).encode())

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    dl_url, fname = fetch_latest_knmi_file_url(
        "dummy-key",
        target_time_utc=datetime.datetime(2026, 12, 3, 0, 0, tzinfo=datetime.timezone.utc),
    )
    assert fname == "KMDS__OPER_P___10M_OBS_L2_202612030000.nc"
    assert dl_url == "https://dl.example/KMDS__OPER_P___10M_OBS_L2_202612030000.nc"
    assert all("orderBy=filename" not in u for u in requested_urls)

    # Also verify historical startAfterFilename seek query works without orderBy=filename
    dl_old, fname_old = fetch_latest_knmi_file_url(
        "dummy-key",
        target_time_utc=datetime.datetime(2026, 12, 2, 12, 0, tzinfo=datetime.timezone.utc),
    )
    assert any("startAfterFilename=" in u and "orderBy=filename" not in u for u in requested_urls)


def test_dwd_poi_bbox_prioritization_and_target_row(monkeypatch, tmp_path):
    import tempest_v2.ingest_dwd_poi as dwd_mod

    monkeypatch.setattr(
        dwd_mod,
        "load_dwd_station_coordinates",
        lambda: {
            "01008": (78.246, 15.466, 28.0),   # Svalbard (outside bbox)
            "10513": (50.865, 7.158, 92.0),    # Koeln-Bonn (inside bbox, after Svalbard alphabetically)
            "99999": (51.500, -1.500, 50.0),   # West of prime meridian (must stay negative lon!)
        },
    )

    html = '<a href="01008-BEOB.csv"></a><a href="10513-BEOB.csv"></a><a href="99999-BEOB.csv"></a>'
    # CSV where newest row is 02:00Z but target 00:00Z is on row index 2 of data!
    header = "h0;h1;h2\nu0;u1;u2\nd0;d1;d2\n"
    def _make_row(hh, tc, p_hpa):
        cols = ["---"] * 38
        cols[0] = "03.12.26"
        cols[1] = f"{hh:02d}:00"
        cols[9] = f"{tc:.1f}".replace(".", ",")
        cols[22] = "120"
        cols[23] = "9,0"
        cols[36] = f"{p_hpa:.1f}".replace(".", ",")
        return ";".join(cols)

    csv_10513 = header + "\n".join([_make_row(2, 5.5, 1033.2), _make_row(1, 5.2, 1032.8), _make_row(0, 4.9, 1032.0)])
    csv_99999 = header + _make_row(0, 9.0, 1029.5)
    csv_01008 = header + _make_row(0, -10.0, 1012.0)

    def _fake_urlopen(req, timeout=15):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.endswith("/poi/"):
            return _fake_http_response(html.encode())
        if url.endswith("10513-BEOB.csv"):
            return _fake_http_response(csv_10513.encode())
        if url.endswith("99999-BEOB.csv"):
            return _fake_http_response(csv_99999.encode())
        return _fake_http_response(csv_01008.encode())

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    out_dir = tmp_path / "20261203_0249Z" / "sfc"
    target_dt = datetime.datetime(2026, 12, 3, 0, 0, tzinfo=datetime.timezone.utc)
    n_obs = ingest_dwd_poi_observations(
        out_dir,
        max_stations=2,  # Would have dropped 10513 and 99999 alphabetically without bbox priority!
        da_hours=6.0,
        target_time_utc=target_dt,
        domain_bbox=(47.5, 57.5, -4.5, 13.5),
    )
    assert n_obs == 2

    with wx1.open_dataset(out_dir / "dwd_poi_obs.wx1") as ds:
        press = np.asarray(ds["pressure"].values, dtype=np.float64)
    with wx1.open_dataset(out_dir / "dwd_poi_obs_lon.wx1") as ds:
        lons = np.asarray(ds["lon"].values, dtype=np.float64)
    with wx1.open_dataset(out_dir / "dwd_poi_obs_time.wx1") as ds:
        times = np.asarray(ds["time"].values, dtype=np.float64)

    assert np.all(lons <= 180.0) and np.any(lons < 0.0)
    assert np.any(np.isclose(press, 103200.0, atol=5.0))
    assert np.allclose(times, target_dt.timestamp(), atol=1.0)


def test_metar_mslp_and_strict_surface_time_window(tmp_path):
    spec = get_domain_spec("d3_nl_2p5km", nz=65)
    t0 = datetime.datetime(2026, 12, 3, 0, 0, tzinfo=datetime.timezone.utc)
    obs_root = tmp_path / "20261203_0249Z"
    sfc = obs_root / "sfc"

    obs = [
        AtmosphericObservation(
            station_id="EHGR_00Z",
            obs_type="METAR",
            latitude=51.567,
            longitude=4.932,
            elevation_m=15.0,
            pressure_pa=103_200.0,
            temp_k=281.15,
            dewpoint_k=280.15,
            u_wind_ms=1.5,
            v_wind_ms=2.0,
            obs_time_epoch=t0.timestamp(),
        ),
        AtmosphericObservation(
            station_id="EHEH_STALE",
            obs_type="METAR",
            latitude=51.450,
            longitude=5.375,
            elevation_m=22.0,
            pressure_pa=103_400.0,
            temp_k=280.15,
            dewpoint_k=279.15,
            u_wind_ms=1.0,
            v_wind_ms=1.5,
            obs_time_epoch=(t0 + datetime.timedelta(hours=3)).timestamp(),
        ),
        AtmosphericObservation(
            station_id="EHWO_UNDATED",
            obs_type="METAR",
            latitude=51.449,
            longitude=4.342,
            elevation_m=19.0,
            pressure_pa=103_200.0,
            temp_k=281.65,
            dewpoint_k=279.65,
            u_wind_ms=0.5,
            v_wind_ms=0.5,
            obs_time_epoch=None,  # Must be rejected for t0 because parent dir is 02:49Z (>0.75h)
        ),
    ]
    save_observations_wx1(obs, sfc / "global_metars.wx1")

    obs_list, stn_rows = load_station_obs_wx1(obs_root, spec, valid_time_utc=t0)
    assert len(stn_rows) == 1
    assert stn_rows[0]["lat"] == pytest.approx(51.567, abs=1e-3)
    assert stn_rows[0]["mslp_pa"] == pytest.approx(103_200.0, abs=10.0)
    assert any(o.var_type == "ps" for o in obs_list)


def test_ecmwf_tclw_tciw_mass_conserving_init():
    spec = get_domain_spec("lam_brabant_250m", nz=65)
    vg = spec.vertical
    hs = np.zeros((spec.ny, spec.nx), dtype=np.float64)
    # Build small subgrid slice via 4x4 domain spec? No, test directly on small synthetic DomainSpec-like grid via d3_nl_2p5km slice
    # Better: use actual VerticalGrid on a 4x4 grid matching DomainSpec attributes used by _distribute_ecmwf_column_condensate
    class _MiniSpec:
        def __init__(self, vg_ref):
            self.vertical = vg_ref
            self.nz = vg_ref.nz
            self.ny = 4
            self.nx = 4

    mini = _MiniSpec(vg)
    hs_4 = np.full((4, 4), 15.0, dtype=np.float64)
    _, z_s, g_s = vg.heights_3d(hs_4)
    dz = g_s * vg.dzeta[:, None, None]
    ref = VerticalGrid.reference_state(z_s)
    z1d = z_s[:, 0, 0]
    t_prof = np.interp(z1d, [0, 750, 3000, 10000, 20000], [281.15, 280.0, 260.0, 223.0, 215.0])
    rh_prof = np.interp(z1d, [0, 400, 800, 1500, 5000, 9000, 20000], [0.90, 0.96, 0.99, 0.70, 0.96, 0.95, 0.30])
    p_prof = ref["p_bar"][:, 0, 0]
    pi_prof = ref["pi_bar"][:, 0, 0]
    th_prof = t_prof / pi_prof
    es_w = 611.2 * np.exp(17.67 * (t_prof - 273.15) / np.maximum(t_prof - 29.65, 1.0))
    qs_w = 0.62198 * es_w / np.maximum(p_prof - 0.378 * es_w, 10.0)
    qv_prof = rh_prof * qs_w

    state: Dict[str, np.ndarray] = {
        "theta_p": np.broadcast_to((th_prof - ref["theta_bar"][:, 0, 0])[:, None, None], (65, 4, 4)).astype(np.float32).copy(),
        "pi_p": np.zeros((65, 4, 4), dtype=np.float32),
        "qv": np.broadcast_to(qv_prof[:, None, None], (65, 4, 4)).astype(np.float32).copy(),
        "qc": np.zeros((65, 4, 4), dtype=np.float32),
        "qi": np.zeros((65, 4, 4), dtype=np.float32),
    }

    tclw = np.full((4, 4), 0.120, dtype=np.float64)  # 120 g/m^2
    tciw = np.full((4, 4), 0.045, dtype=np.float64)  # 45 g/m^2
    _distribute_ecmwf_column_condensate(mini, hs_4, state, tclw, tciw)

    rho = p_prof[:, None, None] / (R_D * np.maximum(100.0, t_prof[:, None, None] * (1.0 + 0.608 * state["qv"])))
    lwp_col = float(np.sum(rho[:, 0, 0] * dz[:, 0, 0] * state["qc"][:, 0, 0]))
    iwp_col = float(np.sum(rho[:, 0, 0] * dz[:, 0, 0] * state["qi"][:, 0, 0]))
    assert np.all(state["qc"] >= 0.0) and np.all(state["qi"] >= 0.0)
    assert lwp_col == pytest.approx(0.120, rel=0.05)
    assert iwp_col == pytest.approx(0.045, rel=0.05)
    assert np.max(state["qc"][0]) == 0.0  # Keep k=0 surface layer free of fake init stratus


def _run_stratus_or_fog_column(init_qc_kgm2: float, t0_k: float, rh_low: float, rh_mid: float):
    spec = get_domain_spec("d3_nl_2p5km", nz=65)
    vg = spec.vertical
    hs = np.full((8, 8), 15.0, dtype=np.float64)
    _, z_s, _ = vg.heights_3d(hs)
    ref = vg.reference_state(z_s)
    z1d = z_s[:, 0, 0]

    s = NonHydrostaticGPUSolver(vgrid=vg, hs_m=hs, dx_m=2500.0, dy_m=2500.0, has_moist=True, has_physics=True, bc_x=0, bc_y=0)
    st = s.empty_state()
    t_prof = np.interp(z1d, [0, 300, 750, 1500, 3000, 5500, 10000, 20000], [t0_k, t0_k - 0.25, t0_k - 0.65, t0_k - 4.15, 269.5, 255.0, 223.0, 215.0])
    rh_prof = np.interp(z1d, [0, 300, 750, 1200, 1800, 3000, 10000], [rh_low, rh_mid, rh_mid, 0.90 if init_qc_kgm2 > 0 else 0.35, 0.65 if init_qc_kgm2 > 0 else 0.30, 0.45, 0.25])

    p_prof = np.zeros_like(z1d)
    p_prof[0] = 103100.0 * np.exp(-9.80665 * (z1d[0] - 15.0) / (R_D * t_prof[0]))
    for k in range(1, len(z1d)):
        p_prof[k] = p_prof[k - 1] * np.exp(-9.80665 * (z1d[k] - z1d[k - 1]) / (R_D * 0.5 * (t_prof[k - 1] + t_prof[k])))
    pi_prof = (p_prof / P0_PA) ** KAPPA
    th_prof = t_prof / pi_prof
    es = 611.21 * np.exp(17.502 * (t_prof - 273.15) / (t_prof - 273.15 + 240.97))
    qv_prof = rh_prof * (0.622 * es / (p_prof - 0.378 * es))

    st["theta_p"][:] = (th_prof[:, None, None] - ref["theta_bar"]).astype(np.float32)
    st["pi_p"][:] = (pi_prof[:, None, None] - ref["pi_bar"]).astype(np.float32)
    st["qv"][:] = qv_prof[:, None, None].astype(np.float32)
    st["u"][:] = 3.0
    st["v"][:] = 2.0
    if init_qc_kgm2 > 0.0:
        mask = (z1d >= 350.0) & (z1d <= 950.0)
        rho1d = p_prof / (R_D * t_prof)
        col_mass = float(np.sum(rho1d[mask] * vg.dzeta[mask]))
        st["qc"][mask, :, :] = float(init_qc_kgm2 / col_mass)

    sstatic = s.default_surface_static()
    sstatic["lat_deg"][:] = 51.57
    sstatic["lon_deg"][:] = 4.93
    sstatic["lsm"][:] = 1.0
    sstatic["z0m_base"][:] = 0.15
    sstatic["veg_frac"][:] = 0.65

    sstate = s.empty_surface_state()
    sstate["t_skin"][:] = t0_k
    sstate["soil_t"][:] = np.array([t0_k, t0_k - 0.5, t0_k - 1.0, 284.0], dtype=np.float64)[:, None, None]
    sstate["soil_m"][:] = 0.35

    s.set_physics_config(
        enable_radiation=True,
        enable_surface=True,
        enable_pbl=True,
        enable_microphysics=True,
        julian_day=337.0,
        utc_seconds=0.0,
        cy46_physics=True,
        pbl_last=True,
    )
    s.set_surface_static(sstatic)
    s.upload_surface(sstate)
    s.upload_state(st)
    s.step_physics(36.0, n_steps=300)  # 3 hours nocturnal
    st_out = s.download_state()
    sf_out = s.download_surface()
    s.close()
    rho1d = p_prof / (R_D * t_prof)
    lwp_out = float(np.sum(rho1d * vg.dzeta * st_out["qc"][:, 4, 4])) * 1000.0
    return {
        "t2m_c": float(sf_out["t2m"][4, 4]) - 273.15,
        "lw_down": float(sf_out["lw_down"][4, 4]),
        "lwp_gm2": lwp_out,
        "tke_cloud_max": float(np.max(st_out["tke"][3:10, 4, 4])),
        "all_finite": all(bool(np.all(np.isfinite(v))) for v in st_out.values()),
    }


def test_gpu_haratu_moist_stratus_sustains_tke_and_prevents_cold_bias():
    cold_start_qc0 = _run_stratus_or_fog_column(init_qc_kgm2=0.0, t0_k=281.15, rh_low=0.94, rh_mid=0.98)
    stratus_ic = _run_stratus_or_fog_column(init_qc_kgm2=0.070, t0_k=281.15, rh_low=0.94, rh_mid=0.98)
    clear_sky_frost = _run_stratus_or_fog_column(init_qc_kgm2=0.0, t0_k=272.15, rh_low=0.65, rh_mid=0.45)

    assert cold_start_qc0["all_finite"] and stratus_ic["all_finite"] and clear_sky_frost["all_finite"]
    # Moist N2_m + cloud-top LW radiative TKE must keep stratus turbulence active (vs prior 1e-4 floor)
    assert stratus_ic["tke_cloud_max"] > 0.01
    # Initializing ECMWF tclw + active stratus mixing prevents nocturnal T2m cold drop (>= +0.25 K over qc=0)
    assert stratus_ic["t2m_c"] - cold_start_qc0["t2m_c"] >= 0.25
    assert cold_start_qc0["t2m_c"] > 7.30
    assert stratus_ic["t2m_c"] > 7.55
    assert stratus_ic["lwp_gm2"] < 260.0
    # Clear-sky radiative cooling regime (qc = 0) stays completely unaffected and still cools below freezing
    assert clear_sky_frost["lwp_gm2"] < 1.0
    assert clear_sky_frost["t2m_c"] < -1.0
