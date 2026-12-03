"""Tests for Copernicus Marine 013_030 ingest, DA prefix/time-window fixes, Ocean 3D T/S NaN-safety, and Huber-VarQC."""

from __future__ import annotations

import datetime
import io
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import wx1

from tempest_v2.da.balance import BalanceOperator
from tempest_v2.da.var3d import (
    RecursiveSpatialFilter,
    Var3DConfig,
    VarObservation,
    VarObservationOperator,
    solve_3dvar_pcg,
)
from tempest_v2.ingest_marine import DEFAULT_ARGO_DEPTHS_M, ingest_full_marine_observations
from tempest_v2.ingest_radiosondes import (
    _parse_dwd_bufr_filename_utc,
    fetch_latest_radiosonde_bufr_files,
    ingest_radiosonde_soundings,
)
from tempest_v2.ocean_si3_bridge import NemoSi3GPUSolver
from tempest_v2.projection import VerticalGrid, get_domain_spec
from tempest_v2.verification import load_station_obs_wx1


def _fake_http_response(payload: bytes):
    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    return _Resp(payload)


def test_cmems_013_030_ingest_qc_si_and_ocean_bridge(monkeypatch, tmp_path):
    """Verify CMEMS 013_030 QC flags, SI conversions, shallow-profile NaN safety, and 3D-Var + OceanSI3 ingestion."""
    spec = get_domain_spec("d3", nz=16)
    c_lat = float(spec.lat2d[spec.ny // 2, spec.nx // 2])
    c_lon = float(spec.lon2d[spec.ny // 2, spec.nx // 2])

    ref_dt = datetime.datetime(2026, 12, 3, 0, 0, tzinfo=datetime.timezone.utc)
    rows = [
        # Good SST (depth 0m) and deeper mooring level (25m) -> 8.5 C & 8.0 C
        {"variable": "TEMP", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-03T00:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 8.5, "value_qc": 1},
        {"variable": "TEMP", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-03T00:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 25.0, "value": 8.0, "value_qc": 2},
        # Bad QC=4 temperature spike MUST be dropped
        {"variable": "TEMP", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-03T00:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 5.0, "value": 39.9, "value_qc": 4},
        # Good marine salinity (34.2 PSU) + freshwater estuary sample (0.06 PSU -> must be filtered out for ocean)
        {"variable": "PSAL", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-03T00:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 34.2, "value_qc": 1},
        {"variable": "PSAL", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-03T00:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 25.0, "value": 34.6, "value_qc": 1},
        {"variable": "PSAL", "platform_id": "RIVER1", "platform_type": "TG", "time": "2026-12-03T00:00:00Z", "longitude": c_lon + 0.1, "latitude": c_lat, "depth": 0.0, "value": 0.06, "value_qc": 1},
        {"variable": "TEMP", "platform_id": "RIVER1", "platform_type": "TG", "time": "2026-12-03T00:00:00Z", "longitude": c_lon + 0.1, "latitude": c_lat, "depth": 0.0, "value": 6.0, "value_qc": 1},
        # Surface atmospheric met: ATMS (1024.0 hPa -> 102400 Pa), DRYT (7.0 C -> 280.15 K), DEWT (5.0 C -> 278.15 K), WSPD/WDIR (10 m/s from 270 -> u=+10, v=0)
        {"variable": "ATMS", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-03T00:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 1024.0, "value_qc": 1},
        {"variable": "DRYT", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-03T00:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 7.0, "value_qc": 1},
        {"variable": "DEWT", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-03T00:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 5.0, "value_qc": 1},
        {"variable": "WSPD", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-03T00:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 10.0, "value_qc": 1},
        {"variable": "WDIR", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-03T00:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 270.0, "value_qc": 1},
    ]
    fake_cmems = types.SimpleNamespace(read_dataframe=lambda **kwargs: pd.DataFrame(rows))
    monkeypatch.setitem(sys.modules, "copernicusmarine", fake_cmems)

    import tempest_v2.ingest_marine as im
    monkeypatch.setattr(im, "fetch_ndbc_buoys", lambda: [])
    monkeypatch.setattr(im, "fetch_noaa_dart_buoys", lambda max_buoys=45: [])
    monkeypatch.setattr(
        im,
        "fetch_coriolis_argo_daily_profiles",
        lambda *args, **kwargs: (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.zeros((0, len(DEFAULT_ARGO_DEPTHS_M))),
            np.zeros((0, len(DEFAULT_ARGO_DEPTHS_M))),
        ),
    )

    marine_dir = tmp_path / "marine"
    res = ingest_full_marine_observations(
        marine_dir,
        target_time_utc=ref_dt,
        domain_bbox=(c_lat - 2.0, c_lat + 2.0, c_lon - 2.0, c_lon + 2.0),
        da_hours=3.0,
    )
    assert res["cmems_surface_platforms"] == 2
    assert res["cmems_ocean_profiles"] == 1

    # Verify depth NaN cutoff (shallow 0-25m mooring must NOT fill 80m..2000m!)
    with wx1.open_dataset(marine_dir / "argo_ocean_profiles_temp.wx1") as ds:
        t3d = np.asarray(ds["temperature"].values, dtype=np.float64)
        assert np.isfinite(t3d[0, 0]) and abs(t3d[0, 0] - (8.4 + 273.15)) < 0.5
        assert np.all(np.isnan(t3d[0, 5:]))  # depths >= 80 m are NaN

    # Verify load_station_obs_wx1 ingests SST, Ps, T2m, qv2m, u_geo, v_geo from marine_buoy_obs
    obs_list, _ = load_station_obs_wx1(tmp_path, spec, valid_time_utc=ref_dt, enable_titan_qc=False)
    marine_obs = [o for o in obs_list if o.station_id.startswith("marine_")]
    sst_vals = [o.value for o in marine_obs if o.var_type == "sst"]
    assert any(abs(v - 281.65) < 0.05 for v in sst_vals)
    assert any(abs(v - 279.15) < 0.05 for v in sst_vals)
    assert not any(v > 305.0 for v in sst_vals)  # QC=4 (39.9 C = 313.05 K) must be dropped
    by_vt = {o.var_type: o.value for o in marine_obs if o.var_type != "sst"}
    assert {"ps", "t2m", "qv2m", "u_geo", "v_geo"}.issubset(by_vt.keys())
    assert abs(by_vt["ps"] - 102400.0) < 5.0
    assert abs(by_vt["t2m"] - 280.15) < 0.05
    assert abs(by_vt["u_geo"] - 10.0) < 0.2
    assert abs(by_vt["v_geo"]) < 0.2

    # Verify OceanSI3 (NemoSi3GPUSolver) assimilates shallow 3D profile cleanly with zero NaNs
    lsm = np.zeros((spec.ny, spec.nx), dtype=np.float32)
    bathy = np.full((spec.ny, spec.nx), 150.0, dtype=np.float32)
    bridge = NemoSi3GPUSolver(
        spec,
        {"lsm": lsm, "bathy_depth_m": bathy},
        nz=10,
        dz_m=np.full(10, 15.0, dtype=np.float64),
    )
    surf_state = {
        "sst_bulk": np.full((spec.ny, spec.nx), 285.0, dtype=np.float32),
        "t2m": np.full((spec.ny, spec.nx), 285.0, dtype=np.float32),
        "sea_ice_frac": np.zeros((spec.ny, spec.nx), dtype=np.float32),
        "sea_ice_thick": np.zeros((spec.ny, spec.nx), dtype=np.float32),
    }
    ost = bridge.init_from_atmosphere_and_osisaf(surf_state, obs_dir=tmp_path)
    if hasattr(bridge, "close"):
        bridge.close()
    assert np.all(np.isfinite(ost["temp_k"]))
    assert np.all(np.isfinite(ost["sal_psu"]))
    # Top 15m cell near station must pull toward observed ~281.5 K (down from 285 K)
    jc, ic = spec.ny // 2, spec.nx // 2
    assert float(ost["temp_k"][0, jc, ic]) < 283.0


def test_da_loader_reads_eumetsat_mtg_amv_and_sondehub_batch_without_duplicates(tmp_path):
    """Verify load_station_obs_wx1 loads eumetsat_mtg_amv and sondehub_batch_soundings cleanly."""
    spec = get_domain_spec("d3", nz=16)
    c_lat = float(spec.lat2d[spec.ny // 2, spec.nx // 2])
    c_lon = float(spec.lon2d[spec.ny // 2, spec.nx // 2])
    ts = datetime.datetime(2026, 12, 3, 0, 0, tzinfo=datetime.timezone.utc).timestamp()

    sat_dir = tmp_path / "satellite"
    upa_dir = tmp_path / "upperair"
    sat_dir.mkdir(parents=True)
    upa_dir.mkdir(parents=True)

    # Write eumetsat_mtg_amv_*.wx1 (exact format produced by ingest_satellite.py)
    wx1.write_array(sat_dir / "eumetsat_mtg_amv_u_wind.wx1", np.array([12.5], dtype=np.float32), dataset_id="u", variable_path="u_wind", dimensions=["n"])
    wx1.write_array(sat_dir / "eumetsat_mtg_amv_v_wind.wx1", np.array([-3.2], dtype=np.float32), dataset_id="v", variable_path="v_wind", dimensions=["n"])
    wx1.write_array(sat_dir / "eumetsat_mtg_amv_pressure.wx1", np.array([50000.0], dtype=np.float32), dataset_id="p", variable_path="pressure", dimensions=["n"])
    wx1.write_array(sat_dir / "eumetsat_mtg_amv_latitude.wx1", np.array([c_lat], dtype=np.float32), dataset_id="lat", variable_path="latitude", dimensions=["n"])
    wx1.write_array(sat_dir / "eumetsat_mtg_amv_longitude.wx1", np.array([c_lon], dtype=np.float32), dataset_id="lon", variable_path="longitude", dimensions=["n"])
    wx1.write_array(sat_dir / "eumetsat_mtg_amv_time.wx1", np.array([ts], dtype=np.float64), dataset_id="t", variable_path="time", dimensions=["n"])

    # Write sondehub_batch_soundings*.wx1
    wx1.write_array(upa_dir / "sondehub_batch_soundings.wx1", np.array([70000.0], dtype=np.float32), dataset_id="p", variable_path="pressure", dimensions=["n"])
    wx1.write_array(upa_dir / "sondehub_batch_soundings_lat.wx1", np.array([c_lat], dtype=np.float32), dataset_id="lat", variable_path="lat", dimensions=["n"])
    wx1.write_array(upa_dir / "sondehub_batch_soundings_lon.wx1", np.array([c_lon], dtype=np.float32), dataset_id="lon", variable_path="lon", dimensions=["n"])
    wx1.write_array(upa_dir / "sondehub_batch_soundings_temp.wx1", np.array([265.0], dtype=np.float32), dataset_id="temp", variable_path="temp", dimensions=["n"])
    wx1.write_array(upa_dir / "sondehub_batch_soundings_u_wind.wx1", np.array([15.0], dtype=np.float32), dataset_id="u", variable_path="u_wind", dimensions=["n"])
    wx1.write_array(upa_dir / "sondehub_batch_soundings_v_wind.wx1", np.array([4.0], dtype=np.float32), dataset_id="v", variable_path="v_wind", dimensions=["n"])
    wx1.write_array(upa_dir / "sondehub_batch_soundings_time.wx1", np.array([ts], dtype=np.float64), dataset_id="t", variable_path="time", dimensions=["n"])

    obs_list, _ = load_station_obs_wx1(tmp_path, spec, enable_titan_qc=False)
    sids = [o.station_id for o in obs_list]
    assert any(s.startswith("eumetsat_amv_") for s in sids)
    assert sum(1 for s in sids if s.startswith("sondehub_") and True) == 3  # theta_p, u_geo, v_geo

    # Adding live sondehub_soundings.wx1 must NOT duplicate sondehub levels
    wx1.write_array(upa_dir / "sondehub_soundings.wx1", np.array([70000.0], dtype=np.float32), dataset_id="p", variable_path="pressure", dimensions=["n"])
    wx1.write_array(upa_dir / "sondehub_soundings_lat.wx1", np.array([c_lat], dtype=np.float32), dataset_id="lat", variable_path="lat", dimensions=["n"])
    wx1.write_array(upa_dir / "sondehub_soundings_lon.wx1", np.array([c_lon], dtype=np.float32), dataset_id="lon", variable_path="lon", dimensions=["n"])
    wx1.write_array(upa_dir / "sondehub_soundings_temp.wx1", np.array([265.5], dtype=np.float32), dataset_id="temp", variable_path="temp", dimensions=["n"])
    wx1.write_array(upa_dir / "sondehub_soundings_time.wx1", np.array([ts], dtype=np.float64), dataset_id="t", variable_path="time", dimensions=["n"])
    obs_list2, _ = load_station_obs_wx1(tmp_path, spec, enable_titan_qc=False)
    assert sum(1 for o in obs_list2 if o.station_id.startswith("sondehub_") and o.var_type == "theta_p") == 1


def test_radiosonde_cycle_window_and_dewpoint_to_qv(monkeypatch, tmp_path):
    """Verify cycle-aligned DWD radiosonde BUFR selection and dewpointTemperature -> rh -> qv loading."""
    target_dt = datetime.datetime(2026, 12, 3, 0, 0, tzinfo=datetime.timezone.utc)
    assert _parse_dwd_bufr_filename_utc("Z__C_EDZW_20261203001500_bda01_MW_700.bin") == datetime.datetime(
        2026, 12, 3, 0, 15, tzinfo=datetime.timezone.utc
    )

    html = """
    <a href="Z__C_EDZW_20261203001500_bda01%2Ctemp_bufr_999999_999999__MW_700.bin">a</a>
    <a href="Z__C_EDZW_20261203103000_bda01%2Ctemp_bufr_999999_999999__MW_750.bin">b</a>
    """
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=12: _fake_http_response(html.encode()))
    chosen = fetch_latest_radiosonde_bufr_files(max_files=10, target_time_utc=target_dt, da_hours=4.0)
    assert len(chosen) == 1 and "20261203001500" in chosen[0][1]

    # Mock BUFR decode producing temperature + dewpoint -> radiosonde_obs_rh.wx1
    spec = get_domain_spec("d3", nz=16)
    c_lat = float(spec.lat2d[spec.ny // 2, spec.nx // 2])
    c_lon = float(spec.lon2d[spec.ny // 2, spec.nx // 2])

    import tempest_v2.ingest_radiosondes as ir
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ir, "fetch_latest_radiosonde_bufr_files", lambda **kw: [("https://example/00z.bin", "Z__C_EDZW_20261203001500_MW_700.bin")])

    bufr_dest = Path("data/cache/radiosondes/Z__C_EDZW_20261203001500_MW_700.bin")
    bufr_dest.parent.mkdir(parents=True, exist_ok=True)
    bufr_dest.write_bytes(b"BUFR")

    msg_state = {"calls": 0}

    class _FakeEccodes:
        @staticmethod
        def codes_bufr_new_from_file(f):
            msg_state["calls"] += 1
            return 1 if msg_state["calls"] == 1 else None

        @staticmethod
        def codes_set(gid, key, val):
            return None

        @staticmethod
        def codes_release(gid):
            return None

        @staticmethod
        def codes_get(gid, key, default=None):
            mapping = {
                "latitude": c_lat,
                "longitude": c_lon,
                "typicalYear": 2026,
                "typicalMonth": 12,
                "typicalDay": 3,
                "typicalHour": 0,
                "typicalMinute": 0,
            }
            if key in mapping:
                return mapping[key]
            if default is not None:
                return default
            raise KeyError(key)

        @staticmethod
        def codes_get_array(gid, key):
            if key == "pressure":
                return np.array([85000.0, 50000.0])
            if key == "airTemperature":
                return np.array([275.15, 255.15])
            if key == "dewpointTemperature":
                return np.array([273.15, 245.15])
            if key == "windSpeed":
                return np.array([10.0, 20.0])
            if key == "windDirection":
                return np.array([270.0, 270.0])
            raise KeyError(key)

    monkeypatch.setattr(ir, "eccodes", _FakeEccodes)
    out_u = tmp_path / "obs" / "upperair"
    n_lv = ingest_radiosonde_soundings(
        out_u,
        target_time_utc=target_dt,
        domain_bbox=(c_lat - 1.0, c_lat + 1.0, c_lon - 1.0, c_lon + 1.0),
    )
    assert n_lv == 2
    assert (out_u / "radiosonde_obs_rh.wx1").is_file()

    obs_list, _ = load_station_obs_wx1(tmp_path / "obs", spec, valid_time_utc=target_dt, enable_titan_qc=False)
    qv_obs = [o for o in obs_list if o.station_id.startswith("radiosonde_") and o.var_type == "qv"]
    assert len(qv_obs) == 2
    assert all(0.0001 < o.value < 0.02 for o in qv_obs)

    # Also verify a truncated/corrupt BUFR trailing message stops gracefully after keeping earlier soundings
    msg_state["calls"] = 0

    def _truncated_next(f):
        msg_state["calls"] += 1
        if msg_state["calls"] == 1:
            return 1
        raise RuntimeError("Wrong message length")

    monkeypatch.setattr(_FakeEccodes, "codes_bufr_new_from_file", staticmethod(_truncated_next))
    out_u2 = tmp_path / "obs2" / "upperair"
    assert ingest_radiosonde_soundings(
        out_u2,
        target_time_utc=target_dt,
        domain_bbox=(c_lat - 1.0, c_lat + 1.0, c_lon - 1.0, c_lon + 1.0),
    ) == 2


def test_huber_varqc_suppresses_gross_outlier_relative_to_l2():
    """Verify IRLS Huber-VarQC downweights a gross outlier while preserving inlier fit."""
    spec = get_domain_spec("d3", nz=12)
    hs = np.zeros((spec.ny, spec.nx), dtype=np.float64)
    _, z_s, _ = spec.vertical.heights_3d(hs)
    ref = VerticalGrid.reference_state(z_s)
    bg = {
        "ps": ref["p_bar"][0].copy(),
        "theta_p": np.zeros((spec.nz, spec.ny, spec.nx), dtype=np.float64),
        "pi_p": np.zeros((spec.nz, spec.ny, spec.nx), dtype=np.float64),
        "u": np.zeros((spec.nz, spec.ny, spec.nx), dtype=np.float64),
        "v": np.zeros((spec.nz, spec.ny, spec.nx), dtype=np.float64),
        "qv": np.full((spec.nz, spec.ny, spec.nx), 5e-3, dtype=np.float64),
    }

    jc, ic = spec.ny // 2, spec.nx // 2
    # 4 colocated buddies reporting exact bg ps (0 innovation), plus 1 gross outlier (+500 Pa, sigma=40 Pa -> ~12 sigma)
    obs = []
    for dj, di in ((0, 0), (0, 1), (1, 0), (-1, 0)):
        obs.append(
            VarObservation(
                station_id=f"BUDDY_{dj}_{di}",
                var_type="ps",
                lat=float(spec.lat2d[jc + dj, ic + di]),
                lon=float(spec.lon2d[jc + dj, ic + di]),
                alt_m=0.0,
                value=float(bg["ps"][jc + dj, ic + di]),
                error_variance=40.0**2,
            )
        )
    obs.append(
        VarObservation(
            station_id="ROGUE_SENSOR",
            var_type="ps",
            lat=float(spec.lat2d[jc, ic]),
            lon=float(spec.lon2d[jc, ic]),
            alt_m=0.0,
            value=float(bg["ps"][jc, ic]) + 500.0,
            error_variance=40.0**2,
        )
    )

    bal = BalanceOperator(spec, hs, alpha_geo=0.5)
    hop = VarObservationOperator(spec, hs, bg)
    flt = RecursiveSpatialFilter(dx_m=spec.dx_m, dy_m=spec.dy_m, dz_m=2000.0, length_scale_h_m=25_000.0, num_passes=2)

    cfg_l2 = Var3DConfig(
        max_iterations=25, tolerance=1e-6, sigma_ps=150.0, bg_check_sigma=0.0, huber_varqc_outer_loops=1
    )
    cfg_huber = Var3DConfig(
        max_iterations=25, tolerance=1e-6, sigma_ps=150.0, bg_check_sigma=0.0, huber_varqc_delta=3.0, huber_varqc_outer_loops=3
    )

    res_l2 = solve_3dvar_pcg(bg, [VarObservation(**{k: getattr(o, k) for k in ("station_id", "var_type", "lat", "lon", "alt_m", "value", "error_variance")}) for o in obs], hop, flt, cfg_l2, balance_op=bal)
    res_huber = solve_3dvar_pcg(bg, [VarObservation(**{k: getattr(o, k) for k in ("station_id", "var_type", "lat", "lon", "alt_m", "value", "error_variance")}) for o in obs], hop, flt, cfg_huber, balance_op=bal)

    assert res_huber.converged
    err_l2 = abs(float(res_l2.analysis_increments["ps"][jc, ic]))
    err_huber = abs(float(res_huber.analysis_increments["ps"][jc, ic]))
    assert err_huber < 0.70 * err_l2
