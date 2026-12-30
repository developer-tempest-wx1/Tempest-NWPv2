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


class CoordinatesOutOfDatasetBounds(Exception):
    pass


def test_cmems_bounds_clamp_and_ocean_lag_fallback(monkeypatch, tmp_path):
    """Verify CMEMS 013_030 clamps short NRT lag, fetches ocean-only SST+profiles up to 96h lag, and rejects >96h lag."""
    import tempest_v2.ingest_marine as im

    spec = get_domain_spec("d3", nz=16)
    c_lat = float(spec.lat2d[spec.ny // 2, spec.nx // 2])
    c_lon = float(spec.lon2d[spec.ny // 2, spec.nx // 2])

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

    # Case 1: Partial overlap (end_datetime 45 min beyond ds_max) -> clamps end_datetime and keeps atm+ocean
    ref_1 = datetime.datetime(2026, 12, 8, 12, 0, tzinfo=datetime.timezone.utc)
    ds_max_1 = "2026-12-08 11:45:00+00:00"
    calls_1: list[dict] = []

    def _read_partial(**kwargs):
        calls_1.append(kwargs)
        if kwargs["end_datetime"] > "2026-12-08T11:45:00":
            raise CoordinatesOutOfDatasetBounds(
                f"Some of your subset selection [{kwargs['start_datetime']}, {kwargs['end_datetime']}] "
                f"for the time dimension exceed the dataset coordinates [2026-11-07 00:00:00+00:00, {ds_max_1}]"
            )
        return pd.DataFrame([
            {"variable": "TEMP", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-08T11:30:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 9.2, "value_qc": 1},
            {"variable": "ATMS", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-08T11:30:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 1018.0, "value_qc": 1},
        ])

    monkeypatch.setitem(sys.modules, "copernicusmarine", types.SimpleNamespace(read_dataframe=_read_partial))
    buoys_1, _, meta_1 = im.fetch_copernicus_marine_insitu(
        target_time_utc=ref_1,
        domain_bbox=(c_lat - 2.0, c_lat + 2.0, c_lon - 2.0, c_lon + 2.0),
        da_hours=3.0,
    )
    assert len(calls_1) == 2
    assert calls_1[1]["end_datetime"] == "2026-12-08T11:45:00"
    assert meta_1["cmems_ocean_only"] == 0
    assert len(buoys_1) == 1 and buoys_1[0]["sst_k"] is not None and buoys_1[0]["pressure_pa"] == pytest.approx(101800.0)

    # Case 2: 30h lag -> retries with ocean-only ["TEMP", "PSAL"], skips stale atm, and DA assimilates SST with age variance
    ref_2 = datetime.datetime(2026, 12, 8, 21, 30, tzinfo=datetime.timezone.utc)
    ds_max_2 = "2026-12-07 15:18:00+00:00"
    calls_2: list[dict] = []

    def _read_30h_lag(**kwargs):
        calls_2.append(kwargs)
        if kwargs["end_datetime"] > "2026-12-07T15:18:00":
            raise CoordinatesOutOfDatasetBounds(
                f"Some of your subset selection [{kwargs['start_datetime']}, {kwargs['end_datetime']}] "
                f"for the time dimension exceed the dataset coordinates [2026-11-07 00:00:00+00:00, {ds_max_2}]"
            )
        return pd.DataFrame([
            {"variable": "TEMP", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-07T15:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 8.8, "value_qc": 1},
            {"variable": "TEMP", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-07T15:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 20.0, "value": 8.6, "value_qc": 1},
            {"variable": "PSAL", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-07T15:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 34.5, "value_qc": 1},
            {"variable": "PSAL", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-07T15:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 20.0, "value": 34.6, "value_qc": 1},
            {"variable": "ATMS", "platform_id": "6200086", "platform_type": "MO", "time": "2026-12-07T15:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 995.0, "value_qc": 1},
        ])

    monkeypatch.setitem(sys.modules, "copernicusmarine", types.SimpleNamespace(read_dataframe=_read_30h_lag))
    obs_root = tmp_path / "obs_30h"
    res_2 = ingest_full_marine_observations(
        obs_root / "marine",
        target_time_utc=ref_2,
        domain_bbox=(c_lat - 2.0, c_lat + 2.0, c_lon - 2.0, c_lon + 2.0),
        da_hours=3.0,
    )
    assert any(c["variables"] == ["TEMP", "PSAL", "EWCT", "NSCT", "HCSP", "HCDT"] for c in calls_2)
    assert res_2["cmems_ocean_only"] == 1
    assert res_2["cmems_surface_platforms"] == 1
    assert res_2["cmems_ocean_profiles"] == 1

    obs_list, _ = load_station_obs_wx1(obs_root, spec, valid_time_utc=ref_2, enable_titan_qc=False)
    marine_sst = [o for o in obs_list if o.station_id.startswith("marine_") and o.var_type == "sst"]
    marine_atm = [o for o in obs_list if o.station_id.startswith("marine_") and o.var_type != "sst"]
    assert len(marine_sst) == 1
    assert abs(marine_sst[0].value - (8.8 + 273.15)) < 0.05
    assert marine_sst[0].error_variance > 0.8**2  # age-inflated variance for ~30.5h old SST
    assert marine_atm == []  # zero stale atmospheric variables assimilated

    # Case 3: Lag > 96h -> skips cleanly and returns empty
    ref_3 = datetime.datetime(2026, 12, 14, 0, 0, tzinfo=datetime.timezone.utc)
    monkeypatch.setitem(
        sys.modules,
        "copernicusmarine",
        types.SimpleNamespace(
            read_dataframe=lambda **kw: (_ for _ in ()).throw(
                CoordinatesOutOfDatasetBounds(
                    "Some of your subset selection [2026-12-13 21:00:00+00:00, 2026-12-14 01:00:00+00:00] "
                    "for the time dimension exceed the dataset coordinates [2026-11-07 00:00:00+00:00, 2026-12-07 15:18:00+00:00]"
                )
            )
        ),
    )
    buoys_3, ctd_3, meta_3 = im.fetch_copernicus_marine_insitu(
        target_time_utc=ref_3,
        domain_bbox=(c_lat - 2.0, c_lat + 2.0, c_lon - 2.0, c_lon + 2.0),
    )
    assert buoys_3 == [] and len(ctd_3[0]) == 0 and meta_3["cmems_surface_platforms"] == 0


def test_cmems_full_currents_ssh_deep_argo_and_relh_wspe(monkeypatch, tmp_path):
    """Verify HF-radar/ADCP ocean currents, MSL SLEV SSH, RELH/WSPE/WSPN marine atm, and Deep Argo (>2000m) assimilation."""
    import tempest_v2.ingest_marine as im

    spec = get_domain_spec("d3", nz=16)
    jc, ic = spec.ny // 2, spec.nx // 2
    c_lat = float(spec.lat2d[jc, ic])
    c_lon = float(spec.lon2d[jc, ic])
    ref_dt = datetime.datetime(2026, 12, 8, 12, 0, tzinfo=datetime.timezone.utc)

    rows = [
        # Buoy with DRYT + RELH (no DEWT) and WSPE/WSPN (no WSPD/WDIR) -> qv2m + u_geo/v_geo
        {"variable": "DRYT", "platform_id": "MET1", "platform_type": "MO", "time": "2026-12-08T12:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 10.0, "value_qc": 1},
        {"variable": "RELH", "platform_id": "MET1", "platform_type": "MO", "time": "2026-12-08T12:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 85.0, "value_qc": 1},
        {"variable": "WSPE", "platform_id": "MET1", "platform_type": "MO", "time": "2026-12-08T12:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 8.0, "value_qc": 1},
        {"variable": "WSPN", "platform_id": "MET1", "platform_type": "MO", "time": "2026-12-08T12:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": -6.0, "value_qc": 1},
        # HF-radar surface ocean current (EWCT=+0.8 m/s, NSCT=-0.4 m/s)
        {"variable": "EWCT", "platform_id": "HFR1", "platform_type": "HF", "time": "2026-12-08T12:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 0.8, "value_qc": 1},
        {"variable": "NSCT", "platform_id": "HFR1", "platform_type": "HF", "time": "2026-12-08T12:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": -0.4, "value_qc": 1},
        # Tide gauge valid MSL SLEV (+0.65 m) vs port chart-datum outlier (+8.2 m -> must be rejected!)
        {"variable": "SLEV", "platform_id": "TG_OK", "platform_type": "TG", "time": "2026-12-08T11:45:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 0.0, "value": 0.65, "value_qc": 1},
        {"variable": "SLEV", "platform_id": "TG_DATUM", "platform_type": "TG", "time": "2026-12-08T11:45:00Z", "longitude": c_lon + 0.05, "latitude": c_lat, "depth": 0.0, "value": 8.20, "value_qc": 1},
        # Deep Argo profile down to 4600 m + ADCP currents down to 300 m
        {"variable": "TEMP", "platform_id": "DEEP1", "platform_type": "PF", "time": "2026-12-08T10:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 10.0, "value": 12.0, "value_qc": 1},
        {"variable": "TEMP", "platform_id": "DEEP1", "platform_type": "PF", "time": "2026-12-08T10:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 2500.0, "value": 2.4, "value_qc": 1},
        {"variable": "TEMP", "platform_id": "DEEP1", "platform_type": "PF", "time": "2026-12-08T10:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 4600.0, "value": 1.6, "value_qc": 1},
        {"variable": "PSAL", "platform_id": "DEEP1", "platform_type": "PF", "time": "2026-12-08T10:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 10.0, "value": 35.1, "value_qc": 1},
        {"variable": "PSAL", "platform_id": "DEEP1", "platform_type": "PF", "time": "2026-12-08T10:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 4600.0, "value": 34.9, "value_qc": 1},
        {"variable": "EWCT", "platform_id": "ADCP1", "platform_type": "AD", "time": "2026-12-08T11:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 10.0, "value": 0.5, "value_qc": 1},
        {"variable": "EWCT", "platform_id": "ADCP1", "platform_type": "AD", "time": "2026-12-08T11:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 300.0, "value": 0.25, "value_qc": 1},
        {"variable": "NSCT", "platform_id": "ADCP1", "platform_type": "AD", "time": "2026-12-08T11:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 10.0, "value": -0.2, "value_qc": 1},
        {"variable": "NSCT", "platform_id": "ADCP1", "platform_type": "AD", "time": "2026-12-08T11:00:00Z", "longitude": c_lon, "latitude": c_lat, "depth": 300.0, "value": -0.1, "value_qc": 1},
    ]
    monkeypatch.setitem(sys.modules, "copernicusmarine", types.SimpleNamespace(read_dataframe=lambda **kw: pd.DataFrame(rows)))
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

    res = ingest_full_marine_observations(
        tmp_path / "marine",
        target_time_utc=ref_dt,
        domain_bbox=(c_lat - 2.0, c_lat + 2.0, c_lon - 2.0, c_lon + 2.0),
        da_hours=3.0,
    )
    assert res["cmems_ocean_currents"] >= 2
    assert res["cmems_ssh_obs"] == 1
    assert (tmp_path / "marine" / "argo_ocean_profiles_depths.wx1").is_file()
    assert (tmp_path / "marine" / "argo_ocean_profiles_u_oce.wx1").is_file()

    # Check RELH -> qv2m and WSPE/WSPN -> u_geo/v_geo in atmospheric 3D-Var loader
    obs_list, _ = load_station_obs_wx1(tmp_path, spec, valid_time_utc=ref_dt, enable_titan_qc=False)
    by_vt = {o.var_type: o.value for o in obs_list if o.station_id.startswith("marine_")}
    assert {"t2m", "qv2m", "u_geo", "v_geo"}.issubset(by_vt.keys())
    assert abs(by_vt["u_geo"] - 8.0) < 0.2
    assert abs(by_vt["v_geo"] - (-6.0)) < 0.2
    assert 0.004 < by_vt["qv2m"] < 0.012

    # Check NEMO deep levels (>2000m), 3D/HF currents (u_oce/v_oce/ub/vb), and bounded MSL ssh
    deep_dz = np.array([5.0, 15.0, 40.0, 100.0, 200.0, 400.0, 700.0, 1000.0, 1200.0, 1300.0], dtype=np.float64)
    lsm = np.zeros((spec.ny, spec.nx), dtype=np.float32)
    bathy = np.full((spec.ny, spec.nx), 5000.0, dtype=np.float32)
    bridge = NemoSi3GPUSolver(spec, {"lsm": lsm, "bathy_depth_m": bathy}, nz=len(deep_dz), dz_m=deep_dz)
    surf_state = {
        "sst_bulk": np.full((spec.ny, spec.nx), 285.0, dtype=np.float32),
        "t2m": np.full((spec.ny, spec.nx), 285.0, dtype=np.float32),
        "sea_ice_frac": np.zeros((spec.ny, spec.nx), dtype=np.float32),
        "sea_ice_thick": np.zeros((spec.ny, spec.nx), dtype=np.float32),
    }
    ost = bridge.init_from_atmosphere_and_osisaf(surf_state, obs_dir=tmp_path, valid_time_utc=ref_dt)
    if hasattr(bridge, "close"):
        bridge.close()
    assert np.all(np.isfinite(ost["temp_k"])) and np.all(np.isfinite(ost["u_oce"])) and np.all(np.isfinite(ost["ssh"]))
    assert float(ost["u_oce"][0, jc, ic]) > 0.25 and float(ost["v_oce"][0, jc, ic]) < -0.10
    assert float(ost["ub"][jc, ic]) > 0.0 and float(ost["vb"][jc, ic]) < 0.0
    assert 0.10 < float(ost["ssh"][jc, ic]) < 0.70  # +0.65m assimilated; +8.2m rejected
    # Deep level k=9 (~4310 m) must reflect Deep Argo 1.6 C (~274.75 K), pulled down from default 276 K
    assert float(ost["temp_k"][9, jc, ic]) < 275.3
