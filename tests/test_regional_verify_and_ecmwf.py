"""Offline unit tests for regional multi-country verification, KNMI hourly support, and ECMWF mirror fallback."""

from __future__ import annotations

import datetime
import math
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = PROJECT_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from tempest_v2.ecmwf_lbc import prepare_ecmwf_lbc_series, resolve_ecmwf_lbc_plan
from tempest_v2.knmi_verify import _hourly_filename, load_knmi_stations
from tempest_v2.projection import get_domain_spec
from tempest_v2.regional_verify import (
    VERIFICATION_PROVIDERS,
    decode_fm12_synop_report,
    deduplicate_hourly_rows,
    parse_brightsky_weather_payload,
    parse_dwd_cdc_station_list,
    parse_iem_asos_csv,
    parse_rmi_belgium_payloads,
    register_verification_provider,
)


def test_ecmwf_mirror_fallback_and_local_step0_reuse(tmp_path) -> None:
    calls = []

    def fake_latest(src: str):
        def _inner(resol: str, step: int) -> datetime.datetime:
            calls.append((src, resol, step))
            if src == "google":
                raise RuntimeError("simulated google outage")
            return datetime.datetime(2026, 11, 23, 0, tzinfo=datetime.timezone.utc)

        return _inner

    # Verify fallback order iterates google -> ecmwf cleanly via resolve_ecmwf_lbc_plan wrapper monkeypatch
    import tempest_v2.ecmwf_lbc as elbc

    orig_fn = elbc._default_ecmwf_latest_fn
    elbc._default_ecmwf_latest_fn = fake_latest
    try:
        plan = resolve_ecmwf_lbc_plan(
            datetime.datetime(2026, 11, 23, 0, tzinfo=datetime.timezone.utc),
            forecast_hours=6.0,
            resol="0p1",
            lbc_interval_hours=3.0,
            source="auto",
        )
    finally:
        elbc._default_ecmwf_latest_fn = orig_fn

    assert plan.source == "ecmwf"
    assert plan.ecmwf_steps == (0, 3, 6)
    assert ("google", "0p1", 0) in calls

    # Test local_ic_sfc / local_ic_pl reuse skips downloading step=0
    local_sfc = tmp_path / "20261123000000-0h-oper-fc-sfc.grib2"
    local_pl = tmp_path / "20261123000000-0h-oper-fc-pl.grib2"
    local_sfc.write_bytes(b"GRIB-sfc-0")
    local_pl.write_bytes(b"GRIB-pl-0")
    dl_steps = []
    converted_steps = []

    def fake_dl(*, step: int, output_dir: Path, **_kw):
        dl_steps.append(step)
        s_p = Path(output_dir) / f"ecmwf_ifs_0p1_20261123_00Z_sfc_step{step:03d}.grib2"
        p_p = Path(output_dir) / f"ecmwf_ifs_0p1_20261123_00Z_pl_step{step:03d}.grib2"
        s_p.write_bytes(b"sfc")
        p_p.write_bytes(b"pl")
        return s_p, p_p

    def fake_grib_to_lbc(sfc_p, pl_p, child_spec, child_hs_m, out_lbc_dir, idx, sim_s, v_dt, **kw):
        converted_steps.append((idx, Path(sfc_p)))
        out_p = Path(out_lbc_dir) / f"lbc_{child_spec.name}_step_{idx:04d}.wx1"
        out_p.write_bytes(b"wx1")
        return out_p

    orig_conv = elbc.ecmwf_grib_to_lbc_wx1
    elbc.ecmwf_grib_to_lbc_wx1 = fake_grib_to_lbc
    try:
        spec = get_domain_spec("d3_nl_2p5km", nz=65)
        res = prepare_ecmwf_lbc_series(
            spec,
            np.zeros((spec.ny, spec.nx), dtype=np.float32),
            datetime.datetime(2026, 11, 23, 0, tzinfo=datetime.timezone.utc),
            6.0,
            tmp_path / "lbc",
            grib_cache_dir=tmp_path / "grib_cache",
            plan=plan,
            local_ic_sfc=local_sfc,
            local_ic_pl=local_pl,
            download_fn=fake_dl,
        )
    finally:
        elbc.ecmwf_grib_to_lbc_wx1 = orig_conv

    assert dl_steps == [3, 6]
    assert converted_steps[0][1] == local_sfc
    expected_link = Path(res["grib_cache_dir"]) / "ecmwf_ifs_0p1_20261123_00Z_sfc_step000.grib2"
    assert expected_link.is_symlink() or expected_link.is_file()


def test_knmi_hourly_filename_and_schema(tmp_path) -> None:
    import netCDF4 as nc

    t_valid = datetime.datetime(2026, 11, 23, 7, 0, tzinfo=datetime.timezone.utc)
    assert _hourly_filename(t_valid) == "hourly-observations-20261123-06.nc"

    nc_p = tmp_path / "hourly-observations-20261123-06.nc"
    with nc.Dataset(nc_p, "w") as ds:
        ds.createDimension("station", 2)
        ds.createDimension("time", 1)
        tvar = ds.createVariable("time", "f8", ("time",))
        tvar[0] = (t_valid - datetime.datetime(1950, 1, 1, tzinfo=datetime.timezone.utc)).total_seconds()
        st = ds.createVariable("station", str, ("station",))
        st[:] = np.array(["06260", "06252"], dtype=object)
        sn = ds.createVariable("stationname", str, ("station",))
        sn[:] = np.array(["De Bilt", "K13-A"], dtype=object)
        for k, vals in (
            ("lat", [52.10, 53.22]),
            ("lon", [5.18, 3.22]),
            ("height", [2.0, 38.0]),
            ("T", [6.4, 8.6]),
            ("TD", [4.1, 6.2]),
            ("U", [85.0, 86.0]),
            ("P", [1024.5, 1023.9]),
            ("FF", [4.2, 9.5]),
            ("FX", [6.5, 13.0]),
            ("DD", [210.0, 220.0]),
            ("RH", [0.4, 0.0]),
            ("Q", [36.0, 40.0]),
            ("N", [6.0, 7.0]),
            ("VV", [65.0, 70.0]),
        ):
            v = ds.createVariable(k, "f8", ("station",))
            v[:] = vals

    rows = load_knmi_stations(nc_p)
    assert len(rows) == 2
    assert rows[0]["obs_source"] == "hourly"
    assert rows[0]["is_offshore"] is False
    assert rows[1]["is_offshore"] is True
    assert math.isclose(rows[0]["sw_down_wm2"], 36.0 * (10_000.0 / 3600.0), rel_tol=1e-5)
    assert math.isclose(rows[0]["precip_1h_mm"], 0.4, rel_tol=1e-6)


def test_wmo_fm12_synop_decoder_uk_and_be() -> None:
    dt = datetime.datetime(2026, 11, 23, 6, 0, tzinfo=datetime.timezone.utc)
    meta_uk = {"name": "BALTASOUND NO.2", "country": "UK", "lat": 60.75, "lon": -0.85, "elev_m": 15.0}
    row_uk = decode_fm12_synop_report(
        "03002",
        dt,
        "AAXX 23064 03002 05582 61007 10053 20016 30231 40249 54001 60005 86/// 333 91110==",
        meta_uk,
    )
    assert row_uk is not None
    assert row_uk["region"] == "UK_England"
    assert math.isclose(row_uk["t2m_c"], 5.3, rel_tol=1e-6)
    assert math.isclose(row_uk["td2m_c"], 1.6, rel_tol=1e-6)
    assert math.isclose(row_uk["mslp_hpa"], 1024.9, rel_tol=1e-6)
    assert math.isclose(row_uk["ws10_ms"], 7.0 * 0.514444, rel_tol=1e-5)  # iw=4 -> knots!
    assert math.isclose(row_uk["gust10_ms"], 10.0 * 0.514444, rel_tol=1e-5)
    assert math.isclose(row_uk["precip_1h_mm"], 0.0, abs_tol=1e-6)
    assert math.isclose(row_uk["tcc"], 6.0 / 8.0, rel_tol=1e-6)

    meta_be = {"name": "MIDDELKERKE", "country": "BE", "lat": 51.20, "lon": 2.87, "elev_m": 4.0}
    row_be = decode_fm12_synop_report(
        "06400",
        dt,
        "AAXX 23001 06400 45/63 /0603 11012 21024 49985 60125 333 91105==",
        meta_be,
    )
    assert row_be is not None
    assert row_be["region"] == "BE_Belgium"
    assert math.isclose(row_be["t2m_c"], -1.2, rel_tol=1e-6)
    assert math.isclose(row_be["td2m_c"], -2.4, rel_tol=1e-6)
    assert math.isclose(row_be["mslp_hpa"], 998.5, rel_tol=1e-6)
    assert math.isclose(row_be["ws10_ms"], 3.0, rel_tol=1e-6)  # iw=1 -> m/s!
    assert math.isclose(row_be["precip_1h_mm"], 12.0, rel_tol=1e-6)


def test_rmi_belgium_brightsky_and_iem_parsers() -> None:
    syn_stns = {"features": [{"properties": {"code": 6477, "name": "DIEPENBEEK", "altitude": 42.0}, "geometry": {"coordinates": [5.45, 50.92]}}]}
    syn_feats = [{"properties": {"code": 6477, "timestamp": "2026-11-23T12:00:00Z", "temp": 3.5, "humidity_relative": 88.0, "wind_speed": 4.0, "wind_speed_unit": 1, "wind_direction": 210.0, "wind_peak_speed": 7.0, "pressure": 1026.8, "precip_quantity": 0.2, "precip_range": 1, "cloudiness": 4}, "geometry": {"coordinates": [5.45, 50.92]}}]
    aws_stns = {"features": [{"properties": {"code": 6455, "name": "DOURBES", "altitude": 234.8}, "geometry": {"coordinates": [4.595, 50.096]}}]}
    aws_feats = [{"properties": {"code": 6455, "timestamp": "2026-11-23T12:00:00Z", "temp_dry_shelter_avg": 2.0, "humidity_rel_shelter_avg": 90.0, "pressure": 988.42, "wind_speed_10m": 3.0, "wind_gusts_speed": 5.5, "precip_quantity": 0.0, "short_wave_from_sky_avg": 180.0}, "geometry": {"coordinates": [4.595, 50.096]}}]
    be_rows = parse_rmi_belgium_payloads(syn_stns, syn_feats, aws_stns, aws_feats)
    assert len(be_rows) == 2
    dourbes = next(r for r in be_rows if r["station_id"] == "06455")
    assert 1016.0 <= dourbes["mslp_hpa"] <= 1019.0  # hypsometrically reduced from 234.8 m!
    assert math.isclose(dourbes["sw_down_wm2"], 180.0, rel_tol=1e-6)

    cdc_txt = (
        "Stations_id von_datum bis_datum Stationshoehe geoBreite geoLaenge Stationsname Bundesland Abgabe\n"
        "----------- --------- --------- ------------- --------- --------- ------------ ---------- ------\n"
        "01078 19690101 20261125 37 51.2960 6.7686 Duesseldorf Nordrhein Frei\n"
        "00003 19500401 20110331 202 50.7827 6.0941 Aachen Nordrhein Frei\n"
    )
    selected = parse_dwd_cdc_station_list(cdc_txt, (50.0, 54.0, 5.0, 8.0), min_end_yyyymmdd=20261122)
    assert [s["dwd_id"] for s in selected] == ["01078"]

    bs_payload = {
        "sources": [{"id": 1, "dwd_station_id": "01078", "wmo_station_id": "10400", "observation_type": "historical", "lat": 51.296, "lon": 6.7686, "height": 37.0, "station_name": "Duesseldorf"}],
        "weather": [{"timestamp": "2026-11-23T12:00:00+00:00", "source_id": 1, "temperature": 275.85, "dew_point": 272.95, "relative_humidity": 82.0, "pressure_msl": 102659.0, "wind_speed": 5.5, "wind_direction": 220.0, "wind_gust_speed": 8.0, "visibility": 12000.0, "precipitation": 0.4, "solar": 720000.0, "cloud_cover": 75.0}],
    }
    bs_rows = parse_brightsky_weather_payload(bs_payload, selected[0])
    assert len(bs_rows) == 1
    assert math.isclose(bs_rows[0]["t2m_c"], 2.7, rel_tol=1e-4)
    assert math.isclose(bs_rows[0]["mslp_hpa"], 1026.59, rel_tol=1e-5)
    assert math.isclose(bs_rows[0]["sw_down_wm2"], 200.0, rel_tol=1e-6)  # 720000 J/m2 / 3600s
    assert bs_rows[0]["region"] == "DE_Germany"

    csv_txt = (
        "station,valid,lon,lat,elevation,tmpc,dwpc,drct,sknt,mslp,alti,gust,p01m,vsby\n"
        "EGLL,2026-11-23 11:50,-0.4614,51.4785,25.0,7.0,4.0,210,12,M,30.12,20,0.0,6.21\n"
        "EGLL,2026-11-23 12:20,-0.4614,51.4785,25.0,6.0,4.0,210,10,M,30.12,M,0.0,6.21\n"
    )
    iem_rows = parse_iem_asos_csv(csv_txt, "UK", station_names={"EGLL": "LONDON/HEATHROW"})
    assert len(iem_rows) == 1
    assert math.isclose(iem_rows[0]["t2m_c"], 7.0, rel_tol=1e-6)  # 11:50 is 10 min from 12Z vs 12:20 (20 min)
    assert iem_rows[0]["obs_time_utc"].startswith("2026-11-23T12:00:00")
    assert iem_rows[0]["region"] == "UK_England"
    assert 1019.0 <= iem_rows[0]["mslp_hpa"] <= 1021.0


def test_deduplication_and_custom_provider_registration(tmp_path) -> None:
    t0 = "2026-11-23T12:00:00+00:00"
    r1 = {
        "station_id": "06447",
        "station_name": "UCCLE SYNOP",
        "lat": 50.797,
        "lon": 4.358,
        "obs_time_utc": t0,
        "provider": "rmi_belgium",
        "t2m_c": 4.0,
        "sw_down_wm2": float("nan"),
        "mslp_hpa": 1025.0,
    }
    r2 = {
        "station_id": "06447",
        "station_name": "UCCLE OGIMET",
        "lat": 50.798,
        "lon": 4.359,
        "obs_time_utc": t0,
        "provider": "ogimet_synop",
        "t2m_c": 4.1,
        "sw_down_wm2": 155.0,
        "mslp_hpa": 1025.1,
    }
    dedup = deduplicate_hourly_rows([r2, r1])
    assert len(dedup) == 1
    assert dedup[0]["provider"] == "rmi_belgium"
    assert math.isclose(dedup[0]["t2m_c"], 4.0, rel_tol=1e-6)
    assert math.isclose(dedup[0]["sw_down_wm2"], 155.0, rel_tol=1e-6)

    def _custom_fn(start_utc, end_utc, spec, cache_dir):
        return []

    try:
        register_verification_provider("custom_test_provider", _custom_fn)
        assert VERIFICATION_PROVIDERS["custom_test_provider"] is _custom_fn
    finally:
        VERIFICATION_PROVIDERS.pop("custom_test_provider", None)
