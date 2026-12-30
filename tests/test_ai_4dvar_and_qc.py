"""Unit and integration tests for opt-in AI 4D-Var DA + 4-layer AI-QC in Tempest-NWP."""

from __future__ import annotations

import datetime
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "python"))

from tempest_v2.da.ai_normalizer import (
    C_STATIC,
    C_STATE,
    CHANNEL_MIN_VALS,
    MOISTURE_INDICES,
    PerLevelSINormalizer,
    VAR2D_IDX,
    VAR3D_SLICES,
    build_analysis_domain_spec,
    build_chronological_splits,
    verify_zero_leakage,
)
from tempest_v2.da.var3d import VarObservation, VarObservationOperator, Var3DConfig, RecursiveSpatialFilter, solve_3dvar_pcg
from tempest_v2.da.balance import BalanceOperator
from tempest_v2.ic_builder import build_domain_static_fields
from tempest_v2.projection import DomainSpec, VerticalGrid, get_domain_spec
from tempest_v2.verification import run_domain_3dvar


def _make_synthetic_domain_state(spec: DomainSpec, *, seed: int = 7):
    rng = np.random.default_rng(seed)
    hs_m = np.maximum(0.0, 80.0 * np.sin(np.linspace(0.0, math.pi, spec.ny))[:, None] * np.ones((1, spec.nx)))
    lsm = (hs_m > 10.0).astype(np.float64)
    st = {
        "u": np.full((spec.nz, spec.ny, spec.nx + 1), 6.0, dtype=np.float32)
        + 0.2 * rng.standard_normal((spec.nz, spec.ny, spec.nx + 1)).astype(np.float32),
        "v": np.full((spec.nz, spec.ny + 1, spec.nx), 2.0, dtype=np.float32)
        + 0.2 * rng.standard_normal((spec.nz, spec.ny + 1, spec.nx)).astype(np.float32),
        "w": np.zeros((spec.nz + 1, spec.ny, spec.nx), dtype=np.float32),
        "theta_p": 0.5 * rng.standard_normal((spec.nz, spec.ny, spec.nx)).astype(np.float32),
        "pi_p": 1e-4 * rng.standard_normal((spec.nz, spec.ny, spec.nx)).astype(np.float32),
        "qv": np.full((spec.nz, spec.ny, spec.nx), 6.0e-3, dtype=np.float32),
        "qc": np.full((spec.nz, spec.ny, spec.nx), 1.0e-4, dtype=np.float32),
        "qr": np.full((spec.nz, spec.ny, spec.nx), 5.0e-5, dtype=np.float32),
    }
    surf = {
        "sst_bulk": np.full((spec.ny, spec.nx), 285.0, dtype=np.float32),
        "t2m": np.full((spec.ny, spec.nx), 283.0, dtype=np.float32),
        "q2m": np.full((spec.ny, spec.nx), 6.0e-3, dtype=np.float32),
        "skt": np.full((spec.ny, spec.nx), 283.0, dtype=np.float32),
        "soil_t": np.full((4, spec.ny, spec.nx), 282.0, dtype=np.float32),
        "soil_m": np.full((4, spec.ny, spec.nx), 0.28, dtype=np.float32),
    }
    return hs_m, lsm, st, surf


def _make_sample_si_states(n: int, ny: int, nx: int, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    st = np.zeros((n, C_STATE, ny, nx), dtype=np.float32)
    st[:, VAR3D_SLICES["T"]] = 275.0 + 10.0 * rng.standard_normal((n, 10, ny, nx)).astype(np.float32)
    st[:, VAR3D_SLICES["u"]] = 5.0 + 4.0 * rng.standard_normal((n, 10, ny, nx)).astype(np.float32)
    st[:, VAR3D_SLICES["v"]] = 1.0 + 4.0 * rng.standard_normal((n, 10, ny, nx)).astype(np.float32)
    st[:, VAR3D_SLICES["qv"]] = np.exp(rng.uniform(-9.0, -4.5, size=(n, 10, ny, nx))).astype(np.float32)
    st[:, VAR3D_SLICES["qc"]] = np.maximum(0.0, 1e-4 * rng.standard_normal((n, 10, ny, nx))).astype(np.float32)
    st[:, VAR3D_SLICES["qr"]] = np.maximum(0.0, 5e-5 * rng.standard_normal((n, 10, ny, nx))).astype(np.float32)
    st[:, VAR2D_IDX["ps"]] = 101_325.0 + 800.0 * rng.standard_normal((n, ny, nx)).astype(np.float32)
    st[:, VAR2D_IDX["t2m"]] = 285.0 + 6.0 * rng.standard_normal((n, ny, nx)).astype(np.float32)
    st[:, VAR2D_IDX["q2m"]] = np.exp(rng.uniform(-7.0, -4.5, size=(n, ny, nx))).astype(np.float32)
    st[:, VAR2D_IDX["u10"]] = 3.0 * rng.standard_normal((n, ny, nx)).astype(np.float32)
    st[:, VAR2D_IDX["v10"]] = 3.0 * rng.standard_normal((n, ny, nx)).astype(np.float32)
    st[:, VAR2D_IDX["sst"]] = 286.0 + 2.0 * rng.standard_normal((n, ny, nx)).astype(np.float32)
    return st


def test_chronological_splits_and_zero_leakage():
    t0 = int(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp())
    # 6 years of 6-hourly steps
    epochs = t0 + 21_600 * np.arange(365 * 6 * 4, dtype=np.int64)
    split = build_chronological_splits(
        epochs,
        min_buffer_days=14,
        min_val_days=365,
        train_end_utc="2023-12-31T18:00:00Z",
        val_end_utc="2025-01-15T18:00:00Z",
    )
    assert len(split.train_idx) > 0 and len(split.val_idx) > 0 and len(split.test_idx) > 0
    assert split.val_start_epoch - split.train_end_epoch >= 14 * 86_400
    assert split.test_start_epoch - split.val_end_epoch >= 14 * 86_400
    assert set(split.val_seasons) == {"DJF", "MAM", "JJA", "SON"}
    verify_zero_leakage(epochs[split.train_idx], epochs[split.val_idx], epochs[split.test_idx])

    # Must raise if buffer is violated (< 14 days)
    bad_val = np.array([split.train_end_epoch + 5 * 86_400], dtype=np.int64)
    with pytest.raises(ValueError):
        verify_zero_leakage(epochs[split.train_idx], bad_val, epochs[split.test_idx], min_buffer_days=14)

    # Normalizer fit must reject any sample beyond allowed_max_train_ts
    st_small = _make_sample_si_states(4, 8, 8)
    bad_ep = np.array([t0, t0 + 21_600, t0 + 43_200, split.val_start_epoch], dtype=np.int64)
    norm = PerLevelSINormalizer("d1_global")
    with pytest.raises(ValueError):
        norm.fit(st_small, bad_ep, allowed_max_train_ts=split.train_end_epoch)


def test_per_level_normalizer_roundtrip_and_moisture_positivity():
    import torch

    t0 = int(datetime.datetime(2021, 1, 1, tzinfo=datetime.timezone.utc).timestamp())
    ep = t0 + 86_400 * np.arange(16, dtype=np.int64)
    st = _make_sample_si_states(16, 12, 12)
    norm = PerLevelSINormalizer("lam_bnl_ns_de_2p5km").fit(st, ep, allowed_max_train_ts=int(ep.max()))

    z = norm.normalize_np(st, ep)
    rec = norm.denormalize_np(z, ep)
    assert np.max(np.abs(rec[:, VAR3D_SLICES["T"]] - st[:, VAR3D_SLICES["T"]])) < 0.05
    assert np.max(np.abs(rec[:, VAR2D_IDX["ps"]] - st[:, VAR2D_IDX["ps"]])) < 2.0
    assert np.max(np.abs(rec[:, VAR3D_SLICES["qv"]] - st[:, VAR3D_SLICES["qv"]])) < 5e-5

    # Huge negative normalized perturbation MUST still yield strictly non-negative moisture!
    extreme_neg = np.full((2, C_STATE, 8, 8), -15.0, dtype=np.float32)
    phys_neg = norm.denormalize_np(extreme_neg, ep[:2])
    for c in MOISTURE_INDICES:
        assert float(phys_neg[:, c].min()) >= float(np.float32(CHANNEL_MIN_VALS[c])) >= 0.0
        assert float(phys_neg[:, c].min()) >= 0.0

    # PyTorch differentiable denormalize_torch positivity check
    from tempest_v2.da.ai_normalizer import doy_basis_from_epochs

    b_t = torch.from_numpy(doy_basis_from_epochs(ep[:2])).float()
    t_neg = torch.from_numpy(extreme_neg)
    phys_t = norm.denormalize_torch(t_neg, b_t)
    for c in MOISTURE_INDICES:
        assert float(phys_t[:, c].min().item()) >= 0.0


def test_four_layer_ai_qc_huber_varqc_and_meta_preservation():
    from tempest_v2.da.ai_qc import F_QC, apply_ai_qc_to_observations, build_ai_qc_model, extract_obs_qc_features

    spec = build_analysis_domain_spec("d1_global", nz=12)
    hs_m, lsm, st, surf = _make_synthetic_domain_state(spec)
    u_c = 0.5 * (st["u"][:, :, :-1] + st["u"][:, :, 1:])
    v_c = 0.5 * (st["v"][:, :-1, :] + st["v"][:, 1:, :])
    bg = {"u": u_c, "v": v_c, "theta_p": st["theta_p"], "pi_p": st["pi_p"], "qv": st["qv"], "ps": np.full((spec.ny, spec.nx), 101_325.0, dtype=np.float32)}

    obs = [
        VarObservation("s1", "t2m", 12.0, 15.0, 50.0, None, 286.0, 1.0, 0.0, True, meta={"value_qc": 1}),
        VarObservation("s2", "t2m", 12.5, 15.5, 50.0, None, 286.2, 1.0, 0.0, True, meta={"value_qc": 1}),
        VarObservation("s3", "t2m", 13.0, 16.0, 50.0, None, 286.1, 1.0, 0.0, True, meta={"value_qc": 1}),
        VarObservation("s4", "t2m", 13.5, 16.5, 50.0, None, 285.9, 1.0, 0.0, True, meta={"value_qc": 1}),
        # Radiosonde T_ua in Kelvin (255 K at 500 hPa) -> MUST pass Layer 1 physical SI bounds
        VarObservation("sonde1", "T_ua", 12.0, 15.0, 50.0, 50_000.0, 255.0, 1.4, 0.0, True, meta={"value_qc": 1}),
        # Gross +35 K outlier -> MUST be rejected cleanly in Layer 2
        VarObservation("bad_spike", "t2m", 14.0, 17.0, 50.0, None, 325.0, 1.0, 0.0, True, meta={"value_qc": 1}),
        # Bad provider QC code 4 -> MUST be rejected in Layer 1
        VarObservation("bad_prov", "ps", 12.0, 15.0, 50.0, None, 101_300.0, 10000.0, 0.0, True, meta={"value_qc": 4}),
    ]

    # Even before prepare_observations (empty h_weights), terrain/LSM context must be computed directly
    h_xb_direct = np.array([286.0, 286.0, 286.0, 286.0, 255.0, 286.0, 101_325.0], dtype=np.float64)
    qc_direct = extract_obs_qc_features(obs, h_xb_direct, bg, spec, hs_m, lsm)
    assert qc_direct.features.shape == (len(obs), F_QC)
    assert bool(qc_direct.layer1_pass[4]) is True  # T_ua passed Kelvin bounds!
    assert bool(qc_direct.layer2_pass[5]) is False  # +39K spike failed Layer 2!
    assert bool(qc_direct.layer1_pass[6]) is False  # value_qc=4 failed Layer 1!

    hop = VarObservationOperator(spec, hs_m, bg)
    qc_model = build_ai_qc_model(in_features=F_QC, hidden_dim=32, n_blocks=2)
    obs_prep, _, stats = apply_ai_qc_to_observations(obs, hop, bg, spec, hs_m, lsm, qc_model=qc_model, device="cpu")
    assert obs_prep[0].valid is True
    assert obs_prep[0].meta.get("ai_qc_var_scaled") is True
    assert obs_prep[5].valid is False
    assert obs_prep[6].valid is False
    assert stats["rejected_layer13"] >= 2

    # Critical invariant: classical VarObservationOperator.prepare_observations & solve_3dvar_pcg MUST keep rejected obs excluded & meta intact
    obs_reprep = hop.prepare_observations(obs_prep)
    kept_ids = {o.station_id for o in obs_reprep}
    assert "bad_spike" not in kept_ids and "bad_prov" not in kept_ids
    assert all(o.valid for o in obs_reprep)
    assert "ai_qc_weight" in obs_reprep[0].meta
    flt = RecursiveSpatialFilter(spec.dx_m, spec.dy_m, dz_m=500.0)
    res = solve_3dvar_pcg(bg, obs_reprep, hop, flt, Var3DConfig(max_iterations=8), balance_op=BalanceOperator(spec, hs_m))
    assert np.all(np.isfinite(res.analysis_increments["theta_p"]))


def test_ai_4dvar_zero_obs_identity_and_driver_lam_and_global():
    from tempest_v2.da.ai_4dvar import build_ai_4dvar_model
    from tempest_v2.da.ai_qc import F_QC, build_ai_qc_model

    for fam, is_per in (("lam_bnl_ns_de_2p5km", False), ("d1_global", True)):
        spec = build_analysis_domain_spec(fam, nz=12)
        if not is_per:
            # Make compact fine grid matching LAM extent so test runs in <1s
            from dataclasses import replace

            spec = replace(spec, name="lam_bnl_ns_de_2p5km", ny=32, nx=32, dx_m=spec.dx_m * 2.0, dy_m=spec.dy_m * 2.0,
                           x_m=np.linspace(spec.x_m[0], spec.x_m[-1], 32), y_m=np.linspace(spec.y_m[0], spec.y_m[-1], 32),
                           lat2d=spec.lat2d[::2, ::2], lon2d=spec.lon2d[::2, ::2],
                           map_factor=spec.map_factor[::2, ::2], coriolis_f=spec.coriolis_f[::2, ::2])
        hs_m, lsm, st, surf = _make_synthetic_domain_state(spec)

        t0 = int(datetime.datetime(2022, 1, 1, tzinfo=datetime.timezone.utc).timestamp())
        norm = PerLevelSINormalizer(fam).fit(
            _make_sample_si_states(6, 8, 8), np.array([t0 + 86_400 * k for k in range(6)]), allowed_max_train_ts=t0 + 6 * 86_400
        )
        import torch
        torch.manual_seed(42)
        solver = build_ai_4dvar_model(base_ch=16, n_iters=2, is_periodic_lon=is_per, grad_checkpoint=False)
        qc_net = build_ai_qc_model(in_features=F_QC, hidden_dim=32, n_blocks=2)
        with torch.no_grad():
            qc_net.head_gross.bias.fill_(-3.0)

        # 1. Exact zero-observation identity
        from tempest_v2.da.ai_4dvar_driver import run_domain_ai_4dvar

        ana0, surf0, iau0, res0 = run_domain_ai_4dvar(
            spec, st, surf, hs_m, lsm, [],
            compute_iau=True, enable_ai_qc=True, ai_da_device="cpu",
            _preloaded_bundle=(solver, norm, qc_net),
        )
        assert res0.iterations == 0
        assert np.allclose(ana0["theta_p"], st["theta_p"])
        assert np.allclose(iau0["u"], 0.0)

        # 2. Live assimilation across surface + seam observations
        c_lat = float(spec.lat2d[spec.ny // 2, spec.nx // 2])
        c_lon = 359.2 if is_per else float(spec.lon2d[spec.ny // 2, spec.nx // 2])
        obs = [
            VarObservation("st_a", "t2m", c_lat, c_lon, 10.0, None, 290.0, 1.0, -3600.0, True, meta={"value_qc": 1}),
            VarObservation("st_b", "ps", c_lat, c_lon + (1.2 if is_per else 0.3), 10.0, None, 101_000.0, 10000.0, 3600.0, True, meta={"value_qc": 1}),
            VarObservation("st_u", "u_geo", c_lat, c_lon, 10.0, None, 11.0, 2.5, 0.0, True, meta={"value_qc": 1}),
            VarObservation("st_v", "v_geo", c_lat, c_lon, 10.0, None, -4.0, 2.5, 0.0, True, meta={"value_qc": 1}),
            VarObservation("st_q", "qv2m", c_lat, c_lon, 10.0, None, 0.009, 1e-6, 0.0, True, meta={"value_qc": 1}),
        ]
        from tempest_v2.da.ai_4dvar_driver import run_domain_ai_4dvar

        ana, ana_surf, iau, res = run_domain_ai_4dvar(
            spec, st, surf, hs_m, lsm, obs,
            compute_iau=True, enable_ai_qc=True, ai_da_device="cpu",
            _preloaded_bundle=(solver, norm, qc_net),
        )
        assert res.converged is True
        assert res.iterations == 2
        assert np.all(ana["qv"] >= 1e-8)
        assert np.all(ana["qc"] >= 0.0) and np.all(ana["qr"] >= 0.0)
        assert np.max(np.abs(res.analysis_increments["theta_p"])) <= 12.0001
        assert np.max(np.abs(res.analysis_increments["pi_p"])) <= 0.004001
        assert np.max(np.abs(res.analysis_increments["u"])) <= 25.0001
        assert set(iau.keys()) >= {"u", "v", "w", "theta_p", "pi_p"}
        assert iau["u"].shape == st["u"].shape and iau["v"].shape == st["v"].shape
        assert "sst_bulk" in ana_surf


def test_default_cli_and_classical_isolation_no_torch():
    # 1. Default classical DA MUST NOT import torch
    code = (
        "import sys, numpy as np; "
        "from tempest_v2.projection import get_domain_spec; "
        "from tempest_v2.da.ai_normalizer import build_analysis_domain_spec; "
        "from tempest_v2.da.var3d import VarObservation; "
        "from tempest_v2.verification import run_domain_3dvar; "
        "spec = build_analysis_domain_spec('d1_global', nz=8); "
        "hs = np.zeros((spec.ny, spec.nx)); lsm = np.zeros_like(hs); "
        "st = {'u': np.zeros((8, spec.ny, spec.nx+1), np.float32), 'v': np.zeros((8, spec.ny+1, spec.nx), np.float32), "
        "'w': np.zeros((9, spec.ny, spec.nx), np.float32), 'theta_p': np.zeros((8, spec.ny, spec.nx), np.float32), "
        "'pi_p': np.zeros((8, spec.ny, spec.nx), np.float32), 'qv': np.full((8, spec.ny, spec.nx), 5e-3, np.float32)}; "
        "sf = {'sst_bulk': np.full((spec.ny, spec.nx), 285.0, np.float32), 't2m': np.full((spec.ny, spec.nx), 285.0, np.float32), "
        "'q2m': np.full((spec.ny, spec.nx), 5e-3, np.float32), 'skt': np.full((spec.ny, spec.nx), 285.0, np.float32), "
        "'soil_t': np.full((4, spec.ny, spec.nx), 285.0, np.float32), 'soil_m': np.full((4, spec.ny, spec.nx), 0.25, np.float32)}; "
        "run_domain_3dvar(spec, st, sf, hs, lsm, [VarObservation('s1','t2m',0.0,10.0,0.0,None,286.0,1.0,0.0,True)]); "
        "assert 'torch' not in sys.modules, 'torch leaked into default classical run!'; "
        "print('NO_TORCH_OK')"
    )
    env = {"PYTHONPATH": str(PROJECT_ROOT / "python"), "PATH": "/usr/bin:/bin"}
    p1 = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, check=True)
    assert "NO_TORCH_OK" in p1.stdout

    # 2. CLI help exposes all opt-in flags cleanly
    p2 = subprocess.run(
        [sys.executable, "scripts/run_tempest_v2.py", "--help"],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in ("--da-engine", "--ai-qc", "--ai-da-checkpoint", "--ai-qc-checkpoint", "--ai-da-device", "--ai-da-blend"):
        assert flag in p2.stdout


def test_rtx3060_training_bf16_ckpt_earlystop_and_vram_smoke(tmp_path: Path):
    import torch
    import zarr
    from tempest_v2.da.ai_4dvar import load_ai_da_checkpoint
    from tempest_v2.da.ai_train import load_compiled_archive, train_ai_4dvar_stage, train_ai_qc_stage

    assert torch.cuda.is_available(), "RTX 3060 CUDA device must be available on this host"

    data_root = tmp_path / "ai_da_data"
    compiled = data_root / "compiled"
    ckpt_root = tmp_path / "ai_da_checkpoints"
    compiled.mkdir(parents=True)

    # Create tiny leak-free global Zarr fixture spanning Train (2020) + 14d + Val (all 4 seasons 2021-2022) + 14d + Test (2022)
    spec = build_analysis_domain_spec("d1_global", nz=65)
    t_start = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)
    # Every 6 days (to cover 3 years quickly in ~185 samples) ->Wait: use 6h steps across 2020..2022? Sample every 12h or fill dense 240 steps
    # Ensure gap check passes cleanly: construct daily/6h blocks covering DJF, MAM, JJA, SON inside Val
    t_list = []
    # Train: 120 6-hourly steps starting 2020-01-01
    for k in range(120):
        t_list.append(t_start + datetime.timedelta(hours=6 * k))
    # Val: 16 steps in each season across 2021-01 -> 2022-01 (>= 15d after Train -> 80 steps total)
    for mo_dt in (
        datetime.datetime(2021, 1, 20, tzinfo=datetime.timezone.utc),
        datetime.datetime(2021, 4, 15, tzinfo=datetime.timezone.utc),
        datetime.datetime(2021, 7, 15, tzinfo=datetime.timezone.utc),
        datetime.datetime(2021, 10, 15, tzinfo=datetime.timezone.utc),
        datetime.datetime(2022, 1, 20, tzinfo=datetime.timezone.utc),
    ):
        for k in range(16):
            t_list.append(mo_dt + datetime.timedelta(hours=6 * k))
    # Test: 2022-02-20 (6h, 24 steps -> total 224 >= 200 timestamps)
    t_te = datetime.datetime(2022, 2, 20, tzinfo=datetime.timezone.utc)
    for k in range(24):
        t_list.append(t_te + datetime.timedelta(hours=6 * k))

    epochs = np.array([int(d.timestamp()) for d in t_list], dtype=np.int64)
    states = _make_sample_si_states(len(epochs), spec.ny, spec.nx, seed=99)

    grp = zarr.open_group(str(compiled / "d1_global.zarr"), mode="w")
    grp.create_array("state", shape=states.shape, chunks=states.shape, dtype="float32")[:] = states
    grp.create_array("epoch_s", shape=epochs.shape, chunks=epochs.shape, dtype="int64")[:] = epochs
    grp.create_array("static", shape=(C_STATIC, spec.ny, spec.nx), dtype="float32")[:] = 0.1
    grp.create_array("hs_m", shape=(spec.ny, spec.nx), dtype="float32")[:] = 0.0
    grp.create_array("lsm", shape=(spec.ny, spec.nx), dtype="float32")[:] = 0.5

    split = build_chronological_splits(
        epochs, min_buffer_days=14, min_val_days=365, train_end_utc="2020-03-01T18:00:00Z", val_end_utc="2022-01-30T18:00:00Z"
    )
    norm = PerLevelSINormalizer("d1_global").fit(
        states[split.train_idx], epochs[split.train_idx], allowed_max_train_ts=split.train_end_epoch
    )
    norm.save_json(compiled / "d1_global_normalizer.json")
    (compiled / "d1_global_split.json").write_text(json.dumps(split.to_metadata(), indent=2), encoding="utf-8")

    # Observations matching epochs
    obs_rows = []
    for ep in epochs:
        for s_i, (la, lo, sp_name) in enumerate([
            (10.0, 20.0, "assimilate"),
            (15.0, 25.0, "assimilate"),
            (20.0, 30.0, "withheld_verify"),
            (25.0, 35.0, "assimilate"),
            (30.0, 40.0, "assimilate"),
        ]):
            obs_rows.append({
                "epoch_s": int(ep), "lat": la, "lon": lo, "elev_m": 10.0, "pressure_pa": np.nan,
                "var_type": "t2m", "value": 285.0 + 0.5 * s_i, "sigma_obs": 1.2, "provider": "metar",
                "station_id": f"st_{s_i}", "provider_qc": 1, "station_split": sp_name,
            })
    pd.DataFrame(obs_rows).to_parquet(compiled / "obs_global.parquet", index=False)

    arch = load_compiled_archive("d1_global", data_root)
    qc_m, qc_met = train_ai_qc_stage(arch, ckpt_root, epochs=4, batch_size=64, max_train_ts=24, max_val_ts=12)
    assert math.isfinite(qc_met["best_val_loss"])
    assert (ckpt_root / "d1_global" / "ai_qc_best.pt").is_file()

    da_m, da_met = train_ai_4dvar_stage(
        arch, ckpt_root, epochs=3, batch_size=2, grad_accum_steps=2, base_ch=32, n_iters=2, num_workers=0, smoke_test=True
    )
    assert math.isfinite(da_met["best_val_loss"])
    assert da_met["peak_vram_mb"] < 4096.0
    ckpt_p = ckpt_root / "d1_global" / "ai_4dvar_best.pt"
    assert ckpt_p.is_file() and ckpt_p.with_suffix(".sha256").is_file()

    loaded_m, loaded_norm, loaded_qc, _ = load_ai_da_checkpoint(ckpt_p, device="cpu")
    assert loaded_qc is not None and loaded_norm.n_train_samples == len(split.train_idx)

    # End-to-end public run_domain_3dvar(..., da_engine="ai_4dvar") dispatch with real saved checkpoint
    hs_d, lsm_d, st_d, sf_d = _make_synthetic_domain_state(spec)
    obs_d = [
        VarObservation("t1", "t2m", 10.0, 20.0, 10.0, None, 287.0, 1.2, 0.0, True, meta={"value_qc": 1}),
        VarObservation("t2", "ps", 15.0, 25.0, 10.0, None, 101_200.0, 10000.0, 0.0, True, meta={"value_qc": 1}),
    ]
    ana_d, sf_out_d, iau_d, res_d = run_domain_3dvar(
        spec, st_d, sf_d, hs_d, lsm_d, obs_d,
        da_engine="ai_4dvar", enable_ai_qc=True, ai_da_checkpoint=ckpt_p, ai_da_device="cuda",
    )
    assert res_d.converged is True and np.all(ana_d["qv"] >= 1e-8) and "sst_bulk" in sf_out_d
    assert iau_d is not None and np.all(np.isfinite(iau_d["theta_p"]))


def test_unified_multidomain_model_and_dynamic_spec():
    import torch
    from tempest_v2.da.ai_4dvar import build_ai_4dvar_model
    from tempest_v2.da.ai_normalizer import C_STATIC_UNIFIED, build_dynamic_analysis_spec, build_static_conditioning

    model = build_ai_4dvar_model(
        state_channels=C_STATE, static_channels=C_STATIC_UNIFIED, base_ch=16, n_iters=2, is_periodic_lon=False, grad_checkpoint=False
    )
    # Same single model handles 32x64 periodic global AND 64x64 non-periodic LAM dynamically
    bg_g = torch.randn(1, 3, C_STATE, 32, 64)
    in_g = torch.randn(1, 3, C_STATE, 32, 64)
    pr_g = torch.ones(1, 3, C_STATE, 32, 64)
    st_g = torch.randn(1, C_STATIC_UNIFIED, 32, 64)
    out_g = model(bg_g, in_g, pr_g, st_g, periodic_lon=True)
    assert out_g.shape == (1, C_STATE, 32, 64) and torch.all(torch.isfinite(out_g))

    bg_l = torch.randn(1, 3, C_STATE, 64, 64)
    in_l = torch.randn(1, 3, C_STATE, 64, 64)
    pr_l = torch.ones(1, 3, C_STATE, 64, 64)
    st_l = torch.randn(1, C_STATIC_UNIFIED, 64, 64)
    out_l = model(bg_l, in_l, pr_l, st_l, periodic_lon=False)
    assert out_l.shape == (1, C_STATE, 64, 64) and torch.all(torch.isfinite(out_l))

    # Dynamic coarse spec + 7-ch static conditioning for sub-km LAM 50m and D2 Europe
    spec_50m = get_domain_spec("lam_brabant_biesbosch_50m", nz=12)
    c_50m = build_dynamic_analysis_spec(spec_50m)
    assert c_50m.ny == 64 and c_50m.nx == 64 and not c_50m.is_periodic_lon
    st7_50m = build_static_conditioning(c_50m, np.zeros((64, 64)), np.ones((64, 64)), unified=True)
    assert st7_50m.shape == (C_STATIC_UNIFIED, 64, 64)
    assert float(st7_50m[4].mean()) < -0.5  # sub-10km log_dx_norm is negative

    # Multi-domain normalizer blocks leakage beyond allowed_max_train_ts
    t0 = int(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp())
    ep_ok = np.array([t0 + 86_400 * k for k in range(5)], dtype=np.int64)
    ep_bad = np.array([t0 + 86_400 * 100], dtype=np.int64)
    s_g = _make_sample_si_states(5, 8, 8)
    s_l = _make_sample_si_states(1, 8, 8)
    norm_u = PerLevelSINormalizer("unified").fit_multi([s_g, s_l], [ep_ok, ep_ok[:1]], allowed_max_train_ts=int(ep_ok.max()))
    assert norm_u.domain_family == "unified" and norm_u.n_train_samples == 6
    with pytest.raises(ValueError):
        PerLevelSINormalizer("unified").fit_multi([s_g, s_l], [ep_ok, ep_bad], allowed_max_train_ts=int(ep_ok.max()))


def test_unified_rtx3060_training_and_multidomain_dispatch(tmp_path: Path):
    import torch
    import zarr
    from tempest_v2.da.ai_4dvar import load_ai_da_checkpoint
    from tempest_v2.da.ai_normalizer import C_STATIC_UNIFIED, build_static_conditioning
    from tempest_v2.da.ai_train import load_compiled_archive, train_unified_ai_4dvar_stage, train_unified_ai_qc_stage

    assert torch.cuda.is_available(), "RTX 3060 CUDA device required"
    data_root = tmp_path / "ai_da_data_uni"
    compiled = data_root / "compiled"
    ckpt_root = tmp_path / "ai_da_ckpts_uni"
    compiled.mkdir(parents=True)

    t_start = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)
    t_list = [t_start + datetime.timedelta(hours=6 * k) for k in range(120)]
    for mo_dt in (
        datetime.datetime(2021, 1, 20, tzinfo=datetime.timezone.utc),
        datetime.datetime(2021, 4, 15, tzinfo=datetime.timezone.utc),
        datetime.datetime(2021, 7, 15, tzinfo=datetime.timezone.utc),
        datetime.datetime(2021, 10, 15, tzinfo=datetime.timezone.utc),
        datetime.datetime(2022, 1, 20, tzinfo=datetime.timezone.utc),
    ):
        for k in range(16):
            t_list.append(mo_dt + datetime.timedelta(hours=6 * k))
    t_te = datetime.datetime(2022, 2, 20, tzinfo=datetime.timezone.utc)
    t_list.extend([t_te + datetime.timedelta(hours=6 * k) for k in range(24)])
    epochs = np.array([int(d.timestamp()) for d in t_list], dtype=np.int64)

    split = build_chronological_splits(
        epochs, min_buffer_days=14, min_val_days=365, train_end_utc="2020-03-01T18:00:00Z", val_end_utc="2022-01-30T18:00:00Z"
    )
    archives = []
    for fam, pq_name in (("d1_global", "obs_global.parquet"), ("lam_bnl_ns_de_2p5km", "obs_lam.parquet")):
        spec = build_analysis_domain_spec(fam, nz=65)
        states = _make_sample_si_states(len(epochs), spec.ny, spec.nx, seed=(12 if fam == "d1_global" else 34))
        hs_z = np.zeros((spec.ny, spec.nx), dtype=np.float32)
        lsm_z = np.full((spec.ny, spec.nx), 0.5, dtype=np.float32)
        st7 = build_static_conditioning(spec, hs_z, lsm_z, unified=True)
        grp = zarr.open_group(str(compiled / f"{fam}.zarr"), mode="w")
        grp.create_array("state", shape=states.shape, chunks=(4, C_STATE, spec.ny, spec.nx), dtype="float32")[:] = states
        grp.create_array("epoch_s", shape=epochs.shape, chunks=epochs.shape, dtype="int64")[:] = epochs
        grp.create_array("static", shape=st7.shape, dtype="float32")[:] = st7
        grp.create_array("hs_m", shape=(spec.ny, spec.nx), dtype="float32")[:] = hs_z
        grp.create_array("lsm", shape=(spec.ny, spec.nx), dtype="float32")[:] = lsm_z
        norm = PerLevelSINormalizer(fam).fit(states[split.train_idx], epochs[split.train_idx], allowed_max_train_ts=split.train_end_epoch)
        norm.save_json(compiled / f"{fam}_normalizer.json")
        (compiled / f"{fam}_split.json").write_text(json.dumps(split.to_metadata(), indent=2), encoding="utf-8")

        c_lat, c_lon = float(spec.lat2d[spec.ny // 2, spec.nx // 2]), float(spec.lon2d[spec.ny // 2, spec.nx // 2])
        obs_rows = []
        for ep in epochs:
            for s_i in range(4):
                obs_rows.append({
                    "epoch_s": int(ep), "lat": c_lat + 0.1 * s_i, "lon": c_lon + 0.1 * s_i, "elev_m": 10.0, "pressure_pa": np.nan,
                    "var_type": "t2m", "value": 285.0 + 0.3 * s_i, "sigma_obs": 1.2, "provider": "knmi",
                    "station_id": f"{fam}_st_{s_i}", "provider_qc": 1, "station_split": ("withheld_verify" if s_i == 2 else "assimilate"),
                })
        pd.DataFrame(obs_rows).to_parquet(compiled / pq_name, index=False)
        archives.append(load_compiled_archive(fam, data_root, use_memmap=False))

    _, qc_met = train_unified_ai_qc_stage(
        archives, ckpt_root, epochs=3, batch_size=64, max_train_ts_per_dom=20, max_val_ts_per_dom=10, mirror_to_default=False
    )
    assert math.isfinite(qc_met["best_val_loss"])
    da_m, da_met = train_unified_ai_4dvar_stage(
        archives, ckpt_root, epochs=2, batch_size=2, grad_accum_steps=2, base_ch=16, n_iters=2, num_workers=0, smoke_test=True
    )
    assert math.isfinite(da_met["best_val_loss"]) and da_met["peak_vram_mb"] < 4096.0
    uni_ckpt = ckpt_root / "unified" / "ai_4dvar_best.pt"
    assert uni_ckpt.is_file() and uni_ckpt.with_suffix(".sha256").is_file()
    loaded_m, _, loaded_qc, _ = load_ai_da_checkpoint(uni_ckpt, device="cpu")
    assert loaded_m.static_channels == C_STATIC_UNIFIED and loaded_qc is not None

    # One single unified checkpoint dispatches on Global D1, LAM 2.5km, AND sub-km LAM 50m!
    for dom_name in ("d1_global", "lam_bnl_ns_de_2p5km", "lam_brabant_biesbosch_50m"):
        spec_t = build_analysis_domain_spec("d1_global", nz=12) if dom_name == "d1_global" else get_domain_spec(dom_name, nz=12)
        if spec_t.ny > 64:
            from dataclasses import replace
            spec_t = replace(spec_t, ny=32, nx=32, x_m=spec_t.x_m[:32], y_m=spec_t.y_m[:32],
                             lat2d=spec_t.lat2d[:32, :32], lon2d=spec_t.lon2d[:32, :32],
                             map_factor=spec_t.map_factor[:32, :32], coriolis_f=spec_t.coriolis_f[:32, :32])
        hs_t, lsm_t, st_t, sf_t = _make_synthetic_domain_state(spec_t)
        la_t, lo_t = float(spec_t.lat2d[spec_t.ny // 2, spec_t.nx // 2]), float(spec_t.lon2d[spec_t.ny // 2, spec_t.nx // 2])
        ana_u, sf_u, iau_u, res_u = run_domain_3dvar(
            spec_t, st_t, sf_t, hs_t, lsm_t,
            [VarObservation("t_u", "t2m", la_t, lo_t, 5.0, None, 286.5, 1.2, 0.0, True, meta={"value_qc": 1})],
            da_engine="ai_4dvar", enable_ai_qc=True, ai_da_checkpoint=uni_ckpt, ai_da_device="cuda",
        )
        assert res_u.converged is True and np.all(ana_u["qv"] >= 1e-8) and "sst_bulk" in sf_u
        assert iau_u is not None and np.all(np.isfinite(iau_u["theta_p"]))
