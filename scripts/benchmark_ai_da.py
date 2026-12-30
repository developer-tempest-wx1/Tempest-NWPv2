"""Fair Out-of-Sample Scientific Benchmark: Classical 3D-Var (+Huber-VarQC) vs Opt-In AI 4D-Var + AI-QC.

Evaluates cleanly on:
1. Benchmark A: Strictly unseen chronological Test split (with 14-day temporal buffer) for both
   `lam_bnl_ns_de_2p5km` and `d1_global`:
   - AI-QC vs Classical L1-3 outlier metrics (Precision, Recall, F1, AUROC)
   - No-DA vs Classical 3D-Var+Huber-VarQC vs Classical 3D-Var+AI-QC vs AI 4D-Var+AI-QC
   - 20% strictly withheld station holdout RMSE/MAE (`t2m`, `ps`, `u10`, `v10`, `qv2m`, `sst`)
   - 3D ERA5 truth RMSE (`T850`, `T500`, `U500`, `V500`, `Q850`, `PS`, `T2M`, `U10`, `V10`)
   - Moisture non-negativity, physical bounds, and wall-clock latency
2. Benchmark B: Real Dec 2026 Operational Benelux Stratus Case (`2026-12-03 00Z`) using cached
   ECMWF 0.1deg IC/LBCs (`2026-12-02 18Z step006..012`) + real observations:
   - Paired 6h GPU Tempest forecasts (`lam_bnl_ns_de_2p5km`) with 80/20 withheld station holdout
     plus independent regional multi-country station verification (`T+0` and `T+1..6h`)
   - Paired global `d1_global` DA + forecast verification against withheld global/European stations
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import datetime
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = PROJECT_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from tempest_v2.da.ai_4dvar_driver import (
    DEFAULT_AI_CKPT_ROOT,
    _grid_mapping,
    _interp_vertical_plev_to_model,
    _tempest_state_to_66ch_coarse,
    resolve_ai_da_checkpoint,
    resolve_ai_qc_checkpoint,
)
from tempest_v2.da.ai_dataset_builder import DEFAULT_EXTERNAL_DATA_ROOT, assign_station_split
from tempest_v2.da.ai_normalizer import AI_PLEV_PA, C_STATE, VAR2D_IDX, VAR3D_SLICES, build_analysis_domain_spec
from tempest_v2.da.ai_train import (
    _eval_qc_features_fast,
    _gather_window_obs,
    build_causal_4d_background,
    load_compiled_archive,
)
from tempest_v2.da.balance import BalanceOperator
from tempest_v2.da.var3d import VarObservation, VarObservationOperator
from tempest_v2.ic_builder import build_domain_static_fields, ecmwf_grib_to_domain_state, stagger_uv
from tempest_v2.projection import DomainSpec, KAPPA, P0_PA, VerticalGrid, get_domain_spec
from tempest_v2.regional_verify import verify_run_against_regional_stations
from tempest_v2.runner import run_domain_forecast, run_ecmwf_lbc_lam_pipeline
from tempest_v2.verification import load_station_obs_wx1, run_domain_3dvar, verify_against_stations

logger = logging.getLogger("tempest_v2.benchmark_ai_da")
_LN_AI_PLEV = np.log(np.array(AI_PLEV_PA, dtype=np.float64))


def _si_66_to_tempest_coarse(
    bg_66: np.ndarray,
    c_spec: DomainSpec,
    hs_m: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Construct clean Tempest 3D + surface dict on `c_spec` matching `bg_66` SI fields."""
    _, z_s, _ = c_spec.vertical.heights_3d(hs_m.astype(np.float64))
    ref = VerticalGrid.reference_state(z_s, theta_sfc_k=288.15, p_sfc_pa=101_325.0, brunt_vaisala_hz=0.01)
    th_bar = ref["theta_bar"]
    pi_bar = ref["pi_bar"]
    ln_p_mod = np.log(np.maximum(ref["p_bar"], 1.0))

    t_mod = _interp_vertical_plev_to_model(bg_66[VAR3D_SLICES["T"]], _LN_AI_PLEV, ln_p_mod)
    u_geo_mod = _interp_vertical_plev_to_model(bg_66[VAR3D_SLICES["u"]], _LN_AI_PLEV, ln_p_mod)
    v_geo_mod = _interp_vertical_plev_to_model(bg_66[VAR3D_SLICES["v"]], _LN_AI_PLEV, ln_p_mod)
    qv_mod = np.clip(_interp_vertical_plev_to_model(bg_66[VAR3D_SLICES["qv"]], _LN_AI_PLEV, ln_p_mod), 1e-8, 0.04)
    qc_mod = np.clip(_interp_vertical_plev_to_model(bg_66[VAR3D_SLICES["qc"]], _LN_AI_PLEV, ln_p_mod), 0.0, 0.015)
    qr_mod = np.clip(_interp_vertical_plev_to_model(bg_66[VAR3D_SLICES["qr"]], _LN_AI_PLEV, ln_p_mod), 0.0, 0.015)

    # Inject 10m wind & 2m T/qv smoothly into lowest model level so surface forward ops match cleanly
    u_geo_mod[0] = bg_66[VAR2D_IDX["u10"]]
    v_geo_mod[0] = bg_66[VAR2D_IDX["v10"]]
    qv_mod[0] = np.clip(bg_66[VAR2D_IDX["q2m"]], 1e-8, 0.04)
    t_mod[0] = bg_66[VAR2D_IDX["t2m"]]

    bal_hyd = BalanceOperator(c_spec, hs_m.astype(np.float64), alpha_hyd=1.0, alpha_geo=0.0)
    dps = bg_66[VAR2D_IDX["ps"]].astype(np.float64) - ref["p_bar"][0]
    pi_eff = pi_bar.copy()
    th_p = np.zeros_like(th_bar, dtype=np.float64)
    for _ in range(2):
        th_p = (t_mod.astype(np.float64) / np.maximum(pi_eff, 0.2)) - th_bar
        pi_p = bal_hyd.forward({"ps": dps, "theta_p": th_p})["pi_p"]
        pi_eff = np.maximum(1e-4, pi_bar + pi_p)
    th_p = np.clip((t_mod.astype(np.float64) / np.maximum(pi_eff, 0.2)) - th_bar, -40.0, 40.0)
    pi_p = np.clip(pi_eff - pi_bar, -0.05, 0.05)

    if c_spec.is_projected and c_spec.projection is not None:
        g = np.asarray(c_spec.projection.wind_rotation_angle_rad(c_spec.lon2d), dtype=np.float64)[None, :, :]
        u_grid = u_geo_mod * np.cos(g) - v_geo_mod * np.sin(g)
        v_grid = u_geo_mod * np.sin(g) + v_geo_mod * np.cos(g)
    else:
        u_grid, v_grid = u_geo_mod, v_geo_mod

    u_st, v_st = stagger_uv(u_grid.astype(np.float32), v_grid.astype(np.float32), periodic_x=bool(c_spec.is_periodic_lon))
    st_3d = {
        "u": u_st,
        "v": v_st,
        "w": np.zeros((c_spec.nz + 1, c_spec.ny, c_spec.nx), dtype=np.float32),
        "theta_p": th_p.astype(np.float32),
        "pi_p": pi_p.astype(np.float32),
        "qv": qv_mod.astype(np.float32),
        "qc": qc_mod.astype(np.float32),
        "qr": qr_mod.astype(np.float32),
    }
    surf = {
        "sst_bulk": np.clip(bg_66[VAR2D_IDX["sst"]], 271.15, 310.0).astype(np.float32),
        "t2m": bg_66[VAR2D_IDX["t2m"]].astype(np.float32),
        "q2m": bg_66[VAR2D_IDX["q2m"]].astype(np.float32),
        "skt": bg_66[VAR2D_IDX["t2m"]].astype(np.float32),
        "soil_t": np.broadcast_to(bg_66[VAR2D_IDX["t2m"]][None, :, :], (4, c_spec.ny, c_spec.nx)).copy(),
        "soil_m": np.full((4, c_spec.ny, c_spec.nx), 0.28, dtype=np.float32),
    }
    return st_3d, surf


def _obs_dict_to_varobs(obs_d: Dict[str, Any], mask: np.ndarray, c_spec: DomainSpec, hs_m: np.ndarray) -> List[VarObservation]:
    idxs = np.where(mask)[0]
    out: List[VarObservation] = []
    for i in idxs:
        vt = str(obs_d["var_types"][i])
        p_raw = float(obs_d["pressures"][i])
        p_opt = p_raw if (math.isfinite(p_raw) and p_raw > 0.0) else None
        val = float(obs_d["values"][i])
        if vt == "T_ua" and p_opt is not None:
            # Tempest VarObservationOperator evaluates theta_p for upper-air temperature
            vt_op = "theta_p"
            z_app = max(0.0, -7400.0 * math.log(max(p_opt / 101_325.0, 1e-4)))
            th_bar = 288.15 * math.exp((1e-4 / 9.80665) * z_app)
            val = (val / ((p_opt / 100_000.0) ** KAPPA)) - th_bar
        else:
            vt_op = vt
        out.append(
            VarObservation(
                station_id=str(obs_d["station_ids"][i]),
                var_type=vt_op,
                lat=float(obs_d["lats"][i]),
                lon=float(obs_d["lons"][i]),
                alt_m=float(obs_d["elevs"][i]),
                pressure_pa=p_opt,
                value=val,
                error_variance=max(float(obs_d["sigmas"][i]) ** 2, 1e-8),
                time_offset_sec=float(obs_d["t_offs"][i]),
                valid=True,
                meta={"value_qc": int(obs_d["provider_qc"][i])},
            )
        )
    return out


def _eval_qc_on_test_split(
    archive,
    qc_ckpt_path: Path,
    test_indices: np.ndarray,
    *,
    max_ts: int = 80,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Evaluate 4-layer QC + trained AIQualityControlNet on strictly unseen Test split."""
    from tempest_v2.da.ai_qc import load_ai_qc_model

    rng = np.random.default_rng(seed)
    qc_model, _ = load_ai_qc_model(qc_ckpt_path, device="cuda" if torch.cuda.is_available() else "cpu")
    dev = next(qc_model.parameters()).device

    sel = test_indices[np.linspace(0, len(test_indices) - 1, min(max_ts, len(test_indices)), dtype=np.int64)]
    y_true_all, l13_all, prob_all = [], [], []
    y_nat_true, prob_nat = [], []

    for idx_t0 in sel:
        obs_d = _gather_window_obs(archive, int(idx_t0), include_withheld=True)
        n = len(obs_d["values"])
        if n == 0:
            continue
        if n > 800:
            sub = np.sort(rng.choice(n, size=800, replace=False))
            obs_d = {k: ([v[i] for i in sub] if isinstance(v, list) else v[sub]) for k, v in obs_d.items()}
            n = len(obs_d["values"])

        bg_4d = build_causal_4d_background(archive, int(idx_t0))
        y_nat = (obs_d["provider_qc"] >= 3).astype(np.int32)
        obs_aug = {k: (list(v) if isinstance(v, list) else v.copy()) for k, v in obs_d.items()}
        y_aug = y_nat.copy()

        # Also evaluate realistic fault-injection benchmark (masked so provider_qc stays 1 like stealth faulty sensors)
        clean_i = np.where(y_nat == 0)[0]
        if clean_i.size >= 10:
            cor_i = rng.choice(clean_i, size=max(1, int(round(0.10 * len(clean_i)))), replace=False)
            for ci in cor_i:
                sig = max(float(obs_aug["sigmas"][ci]), 1e-4)
                obs_aug["values"][ci] += float(rng.choice([-1.0, 1.0]) * rng.uniform(4.5, 14.0) * sig)
                y_aug[ci] = 1

        feat_nat, l13_nat, _, _, _ = _eval_qc_features_fast(
            obs_d, bg_4d, archive.spec, archive.hs_m, archive.lsm, int(archive.epochs_s[idx_t0]), run_titan=True
        )
        feat_aug, l13_aug, _, _, _ = _eval_qc_features_fast(
            obs_aug, bg_4d, archive.spec, archive.hs_m, archive.lsm, int(archive.epochs_s[idx_t0]), run_titan=True
        )

        with torch.inference_mode():
            p_nat = torch.sigmoid(qc_model(torch.from_numpy(feat_nat).to(dev))[0].float()).cpu().numpy()
            p_aug = torch.sigmoid(qc_model(torch.from_numpy(feat_aug).to(dev))[0].float()).cpu().numpy()

        y_nat_true.append(y_nat)
        prob_nat.append(p_nat)
        y_true_all.append(y_aug)
        l13_all.append(l13_aug)
        prob_all.append(p_aug)

    yt = np.concatenate(y_true_all)
    pr = np.concatenate(prob_all)
    l13 = np.concatenate(l13_all)
    pred_ai = (pr >= 0.5) | (~l13)
    pred_cl = ~l13

    def _cls_stats(p_arr: np.ndarray, y_arr: np.ndarray) -> Dict[str, float]:
        tp = int(np.sum(p_arr & (y_arr == 1)))
        fp = int(np.sum(p_arr & (y_arr == 0)))
        fn = int(np.sum((~p_arr) & (y_arr == 1)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    auroc_aug = float(roc_auc_score(yt, pr)) if len(np.unique(yt)) > 1 else float("nan")
    yn_c = np.concatenate(y_nat_true)
    pn_c = np.concatenate(prob_nat)
    auroc_nat = float(roc_auc_score(yn_c, pn_c)) if len(np.unique(yn_c)) > 1 else float("nan")

    return {
        "n_obs": int(len(yt)),
        "n_natural_provider_qc34": int(np.sum(yn_c == 1)),
        "auroc_natural_qc34": auroc_nat,
        "auroc_stealth_faults": auroc_aug,
        "classical_l13_metrics": _cls_stats(pred_cl, yt),
        "ai_4layer_qc_metrics": _cls_stats(pred_ai, yt),
    }


def benchmark_test_split(
    domain_family: str,
    *,
    data_root: Path = DEFAULT_EXTERNAL_DATA_ROOT,
    ckpt_root: Path = Path("/mnt/d/AI/weer-ai/Tempest/ai_da_checkpoints"),
    n_test_episodes: int = 36,
) -> Dict[str, Any]:
    """Run Benchmark A on strictly unseen Test split for one domain."""
    arch = load_compiled_archive(domain_family, data_root)
    uni_da = Path(ckpt_root) / "unified" / "ai_4dvar_best.pt"
    uni_qc = Path(ckpt_root) / "unified" / "ai_qc_best.pt"
    da_ckpt = uni_da if uni_da.is_file() else resolve_ai_da_checkpoint(domain_family)
    qc_ckpt = uni_qc if uni_qc.is_file() else resolve_ai_qc_checkpoint(domain_family, None, da_ckpt)

    t0 = time.perf_counter()
    test_idxs = arch.split.test_idx[arch.split.test_idx >= arch.split.test_idx.min() + 4]
    qc_summary = _eval_qc_on_test_split(arch, qc_ckpt, test_idxs, max_ts=min(72, len(test_idxs)))

    sel_ep = test_idxs[np.linspace(0, len(test_idxs) - 1, min(n_test_episodes, len(test_idxs)), dtype=np.int64)]
    c_spec = arch.spec
    id_map = _grid_mapping(c_spec, c_spec)

    methods = ("no_da", "classical", "classical_ai_qc", "ai_4dvar_ai_qc")
    truth_sq: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in methods}
    wh_sq: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in methods}
    wh_abs: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in methods}
    latencies: Dict[str, List[float]] = {m: [] for m in methods}
    positivity_ok: Dict[str, bool] = {m: True for m in methods}

    eval_channels = {
        "T850_K": VAR3D_SLICES["T"].start + 2,
        "T500_K": VAR3D_SLICES["T"].start + 5,
        "U500_ms": VAR3D_SLICES["u"].start + 5,
        "V500_ms": VAR3D_SLICES["v"].start + 5,
        "Q850_kgkg": VAR3D_SLICES["qv"].start + 2,
        "PS_Pa": VAR2D_IDX["ps"],
        "T2M_K": VAR2D_IDX["t2m"],
        "U10_ms": VAR2D_IDX["u10"],
        "V10_ms": VAR2D_IDX["v10"],
    }
    if c_spec.is_spherical:
        cos_w = np.maximum(np.cos(np.radians(c_spec.lat2d)), 0.05)
        cos_w /= np.mean(cos_w)
    else:
        cos_w = np.ones((c_spec.ny, c_spec.nx), dtype=np.float64)

    for idx_t0 in sel_ep:
        ep_t0 = int(arch.epochs_s[int(idx_t0)])
        dt_u = datetime.datetime.fromtimestamp(ep_t0, tz=datetime.timezone.utc)
        true_66 = np.asarray(arch.states[int(idx_t0)], dtype=np.float32)
        bg_4d = build_causal_4d_background(arch, int(idx_t0))
        bg_66 = bg_4d[1]

        obs_all = _gather_window_obs(arch, int(idx_t0), include_withheld=True)
        if len(obs_all["values"]) == 0:
            continue
        assim_mask = ~obs_all["is_withheld"]
        wh_mask = obs_all["is_withheld"] & (obs_all["provider_qc"] <= 2) & (np.abs(obs_all["t_offs"]) <= 3600.0)
        if not np.any(assim_mask) or not np.any(wh_mask):
            continue

        obs_assim = _obs_dict_to_varobs(obs_all, assim_mask, c_spec, arch.hs_m)
        obs_wh = _obs_dict_to_varobs(obs_all, wh_mask, c_spec, arch.hs_m)

        st_bg, sf_bg = _si_66_to_tempest_coarse(bg_66, c_spec, arch.hs_m)
        st_prev, _ = _si_66_to_tempest_coarse(bg_4d[0], c_spec, arch.hs_m)
        st_next, _ = _si_66_to_tempest_coarse(bg_4d[2], c_spec, arch.hs_m)
        traj = {-21_600.0: st_prev, 0.0: st_bg, 21_600.0: st_next}

        bg_eval_66, _ = _tempest_state_to_66ch_coarse(c_spec, c_spec, st_bg, sf_bg, arch.hs_m, id_map)

        for m in methods:
            if m == "no_da":
                ana_st, ana_sf = st_bg, sf_bg
                dt_m = 0.0
            else:
                engine = "ai_4dvar" if m == "ai_4dvar_ai_qc" else "classical"
                use_qc = m in ("classical_ai_qc", "ai_4dvar_ai_qc")
                obs_in = [copy.deepcopy(o) for o in obs_assim]
                t_s = time.perf_counter()
                ana_st, ana_sf, _, _ = run_domain_3dvar(
                    c_spec,
                    st_bg,
                    sf_bg,
                    arch.hs_m,
                    arch.lsm,
                    obs_in,
                    trajectory=traj,
                    compute_iau=False,
                    da_engine=engine,
                    enable_ai_qc=use_qc,
                    ai_da_checkpoint=da_ckpt if engine == "ai_4dvar" else None,
                    ai_qc_checkpoint=qc_ckpt if use_qc else None,
                    ai_da_device="auto",
                    valid_time_utc=dt_u,
                )
                dt_m = time.perf_counter() - t_s

            latencies[m].append(dt_m)
            if float(np.min(ana_st["qv"])) < 0.0 or not np.all(np.isfinite(ana_st["theta_p"])):
                positivity_ok[m] = False

            eval_66, _ = _tempest_state_to_66ch_coarse(c_spec, c_spec, ana_st, ana_sf, arch.hs_m, id_map)
            # Fair baseline adjustment: evaluate exact delta `eval_66 - bg_eval_66` added onto `bg_66`
            # so any static vertical interpolation discrepancy cancels identically across all 4 methods!
            est_66 = bg_66 + (eval_66 - bg_eval_66)
            for k_name, c_idx in eval_channels.items():
                diff = (est_66[c_idx].astype(np.float64) - true_66[c_idx].astype(np.float64))
                truth_sq[m][k_name].append(float(np.mean((diff * diff) * cos_w)))

            # Independent 20% withheld-station fit via identical VarObservationOperator
            u_c = 0.5 * (ana_st["u"][:, :, :-1] + ana_st["u"][:, :, 1:]) if ana_st["u"].shape[2] == c_spec.nx + 1 else ana_st["u"]
            v_c = 0.5 * (ana_st["v"][:, :-1, :] + ana_st["v"][:, 1:, :]) if ana_st["v"].shape[1] == c_spec.ny + 1 else ana_st["v"]
            ps_est = bg_66[VAR2D_IDX["ps"]] + (eval_66[VAR2D_IDX["ps"]] - bg_eval_66[VAR2D_IDX["ps"]])
            st_op = {
                "u": u_c, "v": v_c, "theta_p": ana_st["theta_p"], "pi_p": ana_st["pi_p"],
                "qv": ana_st["qv"], "ps": ps_est, "sst": ana_sf["sst_bulk"],
            }
            hop = VarObservationOperator(c_spec, arch.hs_m, st_op)
            wh_prep = hop.prepare_observations([copy.deepcopy(o) for o in obs_wh])
            hx = hop.evaluate_h(st_op, wh_prep)
            for idx_o, o in enumerate(wh_prep):
                if not o.valid or not math.isfinite(hx[idx_o]):
                    continue
                err = float(o.value) - float(hx[idx_o])
                if abs(err) > 8.0 * math.sqrt(max(o.error_variance, 1e-6)):
                    continue
                wh_sq[m][o.var_type].append(err * err)
                wh_abs[m][o.var_type].append(abs(err))

    truth_rmse = {
        m: {k: math.sqrt(float(np.mean(v))) if v else float("nan") for k, v in truth_sq[m].items()}
        for m in methods
    }
    wh_rmse = {
        m: {k: math.sqrt(float(np.mean(v))) if v else float("nan") for k, v in wh_sq[m].items()}
        for m in methods
    }
    wh_mae = {
        m: {k: float(np.mean(v)) if v else float("nan") for k, v in wh_abs[m].items()}
        for m in methods
    }
    mean_latency = {m: float(np.mean(latencies[m])) if latencies[m] else 0.0 for m in methods}

    return {
        "domain_family": domain_family,
        "test_span_utc": [arch.split.test_start_utc, arch.split.test_end_utc],
        "n_test_episodes": len(latencies["no_da"]),
        "qc_evaluation": qc_summary,
        "truth_rmse_3d": truth_rmse,
        "withheld_station_rmse": wh_rmse,
        "withheld_station_mae": wh_mae,
        "mean_da_latency_s": mean_latency,
        "positivity_and_bounds_ok": positivity_ok,
        "elapsed_s": time.perf_counter() - t0,
    }


def _run_dec2026_withheld_da_suite(
    spec: DomainSpec,
    hs_m: np.ndarray,
    ss_m: Dict[str, np.ndarray],
    sfc_grib: Path,
    pl_grib: Path,
    obs_src: Path,
    init_dt: datetime.datetime,
    da_ckpt: Path,
    qc_ckpt: Optional[Path],
    da_configs: Sequence[Tuple[str, str, bool]],
) -> Dict[str, Any]:
    """Evaluate 80/20 withheld T+0 DA station RMSE/MAE against cached ECMWF background."""
    st_bg, sf_bg, _ = ecmwf_grib_to_domain_state(sfc_grib, pl_grib, spec, hs_m, surface_static=ss_m)
    obs_all, rows_all = load_station_obs_wx1(obs_src, spec, valid_time_utc=init_dt)
    assim_obs = [o for o in obs_all if assign_station_split(o.station_id) == "assimilate"]
    wh_rows = [r for r in rows_all if assign_station_split(r["station_id"]) == "withheld_verify"]
    suite_res: Dict[str, Any] = {
        "n_assimilate_obs": len(assim_obs),
        "n_withheld_rows": len(wh_rows),
        "verify_bg_withheld": verify_against_stations(spec, st_bg, sf_bg, hs_m, wh_rows),
    }
    for tag, eng, use_qc in da_configs:
        t0 = time.perf_counter()
        ana_st, ana_sf, _iau, vres = run_domain_3dvar(
            spec,
            st_bg,
            sf_bg,
            hs_m,
            ss_m["lsm"],
            [copy.deepcopy(o) for o in assim_obs],
            obs_dir=obs_src,
            compute_iau=False,
            da_engine=eng,
            enable_ai_qc=use_qc,
            ai_da_checkpoint=da_ckpt if eng == "ai_4dvar" else None,
            ai_qc_checkpoint=qc_ckpt if use_qc else None,
            ai_da_device="auto",
            valid_time_utc=init_dt,
        )
        suite_res[tag] = {
            "latency_s": time.perf_counter() - t0,
            "j0": vres.initial_cost_j0,
            "jf": vres.final_cost_j,
            "verify_withheld": verify_against_stations(spec, ana_st, ana_sf, hs_m, wh_rows),
        }
    return suite_res


def benchmark_dec2026_operational_case(
    *,
    ckpt_root: Path = DEFAULT_AI_CKPT_ROOT,
    out_root: Path = Path("/home/j_ord/AI/Tempest/ai_da_checkpoints/benchmarks/dec2026"),
    forecast_hours: float = 6.0,
) -> Dict[str, Any]:
    """Run Benchmark B on real Dec 2026 Benelux Case (`2026-12-03 00Z`) for LAM 2.5km & Global D1."""
    out_root.mkdir(parents=True, exist_ok=True)
    sfc_grib = PROJECT_ROOT / "runs/ecmwf_lbc_cache/20261202_18Z_0p1/ecmwf_ifs_0p1_20261202_18Z_sfc_step006.grib2"
    pl_grib = PROJECT_ROOT / "runs/ecmwf_lbc_cache/20261202_18Z_0p1/ecmwf_ifs_0p1_20261202_18Z_pl_step006.grib2"
    lbc_dir = PROJECT_ROOT / "runs/verify_stratus_da_20261203_00Z/20261203_00Z/lbc_lam_bnl_ns_de_2p5km"
    obs_00z = PROJECT_ROOT / "runs/verify_stratus_da_20261203_00Z/obs/20261203_0000Z"
    obs_all = PROJECT_ROOT / "data/observations/20261203_0249Z"
    init_dt = datetime.datetime(2026, 12, 3, 0, 0, tzinfo=datetime.timezone.utc)

    results: Dict[str, Any] = {
        "init_time_utc": init_dt.isoformat(),
        "lam_da_withheld": {},
        "lam_runs": {},
        "d1_global_da": {},
    }
    if not (sfc_grib.is_file() and pl_grib.is_file() and obs_00z.exists()):
        results["skipped"] = "Missing Dec 2026 cached GRIBs or obs"
        return results

    da_configs: Tuple[Tuple[str, str, bool], ...] = (
        ("classical", "classical", False),
        ("classical_ai_qc", "classical", True),
        ("ai_4dvar_ai_qc", "ai_4dvar", True),
    )

    # 1a. Strictly 80/20 withheld station T+0 DA evaluation on `lam_bnl_ns_de_2p5km`
    lam_da_ckpt = Path(ckpt_root) / "lam_bnl_ns_de_2p5km" / "ai_4dvar_best.pt"
    lam_qc_ckpt = resolve_ai_qc_checkpoint("lam_bnl_ns_de_2p5km", Path(ckpt_root) / "lam_bnl_ns_de_2p5km" / "ai_qc_best.pt", lam_da_ckpt)
    lam_spec = get_domain_spec("lam_bnl_ns_de_2p5km", nz=65)
    hs_lam, ss_lam = build_domain_static_fields(lam_spec)
    results["lam_da_withheld"] = _run_dec2026_withheld_da_suite(
        lam_spec, hs_lam, ss_lam, sfc_grib, pl_grib, obs_00z, init_dt, lam_da_ckpt, lam_qc_ckpt, da_configs
    )

    # 1b. Paired end-to-end 6h GPU LAM 2.5 km runs (`no_da` vs `classical` vs `classical+ai_qc` vs `ai_4dvar+ai_qc`)
    shared_reg_cache = out_root / "regional_obs_cache"
    lam_run_configs = (("no_da", "classical", False),) + da_configs
    for tag, eng, use_qc in lam_run_configs:
        rdir = out_root / f"lam_{tag}"
        summ = run_ecmwf_lbc_lam_pipeline(
            lam_domain="lam_bnl_ns_de_2p5km",
            lam_spec=lam_spec,
            forecast_hours=forecast_hours,
            nz=65,
            init_time_utc=init_dt,
            ic_source="ecmwf",
            sfc_grib=sfc_grib,
            pl_grib=pl_grib,
            obs_dir=obs_00z,
            run_dir=rdir,
            cycle_restart_hours=(6.0,),
            enable_da=(tag != "no_da"),
            lbc_dir=lbc_dir if lbc_dir.exists() else None,
            lbc_cache_dir=sfc_grib.parent,
            download_lbc=not lbc_dir.exists(),
            enable_ocean_si3=True,
            include_3d_diagnostics=False,
            lam_static=(hs_lam, ss_lam),
            show_progress=False,
            log_steps=False,
            pbl_last=True,
            cy46_physics=True,
            da_engine=eng,
            enable_ai_qc=use_qc,
            ai_da_checkpoint=lam_da_ckpt if eng == "ai_4dvar" else None,
            ai_qc_checkpoint=lam_qc_ckpt if use_qc else None,
            ai_da_device="auto",
        )
        reg_ver = verify_run_against_regional_stations(
            rdir,
            outdir=rdir / "regional_verify",
            obs_cache_dir=shared_reg_cache,
            independent_after_hour=4.0,
            max_lead_hours=forecast_hours,
            compare_ifs=False,
            compare_ifs_analysis=False,
            make_maps=False,
        )
        results["lam_runs"][tag] = {
            "da_metrics": summ.get("da", {}),
            "elapsed_s": summ["lam"]["elapsed_s"],
            "regional_independent_all_stations": reg_ver.get("independent_by_region", {}).get("ALL_STATIONS", {}),
        }
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. Paired `d1_global` 80/20 withheld station T+0 DA evaluation
    g_spec = get_domain_spec("d1_global", nz=65)
    hs_g, ss_g = build_domain_static_fields(g_spec)
    obs_src_g = obs_all if obs_all.exists() else obs_00z
    g_da_ckpt = Path(ckpt_root) / "d1_global" / "ai_4dvar_best.pt"
    g_qc_ckpt = resolve_ai_qc_checkpoint("d1_global", Path(ckpt_root) / "d1_global" / "ai_qc_best.pt", g_da_ckpt)
    results["d1_global_da"] = _run_dec2026_withheld_da_suite(
        g_spec, hs_g, ss_g, sfc_grib, pl_grib, obs_src_g, init_dt, g_da_ckpt, g_qc_ckpt, da_configs
    )

    return results


def _append_dec2026_withheld_table(lines: List[str], heading: str, suite: Dict[str, Any]) -> None:
    if not suite:
        return
    lines.extend([
        heading,
        f"- Withheld 20% rows evaluated: {suite.get('n_withheld_rows', 0)} (80% assimilated obs: {suite.get('n_assimilate_obs', 0)})",
        "| Config | T2m RMSE (K) | MSLP RMSE (hPa) | Wind RMSE (m/s) | Latency (s) |",
        "|---|---:|---:|---:|---:|",
    ])
    bg = suite.get("verify_bg_withheld", {}).get("all", {})
    if bg:
        lines.append(
            f"| `no_da_bg` | {bg.get('t2m_rmse_k', float('nan')):.3f} | {bg.get('mslp_rmse_hpa', float('nan')):.3f} | "
            f"{bg.get('wind_rmse_ms', float('nan')):.3f} | 0.00 |"
        )
    for tag in ("classical", "classical_ai_qc", "ai_4dvar_ai_qc"):
        gd = suite.get(tag, {})
        va = gd.get("verify_withheld", {}).get("all", {})
        if va:
            lines.append(
                f"| `{tag}` | {va.get('t2m_rmse_k', float('nan')):.3f} | {va.get('mslp_rmse_hpa', float('nan')):.3f} | "
                f"{va.get('wind_rmse_ms', float('nan')):.3f} | {gd.get('latency_s', float('nan')):.2f} |"
            )
    lines.append("")


def _format_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Tempest-NWP AI 4D-Var + AI-QC Out-of-Sample Benchmark Report",
        "",
        f"Generated UTC: `{report['generated_utc']}`",
        "",
    ]
    for dom in ("lam_bnl_ns_de_2p5km", "d2_eu_lcc", "d1_global"):
        res = report.get("test_split", {}).get(dom)
        if not res:
            continue
        lines.extend([
            f"## Unseen Chronological Test Split — `{dom}`",
            f"- Test span: `{res['test_span_utc'][0]}` .. `{res['test_span_utc'][1]}` ({res['n_test_episodes']} episodes)",
            "",
            "### 4-Layer AI-QC vs Classical Layer 1–3 Quality Control",
            "| Metric | Classical L1-3 | 4-Layer AI-QC |",
            "|---|---:|---:|",
        ])
        cl = res["qc_evaluation"]["classical_l13_metrics"]
        ai = res["qc_evaluation"]["ai_4layer_qc_metrics"]
        lines.append(f"| Precision | {cl['precision']:.3f} | {ai['precision']:.3f} |")
        lines.append(f"| Recall | {cl['recall']:.3f} | {ai['recall']:.3f} |")
        lines.append(f"| F1 | {cl['f1']:.3f} | {ai['f1']:.3f} |")
        lines.append(
            f"| AUROC (stealth faults / natural QC>=3) | n/a | {res['qc_evaluation']['auroc_stealth_faults']:.3f} / {res['qc_evaluation']['auroc_natural_qc34']:.3f} |"
        )
        lines.extend([
            "",
            "### 3D ERA5 Analysis Truth RMSE & Latency",
            "| Method | T850 (K) | T500 (K) | U500 (m/s) | Q850 (g/kg) | PS (Pa) | T2M (K) | Latency (s) | Positive Moisture |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for m in ("no_da", "classical", "classical_ai_qc", "ai_4dvar_ai_qc"):
            r3 = res["truth_rmse_3d"][m]
            lines.append(
                f"| `{m}` | {r3.get('T850_K', float('nan')):.3f} | {r3.get('T500_K', float('nan')):.3f} | "
                f"{r3.get('U500_ms', float('nan')):.3f} | {1000.0 * r3.get('Q850_kgkg', float('nan')):.3f} | "
                f"{r3.get('PS_Pa', float('nan')):.1f} | {r3.get('T2M_K', float('nan')):.3f} | "
                f"{res['mean_da_latency_s'][m]:.3f} | {res['positivity_and_bounds_ok'][m]} |"
            )

        lines.extend([
            "",
            "### Independent 20% Withheld Station Verification (RMSE / MAE)",
            "| Method | T2M (K) | PS (Pa) | U10 (m/s) | V10 (m/s) |",
            "|---|---:|---:|---:|---:|",
        ])
        for m in ("no_da", "classical", "classical_ai_qc", "ai_4dvar_ai_qc"):
            wr = res["withheld_station_rmse"][m]
            wm = res["withheld_station_mae"][m]
            lines.append(
                f"| `{m}` | {wr.get('t2m', float('nan')):.3f} / {wm.get('t2m', float('nan')):.3f} | "
                f"{wr.get('ps', float('nan')):.1f} / {wm.get('ps', float('nan')):.1f} | "
                f"{wr.get('u_geo', float('nan')):.3f} / {wm.get('u_geo', float('nan')):.3f} | "
                f"{wr.get('v_geo', float('nan')):.3f} / {wm.get('v_geo', float('nan')):.3f} |"
            )
        lines.append("")

    dec = report.get("dec2026_case")
    if dec:
        lines.extend([
            "## Dec 2026 Operational Benelux Case (`2026-12-03 00Z`, 6h Forecast + DA)",
            "",
        ])
        _append_dec2026_withheld_table(
            lines, "### `lam_bnl_ns_de_2p5km` Dec 2026 Withheld Station T+0 DA Verification", dec.get("lam_da_withheld", {})
        )
        lines.extend([
            "### `lam_bnl_ns_de_2p5km` 6h GPU Forecast Verification (`T+4..6h` independent regional stations)",
            "| Config | T+0 T2m RMSE (K) | T+0 Wind RMSE (m/s) | Independent T2m RMSE (K) | Independent MSLP RMSE (hPa) | Independent Wind RMSE (m/s) | Runtime (s) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for tag, d in dec.get("lam_runs", {}).items():
            va = d.get("da_metrics", {}).get("verify_ana", {}).get("all", {})
            reg = d.get("regional_independent_all_stations", {})
            lines.append(
                f"| `{tag}` | {va.get('t2m_rmse_k', float('nan')):.3f} | {va.get('wind_rmse_ms', float('nan')):.3f} | "
                f"{reg.get('t2m', {}).get('rmse', float('nan')):.3f} | {reg.get('mslp', {}).get('rmse', float('nan')):.3f} | "
                f"{reg.get('ws10', {}).get('rmse', float('nan')):.3f} | {d.get('elapsed_s', float('nan')):.1f} |"
            )
        lines.append("")
        _append_dec2026_withheld_table(
            lines, "### `d1_global` Dec 2026 Withheld Station T+0 DA Verification", dec.get("d1_global_da", {})
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Tempest AI 4D-Var + AI-QC vs Classical 3D-Var.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_EXTERNAL_DATA_ROOT)
    parser.add_argument("--ckpt-root", type=Path, default=Path("/mnt/d/AI/weer-ai/Tempest/ai_da_checkpoints"))
    parser.add_argument("--n-test-episodes", type=int, default=36)
    parser.add_argument("--skip-dec2026", action="store_true")
    parser.add_argument("--forecast-hours", type=float, default=6.0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    report: Dict[str, Any] = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "test_split": {},
    }
    for dom in ("lam_bnl_ns_de_2p5km", "d2_eu_lcc", "d1_global"):
        if not (Path(args.data_root) / "compiled" / f"{dom}.zarr").exists():
            continue
        logger.info("=== Benchmark A: Unseen Test Split [%s] ===", dom)
        report["test_split"][dom] = benchmark_test_split(
            dom, data_root=args.data_root, ckpt_root=args.ckpt_root, n_test_episodes=args.n_test_episodes
        )

    if not args.skip_dec2026:
        logger.info("=== Benchmark B: Dec 2026 Operational Benelux Case ===")
        report["dec2026_case"] = benchmark_dec2026_operational_case(
            ckpt_root=args.ckpt_root, forecast_hours=args.forecast_hours
        )

    bench_dir = Path(args.ckpt_root) / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    md_text = _format_markdown_report(report)
    (bench_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (bench_dir / "benchmark_report.md").write_text(md_text, encoding="utf-8")
    doc_p = PROJECT_ROOT / "docs" / "ai_4dvar_da_benchmark.md"
    doc_p.parent.mkdir(parents=True, exist_ok=True)
    doc_p.write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
