"""Train AI Quality Control (`AIQualityControlNet`) and AI 4D-Var (`AI4DVarSolver`) on RTX 3060."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = PROJECT_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from tempest_v2.da.ai_dataset_builder import DEFAULT_EXTERNAL_DATA_ROOT  # noqa: E402
from tempest_v2.da.ai_normalizer import PerLevelSINormalizer  # noqa: E402
from tempest_v2.da.ai_train import (  # noqa: E402
    DEFAULT_AI_CKPT_ROOT,
    load_compiled_archive,
    train_ai_4dvar_stage,
    train_ai_qc_stage,
    train_unified_ai_4dvar_stage,
    train_unified_ai_qc_stage,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Tempest-NWP opt-in AI-QC + AI 4D-Var DA.")
    parser.add_argument(
        "--domain",
        choices=["unified", "lam_bnl_ns_de_2p5km", "d2_eu_lcc", "d1_global", "all"],
        default="unified",
    )
    parser.add_argument("--stage", choices=["qc", "4dvar", "all"], default="all")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_EXTERNAL_DATA_ROOT)
    parser.add_argument("--ckpt-root", type=Path, default=Path("/mnt/d/AI/weer-ai/Tempest/ai_da_checkpoints"))
    parser.add_argument("--epochs-qc", type=int, default=30)
    parser.add_argument("--epochs-4dvar", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-4dvar", type=float, default=3e-4)
    parser.add_argument("--base-ch", type=int, default=64)
    parser.add_argument("--n-iters", type=int, default=4)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    summary = {}

    if args.domain == "unified":
        cand_fams = ["d1_global", "d2_eu_lcc", "lam_bnl_ns_de_2p5km"]
        compiled_dir = args.data_root / "compiled"
        uni_norm_p = compiled_dir / "unified_normalizer.json"
        uni_norm = PerLevelSINormalizer.load_json(uni_norm_p) if uni_norm_p.is_file() else None
        archives = [
            load_compiled_archive(fam, args.data_root, normalizer_override=uni_norm)
            for fam in cand_fams
            if (compiled_dir / f"{fam}.zarr").exists()
        ]
        if not archives:
            raise FileNotFoundError(f"No compiled domain Zarrs found under {compiled_dir}; run build_ai_da_datasets.py first.")
        uni_res = {"domains": [a.domain_family for a in archives], "splits": {a.domain_family: a.split.to_metadata() for a in archives}}
        if args.stage in ("qc", "all"):
            _, qc_m = train_unified_ai_qc_stage(
                archives,
                args.ckpt_root,
                epochs=2 if args.smoke_test else args.epochs_qc,
                max_train_ts_per_dom=30 if args.smoke_test else 350,
                max_val_ts_per_dom=16 if args.smoke_test else 120,
                mirror_to_default=not args.smoke_test,
            )
            uni_res["ai_qc"] = qc_m
        if args.stage in ("4dvar", "all"):
            _, v_m = train_unified_ai_4dvar_stage(
                archives,
                args.ckpt_root,
                unified_normalizer=uni_norm,
                epochs=2 if args.smoke_test else args.epochs_4dvar,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum,
                lr=args.lr_4dvar,
                base_ch=args.base_ch,
                n_iters=args.n_iters,
                use_compile=args.compile,
                num_workers=args.num_workers,
                smoke_test=args.smoke_test,
            )
            uni_res["ai_4dvar"] = v_m
        summary["unified"] = uni_res
    else:
        doms = ["lam_bnl_ns_de_2p5km", "d2_eu_lcc", "d1_global"] if args.domain == "all" else [args.domain]
        for dom in doms:
            if not (args.data_root / "compiled" / f"{dom}.zarr").exists():
                continue
            arch = load_compiled_archive(dom, args.data_root)
            dom_res = {"split": arch.split.to_metadata()}
            if args.stage in ("qc", "all"):
                _, qc_m = train_ai_qc_stage(
                    arch,
                    args.ckpt_root,
                    epochs=2 if args.smoke_test else args.epochs_qc,
                    max_train_ts=40 if args.smoke_test else 450,
                    max_val_ts=20 if args.smoke_test else 160,
                )
                dom_res["ai_qc"] = qc_m
            if args.stage in ("4dvar", "all"):
                _, v_m = train_ai_4dvar_stage(
                    arch,
                    args.ckpt_root,
                    epochs=2 if args.smoke_test else args.epochs_4dvar,
                    batch_size=args.batch_size,
                    grad_accum_steps=args.grad_accum,
                    lr=args.lr_4dvar,
                    base_ch=args.base_ch,
                    n_iters=args.n_iters,
                    use_compile=args.compile,
                    num_workers=args.num_workers,
                    smoke_test=args.smoke_test,
                )
                dom_res["ai_4dvar"] = v_m
            summary[dom] = dom_res

    out_json = args.ckpt_root / "training_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    merged_summary = {}
    if out_json.is_file():
        try:
            prev_summary = json.loads(out_json.read_text(encoding="utf-8"))
            if isinstance(prev_summary, dict):
                merged_summary.update(prev_summary)
        except Exception:
            pass
    merged_summary.update(summary)
    out_json.write_text(json.dumps(merged_summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(merged_summary, indent=2, default=str))


if __name__ == "__main__":
    main()
