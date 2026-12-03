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

from tempest_v2.da.ai_dataset_builder import DEFAULT_AI_DATA_ROOT  # noqa: E402
from tempest_v2.da.ai_train import (  # noqa: E402
    DEFAULT_AI_CKPT_ROOT,
    load_compiled_archive,
    train_ai_4dvar_stage,
    train_ai_qc_stage,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Tempest-NWP opt-in AI-QC + AI 4D-Var DA.")
    parser.add_argument("--domain", choices=["lam_bnl_ns_de_2p5km", "d1_global", "all"], default="all")
    parser.add_argument("--stage", choices=["qc", "4dvar", "all"], default="all")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_AI_DATA_ROOT)
    parser.add_argument("--ckpt-root", type=Path, default=DEFAULT_AI_CKPT_ROOT)
    parser.add_argument("--epochs-qc", type=int, default=30)
    parser.add_argument("--epochs-4dvar", type=int, default=45)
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
    doms = ["lam_bnl_ns_de_2p5km", "d1_global"] if args.domain == "all" else [args.domain]
    summary = {}

    for dom in doms:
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
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
