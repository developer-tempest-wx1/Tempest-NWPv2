"""Build multi-year historical ERA5 & real-observation archives for Tempest AI 4D-Var + AI-QC."""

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

from tempest_v2.da.ai_dataset_builder import DEFAULT_EXTERNAL_DATA_ROOT, build_all_datasets  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free multi-year AI 4D-Var / AI-QC datasets.")
    parser.add_argument(
        "--domain",
        choices=["unified", "lam_bnl_ns_de_2p5km", "d2_eu_lcc", "d1_global", "all"],
        default="unified",
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_EXTERNAL_DATA_ROOT)
    parser.add_argument("--start-year", type=int, default=2010)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--no-metar", action="store_true")
    parser.add_argument("--no-cmems", action="store_true")
    parser.add_argument("--force-recompile", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    domains = (
        ["d1_global", "d2_eu_lcc", "lam_bnl_ns_de_2p5km"]
        if args.domain in ("unified", "all")
        else [args.domain]
    )
    summary = build_all_datasets(
        args.data_root,
        domains=domains,
        start_year=args.start_year,
        end_year=args.end_year,
        include_metar=not args.no_metar,
        include_cmems=not args.no_cmems,
        force_recompile=args.force_recompile,
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
