"""CLI for Multi-Country & North Sea Verification of Tempest-NWP .wx1 Forecasts."""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = PROJECT_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from tempest_v2.regional_verify import (  # noqa: E402
    REGIONS,
    VERIFICATION_PROVIDERS,
    verify_run_against_regional_stations,
)


def _fmt(val: float, spec: str = "+.2f") -> str:
    if val is None or not math.isfinite(float(val)):
        return "   n/a"
    return format(float(val), spec)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Tempest-NWP .wx1 forecasts against NL, North Sea, BE, DE, UK, FR, and DK stations."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", type=Path, help="Tempest run directory (containing manifest.json and d3/ or d2/)")
    src.add_argument("--wx1-dir", type=Path, help="Direct directory containing forecast_*_T+*h.wx1 files")
    parser.add_argument("--outdir", type=Path, default=None, help="Output directory for CSV/JSON/PNG artifacts")
    parser.add_argument("--obs-cache-dir", type=Path, default=None, help="Shared cache dir for station downloads")
    parser.add_argument(
        "--providers",
        type=str,
        default=None,
        help=f"Comma-separated provider filter (default all: {','.join(VERIFICATION_PROVIDERS)})",
    )
    parser.add_argument("--rim-margin-cells", type=int, default=12, help="Exclude outer LAM rim cells (default: 12)")
    parser.add_argument("--max-lead-hours", type=float, default=None, help="Optional maximum lead hour")
    parser.add_argument("--independent-after-hour", type=float, default=None, help="Independent spin-up threshold [h]")
    parser.add_argument("--compare-ifs", action="store_true", help="Compare side-by-side against cached ECMWF IFS forecast GRIBs")
    parser.add_argument("--compare-ifs-dir", type=Path, default=None, help="Explicit ECMWF IFS GRIB cache directory")
    parser.add_argument(
        "--compare-ifs-analysis",
        action="store_true",
        help="Compare 00Z/12Z domain & upper-air fields against ECMWF IFS 0.1° step-0 operational analyses",
    )
    parser.add_argument("--ifs-analysis-cache-dir", type=Path, default=None, help="Cache dir for IFS 0.1° step-0 analyses")
    parser.add_argument("--ifs-analysis-source", type=str, default="google", help="ECMWF mirror for step-0 analyses (default: google)")
    parser.add_argument("--no-maps", action="store_true", help="Skip 6-hourly regional PNG map generation")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    target = args.run_dir if args.run_dir is not None else args.wx1_dir
    assert target is not None
    prov_list = [p.strip() for p in args.providers.split(",") if p.strip()] if args.providers else None

    summary = verify_run_against_regional_stations(
        target,
        outdir=args.outdir,
        obs_cache_dir=args.obs_cache_dir,
        providers=prov_list,
        rim_margin_cells=args.rim_margin_cells,
        independent_after_hour=args.independent_after_hour,
        max_lead_hours=args.max_lead_hours,
        compare_ifs=args.compare_ifs or (args.compare_ifs_dir is not None),
        ifs_grib_dir=args.compare_ifs_dir,
        compare_ifs_analysis=args.compare_ifs_analysis,
        ifs_analysis_cache_dir=args.ifs_analysis_cache_dir,
        ifs_analysis_source=args.ifs_analysis_source,
        make_maps=not args.no_maps,
    )

    print(
        f"\n=== Multi-Country & Noordzee Verificatie | Domein: {summary['domain_name']} "
        f"| Uren: {summary['verified_hours']} | Providers: {summary['providers_raw_counts']} ==="
    )
    print(
        "Regio               Stns  Obs-h | T2m(bias/RMSE)  | Td2m(bias) | RH(bias) | "
        "MSLP(bias/RMSE)  | Wind(bias/RMSE/DirMAE) | SS(T2m/MSLP/Ws vs IFS)"
    )
    print("-" * 138)
    by_reg = summary.get("independent_by_region") or {}
    for reg in (*REGIONS, "ALL_LAND", "ALL_STATIONS"):
        b = by_reg.get(reg)
        if not b:
            continue
        sk = b.get("skill_vs_ifs") or {}
        ss_t = _fmt(sk.get("t2m", {}).get("skill_score", float("nan")), "+.2f")
        ss_p = _fmt(sk.get("mslp", {}).get("skill_score", float("nan")), "+.2f")
        ss_w = _fmt(sk.get("ws10", {}).get("skill_score", float("nan")), "+.2f")
        print(
            f"{reg:<18s} {b.get('n_unique_stations', b['n_stations']):4d} {b['t2m']['n']:6d} | "
            f"{_fmt(b['t2m']['bias'])} / {_fmt(b['t2m']['rmse'], '.2f')} K | "
            f"{_fmt(b['td2m']['bias'])} K  | {_fmt(b['rh']['bias'], '+.1f')}%  | "
            f"{_fmt(b['mslp']['bias'])} / {_fmt(b['mslp']['rmse'], '.2f')} | "
            f"{_fmt(b['ws10']['bias'])} / {_fmt(b['ws10']['rmse'], '.2f')} / {_fmt(b['wdir']['mae_deg'], '.0f')}° | "
            f"{ss_t} / {ss_p} / {ss_w}"
        )

    ua = (summary.get("ifs_analysis_upper_air") or {}).get("overall")
    if ua:
        print("\n=== Bovenlucht & Oppervlak vs ECMWF IFS 0.1° Step-0 Analyse (00Z/12Z) ===")
        for label, key, unit in (
            ("MSLP", "mslp_hpa", "hPa"),
            ("T2m", "t2m_c", "K"),
            ("T850", "t850_k", "K"),
            ("Z500", "gh500_m", "m"),
            ("Wind850", "wspd850_ms", "m/s"),
            ("Q850", "q850_gkg", "g/kg"),
        ):
            blk = ua.get(key) or {}
            print(
                f"  {label:<8s}: bias={_fmt(blk.get('bias', float('nan')))} {unit}, "
                f"RMSE={_fmt(blk.get('rmse', float('nan')), '.2f')} {unit} (uren={blk.get('n_hours', 0)})"
            )
    print(f"\nSamenvatting opgeslagen: {summary['artifacts']['summary_json']}")


if __name__ == "__main__":
    main()
