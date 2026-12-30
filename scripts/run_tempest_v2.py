"""Operational CLI entrypoint for Tempest-NWP v2 (0% AI / 0% ML)."""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import logging
import os
import sys
import time
from pathlib import Path

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover - optional terminal progress bar
    _tqdm = None


class _TqdmLoggingHandler(logging.Handler):
    """Route log lines via tqdm.write so live progress bars never get torn."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            if _tqdm is not None:
                _tqdm.write(msg, file=sys.stderr)
            else:
                sys.stderr.write(msg + "\n")
            sys.stderr.flush()
        except Exception:
            self.handleError(record)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = PROJECT_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from tempest_v2.ic_builder import (  # noqa: E402
    aurora_wx1_to_ic,
    build_domain_static_fields,
    clear_cfgrib_cache,
    ecmwf_grib_to_domain_state,
    load_tempest_restart_wx1,
)
from tempest_v2.ingest_dwd_poi import ingest_dwd_poi_observations  # noqa: E402
from tempest_v2.ingest_ecmwf import download_ecmwf_cold_start  # noqa: E402
from tempest_v2.ingest_knmi_observations import ingest_knmi_observations  # noqa: E402
from tempest_v2.projection import (  # noqa: E402
    D1_DOMAIN_DEFAULT_DT_S,
    LAM_DOMAIN_DEFAULT_DT_S,
    get_domain_spec,
)
from tempest_v2.runner import (  # noqa: E402
    forecast_output_schedule_hours,
    run_domain_forecast,
    run_ecmwf_lbc_lam_pipeline,
    run_era5_hindcast_lam_pipeline,
    run_nested_child_lam_pipeline,
    run_three_nest_pipeline,
    run_two_nest_pipeline,
)
from tempest_v2.verification import (  # noqa: E402
    load_station_obs_wx1,
    run_domain_3dvar,
    verify_against_stations,
)


def _grib_valid_time(path):
    import eccodes as ec

    with open(path, "rb") as f:
        h = ec.codes_grib_new_from_file(f)
        date, hour = ec.codes_get(h, "validityDate"), ec.codes_get(h, "validityTime") // 100
        ec.codes_release(h)
    return datetime.datetime.strptime(f"{date}{hour:02d}", "%Y%m%d%H").replace(tzinfo=datetime.timezone.utc)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tempest-NWP v2 — Classical GPU Non-Hydrostatic NWP (0% AI / 0% ML)"
    )
    parser.add_argument(
        "--mode",
        choices=[
            "d1_to_d2_to_d3",
            "d2_to_d3",
            "lam_ecmwf_lbc",
            "lam_era5_hindcast",
            "lam_nested",
            "lam_bnl_ns_de_2p5km",
            "lam_eu_5km",
            "d3",
            "d3_benelux_2p5km",
            "d3_1p5km",
            "d2",
            "d1",
        ],
        default="d2_to_d3",
    )
    parser.add_argument(
        "--lam-domain",
        choices=list(LAM_DOMAIN_DEFAULT_DT_S),
        default="lam_bnl_ns_de_2p5km",
        help="Target LAM domain for --mode lam_ecmwf_lbc / lam_era5_hindcast / lam_nested",
    )
    parser.add_argument(
        "--parent-run-dir",
        type=Path,
        default=None,
        help="Completed parent run directory (with forecast_*.wx1) for --mode lam_nested",
    )
    parser.add_argument(
        "--start-lead-hours",
        type=float,
        default=0.0,
        help="Parent forecast lead hour [h] to start --mode lam_nested from (default: 0.0)",
    )
    parser.add_argument(
        "--lam-center-lat",
        type=float,
        default=None,
        help="Optional custom center latitude [deg N] to relocate sub-km / LAM domains",
    )
    parser.add_argument(
        "--lam-center-lon",
        type=float,
        default=None,
        help="Optional custom center longitude [deg E] to relocate sub-km / LAM domains",
    )
    parser.add_argument(
        "--lbc-resol",
        choices=["auto", "0p1", "0p25"],
        default="auto",
        help="ECMWF Open Data resolution for --mode lam_ecmwf_lbc (auto = 0p1 with 0p25 fallback)",
    )
    parser.add_argument(
        "--lbc-interval-hours",
        type=float,
        default=3.0,
        help="ECMWF LBC cadence [h] for --mode lam_ecmwf_lbc (default: 3.0)",
    )
    parser.add_argument(
        "--ecmwf-source",
        choices=["auto", "google", "ecmwf", "aws", "azure"],
        default="auto",
        help="ECMWF Open Data mirror for LBC/IC downloads (default: auto fallback google->ecmwf->azure->aws)",
    )
    parser.add_argument(
        "--download-lbc",
        action="store_true",
        help="Download time-varying ECMWF LBC steps even when local --sfc-grib/--pl-grib IC files are supplied",
    )
    parser.add_argument("--lbc-dir", type=Path, default=None, help="Optional prebuilt LBC WX-1 directory")
    parser.add_argument("--lbc-cache-dir", type=Path, default=None, help="Shared GRIB2 cache dir across LAM domains")
    parser.add_argument("--era5-cache-dir", type=Path, default=None, help="Shared ARCO-ERA5 regional WX-1 cache dir for --mode lam_era5_hindcast")
    parser.add_argument("--era5-land-soil", type=Path, default=None, help="Optional 9 km ERA5-Land soil/skin/snow file (.wx1/.nc/.grib2)")
    parser.add_argument(
        "--stream-era5-lbc",
        action="store_true",
        help="Stream ERA5 LBC time steps directly into rim-packed LBC .wx1 without intermediate era5_0p25_*.wx1 cache",
    )
    parser.add_argument("--init-time", type=str, default=None, help="Optional UTC ISO init time (e.g. 2026-11-22T18:00Z)")
    parser.add_argument(
        "--dt-lam",
        type=float,
        default=None,
        help="LAM dynamics step [s] (default: auto 0.25s/0.5s/2s/6s/12s/15s by domain dx)",
    )
    parser.add_argument(
        "--d1-domain",
        choices=list(D1_DOMAIN_DEFAULT_DT_S),
        default="d1_global_0p25",
        help="Global D1 grid resolution (0p4=44.5km 1-tile@nz65 / 2-tile@nz137)",
    )
    parser.add_argument("--nz", type=int, choices=[65, 90, 137], default=65)
    parser.add_argument("--hours", type=float, default=6.0)
    parser.add_argument("--d1-hours", type=float, default=None, help="Optional global D1 forecast length [h]")
    parser.add_argument(
        "--ecmwf",
        action="store_true",
        help="Select ECMWF output schedule (3-hourly through T+144, then 6-hourly through T+360); physics/dynamics remain 100%% Tempest.",
    )
    parser.add_argument("--ic-source", choices=["ecmwf", "aurora", "restart"], default="ecmwf")
    parser.add_argument("--sfc-grib", type=Path, default=None)
    parser.add_argument("--pl-grib", type=Path, default=None)
    parser.add_argument("--aurora-ic", type=Path, default=None)
    parser.add_argument("--restart-in", type=Path, default=None)
    parser.add_argument("--d1-restart-in", type=Path, default=None, help="Optional D1 WX-1 restart file for warm-start cycling")
    parser.add_argument("--d2-restart-in", type=Path, default=None, help="Optional D2 WX-1 restart file for warm-start cycling")
    parser.add_argument("--osisaf-wx1", type=Path, default=None, help="Optional OSI-SAF sea-ice WX-1 observation file")
    parser.add_argument("--obs-dir", type=Path, default=PROJECT_ROOT / "data" / "observations")
    parser.add_argument("--da-window", type=float, default=6.0, help="4D-Var: venster [h] vanaf de analysetijd")
    parser.add_argument("--da-slot", type=float, default=60.0, help="4D-Var: tijdslot [min]")
    parser.add_argument("--da-iterations", type=int, default=25, help="Maximaal aantal CG-iteraties")
    parser.add_argument("--da-tlm", choices=["full", "advection"], default="full", help="4D-Var lineair model")
    parser.add_argument("--da-trajectory", choices=["tempest", "advection"], default="tempest",
                        help="4D-Var achtergrondbaan: Tempest-forecast met volle fysica, of alleen advectie")
    parser.add_argument("--da-hours", type=float, default=6.0, help="Observatievenster +/- uren")
    parser.add_argument("--atms", action="store_true", help="ATMS-profielen aanmaken voor de DA")
    parser.add_argument("--download-live", action="store_true", help="Fetch live ECMWF/KNMI/DWD feeds before running")
    parser.add_argument("--enable-da", action="store_true", help="Assimilate KNMI + DWD station obs via Balanced 3D-Var + IAU")
    parser.add_argument(
        "--da-engine",
        type=str,
        choices=["classical", "4dvar", "ai_4dvar"],
        default="classical",
        help="Opt-in Data Assimilation engine: classical (default 0%% AI) or ai_4dvar",
    )
    parser.add_argument(
        "--ai-qc",
        action="store_true",
        default=False,
        help="Opt-in 4-layer QC + trained AIQualityControlNet outlier weighting before assimilation",
    )
    parser.add_argument(
        "--ai-da-checkpoint",
        type=str,
        default=None,
        help="Optional explicit path to trained AI 4D-Var .pt checkpoint",
    )
    parser.add_argument(
        "--ai-qc-checkpoint",
        type=str,
        default=None,
        help="Optional explicit path to trained AI-QC .pt checkpoint",
    )
    parser.add_argument(
        "--ai-da-device",
        type=str,
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Compute device for opt-in AI DA/QC inference",
    )
    parser.add_argument(
        "--ai-da-blend",
        type=float,
        default=1.0,
        help="Optional increment scaling factor in (0, 1] for opt-in AI 4D-Var",
    )
    parser.add_argument("--enable-ocean-si3", action="store_true", help="Enable coupled NEMO 5.0.2 + SI3 GPU ocean/sea-ice")
    parser.add_argument("--no-ocean-si3", action="store_true", help="Disable coupled NEMO+SI3 even in D1 modes")
    parser.add_argument("--no-3d-diagnostics", action="store_true", help="Disable 3D pressure-level & CAPE/synoptic WX-1 diagnostics")
    parser.add_argument("--physics-every", type=int, default=5, help="Substep physics cadence every N dynamics steps")
    parser.add_argument("--dt-d1", type=float, default=None, help="D1 dynamics step [s] (default: auto 60/90/120s for 0p25/0p4/0p5)")
    parser.add_argument("--dt-d2", type=float, default=20.0)
    parser.add_argument("--dt-d3", type=float, default=6.0, help="D3 dynamics step [s] (default: 6.0 for 2.5 km D3; use 4.0 for d3_1p5km)")
    parser.add_argument("--outdir", type=Path, default=PROJECT_ROOT / "data" / "forecasts")
    parser.add_argument("--runs-root", type=Path, default=None, help="Isolated per-cycle runs root (YYYYMMDD_HHZ/...)")
    parser.add_argument("--cycle-restart-hours", type=str, default="6.0", help="Comma-separated cycle restart leads [h]")
    parser.add_argument("--ensemble-members", type=int, default=0, help="0=CF only, 51=CF + 50 perturbed members")
    parser.add_argument("--ensemble-hours", type=float, default=None, help="Ensemble forecast length [h]")
    parser.add_argument("--ensemble-seed", type=int, default=None)
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    parser.add_argument(
        "--quiet-steps",
        action="store_true",
        help="Suppress per-step CLI log lines (keep phase/output logs and tqdm bar)",
    )
    parser.add_argument(
        "--pbl-last",
        action="store_true",
        default=False,
        help="IFS 50r1 physics ordering: execute vertical diffusion/PBL after moist microphysics",
    )
    parser.add_argument(
        "--cy46-physics",
        action="store_true",
        default=False,
        help="HARMONIE-AROME Cy46 physics: pressure CDNC profile (0.25x at k=0), Nielsen LW cloud optics, snow-melt f_sn>=0.25, XRIMAX=0.2",
    )
    parser.add_argument(
        "--mem-profile-every",
        type=int,
        default=0,
        help="Optional diagnostic interval [steps] logging RSS, swap, VRAM, live np.ndarray count, and GPU telemetry (0 = off)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[_TqdmLoggingHandler()],
        force=True,
    )
    logger = logging.getLogger("tempest_v2.cli")
    cyc_rst_hours = tuple(float(h.strip()) for h in args.cycle_restart_hours.split(",") if h.strip())
    show_progress = not args.no_progress
    log_steps = not args.quiet_steps

    sfc_grib = args.sfc_grib
    pl_grib = args.pl_grib
    obs_dir_eff = args.obs_dir

    init_dt_arg = None
    if args.init_time:
        raw_t = datetime.datetime.fromisoformat(args.init_time.strip().replace("Z", "+00:00"))
        init_dt_arg = raw_t.replace(tzinfo=datetime.timezone.utc) if raw_t.tzinfo is None else raw_t.astimezone(datetime.timezone.utc)

    obs_target_dt = init_dt_arg
    if obs_target_dt is None and args.mode == "lam_ecmwf_lbc" and args.ic_source != "restart":
        ref_utc = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=35)
        obs_target_dt = ref_utc.replace(hour=(ref_utc.hour // 3) * 3, minute=0, second=0, microsecond=0)

    if args.da_engine == "4dvar":
        os.environ["TEMPEST_4DVAR_WINDOW_H"] = str(args.da_window)
        os.environ["TEMPEST_4DVAR_SLOT_MIN"] = str(args.da_slot)
        os.environ["TEMPEST_4DVAR_TLM"] = args.da_tlm
    else:
        os.environ.pop("TEMPEST_4DVAR_WINDOW_H", None)

    if args.download_live:
        if args.mode != "lam_ecmwf_lbc" and args.ic_source == "ecmwf" and (sfc_grib is None or pl_grib is None):
            raw_dir = (args.runs_root / "raw_ecmwf") if args.runs_root is not None else (args.outdir / "raw_ecmwf")
            sfc_grib, pl_grib, _ = download_ecmwf_cold_start(
                step=0, prefer_0p1=False, output_dir=raw_dir
            )
        # Waarnemingen rond de analysetijd ophalen, niet rond "nu"
        if obs_target_dt is None and args.ic_source == "ecmwf" and sfc_grib is not None and Path(sfc_grib).is_file():
            obs_target_dt = _grib_valid_time(sfc_grib)
        ingest_hours = args.da_hours
        if args.da_engine == "4dvar" and obs_target_dt is not None:
            obs_target_dt = obs_target_dt + datetime.timedelta(hours=args.da_window / 2)
            ingest_hours = args.da_window / 2
        if args.enable_da:
            from tempest_v2.download_all_observations import run_observation_ingest_pipeline

            args.obs_dir.mkdir(parents=True, exist_ok=True)
            if args.mode in ("lam_ecmwf_lbc", "lam_era5_hindcast", "lam_nested"):
                radar_target_spec = get_domain_spec(
                    args.lam_domain,
                    nz=args.nz,
                    center_lat_deg=args.lam_center_lat,
                    center_lon_deg=args.lam_center_lon,
                )
            elif args.mode in ("lam_bnl_ns_de_2p5km", "lam_eu_5km"):
                radar_target_spec = get_domain_spec(args.mode, nz=args.nz)
            else:
                radar_target_spec = None if args.mode == "d1" else get_domain_spec("d3", nz=args.nz)
            obs_dir_eff, _ = run_observation_ingest_pipeline(
                args.obs_dir,
                da_hours=ingest_hours,
                include_sondehub=True,
                spec_for_radar=radar_target_spec,
                target_time_utc=obs_target_dt,
            )
            if args.atms and sfc_grib is not None and pl_grib is not None:
                import subprocess

                res = subprocess.run([sys.executable, str(Path(__file__).with_name("atms_radiance.py")),
                                      "--sfc", str(sfc_grib), "--pl", str(pl_grib),
                                      "--run-folder", str(obs_dir_eff)])
                if res.returncode != 0:
                    logger.warning("ATMS-stap mislukt; run gaat verder zonder ATMS")

    use_ocean = False if args.no_ocean_si3 else (
        True if (args.enable_ocean_si3 or args.mode in ("d1_to_d2_to_d3", "d1")) else False
    )
    include_3d_diag = not args.no_3d_diagnostics
    dt_d1_eff = float(args.dt_d1) if args.dt_d1 is not None else D1_DOMAIN_DEFAULT_DT_S[args.d1_domain]

    if args.mode == "lam_ecmwf_lbc":
        phys_lam = args.physics_every if "--physics-every" in sys.argv else None
        lam_spec = get_domain_spec(
            args.lam_domain,
            nz=args.nz,
            center_lat_deg=args.lam_center_lat,
            center_lon_deg=args.lam_center_lon,
        )
        summary = run_ecmwf_lbc_lam_pipeline(
            lam_domain=args.lam_domain,
            lam_spec=lam_spec,
            forecast_hours=args.hours,
            nz=args.nz,
            init_time_utc=init_dt_arg,
            ic_source=args.ic_source,
            sfc_grib=sfc_grib,
            pl_grib=pl_grib,
            aurora_wx1_path=args.aurora_ic,
            restart_path=args.restart_in,
            obs_dir=obs_dir_eff if args.enable_da else None,
            outdir=args.outdir,
            runs_root=args.runs_root,
            cycle_restart_hours=cyc_rst_hours,
            ensemble_members=args.ensemble_members,
            ensemble_lead_hours=args.ensemble_hours,
            ensemble_seed=args.ensemble_seed,
            ecmwf_schedule=args.ecmwf,
            enable_da=args.enable_da,
            dt_s=args.dt_lam,
            physics_every=phys_lam,
            lbc_dir=args.lbc_dir,
            lbc_cache_dir=args.lbc_cache_dir,
            lbc_resol=args.lbc_resol,
            lbc_interval_hours=args.lbc_interval_hours,
            download_lbc=args.download_lbc or args.download_live or (args.lbc_dir is None and (sfc_grib is None or pl_grib is None)),
            ecmwf_source=args.ecmwf_source,
            enable_ocean_si3=use_ocean,
            include_3d_diagnostics=include_3d_diag,
            osisaf_wx1_path=args.osisaf_wx1,
            show_progress=show_progress,
            log_steps=log_steps,
            mem_profile_every=args.mem_profile_every,
            pbl_last=args.pbl_last,
            cy46_physics=args.cy46_physics,
            da_engine=args.da_engine,
            enable_ai_qc=args.ai_qc,
            ai_da_checkpoint=args.ai_da_checkpoint,
            ai_qc_checkpoint=args.ai_qc_checkpoint,
            ai_da_device=args.ai_da_device,
            ai_da_blend=args.ai_da_blend,
        )
        printable = {
            "mode": "lam_ecmwf_lbc",
            "domain": args.lam_domain,
            "run_dir": str(summary.get("run_dir")),
            "elapsed_s": summary["lam"]["elapsed_s"],
            "num_tiles": summary["lam"]["num_tiles"],
            "outputs": [str(p) for p in summary["lam"]["output_paths"]],
            "lbc": summary.get("lbc"),
            "restart": str(summary["lam"].get("restart_path")) if summary["lam"].get("restart_path") else None,
            "ocean_restart": str(summary["lam"].get("ocean_restart_path")) if summary["lam"].get("ocean_restart_path") else None,
            "cycle_restart_paths": [str(p) for p in summary.get("cycle_restart_paths", [])],
            "da": summary["da"],
            "ensemble": summary.get("ensemble"),
        }
        print(json.dumps(printable, indent=2, default=str))
        return

    if args.mode == "lam_era5_hindcast":
        if init_dt_arg is None:
            raise SystemExit("--init-time (ISO UTC, e.g. 2024-01-15T00:00Z) is required for --mode lam_era5_hindcast")
        phys_lam = args.physics_every if "--physics-every" in sys.argv else None
        lbc_int_h = args.lbc_interval_hours if "--lbc-interval-hours" in sys.argv else 1.0
        lam_spec = get_domain_spec(
            args.lam_domain,
            nz=args.nz,
            center_lat_deg=args.lam_center_lat,
            center_lon_deg=args.lam_center_lon,
        )
        summary = run_era5_hindcast_lam_pipeline(
            init_dt_arg,
            lam_domain=args.lam_domain,
            lam_spec=lam_spec,
            forecast_hours=args.hours,
            nz=args.nz,
            era5_land_soil_path=args.era5_land_soil,
            obs_dir=obs_dir_eff if args.enable_da else None,
            outdir=args.outdir,
            runs_root=args.runs_root,
            cycle_restart_hours=cyc_rst_hours,
            ensemble_members=args.ensemble_members,
            ensemble_lead_hours=args.ensemble_hours,
            ensemble_seed=args.ensemble_seed,
            ecmwf_schedule=args.ecmwf,
            enable_da=args.enable_da,
            dt_s=args.dt_lam,
            physics_every=phys_lam,
            lbc_dir=args.lbc_dir,
            era5_cache_dir=args.era5_cache_dir,
            lbc_interval_hours=lbc_int_h,
            stream_lbc=args.stream_era5_lbc,
            enable_ocean_si3=use_ocean,
            include_3d_diagnostics=include_3d_diag,
            osisaf_wx1_path=args.osisaf_wx1,
            show_progress=show_progress,
            log_steps=log_steps,
            mem_profile_every=args.mem_profile_every,
            pbl_last=args.pbl_last,
            cy46_physics=args.cy46_physics,
            da_engine=args.da_engine,
            enable_ai_qc=args.ai_qc,
            ai_da_checkpoint=args.ai_da_checkpoint,
            ai_qc_checkpoint=args.ai_qc_checkpoint,
            ai_da_device=args.ai_da_device,
            ai_da_blend=args.ai_da_blend,
        )
        printable = {
            "mode": "lam_era5_hindcast",
            "domain": args.lam_domain,
            "run_dir": str(summary.get("run_dir")),
            "elapsed_s": summary["lam"]["elapsed_s"],
            "num_tiles": summary["lam"]["num_tiles"],
            "outputs": [str(p) for p in summary["lam"]["output_paths"]],
            "lbc": summary.get("lbc"),
            "restart": str(summary["lam"].get("restart_path")) if summary["lam"].get("restart_path") else None,
            "ocean_restart": str(summary["lam"].get("ocean_restart_path")) if summary["lam"].get("ocean_restart_path") else None,
            "cycle_restart_paths": [str(p) for p in summary.get("cycle_restart_paths", [])],
            "da": summary["da"],
            "ensemble": summary.get("ensemble"),
        }
        print(json.dumps(printable, indent=2, default=str))
        return

    if args.mode == "lam_nested":
        if args.parent_run_dir is None:
            raise SystemExit("--parent-run-dir is required for --mode lam_nested")
        phys_lam = args.physics_every if "--physics-every" in sys.argv else None
        lam_spec = get_domain_spec(
            args.lam_domain,
            nz=args.nz,
            center_lat_deg=args.lam_center_lat,
            center_lon_deg=args.lam_center_lon,
        )
        summary = run_nested_child_lam_pipeline(
            args.parent_run_dir,
            lam_domain=args.lam_domain,
            lam_spec=lam_spec,
            forecast_hours=args.hours,
            start_lead_hours=args.start_lead_hours,
            nz=args.nz,
            obs_dir=obs_dir_eff if args.enable_da else None,
            outdir=args.outdir,
            runs_root=args.runs_root,
            cycle_restart_hours=cyc_rst_hours,
            ensemble_members=args.ensemble_members,
            ensemble_lead_hours=args.ensemble_hours,
            ensemble_seed=args.ensemble_seed,
            ecmwf_schedule=args.ecmwf,
            enable_da=args.enable_da,
            dt_s=args.dt_lam,
            physics_every=phys_lam,
            lbc_dir=args.lbc_dir,
            enable_ocean_si3=use_ocean,
            include_3d_diagnostics=include_3d_diag,
            osisaf_wx1_path=args.osisaf_wx1,
            show_progress=show_progress,
            log_steps=log_steps,
            mem_profile_every=args.mem_profile_every,
            pbl_last=args.pbl_last,
            cy46_physics=args.cy46_physics,
            da_engine=args.da_engine,
            enable_ai_qc=args.ai_qc,
            ai_da_checkpoint=args.ai_da_checkpoint,
            ai_qc_checkpoint=args.ai_qc_checkpoint,
            ai_da_device=args.ai_da_device,
            ai_da_blend=args.ai_da_blend,
        )
        printable = {
            "mode": "lam_nested",
            "domain": lam_spec.name,
            "parent_run_dir": str(args.parent_run_dir),
            "run_dir": str(summary.get("run_dir")),
            "elapsed_s": summary["lam"]["elapsed_s"],
            "num_tiles": summary["lam"]["num_tiles"],
            "outputs": [str(p) for p in summary["lam"]["output_paths"]],
            "lbc": summary.get("lbc"),
            "restart": str(summary["lam"].get("restart_path")) if summary["lam"].get("restart_path") else None,
            "ocean_restart": str(summary["lam"].get("ocean_restart_path")) if summary["lam"].get("ocean_restart_path") else None,
            "cycle_restart_paths": [str(p) for p in summary.get("cycle_restart_paths", [])],
            "da": summary["da"],
            "ensemble": summary.get("ensemble"),
        }
        print(json.dumps(printable, indent=2, default=str))
        return

    if args.mode == "d1_to_d2_to_d3":
        summary = run_three_nest_pipeline(
            forecast_hours=args.hours,
            d1_forecast_hours=args.d1_hours,
            nz=args.nz,
            ic_source=args.ic_source,
            sfc_grib=sfc_grib,
            pl_grib=pl_grib,
            aurora_wx1_path=args.aurora_ic,
            restart_path=args.restart_in,
            d2_restart_path=args.d2_restart_in,
            d1_restart_path=args.d1_restart_in,
            obs_dir=obs_dir_eff if args.enable_da else None,
            outdir=args.outdir,
            runs_root=args.runs_root,
            cycle_restart_hours=cyc_rst_hours,
            ensemble_members=args.ensemble_members,
            ensemble_lead_hours=args.ensemble_hours,
            ensemble_seed=args.ensemble_seed,
            d1_spec=get_domain_spec(args.d1_domain, nz=args.nz),
            ecmwf_schedule=args.ecmwf,
            enable_da=args.enable_da,
            dt_d1_s=dt_d1_eff,
            dt_d2_s=args.dt_d2,
            dt_d3_s=args.dt_d3,
            physics_every=args.physics_every,
            enable_ocean_si3=use_ocean,
            include_3d_diagnostics=include_3d_diag,
            osisaf_wx1_path=args.osisaf_wx1,
            show_progress=show_progress,
            log_steps=log_steps,
            mem_profile_every=args.mem_profile_every,
            pbl_last=args.pbl_last,
            cy46_physics=args.cy46_physics,
            da_engine=args.da_engine,
            enable_ai_qc=args.ai_qc,
            ai_da_checkpoint=args.ai_da_checkpoint,
            ai_qc_checkpoint=args.ai_qc_checkpoint,
            ai_da_device=args.ai_da_device,
            ai_da_blend=args.ai_da_blend,
        )
        printable = {
            "run_dir": str(summary.get("run_dir")),
            "d1_elapsed_s": summary["d1"]["elapsed_s"],
            "d2_elapsed_s": summary["d2"]["elapsed_s"],
            "d3_elapsed_s": summary["d3"]["elapsed_s"],
            "d1_outputs": [str(p) for p in summary["d1"]["output_paths"]],
            "d2_outputs": [str(p) for p in summary["d2"]["output_paths"]],
            "d3_outputs": [str(p) for p in summary["d3"]["output_paths"]],
            "ocean_restarts": {
                k: str(summary[k].get("ocean_restart_path"))
                for k in ("d1", "d2", "d3")
                if summary[k].get("ocean_restart_path") is not None
            },
            "cycle_restart_paths": [str(p) for p in summary.get("cycle_restart_paths", [])],
            "da": summary["da"],
            "ensemble": summary.get("ensemble"),
        }
        print(json.dumps(printable, indent=2, default=str))
        return

    if args.mode == "d2_to_d3":
        summary = run_two_nest_pipeline(
            forecast_hours=args.hours,
            nz=args.nz,
            ic_source=args.ic_source,
            sfc_grib=sfc_grib,
            pl_grib=pl_grib,
            aurora_wx1_path=args.aurora_ic,
            restart_path=args.restart_in,
            d2_restart_path=args.d2_restart_in,
            obs_dir=obs_dir_eff if args.enable_da else None,
            outdir=args.outdir,
            runs_root=args.runs_root,
            cycle_restart_hours=cyc_rst_hours,
            ensemble_members=args.ensemble_members,
            ensemble_lead_hours=args.ensemble_hours,
            ensemble_seed=args.ensemble_seed,
            ecmwf_schedule=args.ecmwf,
            enable_da=args.enable_da,
            dt_d2_s=args.dt_d2,
            dt_d3_s=args.dt_d3,
            physics_every=args.physics_every,
            enable_ocean_si3=use_ocean,
            include_3d_diagnostics=include_3d_diag,
            osisaf_wx1_path=args.osisaf_wx1,
            show_progress=show_progress,
            log_steps=log_steps,
            mem_profile_every=args.mem_profile_every,
            pbl_last=args.pbl_last,
            cy46_physics=args.cy46_physics,
            da_engine=args.da_engine,
            enable_ai_qc=args.ai_qc,
            ai_da_checkpoint=args.ai_da_checkpoint,
            ai_qc_checkpoint=args.ai_qc_checkpoint,
            ai_da_device=args.ai_da_device,
            ai_da_blend=args.ai_da_blend,
        )
        printable = {
            "run_dir": str(summary.get("run_dir")),
            "d2_elapsed_s": summary["d2"]["elapsed_s"],
            "d3_elapsed_s": summary["d3"]["elapsed_s"],
            "d3_outputs": [str(p) for p in summary["d3"]["output_paths"]],
            "cycle_restart_paths": [str(p) for p in summary.get("cycle_restart_paths", [])],
            "da": summary["da"],
            "ensemble": summary.get("ensemble"),
        }
        print(json.dumps(printable, indent=2, default=str))
        return

    logger.info("=== Single-Domain Mode [%s] | nz=%d | hours=%.2fh ===", args.mode, args.nz, args.hours)
    t_prep0 = time.perf_counter()
    spec = get_domain_spec(args.d1_domain if args.mode == "d1" else args.mode, nz=args.nz)
    hs_m, sstatic = build_domain_static_fields(spec)
    logger.info("[%s] Building initial conditions from %s...", spec.name, args.ic_source)
    rst_single = (
        args.d1_restart_in if (args.mode == "d1" and args.d1_restart_in is not None)
        else (args.d2_restart_in if (args.mode == "d2" and args.d2_restart_in is not None) else args.restart_in)
    )
    if args.ic_source == "restart" and rst_single is not None:
        state_3d, surf_state, meta = load_tempest_restart_wx1(rst_single)
        init_dt = datetime.datetime.fromisoformat(meta["valid_time_utc"].replace("Z", "+00:00"))
    elif args.ic_source == "aurora" and args.aurora_ic is not None:
        state_3d, surf_state = aurora_wx1_to_ic(args.aurora_ic, spec, hs_m)
        init_dt = datetime.datetime.now(datetime.timezone.utc).replace(minute=0, second=0, microsecond=0)
    elif sfc_grib is not None and pl_grib is not None:
        state_3d, surf_state, init_dt = ecmwf_grib_to_domain_state(
            sfc_grib, pl_grib, spec, hs_m, surface_static=sstatic
        )
    else:
        raise SystemExit("Specify --sfc-grib/--pl-grib, --aurora-ic, --restart-in, or --download-live")
    logger.info("[%s] Static & IC ready in %.2fs (init=%s)", spec.name, time.perf_counter() - t_prep0, init_dt.isoformat())

    da_report = {}
    iau_f = None
    os.environ.pop("TEMPEST_4DVAR_TRAJ_DIR", None)
    if args.enable_da and args.da_engine == "4dvar" and args.da_trajectory == "tempest":
        import shutil
        from tempest_v2.runner import run_domain_forecast

        traj_root = args.outdir / "4dvar_trajectory"
        shutil.rmtree(traj_root, ignore_errors=True)
        slot_h = args.da_slot / 60.0
        hours = [slot_h * k for k in range(1, int(round(args.da_window / slot_h)) + 1)]
        logger.info("[%s] 4D-Var: Tempest-achtergrondforecast van %.1f h", spec.name, args.da_window)
        run_domain_forecast(
            spec, hs_m, sstatic,
            {k: v.copy() for k, v in state_3d.items()},
            {k: (v.copy() if hasattr(v, "copy") else v) for k, v in surf_state.items()},
            init_dt,
            forecast_hours=args.da_window,
            dt_s=dt_d1_eff if args.mode == "d1" else (args.dt_lam or 6.0),
            output_dir=traj_root / "out",
            output_hours=[args.da_window],
            save_cycle_restart_hours=hours,
            cycle_restart_dir=traj_root / "restarts",
            include_3d_diagnostics=False,
        )
        os.environ["TEMPEST_4DVAR_TRAJ_DIR"] = str(traj_root / "restarts")
    if args.enable_da and obs_dir_eff.exists():
        logger.info("[%s] Loading WX-1 DA observations from %s...", spec.name, obs_dir_eff)
        obs_list, stn_rows = load_station_obs_wx1(obs_dir_eff, spec, valid_time_utc=init_dt)
        logger.info("[%s] Loaded %d DA observations across %d surface stations", spec.name, len(obs_list), len(stn_rows))
        if obs_list:
            st_bg = state_3d
            da_report["verify_bg"] = verify_against_stations(spec, st_bg, surf_state, hs_m, stn_rows)
            use_iau = not (spec.is_spherical and spec.nz * spec.ny * spec.nx >= 50_000_000)
            ana_st, surf_state, iau_f, vres = run_domain_3dvar(
                spec,
                st_bg,
                surf_state,
                hs_m,
                sstatic["lsm"],
                obs_list,
                obs_dir=obs_dir_eff,
                compute_iau=use_iau,
                max_iterations=args.da_iterations,
                da_engine=args.da_engine,
                enable_ai_qc=args.ai_qc,
                ai_da_checkpoint=args.ai_da_checkpoint,
                ai_qc_checkpoint=args.ai_qc_checkpoint,
                ai_da_device=args.ai_da_device,
                ai_da_blend=args.ai_da_blend,
                valid_time_utc=init_dt,
            )
            da_report["da_engine"] = str(args.da_engine)
            da_report["enable_ai_qc"] = bool(args.ai_qc)
            da_report["var3d"] = {"j0": vres.initial_cost_j0, "jf": vres.final_cost_j, "iters": vres.iterations}
            da_report["verify_ana"] = verify_against_stations(spec, ana_st, surf_state, hs_m, stn_rows)
            if iau_f is not None:
                # Bloom et al. (1996) IAU: start prognostic momentum/thermo from background so the increment is added once over the IAU window.
                init_st = dict(ana_st)
                for k_iau in ("u", "v", "theta_p", "pi_p"):
                    init_st[k_iau] = st_bg[k_iau]
                state_3d = init_st
            else:
                state_3d = ana_st
            del ana_st, st_bg
    clear_cfgrib_cache()
    gc.collect()

    dt_s = {
        "d1": dt_d1_eff,
        "d2": args.dt_d2,
        "d3": args.dt_d3,
        "d3_benelux_2p5km": args.dt_d3,
        "d3_1p5km": 4.0 if ("--dt-d3" not in sys.argv) else args.dt_d3,
        "lam_bnl_ns_de_2p5km": args.dt_lam if args.dt_lam is not None else LAM_DOMAIN_DEFAULT_DT_S["lam_bnl_ns_de_2p5km"],
        "lam_eu_5km": args.dt_lam if args.dt_lam is not None else LAM_DOMAIN_DEFAULT_DT_S["lam_eu_5km"],
    }[args.mode]
    sched = forecast_output_schedule_hours(args.hours, ecmwf_schedule=args.ecmwf, hourly=True)
    res = run_domain_forecast(
        spec,
        hs_m,
        sstatic,
        state_3d,
        surf_state,
        init_dt,
        forecast_hours=args.hours,
        dt_s=dt_s,
        physics_every=args.physics_every,
        iau_forcing=iau_f,
        iau_duration_s=900.0 if iau_f is not None else 0.0,
        output_dir=args.outdir / f"{args.mode}_wx1",
        output_hours=sched,
        save_restart_path=args.outdir / f"restart_{spec.name}.wx1",
        enable_ocean_si3=use_ocean,
        osisaf_wx1_path=args.osisaf_wx1,
        obs_dir=obs_dir_eff if args.enable_da else None,
        ocean_restart_out=(args.outdir / f"restart_ocean_{spec.name}.wx1") if use_ocean else None,
        include_3d_diagnostics=include_3d_diag,
        show_progress=show_progress,
        log_steps=log_steps,
        mem_profile_every=args.mem_profile_every,
        pbl_last=args.pbl_last,
        cy46_physics=args.cy46_physics,
        da_engine=args.da_engine,
        enable_ai_qc=args.ai_qc,
    )
    print(
        json.dumps(
            {
                "mode": args.mode,
                "elapsed_s": res["elapsed_s"],
                "num_tiles": res["num_tiles"],
                "outputs": [str(p) for p in res["output_paths"]],
                "restart": str(res["restart_path"]),
                "ocean_restart": str(res["ocean_restart_path"]) if res.get("ocean_restart_path") else None,
                "da": da_report,
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
