#!/usr/bin/env python3
"""Koppelt ingest_citizen.py aan Tempest en herstelt enkele fouten. Draaien vanuit de hoofdmap."""
import shutil
from pathlib import Path

root = Path("python/tempest_v2")
shutil.copy(Path(__file__).with_name("ingest_citizen.py"), root / "ingest_citizen.py")
edits = {
    root / "download_all_observations.py": [
        ('    # 1d. WMO WIS2',
         '    try:\n'
         '        from tempest_v2.ingest_citizen import ingest_citizen\n'
         '        from tempest_v2.ingest_obs_global import fetch_global_metars as _ref\n'
         '        counts["citizen_superobs"] = ingest_citizen(\n'
         '            sfc_dir, official=_ref(target_time_utc=target_time_utc, domain_bbox=domain_bbox),\n'
         '            domain_bbox=domain_bbox, target_time_utc=target_time_utc)\n'
         '    except Exception as e:\n'
         '        logger.warning("Citizen ingest notice: %s", e)\n'
         '        counts["citizen_superobs"] = 0\n\n'
         '    # 1d. WMO WIS2'),
    ],
    root / "verification.py": [
        ('        ("metar", "global_metars"),\n',
         '        ("metar", "global_metars"),\n        ("citizen", "citizen_obs"),\n'),
        ('        for _, idx, xm, ym, t_off in sorted(best_by_loc.values(), key=lambda x: x[1]):\n',
         '        err = 2.0 if provider == "citizen" else 1.0   # minder vertrouwen in consumentensensoren\n'
         '        for _, idx, xm, ym, t_off in sorted(best_by_loc.values(), key=lambda x: x[1]):\n'),
        ('error_variance=1.2**2,', 'error_variance=(1.2 * err)**2,'),
        ('error_variance=120.0**2,', 'error_variance=(120.0 * err)**2,'),
        ('error_variance=0.0012**2,', 'error_variance=(0.0012 * err)**2,'),
    ],
    root / "ingest_obs_global.py": [
        ('o.temp_k if o.temp_k else np.nan', 'o.temp_k if o.temp_k is not None else np.nan'),
        ('o.u_wind_ms if o.u_wind_ms else np.nan', 'o.u_wind_ms if o.u_wind_ms is not None else np.nan'),
        ('o.v_wind_ms if o.v_wind_ms else np.nan', 'o.v_wind_ms if o.v_wind_ms is not None else np.nan'),
        ('            ("temp", temps, "K"),\n',
         '            ("temp", temps, "K"),\n'
         '            ("dewp", np.array([np.nan if o.dewpoint_k is None else o.dewpoint_k for o in observations]), "K"),\n'),
    ],
    Path("scripts/run_tempest_v2.py"): [
        ('                radar_target_spec = get_domain_spec("d3", nz=args.nz)\n',
         '                radar_target_spec = None if args.mode == "d1" else get_domain_spec("d3", nz=args.nz)\n'),
    ],
}
nieuw = {}
for path, pairs in edits.items():                      # eerst alles controleren, dan pas schrijven
    s = path.read_text(encoding="utf-8")
    if "citizen" in s and path.name in ("download_all_observations.py", "verification.py"):
        raise SystemExit("Al geinstalleerd.")
    for old, new in pairs:
        if old not in s:
            raise SystemExit(f"Code wijkt af in {path}: {old.strip()!r} niet gevonden. Niets gewijzigd.")
        s = s.replace(old, new)
    nieuw[path] = s
for path, s in nieuw.items():
    shutil.copy(path, path.with_name(path.name + ".bak"))
    path.write_text(s, encoding="utf-8")
print("Geinstalleerd. Back-ups: *.bak")
