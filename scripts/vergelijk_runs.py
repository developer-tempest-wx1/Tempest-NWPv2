#!/usr/bin/env python3
"""Vergelijk twee Tempest-runs op dezelfde KNMI-stations en tijden.

PYTHONPATH=python python scripts/vergelijk_runs.py RUN_A RUN_B
"""
import sys
import tempfile

from tempest_v2 import knmi_verify as kv


def matched(run):
    rows, origineel = [], kv.sample_wx1_at_stations

    def vang(*args, **kwargs):
        found, grid = origineel(*args, **kwargs)
        rows.extend(found)
        return found, grid

    kv.sample_wx1_at_stations = vang
    try:
        with tempfile.TemporaryDirectory() as tmp:      # bestaande verificatie niet overschrijven
            kv.verify_run_against_knmi(run, outdir=tmp, obs_source='10min', make_maps=False)
    finally:
        kv.sample_wx1_at_stations = origineel
    return {(r['valid_time_utc'], r['station_id']): r for r in rows if not r['is_offshore']}


a, b = matched(sys.argv[1]), matched(sys.argv[2])
start = max(min(t for t, _ in a), min(t for t, _ in b))         # start van de kortste (geneste) run
keys = sorted(k for k in a.keys() & b.keys() if k[0] > start)   # eerste uur is alleen interpolatie
print(f'{len({s for _, s in keys})} stations, tijden: {sorted({t[11:16] for t, _ in keys})} UTC')

sa, sb = (kv._summarize_matched_rows([run[k] for k in keys]) for run in (a, b))
print(f"{'':10s}{'bias A':>9s}{'bias B':>9s}{'RMSE A':>9s}{'RMSE B':>9s}")
for name in ('t2m', 'td2m', 'mslp', 'ws10', 'gust'):
    key = next((k for k in sa if k == name or k.startswith(name)), None)
    if key:
        x, y = sa[key], sb[key]
        print(f"{name:10s}{x['bias']:9.2f}{y['bias']:9.2f}{x['rmse']:9.2f}{y['rmse']:9.2f}")
