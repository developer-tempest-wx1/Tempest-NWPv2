#!/usr/bin/env python3
"""Zet NeuralGCM-uitvoer om naar Tempest-NWPv2 randvoorwaarden (WX-1 LBC).

Draaien vanuit de Tempest-NWPv2-map:
  PYTHONPATH=python python ngcm_naar_tempest_lbc.py --run 2026122800 --data /mnt/d/Downloads/Neuralgcm-v2 \
      --domain d3_nl_2p5km --nz 65 --out lbc_ngcm
"""
import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import xarray as xr

from tempest_v2.ingest_era5 import era5_dataset_to_lbc_wx1
from tempest_v2.projection import get_domain_spec

PL = {'t': 'temperature', 'u': 'u_component_of_wind', 'v': 'v_component_of_wind',
      'q': 'specific_humidity', 'z': 'geopotential'}
SFC = {'t2m': '2m_temperature', 'd2m': '2m_dewpoint_temperature', 'u10': '10m_u_component_of_wind',
       'v10': '10m_v_component_of_wind', 'msl': 'mean_sea_level_pressure'}


def open_run(folder, run, kind):
    ds = xr.open_dataset(Path(folder) / f'ngcm_ifs_{run}_{kind}.nc', decode_timedelta=False)
    ds = ds.assign_coords(longitude=(ds.longitude + 180) % 360 - 180).sortby('longitude')
    return ds.sortby('latitude')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='bv. 2026122800')
    ap.add_argument('--data', default='.')
    ap.add_argument('--domain', default='d3_nl_2p5km')
    ap.add_argument('--nz', type=int, default=65)
    ap.add_argument('--out', default='lbc_ngcm')
    args = ap.parse_args()

    spec = get_domain_spec(args.domain, nz=args.nz)
    from tempest_v2.ic_builder import build_domain_static_fields
    hs = build_domain_static_fields(spec)[0]        # zelfde orografie als de Tempest-run

    pl = open_run(args.data, args.run, 'era5_pressure')
    sfc = open_run(args.data, args.run, 'era5_surface')
    init = dt.datetime.strptime(args.run, '%Y%m%d%H').replace(tzinfo=dt.timezone.utc)
    hours = np.intersect1d(pl.timedelta.values, sfc.timedelta.values)

    for i, h in enumerate(hours):
        valid = init + dt.timedelta(hours=int(h))
        p = pl.sel(timedelta=h).transpose('pressure', 'latitude', 'longitude')
        s = sfc.sel(timedelta=h).transpose('latitude', 'longitude')
        data = {k: (('level', 'latitude', 'longitude'), p[v].values) for k, v in PL.items()}
        data |= {k: (('latitude', 'longitude'), s[v].values) for k, v in SFC.items()}
        ds = xr.Dataset(data, coords={'level': p.pressure.values, 'latitude': p.latitude.values,
                                      'longitude': p.longitude.values},
                        attrs={'valid_time_utc': valid.isoformat()})
        path = era5_dataset_to_lbc_wx1(ds, spec, hs, args.out, i, int(h) * 3600.0, valid)
        print(f'{valid:%d-%m %H} UTC -> {path}')


if __name__ == '__main__':
    main()
