#!/usr/bin/env python3
"""Voeg domein lam_nl_1p5km (288 x 288, 1,5 km) toe aan Tempest. Draaien vanuit de hoofdmap."""
from pathlib import Path

p = Path('python/tempest_v2/projection.py')
s = p.read_text(encoding='utf-8')
if 'lam_nl_1p5km' in s:
    raise SystemExit('lam_nl_1p5km bestaat al')

blok = '''    if key == "lam_nl_1p5km":
        proj = LCCProjection(lat1_deg=50.0, lat2_deg=55.5, lat0_deg=52.1, lon0_deg=5.15)
        return _make_lcc_domain(
            "lam_nl_1p5km", ny=288, nx=288, dx_m=1500.0, projection=proj, vertical=vgrid,
            center_lat_deg=52.10, center_lon_deg=5.15,
        )

'''
anker = '    if key in ("lam_bnl_500m_fast"'
assert anker in s, 'code wijkt af: anker niet gevonden'
s = s.replace(anker, blok + anker, 1)
for start, waarde in (('LAM_DOMAIN_DEFAULT_PHYSICS_EVERY: Dict[str, int] = {\n', '5'),):
    assert start in s
    s = s.replace(start, f'{start}    "lam_nl_1p5km": {waarde},\n', 1)
regel = '    "d3_nl_2p5km": 12.0,\n'
assert regel in s
s = s.replace(regel, regel + '    "lam_nl_1p5km": 6.0,\n', 1)
p.write_text(s, encoding='utf-8')
print('toegevoegd')
