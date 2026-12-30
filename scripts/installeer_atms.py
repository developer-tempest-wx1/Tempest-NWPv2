#!/usr/bin/env python3
"""Laat de Tempest-DA de ATMS-temperatuurprofielen lezen. Draaien vanuit de hoofdmap."""
import shutil
from pathlib import Path

p = Path("python/tempest_v2/verification.py")
s = p.read_text(encoding="utf-8")
old = '        ("radiosonde", "radiosonde_obs"),\n'
if '"atms_tretr"' in s:
    raise SystemExit("Al geinstalleerd.")
if old not in s:
    raise SystemExit("Code wijkt af; niets gewijzigd.")
shutil.copy(p, p.with_name(p.name + ".atms.bak"))
p.write_text(s.replace(old, old + '        ("atms", "atms_tretr"),\n'), encoding="utf-8")
print("Geinstalleerd.")
