#!/usr/bin/env python3
"""Compare two SEWAA IFS input files variable by variable (to check a new version
of sewaa_ifs.py against files made before).

    python tools/compare_nc.py old/IFS_20261207_06Z.nc new/IFS_20261207_06Z.nc

Prints, per variable, IDENTICAL or the largest difference relative to the variable's
spread; exit status 0 only if every variable and coordinate is identical.
"""
import sys

import netCDF4 as nc
import numpy as np

a, b = nc.Dataset(sys.argv[1]), nc.Dataset(sys.argv[2])
names = list(a.variables)
if names != list(b.variables):
    sys.exit(f"different variables:\n  {names}\n  {list(b.variables)}")
n_same = 0
for v in names:
    x, y = np.asarray(a[v][:], np.float64), np.asarray(b[v][:], np.float64)
    if x.shape != y.shape:
        print(f"{v:32s} SHAPE {x.shape} vs {y.shape}")
        continue
    if np.array_equal(x, y, equal_nan=True):
        n_same += 1
        continue
    d = np.nanmax(np.abs(x - y))
    print(f"{v:32s} max |diff| {d:.3g} ({d / (np.nanstd(x) or 1):.2g} of its spread)")
print(f"{n_same}/{len(names)} variables identical")
sys.exit(0 if n_same == len(names) else 1)
