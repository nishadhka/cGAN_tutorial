"""Our SEWAA IFS NetCDFs vs Oxford's operational ones, day by day.

For each date, Oxford's 6 h and 24 h IFS_<date>_00Z.nc (the first source in
icpac-igad/SEWAA-forecasts run_forecast.py IFS_SOURCES) are downloaded into a
temporary folder, compared with ours field by field, and deleted again. One row
per date and file goes to --tsv:

  sd_med      median over fields of [median over valid times of sd_oxford / sd_ours]
  sd_lo/hi    the lowest / highest field value of that
  mean_lo/hi  range over fields of mean_oxford / mean_ours (ssr left out: ~0 at night)
  rms_med/max median / largest over fields of RMS(mean_oxford - mean_ours) / sd over
              the domain of mean_oxford, all valid times (the last accumulated index,
              0 in Oxford's files and NaN in ours, left out)
  worst       the field with rms_max

    python runs/compare_oxford_days.py --ours /srv/state/ifs0p1/nc9 --tsv runs/oxford.tsv 20261022 20261023
"""
import argparse
import os
import subprocess
import sys
import tempfile

import netCDF4 as nc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_with_oxford import ACCUMULATED, FIELDS, ratios  # noqa: E402

OX = "https://rain.physics.ox.ac.uk/ICPAC/operational/{a}_accumulations/IFS_forecast_data/{y}/IFS_{d}_00Z.nc"
OURS = {"6h": "cgan-ifs-6h-ens", "24h": "cgan-ifs-7d-ens"}
COLS = ["date", "accum", "sd_med", "sd_lo", "sd_hi", "mean_lo", "mean_hi", "rms_med", "rms_max", "worst"]


def rms_of_means(ox_path, ours_path):
    """{field: RMS(mean_ox - mean_ours) / std(mean_ox)} over all valid times."""
    o, m = nc.Dataset(ox_path), nc.Dataset(ours_path)
    nt = o.dimensions["valid_time"].size
    out = {}
    for f in FIELDS:
        n = nt - (1 if f in ACCUMULATED else 0)
        xo = np.ma.filled(o[f"{f}_ensemble_mean"][:n], np.nan).astype(float)
        xm = np.ma.filled(m[f"{f}_ensemble_mean"][:n], np.nan).astype(float)
        ok = np.isfinite(xo) & np.isfinite(xm)
        out[f] = np.sqrt(np.mean((xo[ok] - xm[ok]) ** 2)) / np.std(xo[ok])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dates", nargs="+")
    ap.add_argument("--ours", required=True, help="folder holding cgan-ifs-{6h,7d}-ens/")
    ap.add_argument("--tsv", required=True, help="rows are appended")
    a = ap.parse_args()
    new = not os.path.exists(a.tsv)
    with open(a.tsv, "a") as out, tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(a.tsv))) as tmp:
        if new:
            out.write("\t".join(COLS) + "\n")
        for d in a.dates:
            for acc, folder in OURS.items():
                ours = os.path.join(a.ours, folder, f"IFS_{d}_00Z.nc")
                if not os.path.exists(ours):
                    print(f"{d} {acc}: no file of ours ({ours})", flush=True)
                    continue
                ox = os.path.join(tmp, f"ox_{acc}_{d}.nc")
                r = subprocess.run(["curl", "-sfL", "--retry", "5", "--max-time", "900", "-o", ox,
                                    OX.format(a=acc, y=d[:4], d=d)])
                if r.returncode != 0:
                    print(f"{d} {acc}: Oxford file not available (curl {r.returncode})", flush=True)
                    continue
                rt, rm = ratios(ox, ours), rms_of_means(ox, ours)
                sd = [rt[f][0] for f in FIELDS]
                mr = [rt[f][3] for f in FIELDS if np.isfinite(rt[f][3])]
                worst = max(rm, key=rm.get)
                row = [d, acc, np.median(sd), min(sd), max(sd), min(mr), max(mr),
                       np.median(list(rm.values())), rm[worst], worst]
                out.write("\t".join(x if isinstance(x, str) else f"{x:.4f}" for x in row) + "\n")
                out.flush()
                os.remove(ox)
                print(f"{d} {acc}: sd {row[2]:.4f} ({row[3]:.3f}-{row[4]:.3f})  mean {row[5]:.4f}-{row[6]:.4f}"
                      f"  rms med {row[7]:.4f} max {row[8]:.4f} ({worst})", flush=True)


if __name__ == "__main__":
    main()
