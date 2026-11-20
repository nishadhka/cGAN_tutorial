"""Our SEWAA IFS NetCDFs vs the operational ones SEWAA's Cloud Run jobs use.

SEWAA's jobs (icpac-igad/SEWAA-forecasts, cloudbuild.yaml) keep the IFS files they
download (from Oxford first, run_forecast.py IFS_SOURCES) in the GCS bucket
cgan-cloud-run, project sewaa-416306:

    gs://cgan-cloud-run/forecasts/IFS_6h_forecast_data/IFS_<date>_<HH>Z.nc    00z 06z 12z 18z
    gs://cgan-cloud-run/forecasts/IFS_24h_forecast_data/IFS_<date>_00Z.nc     00z

(until 2026-10-26 under forecasts/imerg/{6h,24h}/IFS_forecast_data/ and {6h,24h}_IFS_forecasts/,
which are tried next).

For each run, the operational file(s) are downloaded with the service-account key
(GOOGLE_APPLICATION_CREDENTIALS) into a temporary folder, compared field by field
with ours (compare_oxford_days.py's measures), and deleted. One row per run and
file goes to --tsv; the columns are those of compare_oxford_days.py plus `run`.

    python runs/compare_operational_inputs.py --ours /srv/state/ifs0p1/nc9 \\
        --tsv runs/<date>-operational-input-comparison.tsv 2026102006 2026102012 ...
"""
import argparse
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_oxford_days import rms_of_means  # noqa: E402
from compare_with_oxford import FIELDS, ratios  # noqa: E402

BUCKET = "cgan-cloud-run"
OPER = {"6h": "forecasts/IFS_6h_forecast_data", "24h": "forecasts/IFS_24h_forecast_data"}
OURS = {"6h": "cgan-ifs-6h-ens", "24h": "cgan-ifs-7d-ens"}
COLS = ["date", "run", "accum", "sd_med", "sd_lo", "sd_hi", "mean_lo", "mean_hi",
        "rms_med", "rms_max", "worst"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="YYYYMMDDHH")
    ap.add_argument("--ours", required=True, help="folder holding cgan-ifs-{6h,7d}-ens/")
    ap.add_argument("--tsv", required=True, help="rows are appended")
    a = ap.parse_args()
    from google.cloud import storage
    bucket = storage.Client.from_service_account_json(
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"]).bucket(BUCKET)
    new = not os.path.exists(a.tsv)
    with open(a.tsv, "a") as out, tempfile.TemporaryDirectory(
            dir=os.path.dirname(os.path.abspath(a.tsv))) as tmp:
        if new:
            out.write("\t".join(COLS) + "\n")
        for r in a.runs:
            d, h = r[:8], r[8:10]
            for acc in (["6h", "24h"] if h == "00" else ["6h"]):
                name = f"IFS_{d}_{h}Z.nc"
                ours = os.path.join(a.ours, OURS[acc], name)
                if not os.path.exists(ours):
                    print(f"{r} {acc}: no file of ours", flush=True)
                    continue
                # the current folder first, then the layouts used before 2026-10-26
                blob = next((x for x in (bucket.get_blob(f"{p}/{name}") for p in
                             (OPER[acc], f"forecasts/imerg/{acc}/IFS_forecast_data",
                              f"{acc}_IFS_forecasts")) if x is not None), None)
                if blob is None:
                    print(f"{r} {acc}: no operational file in gs://{BUCKET}/{OPER[acc]}", flush=True)
                    continue
                op = os.path.join(tmp, f"op_{acc}_{name}")
                blob.download_to_filename(op)
                rt, rm = ratios(op, ours), rms_of_means(op, ours)
                sd = [rt[f][0] for f in FIELDS]
                mr = [rt[f][3] for f in FIELDS if np.isfinite(rt[f][3])]
                worst = max(rm, key=rm.get)
                row = [d, h, acc, np.median(sd), min(sd), max(sd), min(mr), max(mr),
                       np.median(list(rm.values())), rm[worst], worst]
                out.write("\t".join(x if isinstance(x, str) else f"{x:.4f}" for x in row) + "\n")
                out.flush()
                os.remove(op)
                print(f"{r} {acc}: sd {row[3]:.4f} ({row[4]:.3f}-{row[5]:.3f})  mean {row[6]:.4f}-{row[7]:.4f}"
                      f"  rms med {row[8]:.4f} max {row[9]:.4f} ({worst})", flush=True)


if __name__ == "__main__":
    main()
