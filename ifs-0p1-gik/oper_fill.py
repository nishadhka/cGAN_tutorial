"""Put our SEWAA IFS file into SEWAA's operational IFS folder, ONLY if it is not there yet.

SEWAA's Cloud Run jobs (icpac-igad/SEWAA-forecasts cloudbuild.yaml) mount
  gs://cgan-cloud-run/forecasts/IFS_6h_forecast_data   as 6h_accumulations/IFS_forecast_data
  gs://cgan-cloud-run/forecasts/IFS_24h_forecast_data  as 24h_accumulations/IFS_forecast_data
and run_forecast.py downloads from Oxford only if IFS_<date>_<HH>Z.nc is not already
there and readable. A file of ours in an empty slot is therefore used as it is: a
backup for runs Oxford misses, with no change to SEWAA's code.

The copy is server side (from gs://<our bucket>/{6,24}h_accumulations/IFS_forecast_data/<year>/)
with the precondition if_generation_match=0, so GCS refuses it when ANY object already
has the name: an Oxford file, or one the job is writing, is never replaced. The object
gets metadata source=ecmwf-open-data-gik, code=<commit>, so it can be told apart.

    python oper_fill.py --src-bucket sewaa-cgan-input-0p1-open-data 2026110312:6 2026110600:24
prints, per file, FILLED, PRESENT (operational file already there; nothing done) or
NO-SOURCE (not in our bucket); exit 1 only on an error.
"""
import argparse
import os
import subprocess
import sys

OPER_BUCKET = "cgan-cloud-run"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="+", help="YYYYMMDDHH:<accum 6|24>")
    ap.add_argument("--src-bucket", required=True)
    ap.add_argument("--src-path", default="{accum}h_accumulations/IFS_forecast_data/{year}",
                    help="our object folder (daily_sewaa.sh GCS_PATH)")
    ap.add_argument("--oper-bucket", default=OPER_BUCKET)
    a = ap.parse_args()
    from google.api_core import exceptions as E
    from google.cloud import storage
    c = storage.Client.from_service_account_json(os.environ["GOOGLE_APPLICATION_CREDENTIALS"])
    src_b, dst_b = c.bucket(a.src_bucket), c.bucket(a.oper_bucket)
    try:
        code = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)),
                               "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or "unknown"
    except OSError:
        code = "unknown"
    rc = 0
    for item in a.items:
        run, accum = item.split(":")
        d, h = run[:8], run[8:10] or "00"
        name = f"IFS_{d}_{h}Z.nc"
        src = src_b.get_blob(f"{a.src_path.format(accum=accum, year=d[:4])}/{name}")
        dst_name = f"forecasts/IFS_{accum}h_forecast_data/{name}"
        if src is None:
            print(f"NO-SOURCE  {run} {accum}h: not in gs://{a.src_bucket}")
            continue
        try:
            new = src_b.copy_blob(src, dst_b, dst_name, if_generation_match=0)
            new.metadata = {"source": "ecmwf-open-data-gik", "code": f"cGAN_tutorial@{code}",
                            "copied_from": f"gs://{a.src_bucket}/{src.name}"}
            new.patch()
            print(f"FILLED     {run} {accum}h: gs://{a.oper_bucket}/{dst_name} ({new.size} bytes)")
        except E.PreconditionFailed:
            print(f"PRESENT    {run} {accum}h: gs://{a.oper_bucket}/{dst_name} already there; nothing done")
        except Exception as e:                                  # noqa: BLE001
            print(f"ERROR      {run} {accum}h: {type(e).__name__}: {str(e)[:150]}")
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
