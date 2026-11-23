"""Add the provenance and acknowledgement attributes (step6_sewaa_netcdf.provenance_attrs)
to SEWAA NetCDFs written before they existed, in place (data untouched), and optionally
re-upload each file to our bucket (same object name, size checked).

    python stamp_attrs.py /srv/state/ifs0p1/nc9/cgan-ifs-*-ens/IFS_*Z.nc \\
        [--upload sewaa-cgan-input-0p1-open-data]     # needs GOOGLE_APPLICATION_CREDENTIALS
"""
import argparse
import datetime
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from step6_sewaa_netcdf import provenance_attrs  # noqa: E402

import netCDF4 as nc  # noqa: E402
import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--upload", default=None, help="our bucket: re-upload each stamped file")
    ap.add_argument("--path", default="{accum}h_accumulations/IFS_forecast_data/{year}")
    a = ap.parse_args()
    bucket = None
    if a.upload:
        from google.cloud import storage
        bucket = storage.Client.from_service_account_json(
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"]).bucket(a.upload)
    for f in sorted(a.files):
        d = nc.Dataset(f, "a")
        product = d.getncattr("cgan_product")
        h1900 = float(d["time"][0])
        init = np.datetime64("1900-01-01T00", "h") + np.timedelta64(int(h1900), "h")
        attrs = provenance_attrs(product, str(init))
        old = d.getncattr("history") if "history" in d.ncattrs() else ""
        for k, v in attrs.items():
            if k != "history":
                d.setncattr(k, v)
        stamp = f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ} provenance attributes added by stamp_attrs.py"
        d.setncattr("history", f"{old}; {stamp}" if old else stamp)
        d.close()
        msg = f"stamped {f}"
        if bucket is not None:
            name = os.path.basename(f)
            accum = "6" if product == "jurre-6h" else "24"
            obj = f"{a.path.format(accum=accum, year=name[4:8])}/{name}"
            blob = bucket.blob(obj, chunk_size=64 << 20)
            blob.upload_from_filename(f, content_type="application/x-netcdf", timeout=1800)
            blob.reload()
            if blob.size != os.path.getsize(f):
                sys.exit(f"SIZE MISMATCH gs://{a.upload}/{obj}")
            msg += f" -> gs://{a.upload}/{obj} ({blob.size} bytes)"
        print(msg, flush=True)


if __name__ == "__main__":
    main()
