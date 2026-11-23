"""Copy finished files (the GAN inference output, optionally the IFS NetCDF) to
an object store, then (with --remove) delete the local copy.

    # source.coop: needs the STS credentials of `source-coop creds` in the env
    python upload_files.py --to sourcecoop:forecasts/cgan-ifs-0p1-gan-19e55e-25n15s/20261021T00z \\
        gan/GAN_IFS_20261021_00Z.nc
    # EWC Ceph: AK/SK from --env
    python upload_files.py --to ceph:cgan-ifs-0p1-gan/20261021T00z --env ../.env gan/*.nc --remove

    # Google Cloud Storage: a service-account key file in GOOGLE_APPLICATION_CREDENTIALS
    # (or --env pointing at it); needs google-cloud-storage
    python upload_files.py --to gcs:<bucket>/6h_accumulations/IFS_forecast_data/2026 \\
        --env /path/sa-key.json nc/cgan-ifs-6h-ens/IFS_20261108_00Z.nc

Multipart above 64 MiB (source.coop refuses single PUTs over ~100 MB). The size
of every object is checked after upload. Credentials are never printed.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stores as S  # noqa: E402


def client(kind, env_file):
    import boto3
    from botocore.config import Config
    cfg = Config(s3={"addressing_style": "path"},
                 retries={"max_attempts": 10, "mode": "adaptive"})
    if kind == "ceph":
        if not env_file:
            sys.exit("a ceph: destination needs --env")
        ak, sk = S.load_env(env_file)
        return boto3.client("s3", endpoint_url=S.CEPH_ENDPOINT, aws_access_key_id=ak,
                            aws_secret_access_key=sk, region_name="RegionOne",
                            config=cfg), S.CEPH_BUCKET
    if "AWS_ACCESS_KEY_ID" not in os.environ:
        sys.exit("source.coop: run inside `eval \"$(source-coop creds --format env)\"`")
    return boto3.client("s3", endpoint_url=os.environ.get("AWS_ENDPOINT_URL", S.SC_ENDPOINT),
                        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
                        config=cfg), S.SC_BUCKET


def upload_gcs(files, dest, key_file, remove, if_absent=False, metadata=None):
    """gcs:<bucket>/<prefix>: upload, then compare the object's size with the file.

    if_absent: create only (if_generation_match=0). An object already there (e.g. Oxford's
    file in SEWAA's operational folder) is left as it is: PRESENT, not an error."""
    from google.api_core import exceptions as E
    from google.cloud import storage
    bucket_name, _, prefix = dest.partition("/")
    key_file = key_file or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if not key_file:
        sys.exit("gcs: needs --env <service-account key .json> or GOOGLE_APPLICATION_CREDENTIALS")
    bucket = storage.Client.from_service_account_json(key_file).bucket(bucket_name)
    for f in files:
        name = f"{prefix.strip('/')}/{os.path.basename(f)}" if prefix else os.path.basename(f)
        blob = bucket.blob(name, chunk_size=64 << 20)          # resumable, 64 MiB parts
        if metadata:
            blob.metadata = metadata
        try:
            blob.upload_from_filename(f, content_type="application/x-netcdf", timeout=1800,
                                      if_generation_match=0 if if_absent else None)
        except E.PreconditionFailed:
            print(f"PRESENT gcs:{bucket_name}/{name}  already there; not replaced")
            continue
        blob.reload()
        ok = blob.size == os.path.getsize(f)
        print(f"gcs:{bucket_name}/{name}  {blob.size / 1e9:.2f} GB  {'ok' if ok else 'SIZE MISMATCH'}")
        if not ok:
            sys.exit(1)
        if remove:
            os.remove(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--to", required=True,
                    help="sourcecoop:<prefix>, ceph:<prefix> or gcs:<bucket>/<prefix>")
    ap.add_argument("--env", default=None,
                    help="ceph: AK/SK file; gcs: service-account key .json")
    ap.add_argument("--remove", action="store_true", help="delete the local file once copied")
    ap.add_argument("--if-absent", action="store_true",
                    help="gcs: create only; leave an object already there (PRESENT)")
    ap.add_argument("--metadata", default=None, help="gcs: k=v,k=v object metadata")
    a = ap.parse_args()

    if a.to.startswith("gcs:"):
        md = dict(kv.split("=", 1) for kv in a.metadata.split(",")) if a.metadata else None
        return upload_gcs(a.files, a.to[4:].strip("/"), a.env, a.remove, a.if_absent, md)
    from boto3.s3.transfer import TransferConfig
    kind, prefix = S.parse(a.to)
    if kind == "local":
        sys.exit("--to must be sourcecoop: or ceph:")
    c, bucket = client(kind, a.env)
    cfg = TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=64 << 20,
                         max_concurrency=8)
    for f in a.files:
        key = f"{prefix}/{os.path.basename(f)}"
        c.upload_file(f, bucket, key, Config=cfg)
        size = c.head_object(Bucket=bucket, Key=key)["ContentLength"]
        ok = size == os.path.getsize(f)
        print(f"{kind}:{bucket}/{key}  {size / 1e9:.2f} GB  {'ok' if ok else 'SIZE MISMATCH'}")
        if not ok:
            sys.exit(1)
        if a.remove:
            os.remove(f)


if __name__ == "__main__":
    main()
