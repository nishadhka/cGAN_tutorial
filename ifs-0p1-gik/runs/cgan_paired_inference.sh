#!/bin/bash
# The operational SEWAA cGAN (icpac-igad/SEWAA-forecasts, unchanged code and weights) run on
# two inputs for the same 00z cycle: the operational IFS file (downloaded from Oxford by
# SEWAA's Cloud Run jobs, kept in gs://cgan-cloud-run/forecasts/IFS_{6,24}h_forecast_data/)
# and ours (ifs-0p1-gik, from the ECMWF open data). Same models, same noise (forecast.yaml
# set_seed: True), so any difference in the cGAN output comes from the input alone.
#
#   W=<copy of SEWAA-forecasts with forecast.yaml set_seed: True, ensemble_members: N> \
#   OURS=/srv/state/ifs0p1/nc9 OUT=/srv/state/ifs0p1/work/gan \
#   GOOGLE_APPLICATION_CREDENTIALS=<key> TFPY=<python with TF 2.15> \
#   bash runs/cgan_paired_inference.sh 20261021 20261022 ...
#
# Per date: download the operational 6 h and 24 h files, then for src in oper ours:
#   6h_accumulations/cGAN/dsrnngan/forecast_date.py <date> 0       -> $OUT/<src>/6h/GAN_<date>_00Z.nc
#   24h_accumulations/cGAN/dsrnngan/forecast_date.py <lead> <date> -> $OUT/<src>/24h/GAN_<date>_00Z_v<lead>.nc
# (CGAN_DATASET=imerg; 24 h with CGAN_FIELD_SET=imerg_24h, as run_forecast.py sets them).
# The downloaded 24 h file is deleted afterwards; the 6 h one (~50 MB) is kept.
set -uo pipefail
: "${W:?copy of SEWAA-forecasts}" "${OURS:?our NetCDF folder}" "${OUT:?output folder}"
TFPY=${TFPY:-/srv/state/ifs0p1/venv-infer/bin/python}
PY=${PY:-/srv/state/ifs0p1/venv/bin/python}
OPER=$OUT/oper-input
mkdir -p "$OPER/6h" "$OPER/24h"
export CGAN_DATASET=imerg TF_CPP_MIN_LOG_LEVEL=2

fetch() {   # <accum 6h|24h> <date> <HH>: the operational file from cgan-cloud-run
  [ -s "$OPER/$1/IFS_${2}_${3}Z.nc" ] && return 0
  $PY - "$1" "$2" "$OPER/$1" "$3" <<'EOF'
import os, sys
from google.cloud import storage
acc, d, out, hh = sys.argv[1:]
b = storage.Client.from_service_account_json(os.environ["GOOGLE_APPLICATION_CREDENTIALS"]).bucket("cgan-cloud-run")
# the current folder first, then the layouts used before 2026-10-26
blob = next((x for x in (b.get_blob(f"{p}/IFS_{d}_{hh}Z.nc") for p in
             (f"forecasts/IFS_{acc}_forecast_data", f"forecasts/imerg/{acc}/IFS_forecast_data",
              f"{acc}_IFS_forecasts")) if x is not None), None)
if blob is None:
    sys.exit(f"no operational {acc} file for {d} {hh}z")
blob.download_to_filename(os.path.join(out, f"IFS_{d}_{hh}Z.nc"))
EOF
}

for c in "$@"; do           # YYYYMMDD (00z) or YYYYMMDDHH; 24 h only at 00z
  d=${c:0:8}; h=${c:8:2}; h=${h:-00}
  echo "################ $d ${h}z  $(date -u +%FT%TZ)"
  fetch 6h "$d" "$h" || { echo "!!!! $d ${h}z: operational 6h input missing"; continue; }
  [ "$h" = 00 ] && { fetch 24h "$d" "$h" || { echo "!!!! $d: operational 24h input missing"; continue; }; }
  for src in oper ours; do
    if [ $src = oper ]; then in6=$OPER/6h; in24=$OPER/24h
    else in6=$OURS/cgan-ifs-6h-ens; in24=$OURS/cgan-ifs-7d-ens; fi
    [ -s "$in6/IFS_${d}_${h}Z.nc" ] || { echo "!!!! $d ${h}z: no $src 6h input"; continue; }
    t0=$(date +%s)
    ( cd "$W/6h_accumulations/cGAN/dsrnngan" && CGAN_IFS_DIR=$in6 CGAN_FORECASTS_DIR=$OUT/$src/6h \
        $TFPY forecast_date.py "$d" "$((10#$h))" >/dev/null 2>&1 ) || echo "!!!! $d ${h}z $src 6h failed"
    t1=$(date +%s)
    if [ "$h" = 00 ]; then
      for lead in 0 1 2 3 4 5 6; do
        ( cd "$W/24h_accumulations/cGAN/dsrnngan" && CGAN_IFS_DIR=$in24 CGAN_FORECASTS_DIR=$OUT/$src/24h \
            CGAN_FIELD_SET=imerg_24h $TFPY forecast_date.py "$lead" "$d" >/dev/null 2>&1 ) \
          || echo "!!!! $d $src 24h lead $lead failed"
      done
    fi
    echo "    $src: 6h $((t1 - t0))s, 24h $(( $(date +%s) - t1 ))s"
  done
  rm -f "$OPER/24h/IFS_${d}_00Z.nc"
done
echo "################ done $(date -u +%FT%TZ)"
