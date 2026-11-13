#!/bin/bash
# Daily SEWAA IFS input files from the ECMWF open data, made on this machine and
# uploaded to a bucket that icpac-igad/SEWAA-forecasts run_forecast.py can read in
# place of Oxford's (its IFS_SOURCES: {accum}h_accumulations/IFS_forecast_data/{year}/IFS_<date>_<HH>Z.nc).
#
#   GCS_BUCKET=<bucket> GOOGLE_APPLICATION_CREDENTIALS=<key.json> bash daily_sewaa.sh            # today's 00z
#   GCS_BUCKET=... GOOGLE_APPLICATION_CREDENTIALS=... bash daily_sewaa.sh 20261109 20261110      # these cycles
#   UPLOAD_ONLY=1 GCS_BUCKET=... GOOGLE_APPLICATION_CREDENTIALS=... bash daily_sewaa.sh 20261021 # files already made
#
# Per cycle:
#   1. wait until the four 360 h .index AND .grib2 files are on GCS (GCS can show the
#      .index first; step1 --verify then fails on a reference into a missing file)
#   2. run_local.sh <date> with BUILD_VD=1, PRODUCTS="jurre-6h mvua-7d"
#   3. upload  $OUTDIR/cgan-ifs-6h-ens/IFS_<date>_00Z.nc -> gs://<GCS_BUCKET>/<GCS_PATH with accum=6>/
#              $OUTDIR/cgan-ifs-7d-ens/IFS_<date>_00Z.nc -> gs://<GCS_BUCKET>/<GCS_PATH with accum=24>/
#      GCS_PATH defaults to Oxford's layout, {accum}h_accumulations/IFS_forecast_data/{year},
#      and each object's size is checked after upload
#   4. delete the cycle's realized store (it can be recreated from the virtual store;
#      KEEP_STORE=1 keeps it), and local NetCDFs older than NC_KEEP_DAYS once their
#      uploaded copy has the same size. Nothing is deleted when no upload target is set.
#
# A cycle already in the bucket (both files) is skipped (FORCE=1 redoes it), and one
# instance runs at a time (flock on $IFS0P1_LOCAL_ROOT/.daily_sewaa.lock), so the
# daily timer can simply fire once a day (systemd/sewaa-daily.{service,timer}).
#
# Env (besides run_local.sh's):
#   GCS_BUCKET            the bucket (no gs://); unset: make the files, upload nothing
#   GOOGLE_APPLICATION_CREDENTIALS  service-account key .json with write access to it
#   GCS_PATH              object folder template ({accum}h_accumulations/IFS_forecast_data/{year})
#   GCS_PUBLIC_URL        e.g. https://storage.googleapis.com/<bucket> if the bucket is
#                         public: the size checks then go over HTTPS, as run_forecast.py reads
#   UPLOAD_SC=1           also upload to source.coop (SC_PREFIX, forecasts/ecmwf-ifs-0p1-sewaa),
#                         with the cached `source-coop login`; off since 2026-11-13
#   UPLOAD (1), UPLOAD_ONLY (0), FORCE (0), KEEP_STORE (0), NC_KEEP_DAYS (30), WAIT_H (10)
# Credentials are read from files and never printed.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$D/.venv/bin/python}
GCS_PATH=${GCS_PATH:-'{accum}h_accumulations/IFS_forecast_data/{year}'}
SC_PREFIX=${SC_PREFIX:-forecasts/ecmwf-ifs-0p1-sewaa}
SC_HTTP=https://data.source.coop/e4drr-project
SOURCE_COOP=${SOURCE_COOP:-$(command -v source-coop || echo "$HOME/.local/bin/source-coop")}
OUT=${OUTDIR:-$D/nc}
ROOT=${IFS0P1_LOCAL_ROOT:-$HOME/icechunk-local}
G=https://storage.googleapis.com/ecmwf-open-data
TAG=$($PY -c "import sys; sys.path.insert(0, '$D'); import config; print(config.BOX_TAG)")
export PY OUTDIR=$OUT IFS0P1_LOCAL_ROOT=$ROOT BUILD_VD=1 PRODUCTS="jurre-6h mvua-7d"
mkdir -p "$ROOT"
exec 9>"$ROOT/.daily_sewaa.lock"
flock -n 9 || { echo "daily_sewaa.sh already running ($ROOT/.daily_sewaa.lock); exiting"; exit 0; }
if [ -n "${GCS_BUCKET:-}" ] && [ ! -r "${GOOGLE_APPLICATION_CREDENTIALS:-/nonexistent}" ]; then
  echo "!!!! GCS_BUCKET is set but GOOGLE_APPLICATION_CREDENTIALS is not a readable key file"; exit 2
fi

gcs_dir() {   # <accum 6|24> <year> -> object folder in the bucket
  local p=${GCS_PATH//\{accum\}/$1}; echo "${p//\{year\}/$2}"
}

remote_size() {   # <accum 6|24> <date> -> size of the uploaded copy in the bucket, or nothing
  local obj; obj="$(gcs_dir "$1" "${2:0:4}")/IFS_${2}_00Z.nc"
  [ -n "${GCS_BUCKET:-}" ] || return 0
  if [ -n "${GCS_PUBLIC_URL:-}" ]; then
    curl -s -I "${GCS_PUBLIC_URL%/}/$obj" | tr -d '\r' \
      | awk 'tolower($1)=="content-length:" && f{print $2} /^HTTP/{f=($2==200)}'
  else
    $PY - "$GCS_BUCKET" "$obj" <<'EOF' 2>/dev/null
import os, sys
from google.cloud import storage
b = storage.Client.from_service_account_json(os.environ["GOOGLE_APPLICATION_CREDENTIALS"]).bucket(sys.argv[1])
blob = b.get_blob(sys.argv[2])
print(blob.size if blob is not None else "")
EOF
  fi
}

published() {   # the four last-step .index and .grib2 files of <date> 00z are on GCS
  local d=$1 s x
  for s in enfo/${d}000000-360h-enfo-ef-pl enfo/${d}000000-360h-enfo-ef-sfc \
           oper/${d}000000-360h-oper-fc-pl oper/${d}000000-360h-oper-fc-sfc; do
    for x in index grib2; do
      [ "$(curl -s -o /dev/null -w '%{http_code}' -I "$G/$d/00z/ifs/0p1/$s.$x")" = 200 ] || return 1
    done
  done
}

upload() {   # <date>: both NetCDFs to the bucket (and source.coop with UPLOAD_SC=1), sizes checked
  local d=$1 y=${1:0:4} p a f n ok=0
  for p in "6h:6" "7d:24"; do
    f=$OUT/cgan-ifs-${p%%:*}-ens/IFS_${d}_00Z.nc; a=${p##*:}
    [ -s "$f" ] || { echo "!!!! $f missing"; return 1; }
    if [ -n "${GCS_BUCKET:-}" ]; then
      $PY "$D/upload_files.py" --to "gcs:$GCS_BUCKET/$(gcs_dir "$a" "$y")" "$f" \
        || { echo "!!!! upload of $f to gs://$GCS_BUCKET failed"; return 1; }
      n=$(remote_size "$a" "$d")
      if [ "$n" = "$(stat -c %s "$f")" ]; then
        echo "    gs://$GCS_BUCKET/$(gcs_dir "$a" "$y")/IFS_${d}_00Z.nc ($n bytes${GCS_PUBLIC_URL:+, public})"
      else
        echo "!!!! size of the ${a}h copy in the bucket is '${n}', local $(stat -c %s "$f")"; ok=1
      fi
    fi
    if [ "${UPLOAD_SC:-0}" = 1 ]; then
      ( [ -n "${SC_ENV:-}" ] && { set -a; . "$SC_ENV"; set +a; }
        eval "$("$SOURCE_COOP" creds --format env)" || exit 1
        $PY "$D/upload_files.py" --to "sourcecoop:$SC_PREFIX/${a}h_accumulations/IFS_forecast_data/$y" "$f"
      ) || { echo "!!!! upload of $f to source.coop failed"; ok=1; }
    fi
  done
  return $ok
}

CYCLES=("$@"); [ ${#CYCLES[@]} = 0 ] && CYCLES=("$(date -u +%Y%m%d)")
[ -z "${GCS_BUCKET:-}" ] && [ "${UPLOAD_SC:-0}" != 1 ] && \
  echo "(no GCS_BUCKET: the files are made but not uploaded, and nothing is deleted)"
rc=0
for d in "${CYCLES[@]}"; do
  echo "################ $d 00z  $(date -u +%FT%TZ)"
  if [ "${UPLOAD_ONLY:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && [ -n "${GCS_BUCKET:-}" ] \
     && [ -n "$(remote_size 6 "$d")" ] && [ -n "$(remote_size 24 "$d")" ]; then
    echo "    $d already in gs://$GCS_BUCKET; skipped (FORCE=1 redoes it)"; continue
  fi
  if [ "${UPLOAD_ONLY:-0}" != 1 ]; then
    n=0
    until published "$d"; do
      [ $n -ge $(( ${WAIT_H:-10} * 12 )) ] && { echo "!!!! $d 00z not published after ${WAIT_H:-10} h"; rc=1; continue 2; }
      [ $n = 0 ] && echo "#### waiting for $d 00z (360 h .index and .grib2 on GCS)  $(date -u +%FT%TZ)"
      n=$((n + 1)); sleep 300
    done
    bash "$D/run_local.sh" "$d" || { echo "!!!! $d run_local.sh FAILED"; rc=1; continue; }
  fi
  if [ "${UPLOAD:-1}" = 1 ] && { [ -n "${GCS_BUCKET:-}" ] || [ "${UPLOAD_SC:-0}" = 1 ]; }; then
    t0=$(date +%s)
    upload "$d" || { rc=1; continue; }
    echo "    [time] upload $(( $(date +%s) - t0 ))s"
    if [ -n "${GCS_BUCKET:-}" ]; then
      if [ "${UPLOAD_ONLY:-0}" != 1 ] && [ "${KEEP_STORE:-0}" != 1 ]; then
        s=$ROOT/ecmwf-ifs-0p1-cgan14-$TAG/${d}T00z-jurre-6h+mvua-7d
        [ -d "$s" ] && rm -rf "$s" && echo "    removed realized store $s (recreatable: README 7)"
      fi
      # local NetCDFs older than NC_KEEP_DAYS, each only once its copy in the bucket has the same size
      find "$OUT/cgan-ifs-6h-ens" "$OUT/cgan-ifs-7d-ens" -name 'IFS_*_00Z.nc' \
           -mtime +"${NC_KEEP_DAYS:-30}" 2>/dev/null | while read -r f; do
        b=$(basename "$f"); a=$([[ $f == *cgan-ifs-6h-ens* ]] && echo 6 || echo 24)
        n=$(remote_size "$a" "${b:4:8}")
        [ "$n" = "$(stat -c %s "$f")" ] && rm -f "$f" && echo "    removed old $f (in gs://$GCS_BUCKET)"
      done
    fi
  fi
  df -h "$ROOT" | tail -1
done
echo "################ done $(date -u +%FT%TZ) rc=$rc"
exit $rc
