#!/bin/bash
# Daily SEWAA IFS input files from the ECMWF open data, made on this machine and
# uploaded to a bucket that icpac-igad/SEWAA-forecasts run_forecast.py can read in
# place of Oxford's (its IFS_SOURCES: {accum}h_accumulations/IFS_forecast_data/{year}/IFS_<date>_<HH>Z.nc).
#
#   GCS_BUCKET=<bucket> GOOGLE_APPLICATION_CREDENTIALS=<key.json> bash daily_sewaa.sh            # today's 00z
#   GCS_BUCKET=... GOOGLE_APPLICATION_CREDENTIALS=... bash daily_sewaa.sh 2026110906 20261110     # these runs
#   UPLOAD_ONLY=1 GCS_BUCKET=... GOOGLE_APPLICATION_CREDENTIALS=... bash daily_sewaa.sh 20261021 # files already made
#
# A cycle is YYYYMMDDHH (YYYYMMDD = 00z). As Oxford's routine: 00z makes the 6 h and 24 h
# files; 06z, 12z and 18z make the 6 h file only (PRODUCTS_12="jurre-6h mvua-7d" adds a
# 12z 24 h file; 06z/18z stop at 144 h and cannot make it).
#
# Per cycle, one pass per product, each as soon as ECMWF has published what it needs:
#   1. wait until that product's last step has its four .index AND .grib2 files on GCS:
#      +54 h for the 6 h file (jurre-6h), +174 h for the 24 h file (mvua-7d). That is ~3 h
#      and ~1.5 h before the run's last step (+360 h): 00z +54 h ~10:28, +174 h ~12:07 UTC.
#      (GCS can show the .index before the .grib2; step1 --verify then fails.)
#   2. run_local.sh <date><HH> with PRODUCTS=<product> MAX_STEP=<that step>: step1 builds a
#      throwaway virtual store of the run up to that step only (step1 --max-step); the
#      result is identical to a run from the whole-run store (tested on 20261115 06z)
#   3. upload  $OUTDIR/cgan-ifs-6h-ens/IFS_<date>_<HH>Z.nc -> gs://<GCS_BUCKET>/<GCS_PATH with accum=6>/
#              $OUTDIR/cgan-ifs-7d-ens/IFS_<date>_<HH>Z.nc -> gs://<GCS_BUCKET>/<GCS_PATH with accum=24>/
#      GCS_PATH defaults to Oxford's layout, {accum}h_accumulations/IFS_forecast_data/{year},
#      and each object's size is checked after upload
#   4. delete the pass's realized store and early virtual store (recreatable;
#      KEEP_STORE=1 keeps it), and local NetCDFs older than NC_KEEP_DAYS once their
#      uploaded copy has the same size. Nothing is deleted when no upload target is set.
#
# A cycle already in the bucket (all its files) is skipped (FORCE=1 redoes it), and one
# instance runs at a time (flock on $IFS0P1_LOCAL_ROOT/.daily_sewaa.lock), so the
# daily timer can simply fire once a day (systemd/sewaa-daily.{service,timer}).
#
# Env (besides run_local.sh's):
#   GCS_BUCKET            the bucket (no gs://); unset: make the files, upload nothing
#   GOOGLE_APPLICATION_CREDENTIALS  service-account key .json with write access to it
#   GCS_PATH              object folder template ({accum}h_accumulations/IFS_forecast_data/{year});
#                         SEWAA's operational folder: forecasts/IFS_{accum}h_forecast_data
#   GCS_IF_ABSENT=1       create-only uploads tagged source=ecmwf-open-data-gik: a file already
#                         there is never replaced (for GCS_BUCKET=cgan-cloud-run)
#   GCS_PUBLIC_URL        e.g. https://storage.googleapis.com/<bucket> if the bucket is
#                         public: the size checks then go over HTTPS, as run_forecast.py reads
#   PRODUCTS_12           the 12z products (jurre-6h)
#   OPER_FILL=1           after each upload, copy the file into SEWAA's operational IFS folder
#                         (gs://cgan-cloud-run/forecasts/IFS_{6,24}h_forecast_data/) ONLY if no
#                         file is there yet: a backup for runs Oxford misses (oper_fill.py)
#   UPLOAD_SC=1           also upload to source.coop (SC_PREFIX, forecasts/ecmwf-ifs-0p1-sewaa),
#                         with the cached `source-coop login`; off since 2026-11-13
#   UPLOAD (1), UPLOAD_ONLY (0), FORCE (0), KEEP_STORE (0), NC_KEEP_DAYS (30), WAIT_H (10)
#   VD_PUBLISH (1)        at the end, vd_append_publish.sh: runs published in full are
#                         appended to the full virtual store, mirrored to source.coop
# Credentials are read from files and never printed.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$D/.venv/bin/python}
GCS_PATH=${GCS_PATH:-'{accum}h_accumulations/IFS_forecast_data/{year}'}
SC_PREFIX=${SC_PREFIX:-forecasts/ecmwf-ifs-0p1-sewaa}
SOURCE_COOP=${SOURCE_COOP:-$(command -v source-coop || echo "$HOME/.local/bin/source-coop")}
OUT=${OUTDIR:-$D/nc}
ROOT=${IFS0P1_LOCAL_ROOT:-$HOME/icechunk-local}
G=https://storage.googleapis.com/ecmwf-open-data
S=https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com
# Which mirror: auto (default) = AWS first, GCS when AWS throttles or fails (checked again
# every firing); gcs / aws = that mirror only. AWS is ~40 min ahead (+174 h ~2 h).
export ECMWF_SOURCE=${ECMWF_SOURCE:-auto}
TAG=$($PY -c "import sys; sys.path.insert(0, '$D'); import config; print(config.BOX_TAG)")
export PY OUTDIR=$OUT IFS0P1_LOCAL_ROOT=$ROOT BUILD_VD=1
mkdir -p "$ROOT"
exec 9>"$ROOT/.daily_sewaa.lock"
flock -n 9 || { echo "daily_sewaa.sh already running ($ROOT/.daily_sewaa.lock); exiting"; exit 0; }
if [ -n "${GCS_BUCKET:-}" ] && [ ! -r "${GOOGLE_APPLICATION_CREDENTIALS:-/nonexistent}" ]; then
  echo "!!!! GCS_BUCKET is set but GOOGLE_APPLICATION_CREDENTIALS is not a readable key file"; exit 2
fi

products_of() {   # <HH> -> the products this run makes
  case $1 in 00) echo "jurre-6h mvua-7d" ;; 12) echo "${PRODUCTS_12:-jurre-6h}" ;; *) echo "jurre-6h" ;; esac
}

gcs_dir() {   # <accum 6|24> <year> -> object folder in the bucket
  local p=${GCS_PATH//\{accum\}/$1}; echo "${p//\{year\}/$2}"
}

remote_size() {   # <accum 6|24> <date> <HH> -> size of the uploaded copy in the bucket, or nothing
  local obj; obj="$(gcs_dir "$1" "${2:0:4}")/IFS_${2}_${3}Z.nc"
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

published() {   # <date> <HH> <step>: the four .index and .grib2 files of that step are on a mirror
  # GCS first: when GCS has the step, the whole run reads GCS (refs gs://, ECMWF_SOURCE=gcs).
  # AWS only while GCS does not have it yet, as an early attempt: AWS throttles hard just
  # when a run comes out (SlowDown on every read, 2026-11-30/12-01), and the store's
  # s3:// refs have no fallback. Sets REFS_ON and RUN_SRC.
  local b
  for b in $(case $ECMWF_SOURCE in gcs) echo $G ;; aws) echo $S ;; *) echo $G $S ;; esac); do
    on_mirror "$b" "$@" && { echo "    +$3 h published on ${b#https://}"
      if [ "$b" = "$S" ]; then REFS_ON=aws RUN_SRC=$ECMWF_SOURCE; else REFS_ON=gcs RUN_SRC=gcs; fi
      return 0; }
  done
  return 1
}

on_mirror() {   # <base URL> <date> <HH> <step>
  local G=$1 d=$2 h=$3 st=$4 s x q=
  # GCS serves public objects with max-age=3600: a unique query skips its edge cache
  [[ $G == *storage.googleapis.com* ]] && q="?nocache=$$"
  for s in enfo/${d}${h}0000-${st}h-enfo-ef-pl enfo/${d}${h}0000-${st}h-enfo-ef-sfc \
           oper/${d}${h}0000-${st}h-oper-fc-pl oper/${d}${h}0000-${st}h-oper-fc-sfc; do
    for x in index grib2; do
      [ "$(curl -s -o /dev/null -w '%{http_code}' -I "$G/$d/${h}z/ifs/0p1/$s.$x$q")" = 200 ] || return 1
    done
  done
}

last_step_of() {   # <product> -> the last lead time it needs, h (config.PRODUCTS)
  case $1 in jurre-6h) echo 54 ;; mvua-7d) echo 174 ;; esac
}

upload() {   # <date> <HH> <folder 6h|7d> <accum 6|24>: one NetCDF to the bucket (and source.coop)
  local d=$1 h=$2 fo=$3 a=$4 y=${1:0:4} f n
  f=$OUT/cgan-ifs-${fo}-ens/IFS_${d}_${h}Z.nc
  [ -s "$f" ] || { echo "!!!! $f missing"; return 1; }
  if [ -n "${GCS_BUCKET:-}" ]; then
    local flags=() out
    # GCS_IF_ABSENT=1 (straight into SEWAA's operational folder): create only, never replace
    # a file already there (Oxford's), and tag ours
    [ "${GCS_IF_ABSENT:-0}" = 1 ] && flags=(--if-absent --metadata \
      "source=ecmwf-open-data-gik,code=cGAN_tutorial@$(git -C "$D" rev-parse --short HEAD 2>/dev/null)")
    out=$($PY "$D/upload_files.py" --to "gcs:$GCS_BUCKET/$(gcs_dir "$a" "$y")" "${flags[@]}" "$f" 2>&1) \
      || { echo "$out" | tail -3; echo "!!!! upload of $f to gs://$GCS_BUCKET failed"; return 1; }
    if echo "$out" | grep -q "^PRESENT"; then
      echo "    gs://$GCS_BUCKET/$(gcs_dir "$a" "$y")/IFS_${d}_${h}Z.nc already there (Oxford's); not replaced"
      return 0
    fi
    n=$(remote_size "$a" "$d" "$h")
    if [ "$n" = "$(stat -c %s "$f")" ]; then
      echo "    gs://$GCS_BUCKET/$(gcs_dir "$a" "$y")/IFS_${d}_${h}Z.nc ($n bytes${GCS_PUBLIC_URL:+, public})"
    else
      echo "!!!! size of the ${a}h copy in the bucket is '${n}', local $(stat -c %s "$f")"; return 1
    fi
  fi
  if [ "${UPLOAD_SC:-0}" = 1 ]; then
    ( [ -n "${SC_ENV:-}" ] && { set -a; . "$SC_ENV"; set +a; }
      eval "$("$SOURCE_COOP" creds --format env)" || exit 1
      $PY "$D/upload_files.py" --to "sourcecoop:$SC_PREFIX/${a}h_accumulations/IFS_forecast_data/$y" "$f"
    ) || { echo "!!!! upload of $f to source.coop failed"; return 1; }
  fi
}

# No arguments = AUTO: every run of the last LOOKBACK_H (48) h, oldest first. A product
# already in the bucket is skipped, one ECMWF has not yet published is left for the next
# firing (no wait, not a failure), the rest are made. For a timer firing every hour.
AUTO=0
CYCLES=("$@")
if [ ${#CYCLES[@]} = 0 ]; then
  AUTO=1
  now=$(date -u +%s)
  for ((t = now - ${LOOKBACK_H:-48} * 3600; t <= now; t += 21600)); do
    CYCLES+=("$(date -u -d "@$(( t / 21600 * 21600 ))" +%Y%m%d%H)")
  done
  echo "AUTO: runs ${CYCLES[0]} .. ${CYCLES[-1]}"
fi
[ -z "${GCS_BUCKET:-}" ] && [ "${UPLOAD_SC:-0}" != 1 ] && \
  echo "(no GCS_BUCKET: the files are made but not uploaded, and nothing is deleted)"
rc=0
for c in "${CYCLES[@]}"; do
  d=${c:0:8}; h=${c:8:2}; h=${h:-00}
  for prod in $(products_of "$h"); do
    case $prod in jurre-6h) fo=6h; a=6 ;; mvua-7d) fo=7d; a=24 ;; esac
    st=$(last_step_of "$prod")
    echo "################ $d ${h}z $prod (from +${st} h)  $(date -u +%FT%TZ)"
    if [ "${UPLOAD_ONLY:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] && [ -n "${GCS_BUCKET:-}" ] \
       && [ -n "$(remote_size "$a" "$d" "$h")" ]; then
      echo "    $d ${h}z $prod already in gs://$GCS_BUCKET; skipped (FORCE=1 redoes it)"
      # still offer it to SEWAA's operational folder: fills an empty slot, else PRESENT
      if [ "${OPER_FILL:-0}" = 1 ]; then
        $PY "$D/oper_fill.py" --src-bucket "$GCS_BUCKET" --src-path "$GCS_PATH" "$d$h:$a" 2>&1 \
          | grep -E "^(FILLED|PRESENT|NO-SOURCE|ERROR)" | sed 's/^/    oper: /'
      fi
      continue
    fi
    if [ "${UPLOAD_ONLY:-0}" != 1 ]; then
      n=0
      until published "$d" "$h" "$st"; do
        [ $AUTO = 1 ] && { echo "    $d ${h}z $prod: +${st} h not published yet; next firing"; continue 3; }
        [ $n -ge $(( ${WAIT_H:-10} * 12 )) ] && { echo "!!!! $d ${h}z +${st} h not published after ${WAIT_H:-10} h"; rc=1; continue 3; }
        [ $n = 0 ] && echo "#### waiting for $d ${h}z +${st} h (.index and .grib2 on AWS or GCS)  $(date -u +%FT%TZ)"
        n=$((n + 1)); sleep 300
      done
      if ! PRODUCTS=$prod MAX_STEP=$st REFS_ON=${REFS_ON:-gcs} ECMWF_SOURCE=${RUN_SRC:-$ECMWF_SOURCE} \
           bash "$D/run_local.sh" "$d$h"; then
        if [ "${REFS_ON:-gcs}" = aws ] && [ $AUTO = 1 ]; then
          # the early attempt from AWS (GCS has not got the step yet): not a failure
          echo "    $d ${h}z $prod: early attempt from AWS failed (throttled?); next firing, from GCS once it has the step"
        else
          echo "!!!! $d ${h}z $prod run_local.sh FAILED"; rc=1
        fi
        continue
      fi
    fi
    if [ "${UPLOAD:-1}" = 1 ] && { [ -n "${GCS_BUCKET:-}" ] || [ "${UPLOAD_SC:-0}" = 1 ]; }; then
      t0=$(date +%s)
      upload "$d" "$h" "$fo" "$a" || { rc=1; continue; }
      echo "    [time] upload $(( $(date +%s) - t0 ))s"
      # backup for SEWAA's operational jobs: into gs://cgan-cloud-run/forecasts/IFS_<a>h_forecast_data/
      # only if that slot is empty (oper_fill.py; never replaces Oxford's file)
      if [ "${OPER_FILL:-0}" = 1 ] && [ -n "${GCS_BUCKET:-}" ]; then
        $PY "$D/oper_fill.py" --src-bucket "$GCS_BUCKET" --src-path "$GCS_PATH" "$d$h:$a" 2>&1 \
          | grep -E "^(FILLED|PRESENT|NO-SOURCE|ERROR)" | sed 's/^/    oper: /'
      fi
      if [ -n "${GCS_BUCKET:-}" ] && [ "${UPLOAD_ONLY:-0}" != 1 ] && [ "${KEEP_STORE:-0}" != 1 ]; then
        for s in "$ROOT/ecmwf-ifs-0p1-cgan14-$TAG/${d}T${h}z-$prod" \
                 "$ROOT/ecmwf-ifs-0p1-icechunk-vd-early/${d}T${h}z-s$st"; do
          [ -d "$s" ] && rm -rf "$s" && echo "    removed $s (recreatable: README 7)"
        done
      fi
    fi
  done
  if [ -n "${GCS_BUCKET:-}" ]; then
    # local NetCDFs older than NC_KEEP_DAYS, each only once its copy in the bucket has the same size
    find "$OUT/cgan-ifs-6h-ens" "$OUT/cgan-ifs-7d-ens" -name 'IFS_*Z.nc' \
         -mtime +"${NC_KEEP_DAYS:-30}" 2>/dev/null | while read -r f; do
      b=$(basename "$f"); a=$([[ $f == *cgan-ifs-6h-ens* ]] && echo 6 || echo 24)
      n=$(remote_size "$a" "${b:4:8}" "${b:13:2}")
      [ "$n" = "$(stat -c %s "$f")" ] && rm -f "$f" && echo "    removed old $f (in gs://$GCS_BUCKET)"
    done
  fi
  df -h "$ROOT" | tail -1
done
# the public virtual store: append every run published in full, mirror to source.coop
if [ "${VD_PUBLISH:-1}" = 1 ]; then
  echo "################ virtual store (source.coop)  $(date -u +%FT%TZ)"
  bash "$D/vd_append_publish.sh" "${CYCLES[@]}" || rc=1
fi
echo "################ done $(date -u +%FT%TZ) rc=$rc"
exit $rc
