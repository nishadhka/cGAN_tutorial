#!/bin/bash
# Daily SEWAA IFS input files from the ECMWF open data, made on this machine and
# published as a mirror that icpac-igad/SEWAA-forecasts run_forecast.py can read
# (its IFS_SOURCES: {accum}h_accumulations/IFS_forecast_data/{year}/IFS_<date>_<HH>Z.nc).
#
#   bash daily_sewaa.sh                        # today's 00z: waits for ECMWF, then runs
#   bash daily_sewaa.sh 20261109 20261110      # these cycles, in order
#   UPLOAD_ONLY=1 bash daily_sewaa.sh 20261021 # upload NetCDFs already in $OUTDIR
#
# Per cycle:
#   1. wait until the four 360 h .index AND .grib2 files are on GCS (GCS can show the
#      .index first; step1 --verify then fails on a reference into a missing file)
#   2. run_local.sh <date> with BUILD_VD=1, PRODUCTS="jurre-6h mvua-7d"
#   3. upload  $OUTDIR/cgan-ifs-6h-ens/IFS_<date>_00Z.nc -> <SC_PREFIX>/6h_accumulations/IFS_forecast_data/<year>/
#              $OUTDIR/cgan-ifs-7d-ens/IFS_<date>_00Z.nc -> <SC_PREFIX>/24h_accumulations/IFS_forecast_data/<year>/
#      and check each file's size over public HTTPS
#   4. delete the cycle's realized store (it can be recreated from the virtual store;
#      KEEP_STORE=1 keeps it), and local NetCDFs older than NC_KEEP_DAYS once uploaded
#
# Public URL: https://data.source.coop/e4drr-project/<SC_PREFIX>/{6,24}h_accumulations/IFS_forecast_data/<year>/IFS_<date>_00Z.nc
#
# A cycle whose two files are already public with a size is skipped (FORCE=1 redoes it),
# and one instance runs at a time (flock on $IFS0P1_LOCAL_ROOT/.daily_sewaa.lock), so the
# daily timer can simply fire once a day (systemd/sewaa-daily.{service,timer}).
#
# Env (besides run_local.sh's): SC_PREFIX (forecasts/ecmwf-ifs-0p1-sewaa), UPLOAD (1),
#   UPLOAD_ONLY (0), FORCE (0), KEEP_STORE (0), NC_KEEP_DAYS (30), WAIT_H (10), SC_ENV (optional
#   file sourced before `source-coop creds`). The source.coop credentials come from the
#   cached `source-coop login`, in a subshell only (the AWS_* trap, README 3), never printed.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$D/.venv/bin/python}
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

public_size() {   # <accum 6h|24h> <date> -> Content-Length of the public copy, or nothing
  curl -s -I "$SC_HTTP/$SC_PREFIX/${1}_accumulations/IFS_forecast_data/${2:0:4}/IFS_${2}_00Z.nc" \
    | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}'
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

upload() {   # <date>: both NetCDFs to source.coop, then a public size check
  local d=$1 y=${1:0:4} p a f n ok=0
  for p in "6h:6h" "7d:24h"; do
    f=$OUT/cgan-ifs-${p%%:*}-ens/IFS_${d}_00Z.nc; a=${p##*:}
    [ -s "$f" ] || { echo "!!!! $f missing"; return 1; }
    ( [ -n "${SC_ENV:-}" ] && { set -a; . "$SC_ENV"; set +a; }
      eval "$("$SOURCE_COOP" creds --format env)" || exit 1
      $PY "$D/upload_files.py" --to "sourcecoop:$SC_PREFIX/${a}_accumulations/IFS_forecast_data/$y" "$f"
    ) || { echo "!!!! upload of $f failed"; return 1; }
    n=$(public_size "$a" "$d")
    if [ "$n" = "$(stat -c %s "$f")" ]; then
      echo "    public ${a}: $SC_HTTP/$SC_PREFIX/${a}_accumulations/IFS_forecast_data/$y/IFS_${d}_00Z.nc ($n bytes)"
    else
      echo "!!!! public size of ${a} file is '${n}', local $(stat -c %s "$f")"; ok=1
    fi
  done
  return $ok
}

CYCLES=("$@"); [ ${#CYCLES[@]} = 0 ] && CYCLES=("$(date -u +%Y%m%d)")
rc=0
for d in "${CYCLES[@]}"; do
  echo "################ $d 00z  $(date -u +%FT%TZ)"
  if [ "${UPLOAD_ONLY:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ] \
     && [ -n "$(public_size 6h "$d")" ] && [ -n "$(public_size 24h "$d")" ]; then
    echo "    $d already published at $SC_HTTP/$SC_PREFIX; skipped (FORCE=1 redoes it)"; continue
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
  if [ "${UPLOAD:-1}" = 1 ]; then
    t0=$(date +%s)
    upload "$d" || { rc=1; continue; }
    echo "    [time] upload $(( $(date +%s) - t0 ))s"
    if [ "${UPLOAD_ONLY:-0}" != 1 ] && [ "${KEEP_STORE:-0}" != 1 ]; then
      s=$ROOT/ecmwf-ifs-0p1-cgan14-$TAG/${d}T00z-jurre-6h+mvua-7d
      [ -d "$s" ] && rm -rf "$s" && echo "    removed realized store $s (recreatable: README 7)"
    fi
    # local NetCDFs older than NC_KEEP_DAYS, each only once its public copy has the same size
    find "$OUT/cgan-ifs-6h-ens" "$OUT/cgan-ifs-7d-ens" -name 'IFS_*_00Z.nc' \
         -mtime +"${NC_KEEP_DAYS:-30}" 2>/dev/null | while read -r f; do
      b=$(basename "$f"); a=$([[ $f == *cgan-ifs-6h-ens* ]] && echo 6h || echo 24h)
      n=$(public_size "$a" "${b:4:8}")
      [ "$n" = "$(stat -c %s "$f")" ] && rm -f "$f" && echo "    removed old $f (on source.coop)"
    done
  fi
  df -h "$ROOT" | tail -1
done
echo "################ done $(date -u +%FT%TZ) rc=$rc"
exit $rc
