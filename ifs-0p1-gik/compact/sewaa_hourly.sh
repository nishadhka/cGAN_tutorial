#!/bin/bash
# Run once an hour (systemd timer or cron): make every SEWAA IFS input file that ECMWF has
# published and SEWAA's bucket does not have yet, for the runs of the last 48 hours.
#
#   bash sewaa_hourly.sh                 # what the timer runs
#   bash sewaa_hourly.sh 2026120800      # only this run (6h, and 24h for 00z)
#
# For each run (00, 06, 12, 18z) it calls sewaa_ifs.py --upload for the 6h file, and for
# 00z also the 24h file. sewaa_ifs.py itself skips a file already in the bucket (normally
# Oxford's), waits for one ECMWF has not published yet, and uploads create-only, so this
# script can fire every hour without doing anything twice.
#
# Settings (environment, or the env file the systemd service reads):
#   PY                 the Python with requirements.txt installed (default: python3)
#   OUTDIR             where the NetCDFs are written (default: ./nc next to this script)
#   VD_DIR             where each run's local virtual Icechunk store is kept (default:
#                      ./virtual-store next to this script; references only, never published)
#   KEEP_DAYS          local NetCDFs older than this are deleted (default 30)
#   LOOKBACK_H         how far back to look for runs (default 48)
#   GOOGLE_APPLICATION_CREDENTIALS   key file with write access to the bucket
#   SEWAA_BUCKET, SEWAA_BUCKET_PATH  default cgan-cloud-run, forecasts/IFS_{accum}h_forecast_data
#   VD_PUBLISH=1       also keep the public virtual store on source.coop current
#                      (optional, needs the parent folder's vd_append_publish.sh)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python3}
OUTDIR=${OUTDIR:-$D/nc}
VD_DIR=${VD_DIR:-$D/virtual-store}     # the local virtual Icechunk stores (sewaa_ifs.py --vd-dir)
mkdir -p "$OUTDIR" "$VD_DIR"

# one at a time: a firing that finds the previous one still running exits
exec 9>"$OUTDIR/.sewaa_hourly.lock"
flock -n 9 || { echo "$(date -u +%FT%TZ) previous firing still running; exiting"; exit 0; }

RUNS=("$@")
if [ ${#RUNS[@]} = 0 ]; then
  now=$(date -u +%s)
  for ((t = now - ${LOOKBACK_H:-48} * 3600; t <= now; t += 21600)); do
    RUNS+=("$(date -u -d "@$(( t / 21600 * 21600 ))" +%Y%m%d%H)")
  done
fi
echo "################ $(date -u +%FT%TZ) runs ${RUNS[0]} .. ${RUNS[-1]}"

rc=0
for run in "${RUNS[@]}"; do
  for product in 6h $([ "${run:8:2}" = 00 ] && echo 24h); do
    "$PY" "$D/sewaa_ifs.py" "$run" --product "$product" --outdir "$OUTDIR" --vd-dir "$VD_DIR" --upload
    case $? in
      0|10|11|12) ;;        # made / already there / not published yet / AWS throttled
      *) echo "!!!! $run $product FAILED"; rc=1 ;;
    esac
  done
done

# local copies are not needed once the run is old: the bucket has the operational file;
# the local virtual stores (one per run and product, references only) likewise
find "$OUTDIR" -name 'IFS_*Z.nc' -mtime +"${KEEP_DAYS:-30}" -print -delete | sed 's/^/removed old /'
find "$VD_DIR" -mindepth 1 -maxdepth 1 -type d -mtime +"${KEEP_DAYS:-30}" -print \
  -exec rm -rf {} + 2>/dev/null | sed 's/^/removed old virtual store /'

if [ "${VD_PUBLISH:-0}" = 1 ]; then
  echo "################ virtual store (source.coop)"
  bash "${VD_SCRIPT:-$D/../vd_append_publish.sh}" "${RUNS[@]}" || rc=1
fi
echo "################ $(date -u +%FT%TZ) done rc=$rc"
exit $rc
