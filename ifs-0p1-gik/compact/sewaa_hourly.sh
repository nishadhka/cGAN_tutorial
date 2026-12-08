#!/bin/bash
# Run once an hour (systemd timer or cron): make every SEWAA IFS input file that ECMWF has
# published and SEWAA's bucket does not have yet, for the runs of the last 48 hours, and
# keep the virtual Icechunk store complete.
#
#   bash sewaa_hourly.sh                 # what the timer runs
#   bash sewaa_hourly.sh 2026120800      # only this run (6h, and 24h for 00z)
#
# For each run (00, 06, 12, 18z):
#   1. sewaa_ifs.py --product 6h --upload (and for 00z also 24h): adds the run to the virtual
#      store up to the lead time the file needs, realizes it, writes the file, uploads it
#      create-only. A file already in the bucket (normally Oxford's) is skipped, one ECMWF
#      has not published yet is left for the next firing.
#   2. sewaa_ifs.py --complete: once ECMWF has published the whole run, puts all of it in
#      the virtual store.
# So this script can fire every hour without doing anything twice.
#
# Settings (environment, or the env file the systemd service reads):
#   PY                 the Python with requirements.txt installed (default: python3)
#   OUTDIR             where the NetCDFs are written (default: ./nc next to this script)
#   STORE              the virtual Icechunk store of all runs (default:
#                      ./virtual-store/ecmwf-ifs-0p1-vd; references only, never published)
#   REALIZED           where realized stores are made, and removed after (default ./realized)
#   KEEP_DAYS          local NetCDFs older than this are deleted (default 30)
#   LOOKBACK_H         how far back to look for runs (default 48)
#   GOOGLE_APPLICATION_CREDENTIALS   key file with write access to the bucket
#   SEWAA_BUCKET, SEWAA_BUCKET_PATH  default cgan-cloud-run, forecasts/IFS_{accum}h_forecast_data
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python3}
OUTDIR=${OUTDIR:-$D/nc}
STORE=${STORE:-$D/virtual-store/ecmwf-ifs-0p1-vd}
REALIZED=${REALIZED:-$D/realized}
mkdir -p "$OUTDIR" "$REALIZED"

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
ARGS=(--outdir "$OUTDIR" --store "$STORE" --realized "$REALIZED")

rc=0
for run in "${RUNS[@]}"; do                 # the files first: they are the urgent part
  for product in 6h $([ "${run:8:2}" = 00 ] && echo 24h); do
    "$PY" "$D/sewaa_ifs.py" "$run" --product "$product" "${ARGS[@]}" --upload
    case $? in
      0|10|11|12) ;;        # made / already there / not published yet / AWS throttled
      *) echo "!!!! $run $product FAILED"; rc=1 ;;
    esac
  done
done
for run in "${RUNS[@]}"; do                 # then complete the runs in the virtual store
  "$PY" "$D/sewaa_ifs.py" "$run" --complete "${ARGS[@]}" | grep -v '^SKIP'
  case ${PIPESTATUS[0]} in
    0|10|11) ;;
    *) echo "!!!! $run --complete FAILED"; rc=1 ;;
  esac
done

# local NetCDFs are not needed once the run is old (the bucket has the operational file);
# a realized store left by a failed run is not needed after a day
find "$OUTDIR" -name 'IFS_*Z.nc' -mtime +"${KEEP_DAYS:-30}" -print -delete | sed 's/^/removed old /'
find "$REALIZED" -mindepth 1 -maxdepth 1 -type d -mtime +1 -print -exec rm -rf {} + \
  | sed 's/^/removed old realized store /'
echo "################ $(date -u +%FT%TZ) done rc=$rc"
exit $rc
