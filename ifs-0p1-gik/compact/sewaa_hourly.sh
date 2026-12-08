#!/bin/bash
# Run once an hour (systemd timer or cron): make every SEWAA IFS input file that ECMWF has
# published and SEWAA's bucket does not have yet, for the runs of the last 48 hours.
#
#   bash sewaa_hourly.sh                 # what the timer runs
#   bash sewaa_hourly.sh 2026120800      # only this run (6h, and 24h for 00z)
#
# For each run (00, 06, 12, 18z) it calls sewaa_ifs.py --product 6h --upload (and for 00z
# also 24h): a new virtual store of the run, the realized store, the file, the upload
# (create-only); both stores are removed after. A file already in the bucket (normally
# Oxford's) is skipped, one ECMWF has not published yet is left for the next firing, so
# this script can fire every hour without doing anything twice.
#
# Settings (environment, or the env file the systemd service reads):
#   PY                 the Python with requirements.txt installed (default: python3)
#   OUTDIR             where the NetCDFs are written (default: ./nc next to this script)
#   ECMWF_BUCKET       gcs (default, gs://ecmwf-open-data) or aws (s3://ecmwf-forecasts): where
#                      the virtual stores' references point and the data are read from
#   VD_DIR, REALIZED   where the temporary stores are made (./virtual-store, ./realized)
#   KEEP_DAYS          local NetCDFs older than this are deleted (default 30)
#   LOOKBACK_H         how far back to look for runs (default 48)
#   GOOGLE_APPLICATION_CREDENTIALS   key file with write access to the bucket
#   SEWAA_BUCKET, SEWAA_BUCKET_PATH  default cgan-cloud-run, forecasts/IFS_{accum}h_forecast_data
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python3}
OUTDIR=${OUTDIR:-$D/nc}
VD_DIR=${VD_DIR:-$D/virtual-store}
REALIZED=${REALIZED:-$D/realized}
export ECMWF_BUCKET=${ECMWF_BUCKET:-gcs}
mkdir -p "$OUTDIR" "$VD_DIR" "$REALIZED"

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
echo "################ $(date -u +%FT%TZ) runs ${RUNS[0]} .. ${RUNS[-1]} (bucket $ECMWF_BUCKET)"
ARGS=(--outdir "$OUTDIR" --vd-dir "$VD_DIR" --realized "$REALIZED")

rc=0
for run in "${RUNS[@]}"; do
  for product in 6h $([ "${run:8:2}" = 00 ] && echo 24h); do
    "$PY" "$D/sewaa_ifs.py" "$run" --product "$product" "${ARGS[@]}" --upload
    case $? in
      0|10|11) ;;           # made / already there / not published yet
      *) echo "!!!! $run $product FAILED"; rc=1 ;;
    esac
  done
done

# local NetCDFs are not needed once the run is old (the bucket has the operational file);
# stores left behind by a killed run are not needed after a day
find "$OUTDIR" -name 'IFS_*Z.nc' -mtime +"${KEEP_DAYS:-30}" -print -delete | sed 's/^/removed old /'
find "$VD_DIR" "$REALIZED" -mindepth 1 -maxdepth 1 -type d -mtime +1 -print -exec rm -rf {} + \
  | sed 's/^/removed leftover store /'
echo "################ $(date -u +%FT%TZ) done rc=$rc"
exit $rc
