#!/bin/bash
# The public virtual Icechunk store of the ECMWF IFS ENS 0.1 deg open data, kept current:
# every run ECMWF has published IN FULL (00z/12z to +360 h, 06z/18z to +144 h, on GCS) is
# appended to the full local virtual store, and the store is then mirrored to source.coop
#   s3://e4drr-project/forecasts/ecmwf-ifs-0p1-icechunk-vd   (https://data.source.coop)
# References only (~13 MB a run); the refs point at gs://ecmwf-open-data. Called at the end
# of every daily_sewaa.sh firing with its runs (VD_PUBLISH=1, the default), or by hand:
#
#   bash vd_append_publish.sh 2026111600 2026111606 ...      # these runs (backfill)
#
# A run already in the store (its step1 commit is in the history) is skipped; one not yet
# published to its last step is left for a later firing. The mirror uploads only objects
# not yet at source.coop, the `repo` pointer last (publish_local_to_source_coop.py), with
# the cached `source-coop login` (`source-coop creds` refreshes it).
#
#   VD_LOCAL      the full local store ($IFS0P1_LOCAL_ROOT/ecmwf-ifs-0p1-icechunk-vd)
#   VD_SC_PREFIX  its place at source.coop (forecasts/ecmwf-ifs-0p1-icechunk-vd)
#   VD_MIRROR=0   append only, no upload
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$D/.venv/bin/python}
ROOT=${IFS0P1_LOCAL_ROOT:-$HOME/icechunk-local}
VD=${VD_LOCAL:-$ROOT/ecmwf-ifs-0p1-icechunk-vd}
SC_DEST=${VD_SC_PREFIX:-forecasts/ecmwf-ifs-0p1-icechunk-vd}
SOURCE_COOP=${SOURCE_COOP:-$(command -v source-coop || echo "$HOME/.local/bin/source-coop")}
G=https://storage.googleapis.com/ecmwf-open-data
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_ENDPOINT_URL || true
# a run is appended only once GCS has it in full, so read its .index files there: AWS
# throttles bursts (503), and its request budget is kept for the early stores
export ECMWF_SOURCE=gcs

full_on_gcs() {   # <date> <HH>: the four .index and .grib2 of the run's last step are on GCS
  local d=$1 h=$2 st s x
  st=$(case $h in 00|12) echo 360 ;; *) echo 144 ;; esac)
  for s in enfo/${d}${h}0000-${st}h-enfo-ef-pl enfo/${d}${h}0000-${st}h-enfo-ef-sfc \
           oper/${d}${h}0000-${st}h-oper-fc-pl oper/${d}${h}0000-${st}h-oper-fc-sfc; do
    for x in index grib2; do
      [ "$(curl -s -o /dev/null -w '%{http_code}' -I "$G/$d/${h}z/ifs/0p1/$s.$x?nocache=$$")" = 200 ] || return 1
    done
  done
}

# runs already in the store, from its commit messages ("0p1/06z 20261115: 51 members, ...")
HAVE=$([ -e "$VD/repo" ] && $PY - "$VD" 2>/dev/null <<'EOF'
import sys, icechunk as ic
repo = ic.Repository.open(ic.local_filesystem_storage(sys.argv[1]))
for s in repo.ancestry(branch="main"):
    w = s.message.split()
    if len(w) > 1 and w[0].startswith("0p1/") and w[0].endswith("z"):
        print(w[1].rstrip(":") + w[0][4:6])
EOF
)
rc=0; added=0
for c in "$@"; do
  d=${c:0:8}; h=${c:8:2}; h=${h:-00}
  grep -qx "$d$h" <<< "$HAVE" && continue
  if ! full_on_gcs "$d" "$h"; then
    echo "    vd: $d ${h}z not yet published in full on GCS; later firing"; continue
  fi
  echo "    vd: appending $d ${h}z to $VD"
  $PY "$D/step1_build_virtual.py" --date "$d" --run "$h" --resolution 0p1 --store "$VD" \
    --verify 8 2>&1 | grep -E "refs|committed|read-back|Error|error" | sed 's/^/      /'
  if [ "${PIPESTATUS[0]}" = 0 ]; then added=$((added + 1))
  else echo "!!!! vd: step1 failed for $d ${h}z"; rc=1; fi
done

if [ $added -gt 0 ] && [ "${VD_MIRROR:-1}" = 1 ]; then
  echo "    vd: mirroring $VD -> source.coop $SC_DEST ($added run(s) added)"
  ( eval "$("$SOURCE_COOP" creds --format env)" || exit 1
    AWS_ENDPOINT_URL=https://data.source.coop $PY "$D/publish_local_to_source_coop.py" \
      --src "$VD" --dest "$SC_DEST" 2>&1 | grep -E "objects local|uploaded|retry|Error|error" \
      | sed 's/^/      /'
    exit "${PIPESTATUS[0]}" ) || { echo "!!!! vd: mirror to source.coop failed (source-coop login expired?)"; rc=1; }
fi
exit $rc
