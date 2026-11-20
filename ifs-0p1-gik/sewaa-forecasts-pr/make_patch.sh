#!/bin/bash
# Build the SEWAA-forecasts change once the ICPAC bucket is known: the Oxford entry of
# run_forecast.py IFS_SOURCES is replaced by the ICPAC bucket holding our files.
#
#   bash make_patch.sh https://storage.googleapis.com/<bucket>            # Oxford's layout under it
#   bash make_patch.sh https://storage.googleapis.com/<bucket> keep-oxford # ICPAC first, Oxford kept second
#
# The base URL must serve {accum}h_accumulations/IFS_forecast_data/{year}/IFS_<date>_<HH>Z.nc,
# which daily_sewaa.sh uploads by default (GCS_PATH). Writes 0001-*.patch here, for `git am`.
set -euo pipefail
BASE=${1:?public base URL of the bucket, e.g. https://storage.googleapis.com/<bucket>}
MODE=${2:-replace}
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
git clone -q https://github.com/icpac-igad/SEWAA-forecasts.git "$W"
cd "$W"
python3 - "$BASE" "$MODE" <<'PY'
import sys
base, mode = sys.argv[1].rstrip("/"), sys.argv[2]
p = "run_forecast.py"; s = open(p).read()
oxford = '''    ("University of Oxford",
     "https://rain.physics.ox.ac.uk/ICPAC/operational/{accum}h_accumulations/"
     "IFS_forecast_data/{year}/{fname}"),
'''
icpac = f'''    # ICPAC's bucket: IFS_<date>_<HH>Z.nc built from the ECMWF open data (IFS ENS 0.1 deg)
    # by icpac-igad/cGAN_tutorial ifs-0p1-gik/daily_sewaa.sh, in the same layout, fields
    # and statistics as Oxford's files: 6h at 00/06/12/18z, 24h at 00z, each ~1-1.5 h
    # after Oxford's (00z 6h ~10:30, 24h ~12:20 UTC).
    ("ICPAC GCS (ECMWF open data)",
     "{base}/{{accum}}h_accumulations/"
     "IFS_forecast_data/{{year}}/{{fname}}"),
'''
assert s.count(oxford) == 1, "the Oxford entry in IFS_SOURCES has changed upstream"
s = s.replace(oxford, icpac if mode == "replace" else icpac + oxford)
doc_old = "over HTTP from the Oxford archive, falling back to megacorr.dynu.net and then the\nICPAC data portal (see IFS_SOURCES)."
doc_new = ("over HTTP from ICPAC's bucket of files built from the ECMWF open data, falling back\n"
           "to megacorr.dynu.net and then the ICPAC data portal (see IFS_SOURCES)." if mode == "replace" else
           "over HTTP from ICPAC's bucket of files built from the ECMWF open data, falling back to\n"
           "the Oxford archive, megacorr.dynu.net and then the ICPAC data portal (see IFS_SOURCES).")
assert s.count(doc_old) == 1, "the run_forecast.py docstring has changed upstream"
s = s.replace(doc_old, doc_new)
open(p, "w").write(s)
PY
python3 -m py_compile run_forecast.py
msg="run_forecast: ICPAC GCS bucket as the IFS source$([ "$MODE" = replace ] && echo ' in place of Oxford' || echo ', before Oxford')"
git -c user.name=nishadhka -c user.email=nishadhka@gmail.com commit -q -am "$msg

IFS_<date>_00Z.nc for 6h and 24h, built daily from the ECMWF open data by
icpac-igad/cGAN_tutorial ifs-0p1-gik/daily_sewaa.sh and uploaded to $BASE,
in Oxford's layout. Compared with Oxford's files day by day: see
cGAN_tutorial ifs-0p1-gik/runs/2026-11-13-oxford-comparison.md.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
rm -f "$HERE"/0001-*.patch
git format-patch -1 -o "$HERE" >/dev/null
git log --oneline -1; ls "$HERE"/0001-*.patch
