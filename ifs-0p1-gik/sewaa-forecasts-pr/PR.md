# PR to icpac-igad/SEWAA-forecasts: ICPAC's GCS bucket in place of the Oxford source

**Status 2026-11-13: waiting for the bucket.** The PR is a change to `run_forecast.py` only, in `IFS_SOURCES` (lines 190–200) and the module docstring. It points the first IFS source at a GCS bucket on ICPAC's side that holds our files, in place of Oxford's archive. `make_patch.sh` builds it once the bucket's public URL is known. Nothing else in SEWAA-forecasts changes.

## What the files are

`IFS_<date>_00Z.nc` for 6 h and 24 h. They are built daily from the ECMWF open data (IFS ENS 0.1°) by `daily_sewaa.sh` in icpac-igad/cGAN_tutorial `ifs-0p1-gik/`, and uploaded in Oxford's path layout:

```
gs://<bucket>/{6,24}h_accumulations/IFS_forecast_data/<year>/IFS_<YYYYMMDD>_00Z.nc
```

The files have the same dimensions, variables, frame and valid times as Oxford's, and the same statistics: the sample sd over the 51 members, on the native 0.1° grid before the frame average.

**Compared with Oxford's files, 20261022–1112** (43 pairs, [`../runs/2026-11-13-oxford-comparison.md`](../runs/2026-11-13-oxford-comparison.md)):
- **sd:** the median sd ratio is 0.997–1.001 every day.
- **Means:** within 1.7%.
- **Mean differences:** RMS ~2% of each field's spread, up to ~8% for `cp`.

Timing against Oxford's routine, and the full checklist: [`../runs/2026-11-13-operational-readiness.md`](../runs/2026-11-13-operational-readiness.md).

## The change

From `make_patch.sh https://storage.googleapis.com/<bucket>` (shown here with a placeholder bucket name):

```diff
-over HTTP from the Oxford archive, falling back to megacorr.dynu.net and then the
-ICPAC data portal (see IFS_SOURCES).
+over HTTP from ICPAC's bucket of files built from the ECMWF open data, falling back
+to megacorr.dynu.net and then the ICPAC data portal (see IFS_SOURCES).
 ...
 IFS_SOURCES = [
-    ("University of Oxford",
-     "https://rain.physics.ox.ac.uk/ICPAC/operational/{accum}h_accumulations/"
+    # ICPAC's bucket: IFS_<date>_00Z.nc built daily from the ECMWF open data (IFS ENS
+    # 0.1 deg) by icpac-igad/cGAN_tutorial ifs-0p1-gik/daily_sewaa.sh, in the same
+    # layout, fields and statistics as Oxford's files (00z, ready ~14:00 UTC).
+    ("ICPAC GCS (ECMWF open data)",
+     "https://storage.googleapis.com/<bucket>/{accum}h_accumulations/"
      "IFS_forecast_data/{year}/{fname}"),
     ("megacorr.dynu.net", ...
```

**Two things to decide before replacing Oxford outright:**
- **Init times.** Oxford also serves the 06z, 12z and 18z 6 h files, which `run_forecast.py --accumulation 6h` uses. Our bucket has 00z only. Without Oxford, those three would be looked up in megacorr and the ICPAC data portal only. 12z can be added (both products); 06z/18z can only make the 6 h product, since they stop at 144 h.
- **Time of day.** Ours are ready at ~14:00 UTC, once ECMWF has published the whole 0.1° 00z run. Oxford's are ready at ~09:00–11:00 UTC. With Oxford replaced, the day's forecasts start ~4 h later.

`make_patch.sh <url> keep-oxford` builds the other variant, which avoids both: ICPAC's bucket first, Oxford kept second.

## Needed from ICPAC

1. **The bucket name**, and the object layout if it is not Oxford's (`GCS_PATH` in `daily_sewaa.sh` sets it).
2. **A service-account key (.json) with write access to the bucket,** kept on this machine (e.g. `/srv/state/ifs0p1/<key>.json`, mode 600). Point `GOOGLE_APPLICATION_CREDENTIALS` in `/srv/state/ifs0p1/sewaa-daily.env` at it; the key file is never printed or committed.
3. **Public read access** to the objects: `run_forecast.py` downloads with plain `curl`, without credentials.

Then:

```bash
# the days already made (20261021 onwards), then every day by the timer
UPLOAD_ONLY=1 GCS_BUCKET=<bucket> GOOGLE_APPLICATION_CREDENTIALS=<key.json> \
  GCS_PUBLIC_URL=https://storage.googleapis.com/<bucket> OUTDIR=/srv/state/ifs0p1/nc9 \
  bash daily_sewaa.sh 20261021 20261022 ...
bash sewaa-forecasts-pr/make_patch.sh https://storage.googleapis.com/<bucket>   # -> 0001-*.patch
```

To open the PR from a clone of your fork of SEWAA-forecasts:

```bash
git checkout -b icpac-gcs-ifs-source origin/main
git am /path/to/cGAN_tutorial/ifs-0p1-gik/sewaa-forecasts-pr/0001-*.patch
git push -u origin icpac-gcs-ifs-source
gh pr create --repo icpac-igad/SEWAA-forecasts --base main --head <you>:icpac-gcs-ifs-source
```
