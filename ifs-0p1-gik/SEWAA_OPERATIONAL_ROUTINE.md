# The SEWAA cGAN operational routine (Cloud Run), as deployed on 2026-11-22

How ICPAC's operational cGAN rainfall forecasts are made today. That covers the code, the Cloud Build deployment, the Cloud Run jobs and their schedule, the bucket each job mounts, the models, and what the frontend reads. It also says where the files made here from the ECMWF open data (`daily_sewaa.sh`, [RUNBOOK_20261116.md](RUNBOOK_20261116.md)) fit in.

**Sources:**
- `icpac-igad/SEWAA-forecasts`, branch `main` @ **`4fc67ef`** (2026-11-04, PR #18; unchanged since): `cloudbuild.yaml`, `deploy/setup-cloud-scheduler.sh`, `auto_forecasts.py`, `run_forecast.py`, `dataset_config.py`, `forecast.yaml` / `forecast_operational.yaml`, `docker-compose.yml`, `Dockerfile`.
- A read-only inventory of `gs://cgan-cloud-run` with the `coiled-data@sewaa-416306` key (22,413 objects on 2026-11-19; [runs/2026-11-20-cgan-cloud-run-inventory.txt](runs/2026-11-20-cgan-cloud-run-inventory.txt)).
- The comparisons in [runs/2026-11-20-operational-vs-gik-intercomparison.md](runs/2026-11-20-operational-vs-gik-intercomparison.md) and [runs/2026-11-20-verification-10-cases.md](runs/2026-11-20-verification-10-cases.md).

---

## 1. The chain at a glance

```
ECMWF IFS ENS ──► Oxford builds IFS_<date>_<HH>Z.nc (ens. mean + sd, 384×352 frame)
                   rain.physics.ox.ac.uk/ICPAC/operational/{6,24}h_accumulations/IFS_forecast_data/<year>/
                        │  6 h: 00/06/12/18z, ~9 h after init;  24 h: 00z, ~11 h after init
                        ▼
Cloud Scheduler ──(every 30 min)──► Cloud Run Jobs (image cgan-v3, europe-west1, project sewaa-416306)
   cgan-jobs-imerg-6h │ cgan-jobs-imerg-24h │ cgan-jobs-chirps-24h │ cgan-jobs-rfe-24h
                        │  python auto_forecasts.py --dataset <d> --accumulation <a>
                        ▼
   auto_forecasts.py: every init time of the last 2 days that is ≥7.5 h (6 h) / ≥9.5 h (24 h) old
     and not done yet → run_forecast.py --accumulation <a> --date <d> --time <HHMM> --delete_forecasts Y
                        │
                        ▼
   run_forecast.py: 1. IFS file: use it if already in the mounted IFS folder, else download it
                       (IFS_SOURCES: Oxford → megacorr.dynu.net → ICPAC data portal)
                    2. cGAN: forecast_date.py / forecast_date_MW.py, 1000 members
                    3. histograms: forecast2histogram_lowRAM.py (6 h) / forecast2histogram_7d_lowRAM.py (24 h)
                    4. ELR predictions (24 h, from lead 1); 5. delete the raw ensemble
                        │
                        ▼
gs://cgan-cloud-run/interface/<dataset>/counts_*/…, ELR_predictions/…   (mounted read-only by
                        │                                                   the data portal)
                        ▼
frontend: cgan-v3-data-portal (nginx, SEWAA-forecasts interface/), https://cgan.icpac.net/
```

## 2. Code and deployment

| | |
|---|---|
| Repository | https://github.com/icpac-igad/SEWAA-forecasts (fork of `Fenwick-Cooper/SEWAA-forecasts`). `main` @ `4fc67ef`; other branch `boundaries-fix-and-speedup`; no open PRs or issues; no GitHub Actions |
| Build and deploy | **Cloud Build**, `cloudbuild.yaml`. Builds two images into Artifact Registry `${_AR_DEPLOY_REGION}-docker.pkg.dev/${PROJECT_ID}/cloud-run-source-deploy/`: `cgan-v3:${BUILD_ID}` (the jobs) and `cgan-v3-data-portal:${BUILD_ID}` (nginx frontend/portal). Deploys the four jobs and the portal service |
| Region and project | `_AR_DEPLOY_REGION` (default **europe-west1**), project **`sewaa-416306`** |
| Data bucket | `_FORECAST_DATA_BUCKET: cgan-cloud-run` (europe-west1), mounted with Cloud Storage FUSE |
| Container | `Dockerfile`: `CGAN_DATA_MOUNTED=1`, so `run_forecast.py` uses the in-repo paths that the bucket folders are mounted over (`{6,24}h_accumulations/IFS_forecast_data`, `…/cGAN_forecasts`, `interface/data`) instead of `${STORE}` |
| Logging | `CLOUD_LOGGING_ONLY` |
| Other ways to run it | `docker-compose.yml`, with the same folder layout under `${STORE:-./store}`; `start_forecasting.py` polls in one long-running container. Cloud Run uses `auto_forecasts.py` |

## 3. Cloud Run jobs and their schedule

| Job | Command (`--command=python --args=…`) | CPU / memory | Task timeout | Env |
|---|---|---|---|---|
| `cgan-jobs-imerg-6h` | `auto_forecasts.py --dataset imerg --accumulation 6h` | 4 / 16 GiB | 14,400 s (4 h) | `CGAN_DATASET=imerg`, `CGAN_LOCK_BUCKET=cgan-cloud-run` |
| `cgan-jobs-imerg-24h` | `auto_forecasts.py --dataset imerg --accumulation 24h` | 4 / 8 GiB | 4 h | `CGAN_DATASET=imerg`, … |
| `cgan-jobs-chirps-24h` | `auto_forecasts.py --dataset chirps --accumulation 24h` | 4 / 8 GiB | 4 h | `CGAN_DATASET=chirps`, … |
| `cgan-jobs-rfe-24h` | `auto_forecasts.py --dataset rfe --accumulation 24h` | 4 / 8 GiB | 4 h | `CGAN_DATASET=rfe`, … |
| service `cgan-v3-data-portal` | nginx (`configs/nginx.conf`, `40-web-proxy.sh`) | 1 / 512 MiB | — | serves `interface/` and the data |

**Cloud Scheduler** (`deploy/setup-cloud-scheduler.sh`):
- One HTTP trigger per job, `cgan-jobs-<channel>-trigger`, with schedule **`*/30 * * * *`** (every 30 min). It calls the Cloud Run Jobs API `…/jobs/<job>:run` as the service account `${SCHEDULER_SA}`, which has `roles/run.invoker`.
- The script also removes the per-init-time IMERG 6 h jobs of an earlier layout, `cgan-jobs-imerg-6h-{00z,06z,12z,18z}`.

**`auto_forecasts.py`, one execution:**
- It goes back **`days_to_check=2`** days.
- **Run times:** 6 h at `0000 0600 1200 1800`; 24 h at `0000`.
- **When it asks for a run:** only once the run is older than **`IFS_AVAILABLE_AFTER`**, 7 h 30 min (6 h) or 9 h 30 min (24 h). Earlier, every mirror would answer 404.
- For each due run it calls `run_forecast.py`.
- **Locks:** a lock object `gs://cgan-cloud-run/locks/<channel>.lock` (`job_lock.py`) keeps two executions of one channel from overlapping; a held lock is skipped, not failed.
- **No input:** if no source has the IFS file, `run_forecast.py` exits with an error and the next tick tries again. After 2 days the run leaves the window, and its forecast is never made.

## 4. What `run_forecast.py` does for one run

1. **Input.** `download_ifs_data()` looks in the mounted IFS folder first. If `IFS_<date>_<HH>Z.nc` is **already there and opens with xarray** (`is_valid_netcdf`), it is used as it is. Otherwise it is downloaded from `IFS_SOURCES` in order:
   1. **Oxford** `https://rain.physics.ox.ac.uk/ICPAC/operational/{accum}h_accumulations/IFS_forecast_data/{year}/{fname}`;
   2. `http://megacorr.dynu.net/ICPAC/SEWAA_forecasts/{accum}h_accumulations/IFS_forecast_data/{year}/{fname}`;
   3. ICPAC data portal `https://icpac-data-portal-8979869085.europe-west1.run.app/cgan-data/{accum}h_accumulations/{year}/{fname}`. This returns 404 after 20261025; it seems to serve the bucket's pre-2026-10-26 folders.

   The download uses curl with resume, into `<file>.<host>-<pid>.part` and then `os.replace`. A lock prevents duplicate downloads across jobs.
2. **Climatology** (CHIRPS, RFE). `climatology-datasets/<file>` is fetched through the data-portal URL if it is missing.
3. **cGAN inference** with 1000 members (§5). The raw ensemble goes into the mounted `cGAN_forecasts/` folder.
4. **Histograms.** `forecast2histogram_lowRAM.py` (6 h) or `forecast2histogram_7d_lowRAM.py` (24 h) write the counts files the frontend reads. These hold 25 bins on a log scale, 0.042 … 15 mm/h; the bin below 0.042 is not stored.
5. **ELR.** For 24 h, from the lead-1 raw forecast (`ELR_LEAD_IDX = 1`): `interface/<dataset>/ELR_predictions/24h_accumulations/<Ethiopia|Kenya|Rwanda>/…`.
6. **Clean-up** (`--delete_forecasts Y`). The raw ensemble is deleted once the counts and ELR outputs exist. A run whose counts already exist is skipped.

## 5. The models: one per channel

| Channel | Inference script (from the repo root) | Model folder @ checkpoint | Field set (`dataset_config.py`) | Input channels | Windows / leads |
|---|---|---|---|---|---|
| **IMERG 6 h** | `6h_accumulations/cGAN/dsrnngan/forecast_date.py <date> <hour>` (`forecast.yaml`: `ensemble_members: 1000`, `set_seed: False`) | `datasets/imerg/6h/ICPAC-big-ensmeansd` @ **316800** | `6h_default`: 14 fields incl. `cape` | 56 (mean/sd at start and end of the window) | +30/36/42/48 h, 6 h each |
| **IMERG 24 h** | `24h_accumulations/cGAN/dsrnngan/forecast_date.py <lead> <date>`, run 7 times; `CGAN_FIELD_SET=imerg_24h` | `datasets/imerg/24h/logs_1` @ **203776** (day 0), `logs_5` @ **163840** (day 1), `logs_17` @ **115200** (days 2–6) | `imerg_24h`: 13 fields (no `cape`) | 26 | 7 days from +6 h |
| **CHIRPS 24 h** | `24h_accumulations/cGAN/dsrnngan/forecast_date_MW.py datasets/chirps/24h/forecast_operational.yaml <date> --lead k` (`ensemble_members: 1000`); `CGAN_FIELD_SET=run07` | `datasets/chirps/24h/logs_CHIRPS_run07` @ **204800** | `run07`: CHIRPS climatology as the 1st field + 13 IFS fields | 28 | 7 days |
| **RFE2 24 h** | `forecast_date_MW.py datasets/rfe/24h/forecast_operational.yaml <date> --lead k`; `CGAN_FIELD_SET=run11` | `datasets/rfe/24h/logs_RFE2_run13` @ **160768** | `run11`: 13 IFS fields + RFE climatology mean and sd | 28 | 7 days |

- **Shared constants:** `datasets/shared/` (`elev.nc`, `lsm.nc`).
- **Normalisation:** each model's own `FCSTNorm2018.pkl` (`datasets/imerg/6h/`, `datasets/imerg/24h/`, `datasets/chirps/24h/`, `datasets/rfe/24h/`).
- **Inputs:** IMERG 6 h reads the 6 h IFS file. All three 24 h channels read the same 24 h IFS file.
- **The generator** is `dsrnngan` (`models.py`, `blocks.py`, `layers.py`, `noise.py`). The IMERG 6 h code is identical to `jaysnm/ensemble-cgan` Jurre_brishti, vendored here in `vendor/ensemble_cgan/`.

## 6. Bucket mounts per job (`cloudbuild.yaml`, `--add-volume … type=cloud-storage, bucket=cgan-cloud-run, only-dir=…`)

| Job | `gs://cgan-cloud-run/…` | Mounted at |
|---|---|---|
| imerg-6h | `forecasts/IFS_6h_forecast_data` | `/opt/cgan/6h_accumulations/IFS_forecast_data` |
| | `forecasts/imerg/6h/cGAN_forecasts` | `/opt/cgan/6h_accumulations/cGAN_forecasts` |
| | `interface/imerg` | `/opt/cgan/interface/data` |
| imerg-24h | `forecasts/IFS_24h_forecast_data` | `/opt/cgan/24h_accumulations/IFS_forecast_data` |
| | `forecasts/imerg/24h/cGAN_forecasts` | `/opt/cgan/24h_accumulations/cGAN_forecasts` |
| | `interface/imerg` | `/opt/cgan/interface/data` |
| chirps-24h | `forecasts/IFS_24h_forecast_data` (shared) | `/opt/cgan/24h_accumulations/IFS_forecast_data` |
| | `forecasts/chirps/24h/cGAN_forecasts` | `/opt/cgan/24h_accumulations/cGAN_forecasts` |
| | `interface/chirps` | `/opt/cgan/interface/data` |
| rfe-24h | `forecasts/IFS_24h_forecast_data` (shared) | `/opt/cgan/24h_accumulations/IFS_forecast_data` |
| | `forecasts/rfe/24h/cGAN_forecasts` | `/opt/cgan/24h_accumulations/cGAN_forecasts` |
| | `interface/rfe` | `/opt/cgan/interface/data` |
| data portal (service) | `interface/imerg`, `interface/rfe`, `interface/chirps` (read-only, implicit dirs) | `/opt/interface/counts`, `/opt/interface/rfe-counts`, `/opt/interface/chirps-counts` |

The bucket's layout:

```
gs://cgan-cloud-run/                                   (project sewaa-416306, europe-west1)
├── forecasts/
│   ├── IFS_6h_forecast_data/IFS_<YYYYMMDD>_<HH>Z.nc    input, 00/06/12/18z, ~49 MB; 2,525 files since 20250101
│   ├── IFS_24h_forecast_data/IFS_<YYYYMMDD>_00Z.nc     input, 00z, ~302 MB; 537 files since 20250101
│   ├── imerg/6h/cGAN_forecasts/GAN_<date>_<HH>Z.nc     raw 1000-member output, deleted after the counts
│   ├── imerg/24h/cGAN_forecasts/GAN_<date>_00Z_v<0..6>.nc
│   ├── chirps/24h/cGAN_forecasts/…    rfe/24h/cGAN_forecasts/…
│   └── imerg/{6h,24h}/IFS_forecast_data/               old input folder (20261013–1026), not used
├── interface/                                          frontend data
│   ├── imerg/counts_6h/<year>/counts_<date>_<HH>_<30|36|42|48>h.nc
│   ├── imerg/counts_24h/<year>/counts_<date>_00_<6|30|…|150>h.nc
│   ├── imerg/ELR_predictions/24h_accumulations/<country>/…     imerg/staticELR_climate/…
│   ├── chirps/{counts_24h,ELR_predictions}/…   rfe/{counts_24h,ELR_predictions}/…
│   └── <dataset>/counts_*/available_dates.json         the frontend's date index
├── climatology-datasets/                               e.g. RFE_climatology_meansd_doy.nc
├── locks/<channel>.lock                                job locks
└── 6h_IFS_forecasts/, 24h_IFS_forecasts/               inputs before the 2026-10-26 layout (to 20261025)
```

## 7. Gaps observed, 20261020 – 20261122

| Run | What happened | Frontend |
|---|---|---|
| 20261103 12z, 6 h | Oxford 404, no input in the bucket | **no forecast** |
| 20261116 12z and 18z, 6 h | Oxford 404, no input | **no forecast** |
| 20261106 00z, 24 h | Oxford 404; the input in the bucket was not kept | forecast present |
| **20261121 06z onward** | **Oxford has published nothing since 20261121 00z** (404 at 03:22 UTC on 2026-11-22 for 21 06z, 12z, 18z and 22 00z). The last operational inputs are 20261121 00z: 6 h at 08:01, 24 h at 10:30 | no 6 h forecast since 20261121 00z |

All three mirrors return 404 for these files (checked 2026-11-22: Oxford, megacorr.dynu.net, the ICPAC data portal). So the fallback chain gives no protection when Oxford misses a run. The 20261106 24 h input is missing from all of them today, yet its frontend product exists, so it must have been available somewhere at the time.

## 8. Where the open-data files fit

`daily_sewaa.sh` makes the same two files from the ECMWF open data ([README.md](README.md) §11, [RUNBOOK_20261116.md](RUNBOOK_20261116.md)). It uploads them to `gs://sewaa-cgan-input-0p1-open-data/{6,24}h_accumulations/IFS_forecast_data/<year>/`, in Oxford's layout. The 6 h file is ready ~10.5 h after init, the 24 h file ~12.3 h. Measured against the operational files:
- **Inputs:** 145 pairs agree within ~2% of each field's spread.
- **Forecasts:** SEWAA's own cGAN gives the same forecasts from both, with ensemble-mean correlation ≥ 0.9993 at all four run times, and the same agreement with the frontend product.

There are two ways in, and neither is active yet:

| | How | Status |
|---|---|---|
| **Backup copy** (`oper_fill.py`, `daily_sewaa.sh OPER_FILL=1`) | Server-side copy into `gs://cgan-cloud-run/forecasts/IFS_{6,24}h_forecast_data/` **only into an empty slot** (`if_generation_match=0`); step 1 above then uses it. No code change | Code ready. Writing to `cgan-cloud-run` needs the operators' agreement, and this session's permission rules blocked it |
| **New source** (`sewaa-forecasts-pr/`) | One more `IFS_SOURCES` entry, `https://storage.googleapis.com/sewaa-cgan-input-0p1-open-data/…`, first or after Oxford | Patch built against `4fc67ef`. Needs public read on that bucket (`allUsers` → `roles/storage.objectViewer`) |

Either one would have given forecasts for every gap in §7. During the current Oxford outage, the inputs for 20261119 00z onward are in our bucket (made on 2026-11-22). The jobs look back only 2 days, so a run filled after that would need `auto_forecasts.py --start_date`.

---

## 9. Team note: the open-data backup feed, live since 2026-11-23

**In one paragraph.** Since 2026-11-23, a VM on the **European Weather Cloud (EWC)**, ECMWF's cloud (`jupyterhub-gateway2`, user `ubuntu`) makes SEWAA's IFS input files from the free ECMWF open data. Every hour it puts any file SEWAA does not already have straight into SEWAA's operational bucket, `gs://cgan-cloud-run/forecasts/IFS_{6,24}h_forecast_data/`. No SEWAA code is changed. The Cloud Run jobs already use any `IFS_<date>_<HH>Z.nc` they find in that folder, and download from Oxford only if it is missing. So **the first file to arrive is the one used.** Normally that is Oxford's (~9 h after init for 6 h, ~11 h for 24 h, against ~10.5 h and ~12.3 h for ours), and ours is not made. When Oxford misses a run, as during its outage from 20261121 06z, ours fills the slot, and the next 30-minute job tick makes the forecast. Ours is never written over Oxford's file. Our files give the same cGAN forecast as Oxford's: ensemble-mean correlation ≥ 0.9993 at all four run times ([verification](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/runs/2026-11-20-verification-10-cases.md), [intercomparison](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/runs/2026-11-20-operational-vs-gik-intercomparison.md)).

**How it works, in five points:**
1. **Schedule.** The systemd timer [`systemd/sewaa-daily.timer`](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/systemd/sewaa-daily.timer) fires every hour at :15 UTC and starts [`systemd/sewaa-daily.service`](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/systemd/sewaa-daily.service). Both are installed in `/etc/systemd/system/` and enabled, so the service runs without anyone logged in and catches up after a reboot. Its settings are in `/srv/state/ifs0p1/sewaa-daily.env` (mode 600): `GCS_BUCKET=cgan-cloud-run`, `GCS_PATH=forecasts/IFS_{accum}h_forecast_data`, `GCS_IF_ABSENT=1`, and the key `~/sewaa-coiled-data.json`.
2. **Driver.** [`daily_sewaa.sh`](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/daily_sewaa.sh), run with no arguments, goes through the runs of the last 48 h: 6 h at 00z, 06z, 12z and 18z, and 24 h at 00z.
   - **Already in `cgan-cloud-run`** (normally Oxford's): skipped.
   - **ECMWF's step not yet published** (+54 h for 6 h, +174 h for 24 h): left for the next firing.
   - **Otherwise:** it calls [`run_local.sh`](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/run_local.sh) for that product.
   - A lock (`flock`) keeps firings from overlapping.
3. **Making the file** ([`run_local.sh`](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/run_local.sh), 2–4 min for 6 h, ~12 min for 24 h):
   - [`step1_build_virtual.py`](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/step1_build_virtual.py) `--max-step`: a virtual Icechunk store from the GRIB `.index` files;
   - [`step4_realize.py`](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/step4_realize.py) with [`cgan_dag.py`](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/cgan_dag.py): one HTTP range read of each message's East Africa prefix, 14 fields × 51 members, decoded with libaec;
   - [`step5_check.py`](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/step5_check.py): bit-exact against whole messages, and sanity checks;
   - [`step6_sewaa_netcdf.py`](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/step6_sewaa_netcdf.py): ensemble mean and sample sd on the native 0.1° grid, then the 384 × 352 frame. It also writes the attributes: ECMWF open data acknowledgement (CC BY 4.0), `institution` ICPAC, `project` SEWAA, ACRIFI, and the method;
   - [`step7_infer.py`](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/step7_infer.py) `--dry-run`: checks the network inputs.

   The settings are all in [`config.py`](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/config.py).
4. **The race, settled by GCS.** [`upload_files.py`](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/upload_files.py) `--if-absent` uploads create-only (`if_generation_match=0`) and tags the object `source=ecmwf-open-data-gik`, `code=cGAN_tutorial@<commit>`. If Oxford's file arrives first, even while ours is being made, our upload is refused (`PRESENT`) and Oxford's stays. This was tested on 20261120 06z: same generation, size and MD5. If ours arrives first, SEWAA's `run_forecast.py` finds a valid file and does not download Oxford's. Either way SEWAA gets one file per slot, from whichever source was ready first.
5. **Checking, and telling the files apart.**
   - **Timer:** `systemctl list-timers sewaa-daily.timer`.
   - **Firings:** `journalctl -u sewaa-daily` and `/srv/state/ifs0p1/daily-sewaa.log`.
   - **Telling them apart:** ours has the object metadata `source=ecmwf-open-data-gik` and the NetCDF attribute `cgan_product`; Oxford's has neither.
   - **Day-to-day operation:** [RUNBOOK_20261116.md](https://github.com/icpac-igad/cGAN_tutorial/blob/main/ifs-0p1-gik/RUNBOOK_20261116.md).
   - **Back to Oxford only:** `sudo systemctl disable --now sewaa-daily.timer`.
   - **Copies made before 2026-11-23** are in `gs://sewaa-cgan-input-0p1-open-data`, kept and no longer updated.

## 10. Which mirror: GCS first, AWS only as an early attempt (2026-11-23, revised 2026-12-01)

> **Revised 2026-12-01: GCS is now the source, and AWS only an early attempt.** The AWS-first set-up below (2026-11-23) never once made a file earlier than GCS would have. The early stores read from AWS 10 times from 23 Nov to 1 Dec: 6 failed their read-back and the other 4 succeeded only after GCS had the step anyway. Just when a run comes out, AWS answers **`SlowDown: Please reduce your request rate`** to nearly every read. The early store's `s3://` references have no fallback, and the readiness check kept choosing AWS even after GCS had everything. So 20261130 12z failed five firings in a row (22:15–02:15) and was made at 03:17, and 20261201 00z 6h failed at 10:15 and 11:15. Now:
> - **The readiness check asks GCS first.** When GCS has the step, the whole run reads GCS (`gs://` references, `ECMWF_SOURCE=gcs`) and never touches AWS.
> - **AWS is used only while GCS does not have the step yet.** If that early attempt fails, it is logged as `early attempt from AWS failed (throttled?); next firing, from GCS once it has the step`, not as a failure.
> - **Every GCS read bypasses GCS's edge cache** (`?nocache=<process start>`; the readiness check, step1, `cgan_dag`). GCS serves these public objects with `Cache-Control: public, max-age=3600`. On 20261201, ECMWF **republished all 00z `oper` (control) files at 11:17–11:19**. For up to an hour after, the cache handed out the old 09:34 `.index` next to the new `.grib2` (`q10 m0 s0: Failed to read GRIB message`). With the bypass, the same run passed 8/8 at 11:37 and was uploaded at 11:39.
>
> **In practice, files are made by the first firing after GCS has the step:** 00z 6h at 11:15, 00z 24h at 12:15 or 13:15, 06z at 16:15, 12z at 23:15, 18z at 04:15. That is the GCS column of the timing table below.


**Why.** On 20261123 the 00z 6h file was made at 11:15, not 10:15. ECMWF had published +54 h on AWS (`s3://ecmwf-forecasts`) by 09:44, but the copy on GCS (`gs://ecmwf-open-data`) was only complete at 10:35. At that point the pipeline checked and read the `.index` files only on GCS. Measured with [`runs/ifs_mirror_lag.sh`](runs/ifs_mirror_lag.sh), GCS is behind AWS on **every** run, not only that day. The table gives the time each mirror had all eight files (`.index` and `.grib2` of enfo/oper, pl/sfc) of the last step needed, for 20261119–20261123:

| Run (last step) | AWS complete | GCS complete | GCS behind by |
|---|---|---|---|
| 00z 6h (+54 h) | 09:43–09:45 | 10:25–10:36 | 41–51 min |
| 00z 24h (+174 h) | 09:53–09:54 | 11:51–12:04 | 118–131 min |
| 06z 6h (+54 h) | 15:07–15:09 | 15:40–15:50 | 33–41 min |
| 12z 6h (+54 h) | 21:44–21:45 | 22:22–22:36 | 38–51 min |
| 18z 6h (+54 h) | 03:08–03:09 | 03:46–04:01 | 38–51 min |

AWS times vary by only a minute or two from day to day, and GCS follows 35–50 min later (about 2 h for +174 h).

**The switch, `ECMWF_SOURCE`** (in `daily_sewaa.sh`, exported to every step; set it in `/srv/state/ifs0p1/sewaa-daily.env` to override):

| Value | Readiness check | `.index` and data reads |
|---|---|---|
| `auto` (default) | ready if all eight files are on GCS, **or else** on AWS (early attempt) | GCS only when GCS has the step; otherwise AWS first, GCS on any AWS failure |
| `gcs` | GCS only (the behaviour before 2026-11-23) | GCS only |
| `aws` | AWS only | AWS only |

AWS throttling is the reason `auto` keeps GCS behind it. When AWS refuses or is slow, every request falls through to GCS: the readiness check, the `.index` reads (`step1_build_virtual.get_ecmwf`, `cgan_dag._http`) and the byte-range reads. Each firing starts again from AWS, so a throttled hour does not stick. If AWS throttles and GCS does not have the step yet, the run is not made in that firing; the next firing (one hour later) tries again. That is no later than GCS-only would have been. The log says which mirror the readiness check used (`+54 h published on ecmwf-forecasts.s3...` or `...storage.googleapis.com...`). Tested on 2026-11-23:
- for 20261123 00z +174 h, which AWS had and GCS did not, `auto` and `aws` found it and read it, and `gcs` did not;
- with AWS made unreachable, `auto` fell back to GCS in 8 s.

**How the hourly firing moves from 00z to 06z, 12z and 18z.** There is no switch-over and no threshold. Each firing works from the UTC clock:
1. It lists every run time of the last 48 h, from (now − 48 h) to now, each rounded down to a multiple of 6 h. That makes 9 runs, oldest first. At 11:15 UTC on 2026-11-23, for example, they are 20261121 12z to 20261123 06z.
2. For each run and product (6h at every run, and 24h at 00z):
   - **Already in `cgan-cloud-run`:** skipped, which is one size lookup.
   - **Last step needed (+54 h or +174 h) not on a mirror yet:** "not published yet; next firing", which is eight HEAD requests.
   - **Otherwise:** made and uploaded.

So a run is made by the first firing after its last step is published, and stays on the list for 48 h in case a firing fails. With the timer at :15 and `auto`, the files are made as follows:

| Run | AWS complete (= run + …) | Made by the firing at (`auto`) | With GCS only |
|---|---|---|---|
| 00z 6h | 09:44 (+9 h 44) | 10:15 | 11:15 |
| 00z 24h | 09:54 (+9 h 54) | 10:15 | 12:15 or 13:15 |
| 06z 6h | 15:08 (+9 h 08) | 15:15 | 16:15 |
| 12z 6h | 21:45 (+9 h 45) | 22:15 | 23:15 |
| 18z 6h | 03:08 (+9 h 08) | 03:15 | 04:15 |

**A minimum age before a run is tried (proposed, not set).** A rule such as "only try runs at least N hours old" would only save the eight HEAD requests that each young run costs per firing, and it would delay every file by however much N is past the publication time:
- **N = 12 h** would make each 6h file at run + 12 h 15. That is 00z at 12:15 instead of 10:15, and about 2–3 h later on every run.
- **N = 9 h** is the earliest anything is ever complete (+9 h 08), so it would cost nothing in timing and only quieten the log.

If wanted, add it as `MIN_AGE_H` (default 9) in the AUTO loop of `daily_sewaa.sh`.

**AWS throttling, seen and handled (2026-11-27/28).**
- **What failed.** On 20261127 at 11:15, the 00z 24h run failed. The readiness check had found +174 h on AWS, but the early virtual store pointed its references at `gs://ecmwf-open-data`, and GCS did not have those files yet. So step1's read-back through Icechunk failed (6/8 chunks). Oxford's file arrived at 12:00, so no slot stayed empty.
- **The throttling.** On 2026-11-28, 24 of 76 quick `.index` GETs to AWS got **503 Service Unavailable**. While GCS does not have the object yet (404), the old fallback took GCS's 404 as final.
- **What changed:**
  - **The early store points at the mirror the readiness check used.** `daily_sewaa.sh` sets `REFS_ON=aws` or `gcs`, and `run_local.sh` passes it to `step1_build_virtual.py --refs-on`, so the references are `s3://ecmwf-forecasts/...` while only AWS has the step. The public store (§11) keeps `gs://`.
  - **The readers give up only when every mirror says 404 in the same round** (`step1_build_virtual.get_ecmwf`, `cgan_dag._http`). A 503, 429 or timeout means back off and go round again, for 8 rounds and up to ~2 min.
  - **step1's read-back through Icechunk retries** throttled reads (6 tries with backoff), as step4's `read_virtual` already did.

  Tested on 20261128 00z (+54 h on AWS, not yet on GCS) while a backfill was loading AWS at the same time: the early store was built with `s3://` references and passed read-back 8/8. The `.index` reads took 112 s under that load.

## 11. The public virtual store on source.coop, updated by every firing (2026-11-28)

The virtual Icechunk store of the ECMWF IFS ENS 0.1° open data is public at:
- `s3://e4drr-project/forecasts/ecmwf-ifs-0p1-icechunk-vd`
- endpoint `https://data.source.coop`, read anonymously (`stores.open_virtual("sourcecoop:forecasts/ecmwf-ifs-0p1-icechunk-vd")`).

It holds references only: every GRIB message of all 51 members, all steps and all fields, pointing at `gs://ecmwf-open-data`, about 13 MB per run. It is what the realization steps and outside users read. It had not been updated since 20261026 00z, because the hourly routine builds only throwaway early stores, truncated at +54 h or +174 h and deleted after upload.

**Now, at the end of every firing,** `daily_sewaa.sh` calls [`vd_append_publish.sh`](vd_append_publish.sh) with the runs of the last 48 h (`VD_PUBLISH=1`, the default):
1. **Already in the store** (its step1 commit is in the history): skipped.
2. **Not yet published in full on GCS** (00z/12z to +360 h, 06z/18z to +144 h; GCS because the references point there): left for a later firing.
3. **Otherwise:** `step1_build_virtual.py` appends the run, with no `--max-step`, to the full local store `/srv/state/ifs0p1/icechunk/ecmwf-ifs-0p1-icechunk-vd`, and checks 8 chunks by reading them back.
4. **If any run was added,** `publish_local_to_source_coop.py` mirrors the store to source.coop. It uploads only objects not there yet, and the `repo` pointer last, so a reader never sees a pointer to missing objects. It uses the cached `source-coop login`, refreshed by `source-coop creds`.

It runs inside the firing's lock, because the local store is not safe for concurrent commits. Each full run becomes public within about an hour of GCS completing it: 00z and 12z about 10–13 h after the run time, 06z and 18z about 9–10 h after.

**The switch-over on 2026-11-28.** The local store (20261020 06z – 20261115 18z, 108 commits) and the old public one (20261020 06z – 20261026 00z, 19 commits) were separate histories. The local one is a superset, so it became the public one:
- 20261116 00z onward were appended;
- the store was mirrored (9,792 objects, 2.09 GB in 176 s), with the `repo` pointer last. The public store now holds 20261020 06z – 20261127 18z, read back anonymously;
- the old public `repo` pointer is kept in `/srv/state/ifs0p1/work/sc-vd-backup/repo-20261128`. Re-uploading it restores the old view; the old objects were not deleted.

**What to check:**
- the log lines `################ virtual store (source.coop)`, `vd: appending …`, `read-back: 8/8`, `MIRROR COMPLETE`;
- `!!!! vd: mirror to source.coop failed (source-coop login expired?)`. If you see it, run `source-coop login` once, interactively, as `ubuntu`. The next firing mirrors everything not yet uploaded.
- `VD_PUBLISH=0` in `/srv/state/ifs0p1/sewaa-daily.env` switches the whole thing off.

## 12. Since 2026-12-09: the compact scripts run the hourly feed, without the Oxford check

On 2026-12-09 at 07:45 UTC, the hourly timer on the EWC VM was switched from this folder's pipeline to the compact one:
- `sewaa-daily.timer` (`daily_sewaa.sh`) was disabled;
- `sewaa-hourly.timer` ([`compact/sewaa_hourly.sh`](compact/sewaa_hourly.sh) → [`compact/sewaa_ifs.py`](compact/sewaa_ifs.py)) was enabled, at :15 every hour.

What changed for SEWAA:

| | Until 2026-12-09 (`daily_sewaa.sh`) | Since (`compact/`) |
|---|---|---|
| Oxford's file | looked for first; if present, nothing was made (`already in gs://cgan-cloud-run; skipped`) | **not looked for**: every file is made as soon as ECMWF has published what it needs, and uploaded create-only |
| Upload | create-only into `gs://cgan-cloud-run/forecasts/IFS_{6,24}h_forecast_data/`; Oxford's never replaced | the same (`UPLOADED`, or `PRESENT` when Oxford's is there and is kept); the result is remembered per file (`<file>.upload`) so nothing is made twice |
| Source | Google Cloud first, AWS as an early attempt | `ECMWF_BUCKET=auto`: AWS first; if AWS throttles and Google Cloud has the run, a new store on Google Cloud in the same call |
| Stores | a throwaway early virtual store and a realized store per file | a new virtual store per file (every parameter and level, grib-index-kerchunk layout, three checks) and a realized store, both removed after |
| Files | identical: checked on 2026-12-07 for all five files of the day (`compact/VALIDATION.md`) | |
| Public store on source.coop | `vd_append_publish.sh` at the end of every firing | the same script, called by the new driver (`VD_PUBLISH=1`) |

**Settings:** `/srv/state/sewaa-ifs/sewaa-hourly.env`. **Output and log:** `/srv/state/sewaa-ifs/nc/`, `/srv/state/sewaa-ifs/sewaa-hourly.log`.

**Going back:**
```bash
sudo systemctl disable --now sewaa-hourly.timer && sudo systemctl enable --now sewaa-daily.timer
```

**Test before the switch,** on 20261208 12z 6h against the real bucket, at 07:38 UTC on 2026-12-09:
1. AWS refused the `.index` reads (`503`), so the script switched to a new store on Google Cloud.
2. All checks passed, and the file was made.
3. The upload got `PRESENT`: Oxford's file (created 12-08 21:31) was untouched.
4. A second call printed `DONE`.

AWS refused this VM even outside release hours, so with `auto` each file pays about 2–3 minutes for the AWS attempt before the switch.

(The links work once `main` is pushed to icpac-igad/cGAN_tutorial.)
