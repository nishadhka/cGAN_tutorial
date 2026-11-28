# Running the open-data IFS feed and the public virtual store on Google Cloud: a VM, or an hourly Cloud Run job (2026-11-28)

The hourly feed (`daily_sewaa.sh` + systemd timer, [SEWAA_OPERATIONAL_ROUTINE.md](SEWAA_OPERATIONAL_ROUTINE.md) §9–10) runs today on an EWC VM with 8 vCPU, 31 GB RAM and a 100 GB disk. That is far more than it needs. Each firing does two things:
1. **The SEWAA input files:** it makes any `IFS_<date>_<HH>Z.nc` that `gs://cgan-cloud-run` does not have yet (6h at every run, 24h at 00z) and uploads it create-only.
2. **The public virtual Icechunk store** of the ECMWF IFS ENS 0.1° open data, on **source.coop** (`s3://e4drr-project/forecasts/ecmwf-ifs-0p1-icechunk-vd`, [SEWAA_OPERATIONAL_ROUTINE.md](SEWAA_OPERATIONAL_ROUTINE.md) §11): every run ECMWF has published in full is appended and mirrored there. Unlike the input files, which are only needed when Oxford misses a run, **this happens for every run, every day.**

This note gives what the job measurably needs, and two ways to run it on Google Cloud, with set-up and cost for each:

- **A. A small VM** with the same systemd timer: about **$54/month**. Both parts run as they do on EWC.
- **B. A Cloud Run job** started every hour by Cloud Scheduler, like SEWAA's own `cgan-jobs-*`: about **$2.2–4.7/month**. The input files work unchanged. The virtual store needs a direct-append mode and unattended source.coop credentials first (§3).


## 1. What the job needs (measured)

On 2026-11-28, both products for 20261127 00z were made with `run_local.sh` (the same code the timer runs, no upload), pinned with `taskset` to 2, 4 and 8 cores. Peak memory is the summed RSS of the whole process tree, sampled every second ([runs/measure_resources.sh](runs/measure_resources.sh); raw results in [runs/2026-11-28-resource-measurements.txt](runs/2026-11-28-resource-measurements.txt)).

| Run | Cores | Wall time | Peak RAM | Data read from AWS/GCS | Local disk while running | Check |
|---|---|---|---|---|---|---|
| 6h (+30…54 h) | 2 | 113 s | 1.35 GB | 4.8 GB | 0.45 GB | PASS |
| 24h (+6…174 h) | 2 | 604 s | 4.54 GB | 29.1 GB | 2.8 GB | PASS |
| 24h | 4 | 440 s | 4.63 GB | 29.1 GB | 2.8 GB | PASS |
| 24h | 8 | 398 s | 5.44 GB | 29.1 GB | 2.8 GB | PASS |

Per stage, 24h on 2 cores: step1 (virtual store) 21 s, step4 (range reads + decode) 486 s, step5 (checks) 29 s, step6 (NetCDF) 58 s, step7 (dry run) 9 s.

A firing with nothing to make (every slot already has Oxford's file, or ECMWF has not published yet) takes about 6 s of wall time and 3.5 s of CPU. It only does size lookups in `cgan-cloud-run` and HEAD requests to the mirrors.

**What this shows:**
- **The job is network-bound.** Going from 2 to 8 cores only cuts the 24h run from 10 to 6.6 min; step4's range reads dominate.
- **RAM peaks at ~4.5–5.5 GB** in the 24h run (51 members × 29 lead times held for the mean and SD). The 6h runs need under 1.5 GB.
- **Local disk** is the Icechunk store (2.5 GB for 24h). It is deleted after upload, so the job keeps no state between firings; whether a file is still needed is decided by looking in `cgan-cloud-run`.
- **About 48 GB/day is read** when all five files are made (4 × 4.8 + 29 GB). This is ingress, which Google does not charge for, from ECMWF's public buckets (anonymous; AWS Open Data and Google public datasets).
- **Work per day:** about 18 min on 2 cores when Oxford is down and all five files are made. When Oxford delivers, nothing is made and each firing is a ~6 s check.

**The virtual store part** was measured on 2026-11-28 by appending 20261127 00z in full (85 steps to +360 h, 742,478 references from 340 `.index` files) to a scratch store:

| Step | Wall time | Peak RAM | Added to the store | Uploaded to source.coop |
|---|---|---|---|---|
| append one 00z/12z run (+360 h) | 44 s (`.index` 22 s, commit 6 s, read-back of 8 chunks 15 s) | 0.69 GB | ~13–17 MB | the same ~13–17 MB |
| append one 06z/18z run (+144 h) | ~35–45 s (from the backfill log) | < 0.7 GB | ~8 MB | ~8 MB |

That is **4 appends a day, ~3 min in all**, regardless of Oxford. The full local store holds every run since 20261020 06z: 1.5 GB on 2026-11-28, growing by about **50 MB a day (~1.5 GB a month)**. Its `.index` reads go to GCS, because a run is only appended once GCS has it in full; that keeps AWS's request budget for the time-critical input files.

## 2. Option A: a small VM with the systemd timer

### What it needs

| Resource | Minimum | Why |
|---|---|---|
| Machine | **e2-standard-2** (2 vCPU, 8 GB) | 24h in 10 min; 4.5–5.5 GB peak plus OS. The 4 GB e2-medium is **below** the measured peak |
| Disk | **50 GB** balanced PD | OS ~10 GB, Python env 0.5 GB, one 24h store 2.5 GB, NetCDFs kept `NC_KEEP_DAYS` (30 days ≈ 14 GB; 7 days ≈ 3.5 GB), and the **full virtual store** (1.5 GB now, +1.5 GB a month: ~20 GB after a year) |
| Region | **europe-west1** (Belgium) | where `gs://cgan-cloud-run` is (uploads in-region, free); close to AWS eu-central-1 (Frankfurt) |
| OS | Ubuntu 22.04/24.04 LTS | |
| Identity | a service account with **Storage Object Creator + Storage Object Viewer** on `cgan-cloud-run` | Creator cannot overwrite or delete, which backs up the create-only upload |
| source.coop | the `source-coop` CLI, logged in once as the service user | the mirror of the virtual store uses its cached login (`source-coop creds` refreshes it) |

### Set-up
1. Clone `icpac-igad/cGAN_tutorial`, create the venv from `ifs-0p1-gik/requirements.txt` (Python 3.12), and copy the CONSTANTS folder used by the step7 dry run (1.1 MB).
2. Put a key for the service account at a path readable only by the user, and create `/srv/state/ifs0p1/sewaa-daily.env` as on EWC:
   ```
   GCS_BUCKET=cgan-cloud-run
   GCS_PATH=forecasts/IFS_{accum}h_forecast_data
   GCS_IF_ABSENT=1
   GOOGLE_APPLICATION_CREDENTIALS=<key path>
   ```
3. Copy the full local virtual store from EWC (`/srv/state/ifs0p1/icechunk/ecmwf-ifs-0p1-icechunk-vd`, 1.5 GB) to the same place. Or copy the public store down from source.coop; it is the same store.
4. Install the `source-coop` CLI and run `source-coop login` once, interactively, as the service user.
5. Install and enable `systemd/sewaa-daily.service` and `systemd/sewaa-daily.timer`, fixing the paths.

### Cost (list prices, us-central1; europe-west1 is a few per cent higher)

| | ~$/hour | ~$/month (730 h) |
|---|---|---|
| e2-standard-2, on demand | 0.067 | **~$49** |
| 50 GB balanced disk | | ~$5 |
| **Total, on demand** | | **~$54** |
| with a 1-year committed-use discount (~37 % off the machine) | | ~$36 |
| e2-standard-2 Spot (can be stopped at any time; needs an automatic restart) | ~0.02–0.03 | ~$18–25 |

E2 machines get no sustained-use discount. The VM costs the same whether Oxford is delivering or not, although on most days it makes nothing.

## 3. Option B: a Cloud Run job, started hourly by Cloud Scheduler

This is the way SEWAA already runs its own forecasts (`cgan-jobs-*`, Cloud Scheduler every 30 min, [SEWAA_OPERATIONAL_ROUTINE.md](SEWAA_OPERATIONAL_ROUTINE.md) §3). It is billed per second of execution, so the 23 empty firings a day cost a few seconds each, and there is no machine to maintain.

```
Cloud Scheduler "15 * * * *" (UTC)
      │  HTTP POST  …/jobs/sewaa-ifs-open-data:run   (OAuth, scheduler service account)
      ▼
Cloud Run job sewaa-ifs-open-data (europe-west1, 1 task, 4 vCPU, 12 GiB, timeout 1 h, 0 retries)
      │  daily_sewaa.sh (AUTO): runs of the last 48 h
      │   ├─ already in cgan-cloud-run → skip
      │   ├─ not on AWS/GCS yet        → next firing
      │   └─ else run_local.sh → /tmp (in-memory) → upload create-only
      │  vd_append_publish.sh: runs published in full on GCS, not yet in the store
      │   └─ step1 append, straight into the store on source.coop (no local copy)
      ▼
gs://cgan-cloud-run/forecasts/IFS_{6,24}h_forecast_data/   (read by SEWAA's cgan-jobs-*)
s3://e4drr-project/forecasts/ecmwf-ifs-0p1-icechunk-vd     (https://data.source.coop, public)
```

### Sizing the task
On Cloud Run, the local disk (`/tmp`) is **in memory**, so the store and NetCDFs count against the task's memory: 4.6 GB process peak + 2.5 GB store + 0.3 GB NetCDF + overhead ≈ 8 GiB, too tight for an 8 GiB task. **Use 12 GiB.** Cloud Run needs at least 4 vCPU for more than 8 GiB, so the task is **4 vCPU / 12 GiB**. That gives the measured 4-core time, 440 s for the 24h file.

### What changes compared with the VM
The scripts run unchanged. Only the image and the settings are new:

| On the VM | In the Cloud Run job |
|---|---|
| systemd timer at :15 | Cloud Scheduler `15 * * * *`, time zone UTC |
| `flock` against overlapping firings | kept (harmless). A 24h run takes ~8 min, far below the 1 h period |
| key file in `sewaa-daily.env` | the same key from **Secret Manager**, mounted as a file. Then `GOOGLE_APPLICATION_CREDENTIALS` needs no code change |
| `/srv/state/ifs0p1/...` | `OUTDIR=/tmp/nc`, `IFS0P1_LOCAL_ROOT=/tmp/icechunk`, `TIMING=/tmp/timing.tsv`, `NC_KEEP_DAYS=0` |
| log file `daily-sewaa.log` | stdout → Cloud Logging (`gcloud logging read 'resource.labels.job_name="sewaa-ifs-open-data"'`) |
| commit stamp from the git checkout | `.git` and `git` included in the image, so `code=cGAN_tutorial@<commit>` still works |
| **virtual store:** append to the full local store, then mirror it to source.coop | **no local state survives an execution**, so append **straight into the source.coop store**. `step1_build_virtual.py --store s3://e4drr-project/forecasts/ecmwf-ifs-0p1-icechunk-vd` with `AWS_ENDPOINT_URL=https://data.source.coop` already works. `vd_append_publish.sh` needs a direct mode (`VD_DIRECT=1`): read the "already in the store" list from the source.coop store and skip the mirror. That is about half a day, **not written yet**. Icechunk on object storage also makes overlapping commits safe |
| **source.coop login:** interactive `source-coop login`, refreshed from a file cache | needs **credentials that work unattended**: a long-lived Source Cooperative API key (access key and secret) for the `e4drr-project` account, kept in Secret Manager. The OIDC login cannot be done inside a job, and its refreshed token cannot be written back to a read-only secret. **To be confirmed with Source Cooperative** |

Until those two points are done, run the job with `VD_PUBLISH=0`, and keep the virtual store on a machine with a disk: the EWC VM, or option A.

### Image (sketch, to be tested before switching over)

`ifs-0p1-gik/Dockerfile`, built from the repository root so `.git` is in the context:

```dockerfile
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl git util-linux \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY ifs-0p1-gik/requirements.txt ifs-0p1-gik/requirements.txt
RUN pip install --no-cache-dir -r ifs-0p1-gik/requirements.txt
COPY .git .git
COPY ifs-0p1-gik ifs-0p1-gik
COPY tensorflow-dev-test/cgan_compact_20260202/CONSTANTS tensorflow-dev-test/cgan_compact_20260202/CONSTANTS
ENV PY=/usr/local/bin/python OUTDIR=/tmp/nc IFS0P1_LOCAL_ROOT=/tmp/icechunk \
    TIMING=/tmp/timing.tsv NC_KEEP_DAYS=0 HOME=/tmp
WORKDIR /app/ifs-0p1-gik
ENTRYPOINT ["bash", "daily_sewaa.sh"]
```

The image is about 1 GB: the scientific Python stack and `imagecodecs`, which carries libaec. TensorFlow is not needed, because the step7 dry run only checks the inputs.

### Deploy (project `sewaa-416306`, region `europe-west1`)

```bash
R=europe-west1; P=sewaa-416306; IMG=$R-docker.pkg.dev/$P/cgan/sewaa-ifs-open-data:latest

# image
gcloud artifacts repositories create cgan --repository-format=docker --location=$R   # once
gcloud builds submit --tag $IMG --file ifs-0p1-gik/Dockerfile .

# identity: create-only access to the operational bucket, and the key as a secret
gcloud iam service-accounts create sewaa-ifs-feed
gcloud storage buckets add-iam-policy-binding gs://cgan-cloud-run \
  --member=serviceAccount:sewaa-ifs-feed@$P.iam.gserviceaccount.com --role=roles/storage.objectCreator
gcloud storage buckets add-iam-policy-binding gs://cgan-cloud-run \
  --member=serviceAccount:sewaa-ifs-feed@$P.iam.gserviceaccount.com --role=roles/storage.objectViewer
gcloud iam service-accounts keys create /tmp/k.json --iam-account=sewaa-ifs-feed@$P.iam.gserviceaccount.com
gcloud secrets create sewaa-ifs-feed-key --data-file=/tmp/k.json && rm /tmp/k.json
gcloud secrets add-iam-policy-binding sewaa-ifs-feed-key \
  --member=serviceAccount:sewaa-ifs-feed@$P.iam.gserviceaccount.com --role=roles/secretmanager.secretAccessor

# the job
gcloud run jobs create sewaa-ifs-open-data --image $IMG --region $R \
  --cpu 4 --memory 12Gi --tasks 1 --parallelism 1 --max-retries 0 --task-timeout 3600 \
  --service-account sewaa-ifs-feed@$P.iam.gserviceaccount.com \
  --set-secrets /secrets/key.json=sewaa-ifs-feed-key:latest \
  --set-env-vars "GCS_BUCKET=cgan-cloud-run,GCS_PATH=forecasts/IFS_{accum}h_forecast_data,GCS_IF_ABSENT=1,ECMWF_SOURCE=auto,GOOGLE_APPLICATION_CREDENTIALS=/secrets/key.json"

# the hourly trigger
gcloud run jobs execute sewaa-ifs-open-data --region $R --wait      # one test run first
gcloud scheduler jobs create http sewaa-ifs-open-data-hourly --location $R \
  --schedule "15 * * * *" --time-zone UTC \
  --uri "https://run.googleapis.com/v2/projects/$P/locations/$R/jobs/sewaa-ifs-open-data:run" \
  --http-method POST --oauth-service-account-email sewaa-ifs-feed@$P.iam.gserviceaccount.com
gcloud run jobs add-iam-policy-binding sewaa-ifs-open-data --region $R \
  --member=serviceAccount:sewaa-ifs-feed@$P.iam.gserviceaccount.com --role=roles/run.invoker
```

`GCS_PATH` has no comma, so it is safe inside `--set-env-vars`. If a value ever contains a comma, use `--env-vars-file`. Switch the EWC timer off (`sudo systemctl disable --now sewaa-daily.timer`) only after a few Cloud Run firings have shown the expected log lines. Running both for a while is safe, because the upload is create-only and the first file in wins.

### Cost

Cloud Run jobs prices (Tier 1 regions, which include europe-west1): **$0.000018 per vCPU-second and $0.000002 per GiB-second**. A 4 vCPU / 12 GiB task therefore costs $0.000096 per second ($0.35 per hour while running). The free tier for jobs is the first **240,000 vCPU-seconds and 450,000 GiB-seconds per month, per billing account**. SEWAA's own `cgan-jobs-*` share that allowance and probably use it up, so the costs below are at the paid rate.

Billed seconds per execution (wall time plus ~15 s of start-up):

| Execution | Billed s | Cost each |
|---|---|---|
| check only, nothing to make | ~20 | $0.002 |
| makes a 6h file | ~130 | $0.012 |
| makes the 24h file | ~460 | $0.044 |
| appends one run to the virtual store (inside an execution that runs anyway) | +~50 | $0.005 |

| Month | Executions | Billed s/month | vCPU-s | GiB-s | **Cloud Run $/month** |
|---|---|---|---|---|---|
| **Oxford delivering** (now): only checks | 24/day | ~14,400 | 58k | 173k | **~$1.40** |
| **Oxford down all month**: 5 files/day + checks | 24/day | ~40,800 | 163k | 490k | **~$3.90** |
| Typical (Oxford misses a few runs) | 24/day | ~16–20k | | | ~$1.6–2.0 |
| **plus the virtual store**, every day: 4 appends × ~50 s | | +~6,000 | +24k | +72k | **+~$0.58** |

The other items, monthly:

| Item | $/month |
|---|---|
| Cloud Scheduler: $0.10 per job (3 free per billing account; SEWAA already uses 4) | 0.10 |
| Artifact Registry: ~1 GB image, first 0.5 GB free, then $0.10/GB | ~0.05 |
| Secret Manager: 1 secret version $0.06 + ~720 accesses (first 10k free) | ~0.06 |
| Cloud Logging: a few MB/month, inside the 50 GiB free | 0 |
| Network: reads from AWS/GCS are ingress (free); uploads to `cgan-cloud-run` are in-region (free) | 0 |
| Writes to source.coop: ~50 MB/day of references | 0 (outbound transfer from Cloud Run to the internet is ~1.5 GB/month, at most ~$0.15–0.20) |
| **Total with the virtual store** | **~$2.2 (Oxford delivering) to ~$4.7 (Oxford down all month)** |

## 4. Comparison and recommendation

| | A. VM (e2-standard-2) | B. Cloud Run job + Scheduler |
|---|---|---|
| Cost/month | ~$54 (≈$36 with a 1-year commitment) | **~$2.2–4.7** |
| Pays for idle time | yes, 24 h a day | no, per second of execution |
| Set-up | copy of the EWC set-up, ~1 h | image + job + scheduler, ~half a day including a test |
| Code changes, input files | none | none (key via a Secret Manager mount; paths via env) |
| Virtual store on source.coop | **as today** (local store + mirror, cached login) | needs `VD_DIRECT=1` (~½ day) **and** an unattended source.coop API key (to confirm) |
| Maintenance | OS updates, disk | rebuild the image when the code changes |
| 24h file made in | ~10 min (2 vCPU) | ~7.5 min (4 vCPU) |
| Same as SEWAA's own operations | no | yes (Cloud Run jobs + Cloud Scheduler) |

**Recommendation: B, the Cloud Run job, in two steps.**
- **Now:** the input files on Cloud Run with `VD_PUBLISH=0`. The input-file feed is a backup that, while Oxford delivers, only checks and skips, so paying for a VM 24 hours a day buys nothing. B costs 11–25 times less and runs the same way as SEWAA's own jobs, in the same project. Meanwhile the **virtual store stays on the EWC VM**, whose timer keeps running as it is. Running both is safe, because the uploads are create-only and the first file in wins.
- **Then:** once `VD_DIRECT=1` is written and Source Cooperative has issued an unattended API key, move the virtual store onto the Cloud Run job as well, and retire the EWC timer.

If the virtual store has to leave EWC before that, choose **A**: an e2-standard-2 with a 50 GB disk does both parts as they run today, for ~$54/month. Choose e2-standard-2, not e2-medium.

## 5. Notes

- **Oxford usually comes first.** Oxford has been back since 20261123 18z and normally delivers 00z 6h at about 08:00, before ECMWF's open data are complete (09:44 on AWS). The feed fills the slots Oxford misses: 20261121 06z–20261123 12z, and 20261125 06z.
- **Prices** are list prices as of November 2026, from Google's Cloud Run pricing page and third-party price lists for Compute Engine. Check them in the [GCP pricing calculator](https://cloud.google.com/products/calculator) before ordering. The Cloud Billing catalogue API is not enabled in `sewaa-416306`, so they could not be read from there.
- **The virtual store is the part that runs every day.** The input files are needed only when Oxford misses a run; the source.coop store gets every run published in full, 4 a day. So "where does the job run" is decided by the virtual store's needs: a persistent disk and a source.coop login, or the direct mode and an API key.
- **The Dockerfile and the deploy commands have not been run yet.** Test them with one `gcloud run jobs execute … --wait` before creating the scheduler.
