# Running the open-data IFS feed on a GCP VM: RAM, CPU, disk and cost (2026-11-28)

The hourly feed (`daily_sewaa.sh` + systemd timer, [SEWAA_OPERATIONAL_ROUTINE.md](SEWAA_OPERATIONAL_ROUTINE.md) §9–10) runs today on an EWC VM with 8 vCPU, 31 GB RAM and a 100 GB disk. That is far more than it needs. This note gives the smallest machine that does the job, measured rather than guessed, and what it would cost on Google Cloud.

## 1. What was measured

On 2026-11-28, both products for 20261127 00z were made with `run_local.sh` (the same code the timer runs, no upload), pinned with `taskset` to 2, 4 and 8 cores. Peak memory is the summed RSS of the whole process tree, sampled every second ([runs/measure_resources.sh](runs/measure_resources.sh); raw results in [runs/2026-11-28-resource-measurements.txt](runs/2026-11-28-resource-measurements.txt)).

| Run | Cores | Wall time | Peak RAM | Data read from AWS/GCS | Disk while running | Check |
|---|---|---|---|---|---|---|
| 6h (+30…54 h) | 2 | 113 s | 1.35 GB | 4.8 GB | 0.45 GB | PASS |
| 24h (+6…174 h) | 2 | 604 s | 4.54 GB | 29.1 GB | 2.8 GB | PASS |
| 24h | 4 | 440 s | 4.63 GB | 29.1 GB | 2.8 GB | PASS |
| 24h | 8 | 398 s | 5.44 GB | 29.1 GB | 2.8 GB | PASS |

Per stage, 24h on 2 cores: step1 (virtual store) 21 s, step4 (range reads + decode) 486 s, step5 (checks) 29 s, step6 (NetCDF) 58 s, step7 (dry run) 9 s.

**What this shows:**
- **The job is mostly network-bound.** Going from 2 to 8 cores only cuts the 24h run from 10 to 6.6 min. Step4's range reads dominate, and extra cores mostly add parallel downloads.
- **RAM peaks at ~4.5 GB** (24h run, 51 members × 29 lead times held for the mean and SD). It grows a little with cores because there are more decode threads (`THREADS`, default 12). The 6h runs need under 1.5 GB.
- **Disk while running** is the local Icechunk store (2.5 GB for 24h). It is deleted after upload.
- **Data volume per day:** 4 × 4.8 GB + 29 GB ≈ **48 GB/day read** (~1.5 TB/month). That is ingress, which GCP does not charge for. The reads are anonymous requests to ECMWF's public buckets: AWS Open Data sponsorship covers egress from `s3://ecmwf-forecasts`, and `gs://ecmwf-open-data` is a public Google bucket.
- **Time per day:** about 18 min of real work on 2 cores (4 × ~2 min + ~10 min). The other 23 hourly firings only check and skip, at ~3.5 s of CPU each.

## 2. Minimum machine

| Resource | Minimum | Why |
|---|---|---|
| vCPU | **2** | 24h in 10 min, well inside the hour between firings; more cores buy little |
| RAM | **8 GB** | 4.5–5.5 GB peak plus OS; 4 GB (e2-medium) is **below** the measured peak |
| Disk | **30 GB** balanced PD | OS ~10 GB, two Python envs 1.9 GB, one 24h store 2.5 GB, NetCDFs kept locally `NC_KEEP_DAYS` (30 days ≈ 14 GB; set 7 to keep ~3.5 GB) |
| Region | **europe-west1** (Belgium) | where `gs://cgan-cloud-run` is (uploads stay in-region, free), next to AWS eu-central-1 (Frankfurt) |
| OS | Ubuntu 22.04/24.04 LTS | systemd timer as on EWC; libaec, Python 3.11 env and venv-infer copied from `/srv/state/ifs0p1` |

**Recommended: `e2-standard-2` (2 vCPU, 8 GB) with a 30 GB balanced disk.**

An `e2-medium` (2 shared vCPU, 4 GB) would only work with a smaller `THREADS` and swap. That is untested, and an out-of-memory kill would cost the 24h file. Not recommended.

## 3. Cost on GCP

These are list prices for us-central1, per hour, on-demand. europe-west1 is a few per cent higher. Check them in the [GCP pricing calculator](https://cloud.google.com/products/calculator) before ordering.

| Option | Machine | ~$/hour | ~$/month (730 h) | Notes |
|---|---|---|---|---|
| A. On-demand VM | e2-standard-2 | 0.067 | **~$49** + disk ~$3 | simplest; same setup as EWC |
| A'. 1-year committed use | e2-standard-2 | ~0.042 | **~$31** + disk | ~37 % off, billed for 12 months |
| B. Spot VM | e2-standard-2 | ~0.02–0.03 | **~$15–22** + disk | can be stopped by Google at any time; needs an automatic restart (instance schedule or a small Cloud Function). The 48 h lookback recovers missed runs once it is back |
| C. Cloud Run job (no VM) | 2 vCPU, 8 GiB, per second | — | **~$0–3** | ~1,300 s/day of work ≈ 80k vCPU-s and 320k GiB-s a month, within or near Cloud Run's monthly free tier. Needs porting (§4) |
| For comparison | e2-standard-4 (4 vCPU, 16 GB) | 0.134 | ~$98 | saves ~3 min on the 24h run; not worth it |
| For comparison | e2-medium (2 shared vCPU, 4 GB) | ~0.034 | ~$24 | too little RAM (§2) |

E2 machines get no sustained-use discount. Uploads into a bucket in the same region and anonymous reads of the public ECMWF buckets cost nothing.

## 4. Which to choose

- **To move the current setup as it is:** choose **A, an on-demand e2-standard-2 in europe-west1, at about $52/month**. Install the repo, the two Python environments and the two systemd units (`systemd/`), and copy `/srv/state/ifs0p1/sewaa-daily.env`. Use the VM's own service account with write access to `gs://cgan-cloud-run` instead of a key file. If it runs for a year, a committed-use discount brings it to about $34.
- **The cheapest option is C, a Cloud Run job**, triggered every hour by Cloud Scheduler like SEWAA's own `cgan-jobs-*`. It costs almost nothing, because it is billed only for the ~20 min of work a day. Porting means:
  - building an image from this directory;
  - running `daily_sewaa.sh` once per execution (no timer and no `flock`; set the job's max retries to 0);
  - putting the Icechunk store on the in-memory disk, so the task needs ~8–10 GiB in total;
  - setting `NC_KEEP_DAYS=0`, since nothing persists between executions;
  - giving the job a 1 h timeout.

  That is a day or two of work, with a test run before switching over.
- **Spot (B) is not worth the extra restart plumbing** compared with C.

## 5. Notes

- **The feed is a backup.** Oxford has been back since 20261123 18z and normally delivers 00z 6h at about 08:00, before ECMWF's open data are complete (09:44 on AWS). So most hours the feed only checks and skips, and on most days it makes no file. The machine has to be ready for the days Oxford misses: 20261121 06z–20261123 12z, and 20261125 06z.
- **More cores do not help much,** because the time is in the network reads. On a 2 vCPU machine, keep `THREADS` at its default (12). The decode threads mostly wait on HTTP.
