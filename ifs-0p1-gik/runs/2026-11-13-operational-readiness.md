# Operational readiness: replacing Oxford's IFS files with ICPAC's

SEWAA's cGAN jobs (`icpac-igad/SEWAA-forecasts` `run_forecast.py`) do not make their IFS input. They download a ready-made `IFS_<date>_<HH>Z.nc` from the first source in `IFS_SOURCES` that has it, and Oxford is first. This document sets out:
- **what Oxford's routine delivers and when;**
- **what ours delivers today, and what it could deliver** given ECMWF's publication times;
- **what is still needed** before an ICPAC GCS bucket can take Oxford's place.

All figures are measured. The raw data is in this folder:
- [`2026-11-13-oxford-ready-times.tsv`](2026-11-13-oxford-ready-times.tsv): Oxford's directory listing, 1,578 files of 2026;
- [`2026-11-13-ecmwf-0p1-publication-lag.tsv`](2026-11-13-ecmwf-0p1-publication-lag.tsv): ECMWF publication times, 20261106–1112;
- [`2026-11-13-oxford-comparison.md`](2026-11-13-oxford-comparison.md): the comparison of the file contents;
- the run reports, `2026-10-30-local-9day-*` and `2026-11-08-local-10day-*`.

The cGAN inference itself stays on SEWAA's side and is not part of this.

## 1. Oxford's routine (`rain.physics.ox.ac.uk/ICPAC/operational/`)

| Folder | Runs | File | Size | Ready, UTC (median over 20261014–1113) | Hours after init (median, range) |
|---|---|---|---|---|---|
| `6h_accumulations/IFS_forecast_data/<year>/` | **00z** | `IFS_<date>_00Z.nc` | ~47 MB | **~09:00** | 9.0 (8.5–11.2) |
| | **06z** | `IFS_<date>_06Z.nc` | ~47 MB | **~15:25** | 9.4 (8.7–13.5) |
| | **12z** | `IFS_<date>_12Z.nc` | ~47 MB | **~20:55** | 8.9 (8.5–11.1) |
| | **18z** | `IFS_<date>_18Z.nc` | ~47 MB | **~02:40** the next day | 8.7 (8.5–10.9) |
| `24h_accumulations/IFS_forecast_data/<year>/` | **00z only** | `IFS_<date>_00Z.nc` | ~289 MB | **~10:55** | 10.9 (10.5–13.6) |

- **Coverage:** 2026 so far has 1,263 files of 6 h (00z 317, 06z 315, 12z 315, 18z 316) and 315 of 24 h. The 6 h folder also has 2018, 2024 and 2025.
- **Other folders:** `cGAN_forecast_data/`, `cGAN_v1_counts/` and `s2s_forecasts/` are Oxford's own outputs, not IFS input.
- **Source:** Oxford's files are ready before the 0.1° open data (§2), so Oxford does not build them from it.

## 2. When ECMWF publishes what each product needs (0.1° open data, GCS copy)

Each time below is when all four `.index` and all four `.grib2` files of that step (enfo/oper × pl/sfc) were present: the median over 20261106–1112, with the range in brackets.

| Run | **+54 h** (last step of the 6 h file) | +144 h (end of 06z/18z) | **+174 h** (last step of the 24 h file) | +360 h (end of 00z/12z) |
|---|---|---|---|---|
| 00z | **10.46 h** (10.35–10.74) | 12.00 h | **12.12 h** (11.86–12.84) | 13.60 h (13.53–14.20) |
| 06z | **9.72 h** (9.65–9.86) | 10.93 h (end) | n/a | n/a |
| 12z | **10.49 h** (10.38–10.68) | 11.67 h | **11.96 h** (11.81–12.26) | 13.35 h (13.17–13.67) |
| 18z | **9.76 h** (9.73–9.88) | 10.88 h (end) | n/a | n/a |

ECMWF's timing varies little: the range is ±0.2–0.4 h on any run and step.

## 3. Our processing time, one 8-vCPU machine, no cluster

| Run type | Fetched | Time end to end | Measured on |
|---|---|---|---|
| **6 h only** (+30 … 54 h, 3,570 messages) | 4.9 GB | **2.2 min**: step1 35 s, realize 78 s, check 12 s, NetCDF 6 s | 20261112 06z |
| **6 h + 24 h** (+0 … 174 h, 21,420 messages) | ~29.5 GB | **11.4 min median**, p90 12.9, range 8.2–14.3 | 22 cycles, 00z 20261021–1112 |

The 6 h + 24 h time breaks down as: step1 0.8 min; realize 9.3 min median (6.2–12.4; it is the download, and it varies with ECMWF's servers); check, NetCDF and input checks 1.2 min. Uploading two files takes ~30 s.

**Same content as Oxford's** ([comparison](2026-11-13-oxford-comparison.md)):
- **00z:** 43 file pairs, 6 h and 24 h, 20261022–1112. The median sd ratio is 0.997–1.001, means are within 1.7%, and the mean differences are ~2% of a field's spread (up to ~8% for `cp`).
- **06z:** 20261112, 6 h: median sd ratio 1.0005, mean differences 2.1% median, 7.8% worst (`cp`).

## 4. When ICPAC's files would be ready

Ready = ECMWF has published the last step the product needs, plus processing and upload.

| Product, run | Oxford ready (UTC) | **Ours today** (`daily_sewaa.sh`, 00z, waits for +360 h) | **Ours with the changes in §5** (waits only for the step needed) | Later than Oxford by |
|---|---|---|---|---|
| 6 h 00z | 09:00 | 13:50 (with the 24 h run) | **10:31** (+54 h at 10:28, + 2.5 min) | ~1.5 h |
| 6 h 06z | 15:25 | — | **15:46** (+54 h at 15:43) | ~20 min |
| 6 h 12z | 20:55 | — | **22:32** (+54 h at 22:29) | ~1.6 h |
| 6 h 18z | 02:40 | — | **03:48** (+54 h at 03:46) | ~1.1 h |
| 24 h 00z | 10:55 | 13:50 | **12:20** (+174 h at 12:07, + 12 min) | ~1.4 h |

**ICPAC's files would come 20 min to 1.6 h after Oxford's.** The open data itself is published ~1–1.5 h after Oxford's files appear, and processing adds 2.5 min (6 h) or ~12 min (24 h). As the only source, this delays SEWAA's forecasts by that much. As a source placed after Oxford, it delays nothing and covers the days Oxford is missing or late: Oxford's 06z file has come up to 13.5 h after init, and there was no 24 h file for 20261106.

**When to start each run:** poll from shortly before the expected time, every 5 min, until the needed step's 8 files are there.

| Run | Start polling (UTC) | Polls for | Then runs |
|---|---|---|---|
| 00z 6 h | 10:15 | +54 h | 6 h only, ~2.5 min |
| 00z 24 h | 11:50 | +174 h | 6 h + 24 h, ~12 min. The 6 h file is the same as the one made at 10:31, so the second copy is not uploaded again |
| 06z 6 h | 15:35 | +54 h | 6 h only |
| 12z 6 h | 22:20 | +54 h | 6 h only |
| 18z 6 h | 03:40 | +54 h | 6 h only |

**Per day:**
- **Downloads:** ~4 × 4.9 GB + ~29.5 GB ≈ 50 GB.
- **Machine time:** ~25 min. It is free between runs.
- **Upload:** 4 × 45 MB + 280 MB ≈ 0.46 GB, so the bucket grows by ~170 GB a year if nothing is deleted.
- **Local disk:** a realized store (0.4–2.6 GB) lives only while its run lasts.

## 5. Readiness checklist

| | Item | Status |
|---|---|---|
| ✅ | File layout identical to Oxford's: names, folders, dimensions, the 28 variables, the 384 × 352 frame, valid times | done |
| ✅ | Statistics as Oxford's: sample sd of the 51 members on the native 0.1° grid (fixed 2026-11-09) | done; checked on 43 pairs at 00z and 1 at 06z |
| ✅ | Daily 00z production of 6 h + 24 h | 24 cycles, 20261021–1113, step5 PASS on every one |
| ✅ | Robustness: AWS 503 falls back to the GCS copy; waits for the `.grib2` as well as the `.index` (the 20261108 race); one instance at a time; idempotent; clean-up only after a confirmed upload | done |
| ✅ | Upload to GCS (`upload_files.py gcs:`, sizes checked) and the daily driver (`daily_sewaa.sh`, systemd timer) | done; not yet run against a real bucket |
| ✅ | SEWAA-forecasts change (`sewaa-forecasts-pr/make_patch.sh`) | ready; needs the bucket URL and the replace / keep-Oxford decision |
| ⏳ | **ICPAC GCS bucket, a service-account key with write access, and public read** | waiting for ICPAC |
| ⏳ | **Install the systemd timer** (two `sudo` commands, README §11) | waiting |
| ❌ | **06z, 12z and 18z 6 h runs** (Oxford serves all four). `run_local.sh` already takes `YYYYMMDDHH` and refuses only the 7-day product at 06z/18z; `daily_sewaa.sh` and the timer are 00z only | to do |
| ❌ | **Start each product as soon as its last step is published** (+54 h / +174 h) instead of waiting for +360 h: −3.3 h for 00z 6 h, −1.5 h for 24 h | to do in `daily_sewaa.sh` |
| ❌ | **step1 limited to the needed steps.** It reads every `.index` file of the cycle, so it cannot run before +360 h (00z/12z) or +144 h (06z/18z) is published. A `--max-step` option is needed for the early start | to do in `step1_build_virtual.py` |
| ❌ | **Alerting on failure.** Today a failure is only in the log and the exit code; nobody is told | to do (e-mail or chat webhook from `daily_sewaa.sh`) |
| ⚠️ | **One machine.** If this gateway is down, nothing is made. Disk has 19 GB free; the job deletes as it goes, but other work shares the disk | keep Oxford as the fallback while this holds |
| ⚠️ | **Download time varies with ECMWF's buckets:** realize took 6.2–12.4 min for the same work. The early-start times above include the median, not the worst case | included in the margins below |

## 6. Recommendation

1. **Now (with the bucket):** upload 20261021 onwards. Run the 00z 6 h + 24 h daily with the timer. Merge the change with **`keep-oxford`**: ICPAC's bucket first, Oxford second. A job that runs before ICPAC's file exists gets a 404 from the bucket and takes Oxford's file straight away, so nothing is delayed. A job that runs later takes ICPAC's.
2. **Next:** the three ❌ items of the pipeline (06z/12z/18z, early start, step1 `--max-step`) and alerting. Then all of Oxford's routine is covered, 20 min to 1.6 h after Oxford.
3. **Replace Oxford outright** only after some weeks of 4-runs-a-day running without gaps, and if SEWAA accepts the 20 min to 1.6 h later start.
