# SEWAA cGAN daily input from ECMWF open data (IFS ENS 0.1°)

*An open-data backup feed for ICPAC's cGAN rainfall forecasts, live since 23 Nov 2026*

**The daily run, every hour at :15 UTC**
1. **Readiness.** For each 00/06/12/18z run, wait until ECMWF has published the last lead time needed (+54 h for the 6h product, +174 h for the 7-day 24h product).
2. **Virtual store (GIK).** Turn the GRIB2 `.index` files into a virtual Icechunk store of byte-range references. Nothing is downloaded at this step.
3. **Realize.** Fetch only the East Africa box (15°S–25°N, 19–55°E, 0.1°) of 14 fields × 51 members, one HTTP range read per message.
4. **Check and write.** Check bit-exact against whole GRIB messages. Then write the ensemble mean and SD onto the cGAN 384 × 352 grid as `IFS_<date>_<HH>Z.nc`.
5. **Deliver.** Upload create-only into `gs://cgan-cloud-run`: Oxford's file is never replaced, and ours fills a slot only when Oxford's is missing. Also publish the virtual store on source.coop.

**The 14 cGAN input fields** (ensemble mean + standard deviation over 51 members)

| Moisture and cloud | Precipitation and energy | Dynamics and surface |
|---|---|---|
| `tcwv` total column water vapour | `tp` total precipitation | `u700` U wind at 700 hPa |
| `tcw` total column water | `cp` convective precipitation | `v700` V wind at 700 hPa |
| `tclw` total column cloud liquid water | `cape` convective available potential energy (most-unstable) | `sp` surface pressure |
| `tciw` total column cloud ice water | `ssr` surface net solar radiation | `t2m` 2 m temperature |
| `tcrw` total column rain water | | `mcc` medium cloud cover |

**Why the open-data file comes later: the "9 + 3 hours" delay**

ECMWF releases its open data in steps, and the lead times the cGAN needs are complete only about 9 h 45 min after the run time (for 00z: +54 h at 09:44 UTC, +174 h at 09:54 UTC on AWS). The Google Cloud copy, which we now read from, follows 35–50 minutes later for +54 h and about 2 hours later for +174 h. We read from Google because AWS throttles requests (`SlowDown`) exactly when a new run comes out. With the hourly check and 2–8 minutes of processing, our file reaches SEWAA's bucket 11–13 hours after the run time: 9 h for ECMWF's release plus up to 3 h for the Google copy and processing (00z 6h at ~11:20 UTC, 00z 24h at ~12:30–13:30 UTC). Oxford's licensed real-time feed usually arrives sooner (00z 6h at ~08:00, 24h at ~10:00), so the open-data file is a backup that fills the runs Oxford misses: 15 six-hourly and 2 daily files from 21 Nov to 1 Dec 2026.

*Code: github.com/icpac-igad/cGAN_tutorial, folder `ifs-0p1-gik` · Data: ECMWF open data, CC BY 4.0 · ICPAC, SEWAA / ACRIFI*
