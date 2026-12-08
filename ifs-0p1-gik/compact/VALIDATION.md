# Validation of the compact version (2026-12-08)

## Current version: a new virtual store per file, one bucket, the vendored checks

For every file, `sewaa_ifs.py`:
1. **builds a new local virtual Icechunk store** in the grib-index-kerchunk layout (`0p1/<HH>z`, one array per parameter, one chunk per GRIB2 message). It holds every parameter and level for the run, up to the file's last lead time, with all references on one bucket chosen before running (`ECMWF_BUCKET`, default `gcs`);
2. **checks the store as the vendored code does:** coordinates, members even, and read-back of 9 messages of any parameter against a direct decode;
3. **realizes the 14 cGAN fields** through it;
4. **checks 8 messages read whole through the store** against the realized store;
5. **writes the NetCDF** from the realized store;
6. **removes both stores.**

### Full day 20261207 (clean environment, `ECMWF_BUCKET=gcs`)

| Run | Product | Time | Peak memory | References | Coordinates | Members even | Read-back through the store | Realized = whole messages | Stores left | vs the full pipeline |
|---|---|---|---|---|---|---|---|---|---|---|
| 00z | 6h | 135 s | 1.52 GB | 171,782 | ✓ | ✓ | 9/9 | 8/8 | none | **32/32 variables identical** ¹ |
| 00z | 24h | 537 s | 2.13 GB | 488,217 | ✓ | ✓ | 9/9 | 8/8 | none | **32/32 identical** |
| 06z | 6h | 111 s | 1.50 GB | 171,782 | ✓ | ✓ | 9/9 | 8/8 | none | **32/32 identical** |
| 12z | 6h | 111 s | 1.53 GB | 171,782 | ✓ | ✓ | 9/9 | 8/8 | none | **32/32 identical** ¹ |
| 18z | 6h | 111 s | 1.45 GB | 171,782 | ✓ | ✓ | 9/9 | 8/8 | none | **32/32 identical** |

¹ The timer never made 00z and 12z 6h for this day, because Oxford delivered them. So reference files were made with the full pipeline in the parent folder (`run_local.sh`, `PRODUCTS=jurre-6h MAX_STEP=54`, both `VERDICT PASS`). The other three references are the files the timer made at the time.

The read-back picks of the 24h store show the spread of the check:
```
sfc/tcrw m0 +0h  equal      sfc/mucape m0 +174h  equal    sfc/sve m50 +0h  equal     sfc/u10 m50 +174h  equal
pl/gh400 m0 +0h  equal      pl/v500 m0 +174h  equal       pl/v50 m50 +0h  equal      pl/r250 m50 +174h  equal
sol/sot2 m50 +174h  equal
```

## Earlier versions

### One virtual store for all runs (superseded the same day)

`sewaa_ifs.py` now follows the grib-index-kerchunk layout:
1. **The run goes into ONE local virtual Icechunk store for all runs** (`virtual-store/ecmwf-ifs-0p1-vd`). It uses groups `0p1/<HH>z`, a time axis by append, and manifests split per run. It holds every parameter and level (surface, 14 pressure levels, 4 soil layers) and all 51 members. A run goes in partly first (up to the file's last lead time) and is completed later (`--complete`). Each run's references point at one bucket (`references_on`), and can be re-pointed (`--repoint`, or automatically when AWS throttles).
2. **The 14 cGAN fields are realized** through the virtual store's references into a local realized Icechunk store, as the parent folder's step4 does.
3. **8 random messages read whole through the virtual store must equal the realized store exactly.**
4. **The NetCDF is written from the realized store,** as the parent folder's step6 does. The realized store is then removed.

All tests below used one store (`/srv/state/ifs0p1/work/compact-v4`), in a clean environment built from `requirements.txt`:

| Test | Result |
|---|---|
| 6h 20261207 06z | run added at `0p1/06z` time index 0, lead times 0–54 h, 171,782 references; realized (70 blocks); 8/8 checks through the virtual store; 88 s; **32/32 variables identical** to the full pipeline's file |
| 6h 20261205 06z | same group, time index 1; 92 s; **32/32 identical** |
| 24h 20261207 00z | `0p1/00z` time index 0, lead times 0–174 h, 488,217 references (61 parameters); realized (420 blocks, 397 s); 8/8 checks; 461 s in all; peak memory 2.00 GB; realized store 2.45 GB at most, removed after; **32/32 identical** |
| `--complete` 20261207 06z | same time index extended from 0–54 h to 0–144 h (443,012 references) |
| `--repoint aws`, then `--repoint gcs`, on 20261207 06z | all 443,012 references moved each way, one commit each |
| `sewaa_hourly.sh 2026120500 2026120506` (real bucket, read only) | `SKIP` for the 3 files (Oxford's in `gs://cgan-cloud-run`); `--complete` added 20261205 00z in full (0–360 h, 768,488 references, time index 1) and extended 20261205 06z to 0–144 h; store 46 → 72 MB |

The store's commit history after these tests, newest first:
```
0p1/06z 20261205 (time index 1): lead times 0..144 h on gs://ecmwf-open-data/, 443012 references
0p1/00z 20261205 (time index 1): lead times 0..360 h on gs://ecmwf-open-data/, 768488 references
0p1/00z 20261207 (time index 0): lead times 0..174 h on gs://ecmwf-open-data/, 488217 references
0p1/06z 20261207 (time index 0): re-pointed from s3://ecmwf-forecasts/ to gs://ecmwf-open-data/, 443012 references
0p1/06z 20261207 (time index 0): re-pointed from gs://ecmwf-open-data/ to s3://ecmwf-forecasts/, 443012 references
0p1/06z 20261207 (time index 0): lead times 0..144 h on gs://ecmwf-open-data/, 443012 references
0p1/06z 20261205 (time index 1): lead times 0..54 h on gs://ecmwf-open-data/, 171782 references
0p1/06z 20261207 (time index 0): lead times 0..54 h on gs://ecmwf-open-data/, 171782 references
```

The automatic switch from AWS to Google, and a read through the store failing with `SlowDown` while pointed at AWS, were tested on the previous version (below). The switch logic is the same; only where the references live changed.

### Files compared (first and second versions)

Each run was made with `sewaa_ifs.py` (Google Cloud as the source) and compared with the file the full pipeline had made for the same run (`/srv/state/ifs0p1/nc9`), using `tools/compare_nc.py`. That compares all 28 data variables and the 4 coordinates, bit for bit.

| Run | Product | Time to make | Result |
|---|---|---|---|
| 20261201 00z | 6h | 109 s | 32/32 variables identical |
| 20261203 06z | 6h | 112 s | 32/32 variables identical |
| 20261130 12z | 6h | 110 s | 32/32 variables identical |
| 20261204 18z | 6h | 109 s | 32/32 variables identical |
| 20261205 06z | 6h | 109 s | 32/32 variables identical |
| 20261207 06z | 6h | 105 s | 32/32 variables identical |
| 20261207 00z | 24h | 556 s | 32/32 variables identical |
| 20261205 00z | 24h | 556 s | 32/32 variables identical |
| 20261123 00z | 24h | 549 s | 32/32 variables identical |

These 9 runs were made by the first version, which read the byte ranges straight from the `.index` files. The second version builds the local virtual store first and checks by reading 8 messages whole through it. It was re-checked in a clean environment:

| Run | Product | Time to make | Peak memory | Virtual store | Checks through the store | Result |
|---|---|---|---|---|---|---|
| 20261207 06z | 6h | 96 s | — | 148 KB, 3,570 references | 8/8 equal | 32/32 variables identical |
| 20261130 12z | 6h | 91 s | 1.36 GB | 156 KB | 8/8 equal | 32/32 variables identical |
| 20261207 00z | 24h | 439 s | 1.88 GB | 472 KB, 21,420 references | 8/8 equal | 32/32 variables identical |

**Third version: the store holds every reference, and can be re-pointed between buckets.** Every parameter and level in the `.index` files (surface, 14 pressure levels, 4 soil levels) goes into the store, for every lead time up to the product's last. The store records the bucket its references point at (`references_on`), and can be re-pointed to the other bucket as a new commit, automatically when AWS throttles or by hand with `--repoint`.

| Test | Result |
|---|---|
| 20261207 06z 6h from Google | store: 171,782 references, 58 parameters, 19 lead times, 3.3 MB; 8/8 checks through the store; 87 s; 32/32 variables identical |
| 20261207 00z 24h from Google | store: 488,217 references, 61 parameters, 54 lead times, 9.7 MB; 8/8 checks; 431 s; peak 2.06 GB; 32/32 variables identical |
| `--repoint aws`, then `--repoint gcs`, on the 6h store | all 171,782 references moved each time, one commit each. Pointed at AWS, a read through the store failed with `SlowDown: Please reduce your request rate`, as AWS was throttling (2026-12-08 ~08:45 UTC). Pointed back at Google, the same read worked and gave the same value |
| Automatic switch (Google simulated as not yet published at the start; the AWS attempt made to fail) | `MAKE … AWS (early attempt)` → store built on `s3://` → `SWITCH` → `REPOINT` 171,782 references to `gs://` → file made: 32/32 variables identical, `virtual_store_references = gs://ecmwf-open-data/` in the file, and the store's history shows both commits |

The store now keeps the soil levels of `sot` and `vsw` (4 each), which the parent folder's step1 collapsed to one. That's why it has 5,814 more references than step1's store for the same 6h run.

That covers the 6h file at all four run times (00, 06, 12, 18z) and three 24h files. Every run also passed the script's own checks:
- 8 random messages read whole (gribberish) equal the prefix read exactly;
- all values finite;
- members differ;
- tp, cp and ssr never decrease.

Only the global attributes differ, on purpose: `workflow`, `read_method`, `history`, and the `method` text, which no longer mentions a virtual store. The old files also have `source_store`, `source_snapshot` and the two `virtual_store` attributes, which have no meaning without a store. SEWAA's inference reads only the variables and `cgan_product`.

### Resources

| | Full pipeline (parent folder) | Compact |
|---|---|---|
| Files the hourly run uses | 17 (scripts and the modules they import), ~4,000 lines | 2, ~1,000 lines |
| Python packages | icechunk, zarr, xarray, pandas, pyarrow, frisky, gribberish, imagecodecs, netCDF4, boto3, google-cloud-storage | numpy, netCDF4, imagecodecs, gribberish, icechunk, zarr, google-cloud-storage |
| Installed environment | 538 MB | 272 MB |
| 6h file | ~120 s | ~110 s |
| 24h file | ~400–600 s | ~550 s |
| Peak memory, 24h file | 4.5–5.4 GB | 2.13 GB (current version) |
| Disk while running, 24h file | 2.8 GB (a virtual and a realized Icechunk store) | ~2.5 GB for the two stores (both removed after) + the NetCDF (~270 MB); nothing kept between runs |

### Other paths tested

- **The driver, against the real bucket, read only.** `sewaa_hourly.sh 2026120700 2026121000` printed `SKIP` for both 20261207 00z files (already in `gs://cgan-cloud-run`) and `WAIT` for 20261210 00z (not published).
- **The create-only upload, on a scratch path in `gs://sewaa-cgan-input-0p1-open-data`.** The first upload printed `UPLOADED` with the metadata `source=ecmwf-open-data-gik`. The second was refused (`PRESENT`), so an existing file is never replaced. The test object was deleted afterwards.
- **A clean environment** built only from `requirements.txt` (Python 3.12, uv) imports everything and makes a 24h file identical to the full pipeline's.
