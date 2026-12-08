# Validation of the compact version (2026-12-08)

`sewaa_ifs.py` re-implements, in one file, what the full pipeline in the parent folder does. Since the second version, it first builds a local virtual Icechunk store of the run (references only, `virtual-store/<run>-<product>/`, never published) and reads through its references; there is no realized store. The pipeline it replaces:
- `daily_sewaa.sh` → `run_local.sh`;
- step1, the virtual store;
- step4, the realized store, with `cgan_dag.py`;
- step5, the checks;
- step6, the SEWAA NetCDF.

The reading, decoding and arithmetic are the same code in the same order:
- the prefix read and libaec decode;
- float64 before any arithmetic;
- mean and sample SD (`ddof=1`) over the 51 members on the native 0.1° window;
- the 4-point mean onto 384 × 352;
- 6 h increments for tp, cp and ssr.

So the files should be identical, not just close.

## Files compared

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

## Resources

| | Full pipeline (parent folder) | Compact |
|---|---|---|
| Files the hourly run uses | 17 (scripts and the modules they import), ~4,000 lines | 2, ~870 lines |
| Python packages | icechunk, zarr, xarray, pandas, pyarrow, frisky, gribberish, imagecodecs, netCDF4, boto3, google-cloud-storage | numpy, netCDF4, imagecodecs, gribberish, icechunk, zarr, google-cloud-storage |
| Installed environment | 538 MB | 272 MB |
| 6h file | ~120 s | ~110 s |
| 24h file | ~400–600 s | ~550 s |
| Peak memory, 24h file | 4.5–5.4 GB | 2.06 GB (third version; 1.88 GB with the 14-field store) |
| Disk while running, 24h file | 2.8 GB (a virtual and a realized Icechunk store) | the NetCDF (~270 MB) + the virtual store (9.7 MB, kept) |

## Other paths tested

- **The driver, against the real bucket, read only.** `sewaa_hourly.sh 2026120700 2026121000` printed `SKIP` for both 20261207 00z files (already in `gs://cgan-cloud-run`) and `WAIT` for 20261210 00z (not published).
- **The create-only upload, on a scratch path in `gs://sewaa-cgan-input-0p1-open-data`.** The first upload printed `UPLOADED` with the metadata `source=ecmwf-open-data-gik`. The second was refused (`PRESENT`), so an existing file is never replaced. The test object was deleted afterwards.
- **A clean environment** built only from `requirements.txt` (Python 3.12, uv) imports everything and makes a 24h file identical to the full pipeline's.
