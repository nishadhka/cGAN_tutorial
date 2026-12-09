# SEWAA cGAN IFS input from the ECMWF open data: the compact version

Two scripts make the input files that ICPAC's operational cGAN rainfall forecasts read, from the free **ECMWF open data** (IFS ensemble, 0.1°, 51 members), and upload every one of them to SEWAA's bucket, create-only, so a file already there (normally Oxford's) is never replaced. On the EWC VM `jupyterhub-gateway2` this is the hourly timer since 2026-12-09. They follow the **grib-index-kerchunk** method: a virtual Icechunk store of references, then a realized store of the data needed, then the file.

| File | What it is |
|---|---|
| `sewaa_ifs.py` | makes **one** file: `python sewaa_ifs.py 2026120800 --product 6h` |
| `sewaa_hourly.sh` | runs once an hour, calls `sewaa_ifs.py` for every run of the last 48 h |
| `requirements.txt` | the seven Python packages needed |
| `systemd/` | the hourly timer, for a Linux machine |
| `tools/compare_nc.py` | compares two files variable by variable (to test a change) |
| `RUNBOOK_20261207.md` | one full day (2026-12-07): the command for every file, Google Cloud and AWS, and the results |

No cluster, no Dask and no database: one Python process, about 2 GB of memory (2.13 GB measured for the 24h file).

```
ECMWF .index files ──► VIRTUAL STORE (new each time) ──► REALIZED STORE ──► NetCDF ──► SEWAA's bucket
                       references only, one bucket       14 fields × 51      mean + sd     create-only
                       removed after                     the box; removed    384 × 352
```

> **⚠ Two Icechunk stores are created on your disk for every file. The NetCDF is made from them, then both are removed.**
>
> **1. The virtual store**, made new for each file in `virtual-store/ecmwf-ifs-0p1-vd-<run>-<product>/` next to the script.
> - **Layout,** as grib-index-kerchunk lays it out: group `0p1/<HH>z`, a time axis, one array per parameter (surface, 14 pressure levels, 4 soil layers) × 51 members × the lead times up to the file's last.
> - **Contents:** every chunk is a *reference* (which ECMWF file, at which byte, how long) to one GRIB2 message, from ECMWF's `.index` files. That's about 172,000 references for 6h and 488,000 for 24h. It holds **no weather data**, and it is **not published**.
> - **Checks before anything is downloaded,** as the vendored grib-index-kerchunk code makes them: the coordinates are the expected axes; every parameter has its 50 perturbed members even; 9 messages of any parameter read through the store equal the same messages read directly.
> - **One bucket per store:** all its references point at one bucket, recorded in the store (`references_on`) and never mixed. The environment variable `ECMWF_BUCKET` chooses before running:
>   - `auto` (default): AWS (`s3://ecmwf-forecasts`) as soon as it has the run. If AWS throttles and Google Cloud has the run, the script builds a **new** store on Google Cloud (`gs://ecmwf-open-data`) in the same call.
>   - `aws` or `gcs`: only that bucket.
>
>   Either way, a store is always self-consistent, whoever opens it.
>
> **2. The realized store**, in `realized/<run>-<product>/`: the 14 cGAN fields × 51 members × the file's lead times over the East Africa box, read **through the virtual store's references**. It needs up to 2.5 GB of disk while a 24h file is made (0.4 GB for 6h).
>
> **Both are removed** once the NetCDF is written, and nothing is kept between runs. To look inside them, add `--keep-store`.

## 1. Install (once)

You need Linux (or macOS), Python 3.11 or newer, and internet access.

```bash
cd cGAN_tutorial/ifs-0p1-gik/compact
python3 -m venv .venv                      # a private Python for this folder
.venv/bin/pip install -r requirements.txt  # numpy, netCDF4, imagecodecs, gribberish, icechunk, zarr, google-cloud-storage
```

If your system Python is older than 3.11, install a newer one first. For example, with [uv](https://docs.astral.sh/uv/): `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt`.

## 2. Make one file by hand

```bash
.venv/bin/python sewaa_ifs.py 2026120800 --product 6h
```

- `2026120800` is the run: date `20261208`, hour `00`. Runs are at 00, 06, 12 and 18 UTC.
- `--product 6h` makes the 6-hourly file, with lead times +30 to +54 h, from any run.
- `--product 24h` makes the 7-day file, with lead times +0 to +174 h, from a 00z or 12z run.

The file appears as `nc/cgan-ifs-6h-ens/IFS_20261208_00Z.nc` (or `nc/cgan-ifs-7d-ens/…` for 24h). A 6h file takes about 1.5 minutes and a 24h file about 8 minutes; most of that is waiting for downloads.

The output tells you what happened:

| Line | Meaning | Exit status |
|---|---|---|
| `MAKE`, `VIRTUAL` (the new store), `check coordinates`, `check members`, 9 × `check read-back … equal`, `REALIZED`, 8 × `check … equal`, `wrote` | made | 0 |
| `SWITCH … AWS failed …; a new store on gs://ecmwf-open-data/`, then the same | AWS throttled; made from Google Cloud instead | 0 |
| `UPLOADED …` / `PRESENT … not replaced` | (with `--upload`) uploaded / a file was already there (normally Oxford's) and is kept | 0 |
| `DONE … made and uploaded before` | (with `--upload`) this file was already made and uploaded | 10 |
| `WAIT … not yet on …` | ECMWF has not released the last lead time yet; try later | 11 |
| `LATER … AWS failed …; Google Cloud does not have the run yet` | AWS throttled before Google Cloud has the run; try later | 12 |
| `FAILED …` | an error; read the message (a failed check stops the run) | 1 |

ECMWF releases a run's data about 9–10 hours after the run time, and the Google Cloud copy follows 35 minutes to 2 hours later. So the 00z 6h file can be made from about 10:30 UTC, and the 00z 24h file from about 12:00 UTC.

To use one bucket only, set it before running:

```bash
ECMWF_BUCKET=gcs .venv/bin/python sewaa_ifs.py 2026120800 --product 6h   # only Google Cloud
ECMWF_BUCKET=aws .venv/bin/python sewaa_ifs.py 2026120800 --product 6h   # only AWS
```

AWS has each run about 40 minutes earlier, but it throttles requests (`503`, `SlowDown`). From the EWC VM in December 2026, that happened even outside release hours. With `auto`, an AWS failure costs about 2–3 minutes before the switch to Google Cloud.

## 3. Put files in SEWAA's bucket

```bash
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account-key.json
.venv/bin/python sewaa_ifs.py 2026120800 --product 6h --upload
```

`--upload` makes the file **without looking for Oxford's first**, then uploads it to `gs://cgan-cloud-run/forecasts/IFS_6h_forecast_data/` (`IFS_24h_forecast_data` for 24h) **create-only**:
- **If no file is there yet,** ours is written: `UPLOADED`.
- **If one is there** (normally Oxford's), it is kept and ours is not written: `PRESENT`. Oxford's file is never replaced.

The result is remembered next to the file (`IFS_<date>_<HH>Z.nc.upload`), so the same file is never made twice. If the upload itself fails, the next call uploads the file already made. Our files carry the object metadata `source=ecmwf-open-data-gik`, so they can be told apart.

The key needs permission to read and create objects in the bucket ("Storage Object Viewer" and "Storage Object Creator"). On a Google Cloud machine with its own service account, you can leave `GOOGLE_APPLICATION_CREDENTIALS` unset. Another bucket or folder: set `SEWAA_BUCKET` and `SEWAA_BUCKET_PATH`.

## 4. Run it every hour

`sewaa_hourly.sh` makes and uploads the files (§3) for the runs of the last 48 hours, each as soon as ECMWF has published what it needs. It's safe to run as often as you like, because files already made and uploaded are `DONE`. `ECMWF_BUCKET` in its environment chooses the source for all of them, `auto` by default:

```bash
GOOGLE_APPLICATION_CREDENTIALS=/path/key.json PY=.venv/bin/python bash sewaa_hourly.sh
```

To run it automatically every hour at :15 UTC with systemd:

```bash
sudo mkdir -p /srv/state/sewaa-ifs && sudo chown $USER /srv/state/sewaa-ifs
echo "GOOGLE_APPLICATION_CREDENTIALS=/path/key.json" > /srv/state/sewaa-ifs/sewaa-hourly.env
chmod 600 /srv/state/sewaa-ifs/sewaa-hourly.env
# edit User= and the paths in systemd/sewaa-hourly.service, then:
sudo cp systemd/sewaa-hourly.service systemd/sewaa-hourly.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now sewaa-hourly.timer
```

Without systemd, a crontab line does the same: `15 * * * * cd /path/compact && PY=.venv/bin/python bash sewaa_hourly.sh >> hourly.log 2>&1`.

**Checking it:**
- `systemctl list-timers sewaa-hourly.timer` shows the next firing.
- `tail -50 /srv/state/sewaa-ifs/sewaa-hourly.log` shows what each firing did.
- Lines starting with `!!!!` are failures. Everything else (`DONE`, `WAIT`, `LATER`, `SWITCH`, `PRESENT`) is normal.
- **On the EWC VM:** the service reads `/srv/state/sewaa-ifs/sewaa-hourly.env` (key file, `ECMWF_BUCKET=auto`, and `VD_PUBLISH=1`, which keeps the public source.coop store of the parent folder current) and writes to `/srv/state/sewaa-ifs/` (`nc/`, `sewaa-hourly.log`). The old `sewaa-daily.timer` is disabled; `sudo systemctl enable --now sewaa-daily.timer` (after `disable --now sewaa-hourly.timer`) brings it back.

## 5. How it works

For one file, `sewaa_ifs.py`:

1. **Builds a new virtual store.** It reads the small `.index` files ECMWF publishes next to each GRIB2 file, and writes one reference per message into group `0p1/<HH>z`. That covers every parameter and level, every lead time up to the file's last one, all 51 members, all on the chosen bucket. Then the three checks: coordinates, members even, read-back of 9 messages of any parameter. A failed check, or a cGAN field missing from the index, stops the run before the data are downloaded.
2. **Realizes the 14 cGAN fields.** For each message, through its reference, one HTTP range request fetches the first part of the message, which holds the rows from 90°N down to 15°S. That's about 60 % of the message, instead of whole files of several GB. It is decoded with libaec, cut to the East Africa box (15°S–25°N, 19–55°E), and written into the realized store.
3. **Checks:**
   - 8 random messages, read whole **through the virtual store**, must equal the realized store **exactly**;
   - every value is finite;
   - the members differ;
   - accumulated fields never decrease.
4. **Writes the NetCDF from the realized store:**
   - **ensemble mean and standard deviation** over the 51 members, on the 0.1° grid (sample SD, `ddof=1`);
   - **onto the cGAN's 384 × 352 grid,** each point the mean of the 4 surrounding points;
   - **tp, cp and ssr** turned into 6-hour increments first.

   The file records the bucket used (`virtual_store_references`).
5. **Removes both stores.**

The 14 fields:

| | |
|---|---|
| Moisture and cloud | `tcwv` total column water vapour · `tcw` total column water · `tclw` cloud liquid water · `tciw` cloud ice water · `tcrw` rain water · `mcc` medium cloud cover |
| Precipitation and energy | `tp` total precipitation · `cp` convective precipitation · `cape` convective available potential energy · `ssr` surface net solar radiation |
| Dynamics and surface | `u700`, `v700` wind at 700 hPa · `sp` surface pressure · `t2m` 2 m temperature |

**Where the data come from:** chosen by `ECMWF_BUCKET`. The default, `auto`, is AWS first, then Google Cloud if AWS fails. Google Cloud's one-hour cache is bypassed, so a file ECMWF re-publishes is never read half old, half new.

**Looking inside a virtual store** (made with `--keep-store`):

```python
import sys; sys.path.insert(0, ".")
import sewaa_ifs, zarr
repo = sewaa_ifs.open_store("virtual-store/ecmwf-ifs-0p1-vd-2026120800-6h")
g = zarr.open_group(repo.readonly_session("main").store, path="0p1/00z", mode="r")
print(g.attrs["references_on"], g["time"][:])         # the bucket; the run (hours since 1970)
print(sorted(g.array_keys())[:10], g["u"].shape)      # (1, 51, 85 lead times, 14 levels, 1801, 3600)
x = g["t2m"][0, 0, 0]                                 # downloads that one whole message from ECMWF
```

**Settings** such as the box, the fields, the lead times, the bucket and the number of parallel downloads are the constants at the top of `sewaa_ifs.py`.

## 6. Testing a change

Make a file with your changed script, then compare it with one made before:

```bash
.venv/bin/python sewaa_ifs.py 2026120706 --product 6h --outdir /tmp/new
.venv/bin/python tools/compare_nc.py old/cgan-ifs-6h-ens/IFS_20261207_06Z.nc /tmp/new/cgan-ifs-6h-ens/IFS_20261207_06Z.nc
```

`32/32 variables identical` means nothing changed in the numbers. The compact version gives files identical to the full pipeline in the parent folder (`compact/VALIDATION.md`).

## 7. Differences from the vendored grib-index-kerchunk code

The virtual store is written by `sewaa_ifs.py` itself, not by grib-index-kerchunk's builder. The reference point is the vendored code in the parent folder: `../step1_build_virtual.py` and `../build_ecmwf_icechunk.py` (from `grib-index-kerchunk/ecmwf/gcs-source/index_to_icechunk.py` and `ecmwf/icechunk-par/build_ecmwf_icechunk.py`) and `../grids.py`.

**The same as the vendored code:**

| | |
|---|---|
| Groups | `0p1/<HH>z`, with a `time` axis (`time_mode = "append"`) |
| Coordinates | `time` int64 hours since 1970-01-01; `number` int16 (0 = control); `step` int32, 85 lead times for 00z/12z and 49 for 06z/18z; `isobaricInhPa` the 14 levels 10–1000 hPa; `latitude` 90 → −90 and `longitude` −180 → 179.9 at 0.1° |
| Data arrays | one per parameter, named by shortName (`2t` → `t2m`, `10u` → `u10`, `10v` → `v10`, `_sfc` suffix if the name is also on pressure levels); surface `(time, number, step, latitude, longitude)`, pressure levels `(…, step, isobaricInhPa, …)`; one chunk per GRIB2 message; `GribberishCodec`, no compression, NaN fill |
| References | from the `.index` files; the control from `oper`, members 1–50 from `enfo`; a duplicate key keeps the last line |
| Repository | manifests split along `time`, one run per manifest |
| Partial run | written on the run's full lead-time axis, the rest left empty (as `step1 --max-step`) |
| Checks | the coordinates are the expected axes (`check_coords`); every parameter has its perturbed members even ("members uneven"); messages of any parameter read through the store equal a direct decode (`--verify`; picks: surface and pressure-level × control and member 50 × first and last lead time) |

**Changed:**

| | Vendored code | `sewaa_ifs.py` |
|---|---|---|
| Lifetime | one store kept and grown by appending runs | **a new store for every file**, holding that one run up to the file's last lead time, **removed after use** (`--keep-store` keeps it). Nothing carries over between runs |
| Soil parameters `sot`, `vsw` | the 4 soil levels share one key, so only the **last** line of the `.index` (layer 4) is kept, silently | kept as 4 layers: arrays get a `soilLayer` dimension, and the group a `soilLayer` coordinate. 5,814 more references per 6h run. These two arrays are 6-D instead of the vendored 5-D |
| Buckets | both registered (`s3://ecmwf-forecasts/`, `gs://ecmwf-open-data/`); references on `gs://` | **only the chosen one** registered, and every reference on it. It's chosen before running (`ECMWF_BUCKET=gcs` or `aws`) and recorded as `references_on` |
| Read-back check | 24 messages (8 in the parent's daily run) | 9: the vendored 8 picks plus one soil message |
| Array attributes | `grib_shortName` | `grib_shortName` and `levtype` |
| Grid, lead times, levels | read from `grids.py` and `build_ecmwf_icechunk.py` (single source of truth) | the same values, written as constants at the top of `sewaa_ifs.py`; `check_coordinates` compares the store with those constants. If grib-index-kerchunk ever changes them, the two must be brought back in step by hand |
| `.index` reads | GCS (the parent's copy also does GCS-first with AWS fallback and skips GCS's cache) | the chosen bucket only; GCS's cache is skipped |
| Commit message | `0p1/06z 20261115: 51 members, N refs from .index on GCS (time index i)` | `0p1/06z 20261115: lead times 0..54 h, N references on gs://ecmwf-open-data/` |

**Not supported** (in the vendored code, not here):
- appending many runs to one store;
- a preallocated time axis (`--create-schema`);
- the parity check against stage-1 pars (`--parity-pars`);
- stores on GCS or S3 (only a local directory here);
- eras other than 0.1° (0p25, 0p4-beta).

**The realized store and the NetCDF** follow the parent folder's step4 and step6, with the same arithmetic, so the files are identical. The realized store has no `time` coordinate array (step4 writes one), and its attributes differ.

**Publishing:** nothing here is published. The parent folder's `vd_append_publish.sh` keeps a separate, growing public store on source.coop, written by the vendored code.

*Data: ECMWF open data, CC BY 4.0. "Contains ECMWF open data. Source: www.ecmwf.int." · ICPAC, SEWAA / ACRIFI*
