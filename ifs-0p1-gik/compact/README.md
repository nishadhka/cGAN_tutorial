# SEWAA cGAN IFS input from the ECMWF open data: the compact version

Two scripts make the input files that ICPAC's operational cGAN rainfall forecasts read, from the free **ECMWF open data** (IFS ensemble, 0.1°, 51 members), and put them in SEWAA's bucket whenever Oxford's file is missing. They follow the **grib-index-kerchunk** method: a virtual Icechunk store of references, then a realized store of the data needed, then the file.

| File | What it is |
|---|---|
| `sewaa_ifs.py` | makes **one** file: `python sewaa_ifs.py 2026120800 --product 6h` |
| `sewaa_hourly.sh` | runs once an hour, calls `sewaa_ifs.py` for every run of the last 48 h |
| `requirements.txt` | the seven Python packages needed |
| `systemd/` | the hourly timer, for a Linux machine |
| `tools/compare_nc.py` | compares two files variable by variable (to test a change) |

No cluster, no Dask and no database: one Python process, about 2 GB of memory (2.00 GB measured for the 24h file).

```
ECMWF .index files ──► VIRTUAL STORE (one, all runs) ──► REALIZED STORE (one run) ──► NetCDF ──► SEWAA's bucket
                       references only, kept             14 fields × 51 members,      mean + sd     create-only
                       virtual-store/ecmwf-ifs-0p1-vd    the box; removed after       384 × 352
```

> **⚠ Two Icechunk stores are created on your disk. The NetCDF is made from them.**
>
> **1. The virtual store: one store for all runs**, in `virtual-store/ecmwf-ifs-0p1-vd/` next to the script (change with `--store`).
> - **Layout,** as grib-index-kerchunk lays it out: a group per run hour (`0p1/00z`, `0p1/06z`, `0p1/12z`, `0p1/18z`), each with a time axis that grows by one run, and one array per parameter (surface, 14 pressure levels, 4 soil layers) × 51 members × every lead time.
> - **Contents:** every chunk is a *reference* (which ECMWF file, at which byte, how long) to one GRIB2 message, taken from ECMWF's `.index` files. It holds **no weather data**, and it is **not published**.
> - **Partial, then complete:** a run goes in partly first, up to the lead time the file needs (+54 h for 6h, +174 h for 24h). Once ECMWF has published the whole run (+360 h for 00z/12z, +144 h for 06z/18z), `--complete` fills in the rest; the hourly script does this.
> - **Which bucket:** the store records, per run, where that run's references point (`references_on`). Normally that's Google Cloud (`gs://ecmwf-open-data`); for an early attempt before Google has the run, it's AWS (`s3://ecmwf-forecasts`). Both buckets hold the same files, so a run can be **re-pointed**. If AWS throttles during a run and Google has the data by then, the script moves that run's references to Google as a new commit (`SWITCH`) and carries on. By hand: `--repoint gcs` or `--repoint aws`.
> - **It keeps growing,** by roughly 50–80 MB a day, about 2 GB a month (references only; a complete 00z run with 768,000 references adds ~18 MB, plus the earlier partial writes). Deleting it is safe: the next runs start a new one, but older runs are then no longer in it.
>
> **2. The realized store: one per file being made**, in `realized/<run>-<product>/`. The 14 cGAN fields × 51 members × the file's lead times, over the East Africa box, read **through the virtual store's references**. The NetCDF is made from it, and it is **removed afterwards** (keep it with `--keep-realized`). It needs up to 2.5 GB of disk while a 24h file is made (0.4 GB for 6h).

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
| `MAKE`, `VIRTUAL` (the run added to the virtual store), `REALIZED`, 8 × `check … equal`, `wrote` | made | 0 |
| `SWITCH`, then the same | AWS throttled; the run was re-pointed to Google Cloud and the file made from there | 0 |
| `SKIP … already in gs://cgan-cloud-run` | (with `--upload`) SEWAA has the file already | 10 |
| `WAIT … not published yet` | ECMWF has not released the last lead time yet; try later | 11 |
| `LATER … early attempt from AWS failed` | AWS was busy; it will use Google Cloud next time | 12 |
| `FAILED …` | an error; read the message | 1 |

ECMWF releases a run's data about 9–10 hours after the run time, and the Google Cloud copy follows 35 minutes to 2 hours later. So the 00z 6h file can be made from about 10:30 UTC, and the 00z 24h file from about 12:00 UTC.

Other commands on the virtual store:

```bash
.venv/bin/python sewaa_ifs.py 2026120800 --complete      # add the whole run (once ECMWF has published it)
.venv/bin/python sewaa_ifs.py 2026120800 --repoint aws   # point that run's references at AWS
.venv/bin/python sewaa_ifs.py 2026120800 --repoint gcs   # ... and back at Google Cloud
```

## 3. Put files in SEWAA's bucket

```bash
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account-key.json
.venv/bin/python sewaa_ifs.py 2026120800 --product 6h --upload
```

`--upload` first looks in `gs://cgan-cloud-run/forecasts/IFS_6h_forecast_data/` (`IFS_24h_forecast_data` for 24h):
- **If the file is already there** (normally Oxford's), it does nothing.
- **Otherwise** it makes the file and uploads it **create-only**: if a file appears in the meantime, ours is not written. Oxford's file is never replaced.

Our files carry the object metadata `source=ecmwf-open-data-gik`, so they can be told apart.

The key needs permission to read and create objects in the bucket ("Storage Object Viewer" and "Storage Object Creator"). On a Google Cloud machine with its own service account, you can leave `GOOGLE_APPLICATION_CREDENTIALS` unset. Another bucket or folder: set `SEWAA_BUCKET` and `SEWAA_BUCKET_PATH`.

## 4. Run it every hour

`sewaa_hourly.sh` handles the runs of the last 48 hours: it makes the files (§3) and completes the runs in the virtual store. It's safe to run as often as you like, because finished work is skipped:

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
- Lines starting with `!!!!` are failures. Everything else (`SKIP`, `WAIT`, `LATER`) is normal.

## 5. How it works

For one file, `sewaa_ifs.py`:

1. **Adds the run to the virtual store.** It reads the small `.index` files ECMWF publishes next to each GRIB2 file, and writes one reference per message into the run's place in the store (group `0p1/<HH>z`, the run's index on the time axis). That's every parameter and level, every lead time up to the file's last one, all 51 members: about 172,000 references for a 6h file. A cGAN field missing from the index stops the run here, before anything is downloaded.
2. **Realizes the 14 cGAN fields.** For each message, through its reference, one HTTP range request fetches the first part of the message, which holds the rows from 90°N down to 15°S. That's about 60 % of the message, instead of whole files of several GB. It is decoded with libaec, cut to the East Africa box (15°S–25°N, 19–55°E), and written into the realized store.
3. **Checks:**
   - 8 random messages, read whole **through the virtual store** (Icechunk fetches the bytes, gribberish decodes them), must equal the realized store **exactly**;
   - every value is finite;
   - the members differ;
   - accumulated fields never decrease.
4. **Writes the NetCDF from the realized store:**
   - **ensemble mean and standard deviation** over the 51 members, on the 0.1° grid (sample SD, `ddof=1`);
   - **onto the cGAN's 384 × 352 grid,** each point the mean of the 4 surrounding points;
   - **tp, cp and ssr** turned into 6-hour increments first.

   The file records the virtual store, the run's time index and the bucket used (`virtual_store`, `virtual_store_references`).

The 14 fields:

| | |
|---|---|
| Moisture and cloud | `tcwv` total column water vapour · `tcw` total column water · `tclw` cloud liquid water · `tciw` cloud ice water · `tcrw` rain water · `mcc` medium cloud cover |
| Precipitation and energy | `tp` total precipitation · `cp` convective precipitation · `cape` convective available potential energy · `ssr` surface net solar radiation |
| Dynamics and surface | `u700`, `v700` wind at 700 hPa · `sp` surface pressure · `t2m` 2 m temperature |

**Where the data come from:** Google Cloud (`gs://ecmwf-open-data`) when it has the run. AWS (`s3://ecmwf-forecasts`) has it about 40 minutes earlier, but it throttles requests just when a new run comes out. So AWS is only tried as an early attempt, and the run is re-pointed to Google as soon as AWS fails and Google has the data. Google Cloud's one-hour cache is bypassed, so a file ECMWF re-publishes is never read half old, half new.

**Looking inside the virtual store:**

```python
import sys; sys.path.insert(0, ".")
import sewaa_ifs, zarr
repo = sewaa_ifs.open_store("virtual-store/ecmwf-ifs-0p1-vd")
g = zarr.open_group(repo.readonly_session("main").store, path="0p1/00z", mode="r")
print(g["time"][:])                                   # the runs (hours since 1970)
print(g.attrs["steps_written"], g.attrs["references_on"])   # per run: lead times in, bucket
print(sorted(g.array_keys())[:10], g["u"].shape)      # (runs, 51, lead times, 14 levels, 1801, 3600)
print([c.message for c in repo.ancestry(branch="main")][:5])   # what was added, re-pointed, when
x = g["t2m"][0, 0, 0]                                 # downloads that one whole message from ECMWF
```

**Settings** such as the box, the fields, the lead times, the bucket and the number of parallel downloads are the constants at the top of `sewaa_ifs.py`.

## 6. Testing a change

Make a file with your changed script, then compare it with one made before:

```bash
.venv/bin/python sewaa_ifs.py 2026120706 --product 6h --outdir /tmp/new --store /tmp/new/vd
.venv/bin/python tools/compare_nc.py old/cgan-ifs-6h-ens/IFS_20261207_06Z.nc /tmp/new/cgan-ifs-6h-ens/IFS_20261207_06Z.nc
```

`32/32 variables identical` means nothing changed in the numbers. The compact version gives files identical to the full pipeline in the parent folder (`compact/VALIDATION.md`).

## 7. Differences from the vendored grib-index-kerchunk code

The virtual store is written by `sewaa_ifs.py` itself, not by grib-index-kerchunk's builder. The reference point is the vendored code in the parent folder: `../step1_build_virtual.py` and `../build_ecmwf_icechunk.py` (from `grib-index-kerchunk/ecmwf/gcs-source/index_to_icechunk.py` and `ecmwf/icechunk-par/build_ecmwf_icechunk.py`) and `../grids.py`.

**The same as the vendored code:**

| | |
|---|---|
| Groups | `0p1/00z`, `0p1/06z`, `0p1/12z`, `0p1/18z`; time axis grown by append (`time_mode = "append"`) |
| Coordinates | `time` int64 hours since 1970-01-01; `number` int16 (0 = control); `step` int32, 85 lead times for 00z/12z and 49 for 06z/18z; `isobaricInhPa` the 14 levels 10–1000 hPa; `latitude` 90 → −90 and `longitude` −180 → 179.9 at 0.1° |
| Data arrays | one per parameter, named by shortName (`2t` → `t2m`, `10u` → `u10`, `10v` → `v10`, `_sfc` suffix if the name is also on pressure levels); surface `(time, number, step, latitude, longitude)`, pressure levels `(…, step, isobaricInhPa, …)`; one chunk per GRIB2 message; `GribberishCodec`, no compression, NaN fill |
| References | from the `.index` files; the control from `oper`, members 1–50 from `enfo`; a duplicate key keeps the last line |
| Repository | both buckets registered as virtual chunk containers (`s3://ecmwf-forecasts/`, `gs://ecmwf-open-data/`; the vendored step1 already did this); manifests split along `time`, one run per manifest |
| Partial run | written on the run's full lead-time axis, the rest left empty (as `step1 --max-step`) |

**Changed:**

| | Vendored code | `sewaa_ifs.py` |
|---|---|---|
| Soil parameters `sot`, `vsw` | the 4 soil levels share one key, so only the **last** line of the `.index` (layer 4) is kept, silently | kept as 4 layers: arrays get a `soilLayer` dimension, and each group a `soilLayer` coordinate. 5,814 more references per 6h run. A reader expecting the vendored 5-D shape for these two arrays sees 6-D |
| A run already in the group | refused: `already in group` (append mode) | **re-written at its own time index**: to extend a partial run to the complete one (`--complete`), or to re-point it to the other bucket. The vendored workflow needed separate throwaway "early" stores for partial runs |
| Which bucket a run points at | not recorded; references are `gs://` (the parent's `--refs-on aws` was only for throwaway early stores) | recorded per run in the group attributes (`references_on`: date → bucket), with `steps_written` (date → last lead time written). Re-pointing (`--repoint`, or automatic when AWS throttles) re-writes the run's references as a new commit |
| Array attributes | `grib_shortName` | `grib_shortName` and `levtype` |
| Grid, lead times, levels | read from `grids.py` and `build_ecmwf_icechunk.py` (single source of truth) | the same values, written as constants at the top of `sewaa_ifs.py`. If grib-index-kerchunk ever changes them, the two must be brought back in step by hand |
| `.index` reads | GCS (the parent's copy also does GCS-first with AWS fallback and skips GCS's cache) | GCS, or AWS first for an early attempt; GCS's cache is skipped |
| Concurrent writers | not guarded | a lock file (`ecmwf-ifs-0p1-vd.lock`) around every write |
| Commit messages | `0p1/06z 20261115: 51 members, N refs from .index on GCS (time index i)` | `0p1/06z 20261115 (time index i): lead times 0..54 h on gs://…, N references`, or `…re-pointed from s3://… to gs://…` |

**Checks of the vendored code not carried over:**

| Vendored check | In `sewaa_ifs.py` |
|---|---|
| step1 `--verify`: 24 (8 in the daily run) random chunks of **any** parameter, read through the store, compared with a direct decode, right after writing | 8 random messages of the **14 cGAN fields**, read through the store and compared with the realized store, after realization. Other parameters' references are not read back |
| "members uneven": every perturbed member must have the same number of references, for all parameters | only the 14 cGAN fields must be complete for all 51 members, at the file's lead times |
| `check_coords`: refuse to append into a group whose latitude/longitude disagree with `grids.py`, and `step` axis equal | not checked: the group's coordinates are written once, when the group is created |

**Not supported** (in the vendored code, not here):
- a preallocated time axis (`--create-schema`, `time_mode = "preallocated"`);
- the parity check against stage-1 pars (`--parity-pars`);
- stores on GCS or S3 (only a local directory here);
- eras other than 0.1° (0p25, 0p4-beta).

**The realized store and the NetCDF** follow the parent folder's step4 and step6, with the same arithmetic, so the files are identical. The realized store has no `time` coordinate array (step4 writes one), and its attributes differ.

**Publishing:** the store here is local and not published. The parent folder's `vd_append_publish.sh` keeps a separate public store on source.coop, written by the vendored code.

*Data: ECMWF open data, CC BY 4.0. "Contains ECMWF open data. Source: www.ecmwf.int." · ICPAC, SEWAA / ACRIFI*
