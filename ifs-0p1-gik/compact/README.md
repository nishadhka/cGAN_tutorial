# SEWAA cGAN IFS input from the ECMWF open data: the compact version

Two scripts make the input files that ICPAC's operational cGAN rainfall forecasts read, from the free **ECMWF open data** (IFS ensemble, 0.1°, 51 members), and put them in SEWAA's bucket whenever Oxford's file is missing.

| File | What it is |
|---|---|
| `sewaa_ifs.py` | makes **one** file: `python sewaa_ifs.py 2026120800 --product 6h` |
| `sewaa_hourly.sh` | runs once an hour, calls `sewaa_ifs.py` for every run of the last 48 h |
| `requirements.txt` | the seven Python packages needed |
| `systemd/` | the hourly timer, for a Linux machine |
| `tools/compare_nc.py` | compares two files variable by variable (to test a change) |

No cluster, no Dask and no database: one Python process, about 2 GB of memory (2.06 GB measured for the 24h file), a few hundred MB of disk.

> **⚠ A virtual Icechunk store is created on your disk for every file made.**
> Before downloading anything, `sewaa_ifs.py` builds a *virtual* Icechunk store of the run in `virtual-store/<run>-<product>/`, next to the script (change it with `--vd-dir`).
> - **What's in it:** a *reference* (which ECMWF file, at which byte, how long) to **every** GRIB2 message of the run, up to the product's last lead time: all 58 parameters (surface, 14 pressure levels, 4 soil levels), all 51 members, every lead time. That's about 172,000 references and 3.3 MB on disk for 6h, and 488,000 references and 9.7 MB for 24h. The references come from ECMWF's `.index` files, and the store holds no weather data.
> - **Which bucket it points at:** recorded in the store as `references_on`. Normally that's Google Cloud (`gs://ecmwf-open-data`); for an early attempt before Google has the run, it's AWS (`s3://ecmwf-forecasts`). Both buckets hold the same files, so the store can be **re-pointed**. If AWS throttles during a run and Google has the data by then, the script moves every reference to Google as a new commit (`SWITCH`, `REPOINT`) and carries on. By hand: `--repoint gcs` or `--repoint aws`.
> - **How it's used:** all the next steps work from it. The download reads each of the 14 cGAN fields through its reference, and the final check reads 8 messages whole *through the store* and compares them with the download.
> - **If it can't be built** (a cGAN field or member missing from ECMWF's index), the run stops there with an error, before anything is downloaded.
> - **It stays on your machine:** nothing is published. The hourly script deletes stores older than `KEEP_DAYS` (30 days). You can delete the folder at any time; it's rebuilt on the next run.
> - **You can open it** to inspect it, as shown in §5.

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

It first builds the local virtual store, `virtual-store/2026120800-6h/`, and prints a `VIRTUAL` line saying so. The file then appears as `nc/cgan-ifs-6h-ens/IFS_20261208_00Z.nc` (6h) or `nc/cgan-ifs-7d-ens/IFS_20261208_00Z.nc` (24h). A 6h file takes about 2 minutes and a 24h file about 7–10 minutes; most of that is waiting for downloads.

The output tells you what happened:

| Line | Meaning | Exit status |
|---|---|---|
| `MAKE … from Google Cloud`, `VIRTUAL …` (the local store), then `wrote …` | made | 0 |
| `SWITCH …`, `REPOINT …`, then `wrote …` | AWS throttled; the store was re-pointed to Google Cloud and the file made from there | 0 |
| `SKIP … already in gs://cgan-cloud-run` | (with `--upload`) SEWAA has the file already | 10 |
| `WAIT … not published yet` | ECMWF has not released the last lead time yet; try later | 11 |
| `LATER … early attempt from AWS failed` | AWS was busy; it will use Google Cloud next time | 12 |
| `FAILED …` | an error; read the message | 1 |

ECMWF releases a run's data about 9–10 hours after the run time, and the Google Cloud copy follows 35 minutes to 2 hours later. So the 00z 6h file can be made from about 10:30 UTC, and the 00z 24h file from about 12:00 UTC.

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

`sewaa_hourly.sh` does everything for the last 48 hours of runs. It's safe to run as often as you like, because finished files are skipped:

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

This is the "grib-index-kerchunk" idea.

1. **It builds the virtual Icechunk store** (local, see the caution at the top). It reads the small `.index` files ECMWF publishes next to each GRIB2 file, and writes one reference per message into `virtual-store/<run>-<product>/`. That's every parameter and level of the run, for every lead time up to the product's last: about 172,000 references for 6h, all pointing at one bucket.

Then, for each message of the 14 cGAN fields, through its reference in the store:

2. **It downloads only the start of the message.** One HTTP range request fetches the first part, which holds the rows from 90°N down to 15°S. About 60 % of the message, instead of whole files of several GB.
3. **It decodes it** with libaec and cuts out the East Africa box (15°S–25°N, 19–55°E).

Then, field by field:
- **Ensemble mean and standard deviation** over the 51 members, on the 0.1° grid. The standard deviation is the sample one, `ddof=1`.
- **Onto the cGAN's 384 × 352 grid,** each point the mean of the 4 surrounding points.
- **tp, cp and ssr** are turned into 6-hour increments first.

Before writing, it checks:
- 8 random messages, read whole **through the virtual store** (Icechunk fetches the bytes, gribberish decodes them), equal the partial read **exactly**;
- every value is finite;
- the members differ;
- accumulated fields never decrease.

**Opening a virtual store** (for the curious):

```python
import icechunk, zarr
repo = icechunk.Repository.open(icechunk.local_filesystem_storage("virtual-store/2026120800-6h"))
g = zarr.open_group(repo.readonly_session("main").store, mode="r")
print(g.attrs["references_on"])                  # the bucket the references point at
print(list(g["sfc"].array_keys())[:5], list(g["pl"].array_keys()))   # parameters by level type
print(g["pl/u"].shape, g["pl/u"].attrs["levels"])  # (lead times, 51, 14 levels, 1801, 3600), hPa
print([c.message for c in repo.ancestry(branch="main")])   # history, including any re-pointing
```

Reading a value, such as `g["sfc/2t"][0, 0]`, downloads that whole message from ECMWF through its reference. To do that, open the repository with the anonymous credentials used in `build_virtual_store()`.

The 14 fields:

| | |
|---|---|
| Moisture and cloud | `tcwv` total column water vapour · `tcw` total column water · `tclw` cloud liquid water · `tciw` cloud ice water · `tcrw` rain water · `mcc` medium cloud cover |
| Precipitation and energy | `tp` total precipitation · `cp` convective precipitation · `cape` convective available potential energy · `ssr` surface net solar radiation |
| Dynamics and surface | `u700`, `v700` wind at 700 hPa · `sp` surface pressure · `t2m` 2 m temperature |

**Where the data come from:** Google Cloud (`gs://ecmwf-open-data`) when it has the run. AWS (`s3://ecmwf-forecasts`) has it about 40 minutes earlier, but it throttles requests just when a new run comes out. So AWS is only tried as an early attempt, and Google Cloud is used as soon as it has the data. Google Cloud's one-hour cache is bypassed, so a file ECMWF re-publishes is never read half old, half new.

**Settings** such as the box, the fields, the lead times, the bucket and the number of parallel downloads are the constants at the top of `sewaa_ifs.py`.

## 6. Testing a change

Make a file with your changed script, then compare it with one made before:

```bash
.venv/bin/python sewaa_ifs.py 2026120706 --product 6h --outdir /tmp/new
.venv/bin/python tools/compare_nc.py old/cgan-ifs-6h-ens/IFS_20261207_06Z.nc /tmp/new/cgan-ifs-6h-ens/IFS_20261207_06Z.nc
```

`32/32 variables identical` means nothing changed in the numbers.

This compact version was checked on 2026-12-08 against the files of the full pipeline in the parent folder (`../daily_sewaa.sh`, `../run_local.sh`, steps 1–7). The files were identical for 6h runs at all four run times and for 24h runs (`compact/VALIDATION.md`).

## 7. Optional: the public virtual store on source.coop

The parent folder also keeps a public virtual Icechunk store of the whole open-data run on source.coop (`../vd_append_publish.sh`, `../SEWAA_OPERATIONAL_ROUTINE.md` §11). SEWAA's input files do not need it. To keep it updated from the hourly firing, set `VD_PUBLISH=1`. It needs the parent folder's environment (icechunk) and a `source-coop login`.

*Data: ECMWF open data, CC BY 4.0. "Contains ECMWF open data. Source: www.ecmwf.int." · ICPAC, SEWAA / ACRIFI*
