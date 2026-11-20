# SEWAA's operational cGAN chain against ours: inputs and forecasts, 20261020 – 20261118

**Question.** Can the IFS input files made here from the ECMWF open data (`ifs-0p1-gik`, the "GIK method") take the place of the Oxford files that SEWAA's operational cGAN uses now, without changing the forecasts?

**Answer: yes.**
- **The input files are the same to within ~2% of each field's spread.** That covers 145 file pairs, every run of the period.
- **The forecasts come out the same.** SEWAA's own cGAN, run on the operational input and on ours with the same models and the same noise, gives forecasts that are practically identical: ensemble-mean correlation ≥ 0.9996, domain mean within ±0.8%, exceedance probabilities differing by ~0.1 percentage points (median over the domain).
- **Against the frontend's 1000-member product, ours are as close as the operational input's.** Our 20-member forecasts sit exactly as close to it as 20-member forecasts from the operational input.
- **Our input also covers runs that are missing operationally.** It covers three 6 h runs for which Oxford has no file and SEWAA shows no forecast.

---

## 1. Where SEWAA's operational inputs and forecasts are

From the bucket (inventory in [`2026-11-20-cgan-cloud-run-inventory.txt`](2026-11-20-cgan-cloud-run-inventory.txt), 22,413 objects on 2026-11-19) and from `icpac-igad/SEWAA-forecasts` (`main` @ `4fc67ef`: `cloudbuild.yaml`, `docker-compose.yml`, `run_forecast.py`):

```
Oxford  rain.physics.ox.ac.uk/ICPAC/operational/{6,24}h_accumulations/IFS_forecast_data/<year>/IFS_<date>_<HH>Z.nc
   │   (run_forecast.py IFS_SOURCES, first of three mirrors; megacorr.dynu.net, then the ICPAC data portal)
   ▼
Cloud Run jobs, image cgan-v3 (cloudbuild.yaml), bucket mounted: _FORECAST_DATA_BUCKET = cgan-cloud-run (project sewaa-416306, europe-west1)
   │   download_ifs_data() → forecasts/IFS_{6,24}h_forecast_data/
   ▼
gs://cgan-cloud-run/forecasts/IFS_6h_forecast_data/IFS_<date>_<HH>Z.nc    00z 06z 12z 18z, 2,525 files, 20250101 – today, ~49 MB
gs://cgan-cloud-run/forecasts/IFS_24h_forecast_data/IFS_<date>_00Z.nc     00z, 537 files, 20250101 – today, ~302 MB
   │   forecast_date.py (6h_accumulations/cGAN/dsrnngan, 24h_accumulations/cGAN/dsrnngan), 1000 members
   │     6 h:  datasets/imerg/6h/ICPAC-big-ensmeansd  gen_weights-0316800.h5 (14 fields, 56 channels)
   │     24 h: datasets/imerg/24h/logs_1 (day 0) / logs_5 (day 1) / logs_17 (days 2–6), field set imerg_24h (13 fields)
   ▼
gs://cgan-cloud-run/forecasts/imerg/{6h,24h}/cGAN_forecasts/GAN_<date>_<HH>Z[_v<lead>].nc   raw ensembles, kept for the day only
   │   forecast2histogram_lowRAM.py, then the raw ensemble is deleted (--delete_forecasts Y)
   ▼
gs://cgan-cloud-run/interface/imerg/counts_6h/<year>/counts_<date>_<HH>_<30|36|42|48>h.nc            4 runs a day
gs://cgan-cloud-run/interface/imerg/counts_24h/<year>/counts_<date>_00_<6|30|…|150>h.nc
gs://cgan-cloud-run/interface/imerg/ELR_predictions/24h_accumulations/<country>/…
   │   25-bin histograms of the 1000 members on the 384 × 352 frame (counts int16, num_members 1000)
   ▼
frontend: SEWAA-forecasts interface/ (nginx image cgan-v3-data-portal; the cgan-cms service mounts interface/<dataset>),
          https://cgan.icpac.net/
```

**Other folders in the bucket:**
- **CHIRPS and RFE 24 h products:** `forecasts/{chirps,rfe}/24h/cGAN_forecasts/` and `interface/{chirps,rfe}/` (from 2026-10-01), made from the same 24 h IFS file.
- **The folders before the 2026-10-26 layout change:**
  - `6h_IFS_forecasts/` and `24h_IFS_forecasts/`: 20250101 – 20261025;
  - `forecasts/imerg/{6h,24h}/IFS_forecast_data/`: 20261013 – 20261026.

  The ICPAC data portal, the third mirror (`…/cgan-data/{accum}h_accumulations/<year>/`), returns 404 for dates after 20261025. That is consistent with it serving the old folders.

**Gaps in the operational record, 20261020 06z – 20261118 18z:**

| Run | Operational input in `cgan-cloud-run` | On Oxford | Frontend product | Ours |
|---|---|---|---|---|
| 20261103 12z, 6 h | missing | 404 | **missing** | ✅ |
| 20261116 12z, 6 h | missing | 404 | **missing** | ✅ |
| 20261116 18z, 6 h | missing | 404 | **missing** | ✅ |
| 20261106 00z, 24 h | missing (Oxford never had it) | 404 | present (input taken from another mirror and not kept) | ✅ |
| 20261026 00z, 6 h | under the old path `forecasts/imerg/6h/IFS_forecast_data/` | ✅ | present | ✅ |

## 2. Our chain

`daily_sewaa.sh` (see [RUNBOOK_20261116.md](../RUNBOOK_20261116.md)) makes the same files from the ECMWF open data and puts them, in Oxford's layout, in `gs://sewaa-cgan-input-0p1-open-data/{6,24}h_accumulations/IFS_forecast_data/<year>/`. It covers every run from 20261020 06z to 20261118 18z. It goes:
1. virtual Icechunk store from the `.index` files;
2. prefix read of the 14 fields × 51 members over the box;
3. bit-exact check;
4. ensemble mean and the sample sd over 51 members on the native 0.1° grid, then the 384 × 352 frame;
5. upload.

## 3. The input files: operational against ours

`runs/compare_operational_inputs.py`, every field and valid time, for every run in both buckets: 116 files of 6 h and 29 of 24 h. Rows are in [`2026-11-20-operational-input-comparison.tsv`](2026-11-20-operational-input-comparison.tsv).

| | 6 h (116: 00z 29, 06z 30, 12z 28, 18z 29) | 24 h (00z, 29) |
|---|---|---|
| sd ratio operational/ours, median over fields | 0.9968 – 1.0015 | 0.9981 – 1.0013 |
| sd ratio, lowest / highest field | 0.906 / 1.009 | 0.968 / 1.008 |
| mean ratio, all fields (`ssr` left out) | 0.9891 – 1.0197 | 0.9945 – 1.0109 |
| RMS(mean difference) / sd of the field, median over fields | 0.020 – 0.025 | 0.020 – 0.023 |
| the same, worst field | 0.059 – 0.093 (`cp` 80, `tclw` 36) | 0.060 – 0.072 (`cp` 27, `tclw` 2) |

- **The init times behave alike:** the median RMS ratio is 0.022 at 00z, 06z, 12z and 18z.
- **The low sd values are convective precipitation (`cp`) and `tp`** on a few days (20261101–1104, 6 h). The operational sd there is 5–9% below ours, while the means agree.
- **The cause is the source data,** as in [`2026-11-13-oxford-comparison.md`](2026-11-13-oxford-comparison.md): the operational files are ready before the 0.1° open data, so they come from a different copy of the forecast.

## 4. The cGAN forecasts: operational input against ours

**Method** (`runs/cgan_paired_inference.sh`, `runs/compare_cgan_outputs.py`):
- **Model and code:** SEWAA's own `forecast_date.py` and weights (`SEWAA-forecasts` @ `4fc67ef`, code unchanged).
- **The only change** is in `forecast.yaml`: `set_seed: True` and `ensemble_members: 20`.
- **What was run:** each 00z cycle, 20261021–1118, on the operational input and on ours, with the same models and the same noise. Any difference in the forecast is the input's.
- **Products:** 6 h, 4 windows (+30 … 54 h), and 24 h, 7 lead days. That is 29 days × 11 = 319 window/lead pairs, about 1 min (6 h) and 1.3 min (24 h) of CPU per input and day.
- **Not the operational ensemble size:** 1000 members, as operations use, would take ~50× longer on this CPU. With identical noise between the two inputs, 20 members is enough to see the input's effect.

**Paired: ours against the operational input, same model and same noise** (rows in [`2026-11-20-cgan-output-comparison.tsv`](2026-11-20-cgan-output-comparison.tsv)):

| Product, window/lead | Domain mean of the ensemble mean, ours/oper (range over 29 days) | Correlation of the ensemble-mean fields (lowest) | RMS difference / sd (median) | mean \|ΔP\|, P ≥ 0.208 / ≥ 1.0 mm/h (median) |
|---|---|---|---|---|
| 6 h +30 h | 0.998 – 1.008 | 0.9996 | 0.021 | 0.0009 / 0.0004 |
| 6 h +36 h | 0.993 – 0.999 | 0.9997 | 0.018 | 0.0012 / 0.0007 |
| 6 h +42 h | 0.996 – 1.002 | 0.9997 | 0.016 | 0.0007 / 0.0004 |
| 6 h +48 h | 0.996 – 1.003 | 0.9998 | 0.015 | 0.0007 / 0.0003 |
| 24 h day 0 (+6 h) | 1.000 – 1.007 | 0.9999 | 0.008 | 0.0006 / 0.0001 |
| 24 h day 1 (+30 h) | 0.999 – 1.003 | 0.9999 | 0.009 | 0.0006 / 0.0002 |
| 24 h day 2 (+54 h) | 0.999 – 1.007 | 0.9999 | 0.009 | 0.0007 / 0.0002 |
| 24 h day 3 (+78 h) | 0.997 – 1.007 | 0.9999 | 0.010 | 0.0007 / 0.0002 |
| 24 h day 4 (+102 h) | 0.998 – 1.005 | 0.9999 | 0.010 | 0.0008 / 0.0002 |
| 24 h day 5 (+126 h) | 0.998 – 1.006 | 0.9998 | 0.011 | 0.0008 / 0.0002 |
| 24 h day 6 (+150 h) | 0.998 – 1.004 | 0.9998 | 0.010 | 0.0008 / 0.0002 |

The two inputs' input differences of ~2% of a field's spread shrink to ~1–2% in the precipitation forecast. The probability of 5 mm/day or more differs by under 0.12 percentage points, as a domain mean.

**Against the operational product on the frontend** (1000 members, different noise). These are probabilities read from the `interface/imerg/counts_*` files, compared with each 20-member run, median over 29 days:

| Product, window/lead | P ≥ 0.208 mm/h, domain mean: operational 1000 / oper-input 20 / ours 20 | Correlation with the operational P field: oper-input / ours (≥ 0.208) | the same, ≥ 1.0 mm/h |
|---|---|---|---|
| 6 h +30 h | 0.0854 / 0.0861 / 0.0861 | 0.9447 / 0.9447 | 0.8812 / 0.8806 |
| 6 h +36 h | 0.1153 / 0.1149 / 0.1147 | 0.9599 / 0.9596 | 0.8959 / 0.8949 |
| 6 h +42 h | 0.0749 / 0.0762 / 0.0760 | 0.9331 / 0.9329 | 0.8558 / 0.8555 |
| 6 h +48 h | 0.0698 / 0.0703 / 0.0703 | 0.9398 / 0.9396 | 0.8827 / 0.8829 |
| 24 h day 0 | 0.0898 / 0.0917 / 0.0918 | 0.9556 / 0.9555 | 0.7966 / 0.7967 |
| 24 h day 1 | 0.0857 / 0.0856 / 0.0859 | 0.9510 / 0.9511 | 0.7701 / 0.7705 |
| 24 h day 2 | 0.0887 / 0.0902 / 0.0903 | 0.9539 / 0.9538 | 0.7794 / 0.7801 |
| 24 h day 3 | 0.0976 / 0.0943 / 0.0943 | 0.9507 / 0.9507 | 0.7434 / 0.7425 |
| 24 h day 4 | 0.0910 / 0.0916 / 0.0919 | 0.9445 / 0.9442 | 0.7724 / 0.7702 |
| 24 h day 5 | 0.0938 / 0.0880 / 0.0883 | 0.9369 / 0.9366 | 0.7050 / 0.7036 |
| 24 h day 6 | 0.0932 / 0.0927 / 0.0929 | 0.9376 / 0.9376 | 0.7316 / 0.7318 |

**Ours is as close to the frontend product as the operational input is.** For every window and lead, our 20-member forecast agrees with the 1000-member operational product to the same degree as a 20-member forecast from the operational input itself; the correlations agree to the third decimal. What separates both from the frontend product is the ensemble size (20 against 1000) and the noise, not the input.

## 5. Conclusions

1. **The forecasts come out the same.** Replacing Oxford's input with ours changes SEWAA's cGAN forecasts by about 1–2% of their spatial variability in the ensemble mean, and by under 0.12 percentage points in exceedance probability. That holds for every 6 h window and 24 h lead day over 29 days, and is far below the spread between ensemble members.
2. **Ours covers runs that are missing operationally.** In this period Oxford has no file for three 6 h runs (20261103 12z, 20261116 12z, 20261116 18z), and SEWAA shows no forecast for them; our bucket has all three. Oxford also has no 24 h file for 20261106.
3. **What remains for operation** is in [RUNBOOK_20261116.md](../RUNBOOK_20261116.md) §8 and [`2026-11-13-operational-readiness.md`](2026-11-13-operational-readiness.md):
   - public read on `sewaa-cgan-input-0p1-open-data`;
   - the timer for all four runs;
   - the `run_forecast.py` change (`sewaa-forecasts-pr/make_patch.sh`, best with `keep-oxford`, so ours fills Oxford's gaps from day one).

## Reproduce

```bash
export GOOGLE_APPLICATION_CREDENTIALS=~/sewaa-coiled-data.json      # read access to cgan-cloud-run
# inputs
python runs/compare_operational_inputs.py --ours /srv/state/ifs0p1/nc9 --tsv inputs.tsv 2026102006 ... 2026111818
# forecasts: a copy of SEWAA-forecasts with forecast.yaml set_seed: True, ensemble_members: 20
W=<copy> OURS=/srv/state/ifs0p1/nc9 OUT=/srv/state/ifs0p1/work/gan bash runs/cgan_paired_inference.sh 20261021 ... 20261118
python runs/compare_cgan_outputs.py --gan /srv/state/ifs0p1/work/gan --tsv cgan.tsv 20261021 ... 20261118
```
