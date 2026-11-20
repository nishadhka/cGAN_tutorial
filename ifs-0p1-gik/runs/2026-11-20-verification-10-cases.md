# Verification on 10 cases: the GIK input against SEWAA's operational input, and the cGAN forecasts from both

**Outcome: our input passes for every case.**
- **Inputs:** our input file matches SEWAA's operational one (Oxford's, from `gs://cgan-cloud-run`) to within ~2% of each field's spread.
- **Forecasts:** SEWAA's own cGAN, run on both inputs with the same models and the same noise, 50 members, gives forecasts that agree to an ensemble-mean correlation of **≥ 0.9993**, a domain mean within **-0.8% … +0.8%**, and exceedance probabilities within **0.17 percentage points**.
- **Against the frontend's 1000-member product,** the forecast from our input is as close as the forecast from the operational input. The correlations differ by -0.0005 … +0.0002.

This covers all four run times (00z, 06z, 12z, 18z) and both products. It extends [`2026-11-20-operational-vs-gik-intercomparison.md`](2026-11-20-operational-vs-gik-intercomparison.md), which had 29 days at 00z with 20 members.

## Cases

Ten runs spread over 20261021–1117, with every run time present. Each has the 6 h product (4 windows, +30 … 54 h); the two 00z runs also have the 24 h product (7 lead days):

`2026102106 2026102512 2026102918 2026110200 2026110506 2026110812 2026111018 2026111300 2026111506 2026111712`

## 1. The input files (`compare_operational_inputs.py`)

**Columns:**
- **sd:** median over fields of the sd ratio operational/ours, with the lowest and highest field.
- **mean:** range over fields of the mean ratio.
- **rms:** RMS(mean difference) / sd of the field, median over fields and worst field.

| Run | File | sd | mean | rms |
|---|---|---|---|---|
| 20261021 06z | 6h | 1.0003 (0.951–1.008) | 0.9985–1.0062 | 0.023 / 0.067 `tclw` |
| 20261025 12z | 6h | 0.9990 (0.970–1.008) | 0.9987–1.0082 | 0.023 / 0.083 `cp` |
| 20261029 18z | 6h | 0.9982 (0.979–1.008) | 0.9985–1.0081 | 0.022 / 0.084 `cp` |
| 20261102 00z | 6h | 0.9979 (0.926–1.008) | 0.9981–1.0168 | 0.023 / 0.078 `cp` |
| 20261102 00z | 24h | 0.9994 (0.970–1.008) | 0.9984–1.0088 | 0.023 / 0.070 `cp` |
| 20261105 06z | 6h | 0.9992 (0.972–1.008) | 0.9966–1.0055 | 0.024 / 0.065 `tclw` |
| 20261108 12z | 6h | 1.0015 (0.990–1.008) | 0.9978–1.0104 | 0.022 / 0.076 `cp` |
| 20261110 18z | 6h | 1.0005 (0.991–1.007) | 0.9942–1.0043 | 0.021 / 0.061 `tclw` |
| 20261113 00z | 6h | 0.9986 (0.982–1.007) | 0.9985–1.0092 | 0.021 / 0.087 `cp` |
| 20261113 00z | 24h | 0.9995 (0.988–1.007) | 0.9993–1.0088 | 0.021 / 0.071 `cp` |
| 20261115 06z | 6h | 0.9996 (0.980–1.008) | 0.9964–1.0072 | 0.021 / 0.070 `tclw` |
| 20261117 12z | 6h | 0.9983 (0.962–1.008) | 0.9978–1.0116 | 0.022 / 0.070 `cp` |

All 12 files agree to within ~2% of a field's spread (median). The worst field is always convective precipitation `cp` or cloud liquid water `tclw`, at 6–9%: the operational files come from a different copy of the same forecast (README §11).

## 2. The cGAN forecasts (`cgan_paired_inference.sh`, `compare_cgan_outputs.py`)

**How they were made:**
- SEWAA-forecasts `forecast_date.py` and weights (`main` @ `4fc67ef`, code unchanged).
- `forecast.yaml`: `set_seed: True`, **50 members**.
- The same model and noise for both inputs.
- 6 h: `datasets/imerg/6h/ICPAC-big-ensmeansd` @ 316800. 24 h: `datasets/imerg/24h/logs_1`, `logs_5`, `logs_17` by lead day.

**Columns:**
- **ratio, corr, rms:** paired, ours against the operational input, on the ensemble-mean precipitation. rms is relative to the operational field's spatial sd.
- **max |ΔP|:** the largest, over the windows, domain-mean difference in P(rate ≥ 0.208 / ≥ 1.0 mm/h).
- **corr with frontend:** correlation of each forecast's probability field with the operational 1000-member product (`interface/imerg/counts_*`), mean over the windows, operational input / ours.

| Run | Product | ratio | corr (lowest) | rms (largest) | max \|ΔP\| ≥0.208 / ≥1.0 | corr with frontend, P ≥ 0.208: oper / ours | P ≥ 1.0: oper / ours |
|---|---|---|---|---|---|---|---|
| 20261021 06z | 6h +30…48 h (4) | 0.997–1.005 | 0.9993 | 0.040 | 0.0011 / 0.0007 | 0.9822 / 0.9819 | 0.9579 / 0.9574 |
| 20261025 12z | 6h +30…48 h (4) | 0.995–1.002 | 0.9998 | 0.019 | 0.0014 / 0.0009 | 0.9800 / 0.9799 | 0.9500 / 0.9496 |
| 20261029 18z | 6h +30…48 h (4) | 0.993–1.003 | 0.9997 | 0.024 | 0.0012 / 0.0007 | 0.9684 / 0.9682 | 0.9219 / 0.9214 |
| 20261102 00z | 6h +30…48 h (4) | 0.996–1.003 | 0.9997 | 0.025 | 0.0007 / 0.0004 | 0.9657 / 0.9655 | 0.9229 / 0.9224 |
| 20261102 00z | 24h days 0–6 (7) | 1.000–1.007 | 0.9999 | 0.013 | 0.0007 / 0.0001 | 0.9683 / 0.9683 | 0.8107 / 0.8106 |
| 20261105 06z | 6h +30…48 h (4) | 0.997–1.004 | 0.9997 | 0.025 | 0.0010 / 0.0006 | 0.9735 / 0.9734 | 0.9339 / 0.9337 |
| 20261108 12z | 6h +30…48 h (4) | 0.993–1.001 | 0.9998 | 0.021 | 0.0017 / 0.0011 | 0.9747 / 0.9746 | 0.9404 / 0.9401 |
| 20261110 18z | 6h +30…48 h (4) | 0.992–0.998 | 0.9999 | 0.018 | 0.0016 / 0.0013 | 0.9830 / 0.9829 | 0.9585 / 0.9583 |
| 20261113 00z | 6h +30…48 h (4) | 0.995–1.000 | 0.9998 | 0.019 | 0.0013 / 0.0008 | 0.9709 / 0.9707 | 0.9239 / 0.9235 |
| 20261113 00z | 24h days 0–6 (7) | 1.000–1.002 | 0.9999 | 0.011 | 0.0008 / 0.0002 | 0.9748 / 0.9747 | 0.8564 / 0.8560 |
| 20261115 06z | 6h +30…48 h (4) | 0.993–1.000 | 0.9999 | 0.018 | 0.0013 / 0.0008 | 0.9802 / 0.9802 | 0.9506 / 0.9504 |
| 20261117 12z | 6h +30…48 h (4) | 0.997–1.008 | 0.9998 | 0.019 | 0.0010 / 0.0005 | 0.9733 / 0.9733 | 0.9337 / 0.9337 |

**Over all 54 windows and leads:**
- **Ensemble-mean ratio:** 0.992 – 1.008.
- **Correlation:** ≥ 0.9993.
- **RMS difference:** 0.016 of the field's sd (median), 0.040 at most.
- **Probability of ≥ 5 mm/day:** within 0.17 percentage points.
- **Correlation with the frontend product:** ours minus operational input is -0.0005 … +0.0002 for P ≥ 0.208 mm/h, and -0.0015 … +0.0015 for P ≥ 1.0 mm/h.

The 50-member forecasts sit closer to the 1000-member frontend product than the 20-member ones did (correlation ~0.95–0.99 against ~0.93–0.96, for P ≥ 0.208 mm/h). They are still equally close from either input.

## 3. Conclusion

At all four run times and for both products, the GIK input gives SEWAA's cGAN the same forecast as the operational Oxford input, within ~2% in the ensemble mean and under 0.2 percentage points in probability. The input differences of ~2% of a field's spread do not grow through the model; they shrink. Our input can serve as an equivalent alternative to Oxford's.

Data: [`2026-11-20-verify10-inputs.tsv`](2026-11-20-verify10-inputs.tsv), [`2026-11-20-verify10-cgan.tsv`](2026-11-20-verify10-cgan.tsv). Time on this machine (8 vCPU, no GPU): ~130 s per 6 h run and input, ~115 s per 24 h run (7 leads) at 50 members.
