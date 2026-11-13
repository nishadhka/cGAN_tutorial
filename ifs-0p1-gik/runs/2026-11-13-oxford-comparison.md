# Our SEWAA IFS files compared with Oxford's, 20261022–1112 00z

Oxford's `IFS_<date>_00Z.nc` is the first source in icpac-igad/SEWAA-forecasts `run_forecast.py` (`IFS_SOURCES`), the input the operational cGAN jobs use today. This compares it, day by day, with the file of ours for the same day, to show whether ours can replace it.
- **Ours:** `step6_sewaa_netcdf.py` at `4e3acc4`, regenerated 2026-11-09 for 20261021–1108 and made by `daily_sewaa.sh` for 20261109–1112.
- **The comparison:** `runs/compare_oxford_days.py` (with `compare_with_oxford.py`) downloads Oxford's 6 h and 24 h files, compares every field and valid time, and deletes the download. The rows are in [`2026-11-13-oxford-comparison.tsv`](2026-11-13-oxford-comparison.tsv).
- **Coverage:** 22 days × 2 files, except that Oxford has no 24 h file for 20261106: 43 pairs.

Timing, Oxford's routine (4 runs a day for 6 h) and what is still needed to replace it: [`2026-11-13-operational-readiness.md`](2026-11-13-operational-readiness.md).

## Result

**Ours can replace Oxford's.**
- **Layout:** the same dimensions, variables, frame and valid times.
- **Means:** agree within 1.7% for every field (within 1% on most days).
- **sd:** the median sd ratio is within 0.3% of 1 on every day.
- **What differs:** the field means differ by about 2% of each field's spread (median over fields). That reaches ~6–8% for convective precipitation `cp` (and `tclw` on 3 days), the field with the most small-scale detail. Oxford's files are ready ~5 h before the 0.1° open data, so they are built from a different copy of the same forecast, and the grid or interpolation differs a little.

| | 6 h files (22) | 24 h files (21) |
|---|---|---|
| sd ratio, median over fields | 0.9972 – 1.0003 | 0.9981 – 1.0013 |
| sd ratio, lowest / highest field | 0.926 / 1.009 | 0.968 / 1.008 |
| mean ratio, all fields (`ssr` left out) | 0.9891 – 1.0168 | 0.9945 – 1.0099 |
| RMS(mean difference) / sd of the field, median over fields | 0.021 – 0.025 | 0.020 – 0.023 |
| the same, worst field | 0.059 – 0.080 (`cp` 19 days, `tclw` 3) | 0.062 – 0.072 (`cp` every day) |

**The low sd values in the 6 h file are precipitation.** On 20261101–1104, 6 h, Oxford's sd of `cp` is 5–7% below ours, and `tp` ~5%. On 20261102, for example, the sd ratio is `cp` 0.927 and `tp` 0.946, while the mean ratio is `cp` 1.003 and `tp` 1.004. Every other field is within 1.5% that day. On the other days the lowest field is within 3.5% (20261031: 0.965).

## Day by day

sd: median over fields of the sd ratio (Oxford/ours), with the lowest and highest field. mean: range over fields of the mean ratio. rms: median / worst field of RMS(mean difference) relative to the field's sd, and the worst field.

| date | 6 h sd | 6 h mean | 6 h rms | 24 h sd | 24 h mean | 24 h rms |
|---|---|---|---|---|---|---|
| 20261022 | 1.0002 (0.967–1.008) | 0.9981–1.0070 | 0.023 / 0.061 `tclw` | 1.0003 (0.987–1.008) | 0.9988–1.0084 | 0.022 / 0.062 `cp` |
| 20261023 | 0.9995 (0.977–1.008) | 0.9974–1.0124 | 0.023 / 0.059 `tclw` | 1.0004 (0.987–1.008) | 0.9989–1.0083 | 0.022 / 0.068 `cp` |
| 20261024 | 0.9982 (0.977–1.008) | 0.9976–1.0108 | 0.021 / 0.077 `cp` | 0.9997 (0.983–1.008) | 0.9973–1.0085 | 0.021 / 0.067 `cp` |
| 20261025 | 1.0003 (0.971–1.008) | 0.9988–1.0101 | 0.022 / 0.080 `cp` | 1.0011 (0.987–1.008) | 0.9985–1.0080 | 0.021 / 0.070 `cp` |
| 20261026 | 0.9989 (0.984–1.008) | 0.9981–1.0062 | 0.023 / 0.076 `cp` | 0.9999 (0.987–1.007) | 0.9975–1.0075 | 0.022 / 0.071 `cp` |
| 20261027 | 0.9992 (0.977–1.007) | 0.9984–1.0076 | 0.023 / 0.064 `cp` | 0.9996 (0.986–1.007) | 0.9985–1.0088 | 0.022 / 0.064 `cp` |
| 20261028 | 0.9995 (0.976–1.007) | 0.9963–1.0061 | 0.022 / 0.063 `cp` | 0.9994 (0.983–1.008) | 0.9989–1.0084 | 0.021 / 0.066 `cp` |
| 20261029 | 0.9978 (0.976–1.007) | 0.9961–1.0069 | 0.022 / 0.065 `cp` | 0.9988 (0.980–1.008) | 0.9981–1.0077 | 0.022 / 0.065 `cp` |
| 20261030 | 0.9972 (0.971–1.008) | 0.9977–1.0123 | 0.023 / 0.077 `cp` | 0.9987 (0.975–1.008) | 0.9969–1.0099 | 0.022 / 0.071 `cp` |
| 20261031 | 0.9978 (0.965–1.008) | 0.9971–1.0069 | 0.023 / 0.075 `cp` | 0.9998 (0.969–1.008) | 0.9982–1.0094 | 0.022 / 0.072 `cp` |
| 20261101 | 1.0003 (0.947–1.008) | 0.9980–1.0099 | 0.022 / 0.076 `cp` | 0.9987 (0.968–1.008) | 0.9982–1.0090 | 0.022 / 0.071 `cp` |
| 20261102 | 0.9979 (0.926–1.008) | 0.9981–1.0168 | 0.023 / 0.078 `cp` | 0.9994 (0.970–1.008) | 0.9984–1.0088 | 0.023 / 0.070 `cp` |
| 20261103 | 0.9984 (0.928–1.009) | 0.9953–1.0126 | 0.024 / 0.077 `cp` | 0.9981 (0.975–1.008) | 0.9981–1.0098 | 0.023 / 0.070 `cp` |
| 20261104 | 0.9978 (0.930–1.008) | 0.9931–1.0097 | 0.025 / 0.063 `cp` | 0.9994 (0.985–1.008) | 0.9987–1.0097 | 0.022 / 0.068 `cp` |
| 20261105 | 0.9997 (0.968–1.008) | 0.9977–1.0073 | 0.023 / 0.065 `tclw` | 1.0011 (0.989–1.008) | 0.9989–1.0086 | 0.022 / 0.067 `cp` |
| 20261106 | 0.9986 (0.980–1.008) | 0.9939–1.0098 | 0.023 / 0.072 `cp` | — | — | — |
| 20261107 | 0.9994 (0.981–1.009) | 0.9952–1.0121 | 0.023 / 0.068 `cp` | 1.0013 (0.992–1.008) | 0.9990–1.0079 | 0.021 / 0.067 `cp` |
| 20261108 | 0.9996 (0.990–1.009) | 0.9973–1.0096 | 0.022 / 0.078 `cp` | 1.0012 (0.993–1.007) | 0.9945–1.0075 | 0.021 / 0.067 `cp` |
| 20261109 | 1.0002 (0.990–1.007) | 0.9891–1.0078 | 0.021 / 0.070 `cp` | 1.0006 (0.992–1.007) | 0.9973–1.0073 | 0.021 / 0.072 `cp` |
| 20261110 | 0.9995 (0.989–1.008) | 0.9959–1.0056 | 0.021 / 0.068 `cp` | 1.0004 (0.992–1.008) | 0.9978–1.0067 | 0.021 / 0.070 `cp` |
| 20261111 | 0.9998 (0.989–1.007) | 0.9965–1.0059 | 0.021 / 0.062 `cp` | 1.0004 (0.992–1.007) | 0.9982–1.0083 | 0.021 / 0.070 `cp` |
| 20261112 | 1.0001 (0.993–1.007) | 0.9966–1.0069 | 0.021 / 0.077 `cp` | 1.0011 (0.992–1.007) | 0.9982–1.0077 | 0.020 / 0.071 `cp` |

## How the comparison is made

- **sd ratio:** for each field and valid time, the median of sd_Oxford / sd_ours over the points where sd_ours is above its median (so near-zero spread does not dominate), then the median over valid times.
- **mean ratio:** the domain mean of Oxford's ensemble mean over ours, median over valid times. `ssr` is left out, being ~0 at night.
- **rms:** RMS(mean_Oxford − mean_ours) over the domain and all valid times, divided by the spatial sd of mean_Oxford.
- **The last index of `tp`, `cp` and `ssr`** is left out. It is 0 in Oxford's files and NaN in ours, and neither SEWAA script reads it.

```bash
python runs/compare_oxford_days.py --ours /srv/state/ifs0p1/nc9 --tsv runs/2026-11-13-oxford-comparison.tsv 20261022 ... 20261112
```
