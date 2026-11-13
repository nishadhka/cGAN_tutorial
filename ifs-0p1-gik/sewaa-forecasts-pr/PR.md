# PR to icpac-igad/SEWAA-forecasts: ECMWF open data as a fourth IFS source

The change is [`0001-run_forecast-add-the-ECMWF-open-data-mirror.patch`](0001-run_forecast-add-the-ECMWF-open-data-mirror.patch), against `main` @ `4fc67ef` (2026-11-04). It is 8 lines in `run_forecast.py`.

To open the PR from a clone of your fork of icpac-igad/SEWAA-forecasts:

```bash
git checkout -b ifs-open-data-mirror origin/main
git am /path/to/cGAN_tutorial/ifs-0p1-gik/sewaa-forecasts-pr/0001-run_forecast-add-the-ECMWF-open-data-mirror.patch
git push -u origin ifs-open-data-mirror
gh pr create --repo icpac-igad/SEWAA-forecasts --base main --head <your-user>:ifs-open-data-mirror \
  --title "run_forecast: add the ECMWF open data mirror as the last IFS source" --body-file PR-body.md
```

The PR description to paste (also `PR-body.md`) follows.

---

## run_forecast: add the ECMWF open data mirror as the last IFS source

Adds a fourth entry to `IFS_SOURCES`. These are `IFS_<date>_00Z.nc` files for 6h and 24h, built every day from the **ECMWF open data** (IFS ENS at 0.1°, `s3://ecmwf-forecasts`) and published on source.coop with the same path layout as Oxford:

```
https://data.source.coop/e4drr-project/forecasts/ecmwf-ifs-0p1-sewaa/{accum}h_accumulations/IFS_forecast_data/{year}/IFS_<date>_00Z.nc
```

The new source is **last**, so it is used only when Oxford, megacorr.dynu.net and the ICPAC data portal all fail. It has 00z only, and the files are ready at about 14:00 UTC, about 15 min after ECMWF finishes publishing the 0.1° open data. Oxford's are usually ready at 08:50–10:50 UTC.

### How the files are made

[icpac-igad/cGAN_tutorial `ifs-0p1-gik/`](https://github.com/icpac-igad/cGAN_tutorial/tree/main/ifs-0p1-gik), `daily_sewaa.sh`, once a day:
1. A virtual Icechunk store of the cycle, built from the GRIB `.index` files.
2. The 14 cGAN fields × 51 members × the lead times SEWAA needs (+0 … 174 h), read over 25°N–15°S, 19–55°E.
3. A bit-exact check against whole GRIB messages.
4. `step6_sewaa_netcdf.py` writes the two files on the 384 × 352 frame (−13.65 … 24.65°N, 19.15 … 54.25°E). Each holds `<field>_ensemble_mean` and `<field>_ensemble_standard_deviation`, with `tp`, `cp` and `ssr` as 6 h increments:
   - 6 h: valid times +30 … 54 h;
   - 24 h: +0 … 174 h.
5. Upload, then a size check over public HTTPS.

The whole run takes about 10 min on one 8-vCPU machine. It needs no credentials to read ECMWF and uploads only the two files.

### Compared with Oxford's files

Oxford's 6 h and 24 h files for 20261026 00z, every field and valid time:
- **Layout:** identical. The same dimensions, variables, frame and valid times. Our accumulated fields are 6 h increments, as in Oxford's files, whose `units` label says "per hour/second". The last accumulated index is 0 in Oxford's files and NaN in ours; neither `forecast_date.py` reads it.
- **Means:** mean(Oxford)/mean(ours) is 0.997–1.008 for every field.
- **Standard deviation:** the median over fields of sd(Oxford)/sd(ours) is **0.999 (6 h) and 1.000 (24 h)**, and 0.984–1.008 per field. That needs the sample sd (`ddof=1`) over all 51 members, taken on the native 0.1° grid before the frame average.
- **Small residual:** the RMS difference of the means is 1–2.5% of each field's spread. That is consistent with a different source grid or interpolation, since Oxford's files are ready before the open data.

### Tested

- `_fetch_ifs_data` with only the new source, for 20261021 6 h and 24 h: the `curl -Isw` check returns 200, the `curl -fL` download completes, and `is_valid_netcdf` is True. The files are 44 MB and 279 MB.
- **Model inputs.** The cGAN_tutorial pipeline (`step7_infer.py --dry-run`) builds every network input from these files: finite, 4 windows × 56 channels for 6 h, and 7 days × 28 channels in the Mvua-Kubwa 24 h layout.
  - The 6 h layout is the one `6h_accumulations/cGAN/dsrnngan/forecast_date.py` reads: 14 fields, the file starting at +30 h.
  - `24h_accumulations/cGAN/dsrnngan/forecast_date.py` reads indices 4d+1 … 4d+5 with the same mean/RMS/trapezium expressions. Every field set in its `data.py` `FIELD_SETS` (`imerg_24h`, `run05`–`run11`) uses a subset of the file's 14 fields; the `climatology` channel of `run07` does not come from the IFS file.

### Available now

20261021–20261113 00z, then each new day.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
