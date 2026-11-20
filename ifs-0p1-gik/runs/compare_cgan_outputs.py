"""SEWAA cGAN forecasts from two inputs, and against the operational frontend product.

Inputs (runs/cgan_paired_inference.sh): for each 00z date, the operational SEWAA cGAN
(icpac-igad/SEWAA-forecasts, unchanged, set_seed: True, N members) run on
  oper  the operational IFS file (Oxford's, from gs://cgan-cloud-run/forecasts/IFS_*_forecast_data)
  ours  our IFS file (ifs-0p1-gik, ECMWF open data)
    <gan>/{oper,ours}/6h/GAN_<date>_00Z.nc          4 windows, +30/36/42/48 h
    <gan>/{oper,ours}/24h/GAN_<date>_00Z_v<lead>.nc  lead 0..6, days from +6 h
and the operational product shown on the frontend: 1000-member histogram counts in
    gs://cgan-cloud-run/interface/imerg/counts_{6h,24h}/<year>/counts_<date>_00_<h>h.nc
(P(rate >= edge_i) = sum(counts[i:]) / 1000; forecast2histogram_lowRAM.py).

One row per date, product and window/lead:
  paired (same model, same noise, so the difference is the input's):
    ratio   domain mean of ens-mean precip, ours / oper
    corr    correlation of the ens-mean fields
    rms     RMS(ours - oper) of the ens-mean fields / spatial sd of oper's
    dp_<t>  mean |P_ours - P_oper| of P(rate >= t), over the domain
  vs the operational 1000-member product:
    pop_<t>        domain-mean P(rate >= t) of the operational product
    p<src>_<t>     the same from <src>'s N members
    c<src>_<t>     correlation of <src>'s P field with the operational one
  t = 0.208 mm/h (5 mm/day) and 1.0 mm/h, both bin edges of the counts.

    python runs/compare_cgan_outputs.py --gan /srv/state/ifs0p1/work/gan --tsv out.tsv 20261021 ...
"""
import argparse
import os
import sys
import tempfile

import netCDF4 as nc
import numpy as np

THR = (0.2083, 1.0)
LEADS = {"6h": [(k, 30 + 6 * k) for k in range(4)], "24h": [(k, 6 + 24 * k) for k in range(7)]}


def members(path, k):
    """(member, lat, lon) precipitation of window/lead k (mm/h)."""
    d = nc.Dataset(path)
    v = d["precipitation"]
    x = np.asarray(v[0, :, k] if v.shape[2] > k else v[0, :, 0], dtype=np.float64)
    d.close()
    return x


def prob(x, t):
    return (x >= t).mean(axis=0)


def counts_prob(path, t):
    d = nc.Dataset(path)
    edges = np.asarray(d["bins"][:], dtype=np.float64)
    i = int(np.argmin(np.abs(edges - t)))
    c = np.asarray(d["counts"][:], dtype=np.float64)
    n = float(d["counts"].num_members)
    d.close()
    return c[i:].sum(axis=0) / n


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dates", nargs="+")
    ap.add_argument("--gan", required=True)
    ap.add_argument("--tsv", required=True, help="rows are appended")
    a = ap.parse_args()
    from google.cloud import storage
    bucket = storage.Client.from_service_account_json(
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"]).bucket("cgan-cloud-run")
    cols = (["run", "product", "lead_h", "ratio", "corr", "rms"] + [f"dp_{t}" for t in THR]
            + [f"{p}_{t}" for t in THR for p in ("pop", "poper", "pours", "coper", "cours")])
    new = not os.path.exists(a.tsv)
    with open(a.tsv, "a") as out, tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(a.tsv))) as tmp:
        if new:
            out.write("\t".join(cols) + "\n")
        for c in a.dates:                  # YYYYMMDD (00z) or YYYYMMDDHH
            d, hh = c[:8], (c[8:10] or "00")
            for prod, leads in LEADS.items():
                if prod == "24h" and hh != "00":
                    continue
                for k, h in leads:
                    f = {s: os.path.join(a.gan, s, prod, f"GAN_{d}_{hh}Z.nc" if prod == "6h"
                                         else f"GAN_{d}_00Z_v{k}.nc") for s in ("oper", "ours")}
                    if not all(os.path.exists(p) for p in f.values()):
                        continue
                    kk = k if prod == "6h" else 0
                    xo, xu = members(f["oper"], kk), members(f["ours"], kk)
                    eo, eu = xo.mean(0), xu.mean(0)
                    row = [d + hh, prod, str(h), eu.mean() / eo.mean() if eo.mean() > 0 else np.nan,
                           corr(eu, eo), np.sqrt(((eu - eo) ** 2).mean()) / eo.std()]
                    row += [np.abs(prob(xu, t) - prob(xo, t)).mean() for t in THR]
                    blob = bucket.get_blob(f"interface/imerg/counts_{prod}/{d[:4]}/counts_{d}_{hh}_{h}h.nc")
                    if blob is None:
                        row += [np.nan] * (5 * len(THR))
                    else:
                        cp = os.path.join(tmp, "counts.nc")
                        blob.download_to_filename(cp)
                        for t in THR:
                            pop, po, pu = counts_prob(cp, t), prob(xo, t), prob(xu, t)
                            row += [pop.mean(), po.mean(), pu.mean(), corr(po, pop), corr(pu, pop)]
                    out.write("\t".join(x if isinstance(x, str) else f"{x:.4f}" for x in row) + "\n")
                    out.flush()
            print(c, "done", flush=True)


if __name__ == "__main__":
    main()
