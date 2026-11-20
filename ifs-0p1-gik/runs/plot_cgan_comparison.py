"""Maps of SEWAA's cGAN forecasts from the Oxford (operational) input and from the GIK input.

One figure per case and product (runs/cgan_paired_inference.sh output), one row per
6 h window (+30/36/42/48 h) or 24 h lead day, columns:
  1 ensemble mean, operational (Oxford) input      2 ensemble mean, GIK input
  3 GIK - Oxford                                   4 P(rate >= 0.208 mm/h), frontend (1000 members)
  5 P(rate >= 0.208 mm/h), GIK input
6 h panels in mm/h; 24 h panels in mm/day. Plus summary.png from a
compare_cgan_outputs.py table (paired correlation and mean ratio per window/lead, and
agreement with the frontend product from both inputs).

    python runs/plot_cgan_comparison.py --gan /srv/state/ifs0p1/work/gan10 --counts <dir> \\
        --out <dir> --summary runs/2026-11-20-cgan-output-comparison.tsv 2026102106 ...
(needs matplotlib, cartopy, netCDF4)
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4 as nc  # noqa: E402
import numpy as np  # noqa: E402

THR = 0.2083
LEADS = {"6h": [(k, 30 + 6 * k) for k in range(4)], "24h": [(k, 6 + 24 * k) for k in range(7)]}


def ens(path, k):
    d = nc.Dataset(path)
    v = d["precipitation"]
    x = np.asarray(v[0, :, k] if v.shape[2] > k else v[0, :, 0], dtype=np.float64)
    lat, lon = d["latitude"][:], d["longitude"][:]
    d.close()
    return x, lat, lon


def frontend_prob(path):
    d = nc.Dataset(path)
    e = np.asarray(d["bins"][:])
    i = int(np.argmin(np.abs(e - THR)))
    p = np.asarray(d["counts"][:], dtype=np.float64)[i:].sum(0) / float(d["counts"].num_members)
    d.close()
    return p


def case_figure(gan, counts, run, prod, out):
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    d, hh = run[:8], run[8:10]
    leads = LEADS[prod]
    scale, unit = (1.0, "mm/h") if prod == "6h" else (24.0, "mm/day")
    fig, ax = plt.subplots(len(leads), 5, figsize=(19, 3.6 * len(leads)),
                           subplot_kw=dict(projection=ccrs.PlateCarree()), squeeze=False)
    for r, (k, h) in enumerate(leads):
        f = {s: os.path.join(gan, s, prod, f"GAN_{d}_{hh}Z.nc" if prod == "6h"
                             else f"GAN_{d}_00Z_v{k}.nc") for s in ("oper", "ours")}
        kk = k if prod == "6h" else 0
        xo, lat, lon = ens(f["oper"], kk)
        xu, _, _ = ens(f["ours"], kk)
        eo, eu = xo.mean(0) * scale, xu.mean(0) * scale
        pu = (xu >= THR).mean(0)
        cpath = os.path.join(counts, f"counts_{prod}_counts_{d}_{hh}_{h}h.nc")
        pf = frontend_prob(cpath) if os.path.exists(cpath) else np.full_like(pu, np.nan)
        vmax = max(np.nanpercentile(eo, 99.5), 1e-3)
        diff = eu - eo
        dm = max(np.nanpercentile(np.abs(diff), 99.5), 1e-4)
        corr = np.corrcoef(eo.ravel(), eu.ravel())[0, 1]
        panels = [
            (eo, "Blues", 0, vmax, f"Oxford input, ens. mean ({unit})"),
            (eu, "Blues", 0, vmax, f"GIK input, ens. mean ({unit})"),
            (diff, "RdBu_r", -dm, dm, f"GIK − Oxford ({unit})  r={corr:.4f}"),
            (pf, "YlGnBu", 0, 1, "P(≥0.208 mm/h), frontend 1000 m."),
            (pu, "YlGnBu", 0, 1, f"P(≥0.208 mm/h), GIK input {xu.shape[0]} m."),
        ]
        for c, (fld, cmap, lo, hi, title) in enumerate(panels):
            a = ax[r, c]
            m = a.pcolormesh(lon, lat, fld, cmap=cmap, vmin=lo, vmax=hi, shading="auto",
                             transform=ccrs.PlateCarree())
            a.add_feature(cf.COASTLINE, linewidth=0.5)
            a.add_feature(cf.BORDERS, linewidth=0.3)
            a.set_extent([float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())])
            lab = f"+{h} h" if prod == "6h" else f"day {k} (+{h} h)"
            a.set_title(f"{lab}: {title}", fontsize=9)
            fig.colorbar(m, ax=a, orientation="horizontal", pad=0.03, shrink=0.85)
    fig.suptitle(f"SEWAA cGAN {prod}, {d} {hh}z: Oxford (operational) input vs GIK input "
                 f"(same model, same noise, {xu.shape[0]} members)", fontsize=12)
    fig.tight_layout()
    p = os.path.join(out, f"cgan_{prod}_{d}_{hh}z.png")
    fig.savefig(p, dpi=80)
    plt.close(fig)
    return p


def summary_figure(tsv, out):
    rows = list(csv.DictReader(open(tsv), delimiter="\t"))
    key = "run" if "run" in rows[0] else "date"
    labels = [("6h", h) for h in (30, 36, 42, 48)] + [("24h", h) for h in (6, 30, 54, 78, 102, 126, 150)]
    names = [f"6h +{h}" if p == "6h" else f"24h d{i}" for i, (p, h) in enumerate(labels, start=-4)]
    names = [n if n.startswith("6h") else f"24h day {j}" for j, n in enumerate(names, start=-4)]
    by = {lab: [q for q in rows if q["product"] == lab[0] and int(q["lead_h"]) == lab[1]] for lab in labels}
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for i, lab in enumerate(labels):
        c = [float(q["corr"]) for q in by[lab]]
        r = [float(q["ratio"]) for q in by[lab]]
        ax[0].scatter([i] * len(c), c, s=12, color="tab:blue", alpha=0.6)
        ax[1].scatter([i] * len(r), r, s=12, color="tab:orange", alpha=0.6)
    for a, t, yl in ((ax[0], "Paired: correlation of ens.-mean fields, GIK vs Oxford input", "correlation"),
                     (ax[1], "Paired: domain mean ratio, GIK / Oxford input", "ratio")):
        a.set_xticks(range(len(labels)))
        a.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        a.set_title(t, fontsize=10)
        a.set_ylabel(yl)
        a.grid(alpha=0.3)
    ax[1].axhline(1, color="k", lw=0.8)
    co = [float(q["coper_0.2083"]) for q in rows]
    cu = [float(q["cours_0.2083"]) for q in rows]
    ax[2].scatter(co, cu, s=10, alpha=0.6)
    lo, hi = min(co + cu), max(co + cu)
    ax[2].plot([lo, hi], [lo, hi], "k-", lw=0.8)
    ax[2].set_xlabel("Oxford input vs frontend product: corr of P(≥0.208 mm/h)")
    ax[2].set_ylabel("GIK input vs frontend product")
    ax[2].set_title("Agreement with the operational 1000-member product", fontsize=10)
    ax[2].grid(alpha=0.3)
    n = len(set(q[key] for q in rows))
    fig.suptitle(f"SEWAA cGAN from the Oxford input and the GIK input: {n} cycles, {len(rows)} windows/leads", fontsize=12)
    fig.tight_layout()
    p = os.path.join(out, "summary.png")
    fig.savefig(p, dpi=90)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--gan", required=True)
    ap.add_argument("--counts", required=True, help="frontend counts, named counts_<prod>_<file>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default=None, help="compare_cgan_outputs.py table")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for run in a.runs:
        for prod in (["6h", "24h"] if run[8:10] == "00" else ["6h"]):
            print("wrote", case_figure(a.gan, a.counts, run, prod, a.out), flush=True)
    if a.summary:
        print("wrote", summary_figure(a.summary, a.out))


if __name__ == "__main__":
    main()
