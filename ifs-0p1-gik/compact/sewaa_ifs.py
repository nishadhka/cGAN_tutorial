#!/usr/bin/env python3
"""Make one SEWAA cGAN IFS input file from the ECMWF open data (IFS ENS 0.1 deg).

    python sewaa_ifs.py 2026120800 --product 6h              # make nc/cgan-ifs-6h-ens/IFS_20261208_00Z.nc
    python sewaa_ifs.py 2026120800 --product 24h --upload    # make it, then put it in SEWAA's bucket

RUN is YYYYMMDDHH (HH = 00, 06, 12 or 18). The 6h file holds +30..54 h and can be made
from every run; the 24h file holds +0..174 h and needs a 00z or 12z run.

What it does, in order (the "grib-index-kerchunk" method):
  1. skip      with --upload: stop if SEWAA's bucket already has the file (Oxford's or ours)
  2. ready?    are the GRIB2 files of the last lead time needed on Google Cloud (preferred)
               or, as an early attempt, on AWS? If neither: stop, try again later
  3. virtual   ** a VIRTUAL ICECHUNK STORE of the run is built on local disk **, in
     store     virtual-store/<run>-<product>/ next to this script (--vd-dir), from the GRIB2
               .index files: for each of the 14 fields, lead times and 51 members, a
               reference (file, byte offset, length) to the GRIB2 message. No data is
               copied, and it is NOT published. A missing field or member stops here
  4. read      through those references: ONE HTTP range request per message for its first
               part, which holds the East Africa rows, decoded with libaec
  5. reduce    ensemble mean and sample standard deviation (ddof 1) over the 51 members on
               the native 0.1 deg grid, then onto the cGAN 384 x 352 grid (mean of the 4
               surrounding points). tp, cp and ssr become 6 h increments
  6. check     8 random messages read whole THROUGH THE VIRTUAL STORE must equal the
               prefix read exactly; values finite; members differ; tp/cp/ssr never decrease
  7. write     the NetCDF, with the ECMWF open-data acknowledgement (CC BY 4.0)
  8. upload    with --upload: create-only, so a file already there is never replaced

Exit status: 0 made (and uploaded, or already there), 10 skipped (already in the bucket),
11 not published yet, 12 early attempt from AWS failed (throttled; try again later),
1 error. sewaa_hourly.sh runs this for every run of the last 48 h, once an hour.

Settings are the constants just below. Credentials for --upload: a service-account key
file in GOOGLE_APPLICATION_CREDENTIALS, or the machine's own Google identity.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import glob
import json
import os
import random
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# ── settings ────────────────────────────────────────────────────────────────
# East Africa box on the 0.1 deg grid: 401 rows (25N -> 15S) x 361 columns (19E -> 55E).
# It surrounds the cGAN grid with one point to spare on each side.
BOX = dict(lat_max=25.0, lat_min=-15.0, lon_min=19.0, lon_max=55.0, deg=0.1)

# The cGAN grid: 384 latitudes x 352 longitudes, each point midway between four 0.1 deg points.
CGAN_LAT = np.round(np.arange(-13.65, 24.7, 0.1), 2)
CGAN_LON = np.round(np.arange(19.15, 54.3, 0.1), 2)

# The 14 cGAN fields: name -> (param in the .index file, pressure level hPa or None, units).
FIELDS = {
    "cape": ("mucape", None, "J kg**-1"),     # published as mucape since 2024-11-13
    "cp":   ("cp",     None, "m"),
    "mcc":  ("mcc",    None, "(0 - 1)"),
    "sp":   ("sp",     None, "Pa"),
    "ssr":  ("ssr",    None, "J m**-2"),
    "t2m":  ("2t",     None, "K"),
    "tciw": ("tciw",   None, "kg m**-2"),
    "tclw": ("tclw",   None, "kg m**-2"),
    "tcrw": ("tcrw",   None, "kg m**-2"),
    "tcw":  ("tcw",    None, "kg m**-2"),
    "tcwv": ("tcwv",   None, "kg m**-2"),
    "tp":   ("tp",     None, "m"),
    "u700": ("u",      700,  "m s**-1"),
    "v700": ("v",      700,  "m s**-1"),
}
ACCUMULATED = ("tp", "cp", "ssr")             # accumulated from step 0 -> 6 h increments
MEMBERS = list(range(51))                     # 0 = control (oper stream), 1..50 perturbed

# The two SEWAA products. `name` goes into the file (SEWAA's inference reads it).
PRODUCTS = {
    "6h":  dict(name="jurre-6h", steps=list(range(30, 55, 6)), folder="cgan-ifs-6h-ens", accum=6),
    "24h": dict(name="mvua-7d", steps=list(range(0, 175, 6)), folder="cgan-ifs-7d-ens", accum=24),
}

# SEWAA's operational bucket and folder (icpac-igad/SEWAA-forecasts mounts it).
BUCKET = os.environ.get("SEWAA_BUCKET", "cgan-cloud-run")
BUCKET_PATH = os.environ.get("SEWAA_BUCKET_PATH", "forecasts/IFS_{accum}h_forecast_data")

# The two copies of the ECMWF open data. GCS is the source; AWS is ~40 min earlier but
# throttles hard ("SlowDown") just when a run comes out, so it is only an early attempt.
GCS = "https://storage.googleapis.com/ecmwf-open-data/"
AWS = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/"
NOCACHE = f"?nocache={int(time.time())}"      # GCS caches public files 1 h: skip that cache

THREADS = 48                                  # HTTP range requests in flight
HERE = os.path.dirname(os.path.abspath(__file__))
# icechunk warns that a store on local disk is not safe for CONCURRENT commits; here one
# process writes each store once (and sewaa_hourly.sh runs one firing at a time)
os.environ.setdefault("ICECHUNK_LOG", "error")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="netCDF4")
warnings.filterwarnings("ignore", message="Setting the shape on a NumPy array")


# ── HTTP ────────────────────────────────────────────────────────────────────
def get(path, source, byte_range=None):
    """GET one ECMWF object (path below the bucket), optionally a byte range (a, b).

    source "gcs": GCS only; "aws": AWS only; "auto": AWS first, GCS when AWS fails.
    Gives up only when every mirror says 404 in the same round: a 503/429 (throttling)
    or a timeout is worth another round (8 rounds, up to ~2 min).
    """
    urls = {"gcs": [GCS + path + NOCACHE], "aws": [AWS + path]}.get(
        source, [AWS + path, GCS + path + NOCACHE])
    hdr = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else {}
    delay, err = 0.5, None
    for _ in range(8):
        codes = []
        for u in urls:
            try:
                return urllib.request.urlopen(urllib.request.Request(u, headers=hdr),
                                              timeout=120).read()
            except Exception as e:                            # noqa: BLE001
                err = e
                codes.append(getattr(e, "code", 503))
        if all(c in (400, 403, 404) for c in codes):
            raise err
        time.sleep(delay + random.random() * delay)
        delay = min(delay * 2, 30)
    raise RuntimeError(f"GET {path} {byte_range or ''} failed on every mirror: {err}")


def grib_path(date8, hh, step, stream, kind):
    """Object path of one GRIB2 file (without .index / .grib2)."""
    s = "oper-fc" if stream == "oper" else "enfo-ef"
    return f"{date8}/{hh}z/ifs/0p1/{stream}/{date8}{hh}0000-{step}h-{s}-{kind}"


def published(date8, hh, step, base):
    """Are the four .index and .grib2 files of this lead time on this mirror?"""
    q = NOCACHE if base == GCS else ""
    for stream, kind in (("enfo", "pl"), ("enfo", "sfc"), ("oper", "pl"), ("oper", "sfc")):
        for ext in (".index", ".grib2"):
            req = urllib.request.Request(base + grib_path(date8, hh, step, stream, kind) + ext + q,
                                         method="HEAD")
            try:
                urllib.request.urlopen(req, timeout=60)
            except Exception:                                 # noqa: BLE001
                return False
    return True


_INDEX, _LOCK = {}, threading.Lock()


def index(date8, hh, step, stream, kind, source):
    """{(param, level, member): (offset, length)} of one .index file, read once."""
    key = (date8, hh, step, stream, kind)
    with _LOCK:
        if key in _INDEX:
            return _INDEX[key]
    path = grib_path(date8, hh, step, stream, kind)
    refs = {}
    for line in get(path + ".index", source).decode().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d["_length"] == -1:
            continue
        lev = int(d["levelist"]) if d.get("levtype") == "pl" else None
        refs[(d["param"], lev, int(d.get("number", 0)))] = (int(d["_offset"]), int(d["_length"]))
    with _LOCK:
        _INDEX[key] = (path + ".grib2", refs)        # a duplicate key keeps the LAST line
    return _INDEX[key]


# ── GRIB2: just enough to decode the first rows of a message ────────────────
def _signed(b):
    """GRIB sign-and-magnitude integer."""
    v = int.from_bytes(b, "big")
    top = 1 << (8 * len(b) - 1)
    return -(v & (top - 1)) if v & top else v


def grib_header(msg):
    """Grid (template 3.0) and CCSDS packing (template 5.42) constants of a message."""
    pos, sec = 16, {}
    while pos + 5 <= len(msg) and msg[pos:pos + 4] != b"7777":
        n = msg[pos + 4]
        sec[n] = (pos, int.from_bytes(msg[pos:pos + 4], "big"))
        if n == 7:
            break
        pos += sec[n][1]
    if 7 not in sec:
        raise ValueError("prefix too short to reach Section 7")
    s3, s5 = msg[sec[3][0]:], msg[sec[5][0]:]
    if int.from_bytes(s3[12:14], "big") != 0 or int.from_bytes(s5[9:11], "big") != 42:
        raise ValueError("not grid 3.0 + packing 5.42")
    if msg[sec[6][0] + 5] != 255 or s3[71] != 0:
        raise ValueError("bitmap present or scan mode not N->S, W->E")
    K = dict(ni=int.from_bytes(s3[30:34], "big"), nj=int.from_bytes(s3[34:38], "big"),
             la1=_signed(s3[46:50]) / 1e6, lo1=_signed(s3[50:54]) / 1e6,
             R=struct.unpack(">f", s5[11:15])[0], E=_signed(s5[15:17]), D=_signed(s5[17:19]),
             bits=s5[19], flags=s5[21], bs=s5[22], rsi=int.from_bytes(s5[23:25], "big"),
             d0=sec[7][0] + 5)
    b = K["bits"]
    K["bps"] = 1 if b <= 8 else 2 if b <= 16 else 3 if (K["flags"] & 2 and b <= 24) else 4
    return K


_AEC = []


def aec_decode(data, K, nsamp):
    """libaec (shipped inside imagecodecs): decode up to nsamp samples from bit 0.
    Returns (raw bytes, samples decoded, input bytes used)."""
    if not _AEC:
        import imagecodecs
        lib = ctypes.CDLL(glob.glob(os.path.join(os.path.dirname(imagecodecs.__file__),
                                                 "..", "imagecodecs.libs", "libaec*"))[0])

        class Stream(ctypes.Structure):
            _fields_ = [("next_in", ctypes.c_void_p), ("avail_in", ctypes.c_size_t),
                        ("total_in", ctypes.c_size_t), ("next_out", ctypes.c_void_p),
                        ("avail_out", ctypes.c_size_t), ("total_out", ctypes.c_size_t),
                        ("bits_per_sample", ctypes.c_uint), ("block_size", ctypes.c_uint),
                        ("rsi", ctypes.c_uint), ("flags", ctypes.c_uint),
                        ("state", ctypes.c_void_p)]
        _AEC[:] = [lib, Stream]
    lib, Stream = _AEC
    out = np.empty(nsamp * K["bps"], np.uint8)
    inb = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    s = Stream()
    s.next_in, s.avail_in = ctypes.addressof(inb), len(data)
    s.next_out, s.avail_out = out.ctypes.data, out.nbytes
    s.bits_per_sample, s.block_size, s.rsi, s.flags = K["bits"], K["bs"], K["rsi"], K["flags"]
    if lib.aec_decode_init(ctypes.byref(s)) != 0:
        raise ValueError("aec_decode_init failed")
    rc = lib.aec_decode(ctypes.byref(s), 0)
    got, used = (out.nbytes - s.avail_out) // K["bps"], int(s.total_in)
    lib.aec_decode_end(ctypes.byref(s))
    if rc != 0:
        raise ValueError(f"libaec error {rc}")
    return out[:got * K["bps"]], got, used


def box_offsets(K, ny):
    """(first row, first column, last row + 1) of the box in a message's grid."""
    dl = 180.0 / (K["nj"] - 1)
    lo1 = K["lo1"] - 360 if K["lo1"] >= 180 else K["lo1"]
    j0 = round((K["la1"] - BOX["lat_max"]) / dl)
    return j0, round((BOX["lon_min"] - lo1) / dl), j0 + ny


_SHARE = {}                                   # field -> share of the message the box needed


def read_box(refs, field, step, member, source):
    """One message -> the box (float32, 401 x 361, north to south), from a message prefix.

    `refs` are the references committed to the virtual store (build_virtual_store):
    (field, step, member) -> (object path, byte offset, byte length).
    The first request asks for the share this field needed last time plus 1.5 %; a short
    guess costs one more request, never a wrong value.
    """
    path, off, length = refs[(field, step, member)]
    ny, nx = box_shape()
    need = _SHARE.get(field)
    frac = need + 0.015 if need else min(1.0, (90.0 - BOX["lat_min"]) / 180.0 * 1.35 + 0.03)
    msg = get(path, source, (off, off + min(length, int(frac * length) + 4096) - 1))
    while True:
        K = grib_header(msg)
        if K["bits"] == 0:                    # constant field: every value is R
            return np.full((ny, nx), K["R"] / 10.0 ** K["D"], np.float32)
        j0, i0, j1 = box_offsets(K, ny)
        ni = K["ni"]
        data = msg[K["d0"]:length - 4] if len(msg) == length else msg[K["d0"]:]
        raw, got, used = aec_decode(data, K, j1 * ni)
        if got >= j1 * ni:
            share = (K["d0"] + used) / length
            if share > _SHARE.get(field, 0.0):
                _SHARE[field] = share
            if K["bps"] == 3:
                r3 = raw.reshape(-1, 3).astype(np.uint32)
                X = (r3[:, 0] << 16) | (r3[:, 1] << 8) | r3[:, 2]
            else:
                X = raw.view({1: "u1", 2: ">u2", 4: ">u4"}[K["bps"]])
            X = X[:j1 * ni].reshape(j1, ni)[j0:j1, i0:i0 + nx].astype(np.float64)
            return ((K["R"] + X * 2.0 ** K["E"]) / 10.0 ** K["D"]).astype(np.float32)
        if len(msg) >= length:
            raise ValueError(f"{field} m{member} +{step}h: whole message gave {got} samples")
        more = min(length - len(msg), int(0.05 * length) + 4096)
        msg += get(path, source, (off + len(msg), off + len(msg) + more - 1))


def read_box_from_store(repo, refs, field, step, member, steps, source):
    """The same box, read as the WHOLE message THROUGH the virtual store (Icechunk fetches
    the referenced bytes, gribberish decodes them). Used by the check."""
    import zarr
    path, off, _ = refs[(field, step, member)]
    K = grib_header(get(path, source, (off, off + 4095)))        # grid of the message
    j0, i0, j1 = box_offsets(K, box_shape()[0])
    arr = zarr.open_array(repo.readonly_session("main").store, path=field, mode="r")
    for k in range(6):                       # AWS throttles bursts (SlowDown): retry
        try:
            full = np.asarray(arr[steps.index(step), member])
            break
        except Exception:                                     # noqa: BLE001
            if k == 5:
                raise
            time.sleep(2 ** k + random.random())
    return full[j0:j1, i0:i0 + box_shape()[1]]


# ── the virtual Icechunk store (local only) ─────────────────────────────────
GLOBAL_GRID = (1801, 3600)                    # ECMWF 0.1 deg: 90N..90S x 180W..179.9E


def build_virtual_store(date8, hh, product, source, vd_dir):
    """Build the run's virtual Icechunk store on local disk and return its references.

    One array per cGAN field, (step, member, latitude, longitude), one chunk per GRIB2
    message; each chunk is a REFERENCE (object, byte offset, length) into ECMWF's file,
    taken from the .index files. No data is copied. The store is kept in vd_dir (never
    published); the steps after this read the data through these references, and the
    check reads messages through the store itself. A missing field or member stops the
    run here, before anything is downloaded.
    Returns (repo, refs) with refs[(field, step, member)] = (object path, offset, length).
    """
    import shutil

    import icechunk as ic
    import zarr
    from gribberish.zarr.codec import GribberishCodec
    steps = PRODUCTS[product]["steps"]
    where = os.path.join(vd_dir, f"{date8}{hh}-{product}")
    jobs = [(st, stream, kind) for st in steps for stream in ("enfo", "oper") for kind in ("sfc", "pl")]
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda j: index(date8, hh, *j, source), jobs))
    refs = {}
    for f, (param, level, _) in FIELDS.items():
        for st in steps:
            for m in MEMBERS:
                path, idx = index(date8, hh, st, "oper" if m == 0 else "enfo",
                                  "sfc" if level is None else "pl", source)
                if (param, level, m) not in idx:
                    raise RuntimeError(f"{f} member {m} +{st}h is not in {path[:-6]}.index")
                refs[(f, st, m)] = (path,) + idx[(param, level, m)]
    # the references point at the mirror the data come from: GCS, or AWS (early attempt)
    prefix = "gs://ecmwf-open-data/" if source == "gcs" else "s3://ecmwf-forecasts/"
    conts = {"s3://ecmwf-forecasts/": (ic.s3_store(region="eu-central-1", anonymous=True),
                                       ic.s3_anonymous_credentials()),
             "gs://ecmwf-open-data/": (ic.gcs_store(), ic.GcsCredentials.Anonymous())}
    cfg = ic.RepositoryConfig.default()
    for p, (st, _) in conts.items():
        cfg.set_virtual_chunk_container(ic.VirtualChunkContainer(p, st))
    auth = ic.containers_credentials({p: c for p, (_, c) in conts.items()})
    shutil.rmtree(where, ignore_errors=True)  # rebuilt on every attempt
    os.makedirs(vd_dir, exist_ok=True)
    repo = ic.Repository.create(ic.local_filesystem_storage(where), cfg,
                                authorize_virtual_chunk_access=auth)
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="w", zarr_format=3, attributes=dict(
        title="ECMWF IFS ENS 0.1 deg, virtual store of the 14 cGAN fields (local, not published)",
        run=f"{date8} {hh}z", product=PRODUCTS[product]["name"], references=prefix))
    for name, values in (("step", steps), ("number", MEMBERS)):
        a = root.create_array(name, shape=(len(values),), dtype="int32", dimension_names=[name])
        a[:] = np.asarray(values, "int32")
    for f, (param, level, units) in FIELDS.items():
        zarr.create_array(session.store, name=f, shape=(len(steps), len(MEMBERS)) + GLOBAL_GRID,
                          chunks=(1, 1) + GLOBAL_GRID, dtype="float32", fill_value=float("nan"),
                          serializer=GribberishCodec(var=f), compressors=None, filters=None,
                          dimension_names=["step", "number", "latitude", "longitude"],
                          attributes={"grib_param": param, "level_hPa": level, "units": units})
        specs = [ic.VirtualChunkSpec(index=[k, m, 0, 0], location=prefix + refs[(f, st, m)][0],
                                     offset=refs[(f, st, m)][1], length=refs[(f, st, m)][2])
                 for k, st in enumerate(steps) for m in MEMBERS]
        rejected = session.store.set_virtual_refs(f, specs)
        if rejected:
            raise RuntimeError(f"{f}: {len(rejected)} references rejected by the store")
    session.commit(f"{date8} {hh}z {product}: {len(refs)} references from the .index files")
    print(f"VIRTUAL  {where}\n         local virtual Icechunk store, NOT published: {len(refs)} "
          f"references ({len(FIELDS)} fields x {len(steps)} lead times x {len(MEMBERS)} members) "
          f"on {prefix}; the steps below read the data through these references", flush=True)
    return repo, refs


def box_shape():
    ny = int(round((BOX["lat_max"] - BOX["lat_min"]) / BOX["deg"])) + 1
    nx = int(round((BOX["lon_max"] - BOX["lon_min"]) / BOX["deg"])) + 1
    return ny, nx


# ── onto the cGAN grid ──────────────────────────────────────────────────────
def cgan_window():
    """First row/column of the 0.1 deg window around the cGAN grid (latitude ascending)."""
    ny, nx = box_shape()
    lat_asc = np.round(BOX["lat_min"] + BOX["deg"] * np.arange(ny), 2)
    lon = np.round(BOX["lon_min"] + BOX["deg"] * np.arange(nx), 2)

    def first(axis, grid):
        i = int(np.argmin(np.abs(axis - (grid[0] - 0.05))))
        seg = axis[i:i + len(grid) + 1]
        if len(seg) != len(grid) + 1 or not np.allclose((seg[:-1] + seg[1:]) / 2, grid, atol=1e-4):
            sys.exit("BOX does not surround the cGAN grid: widen it")
        return i
    return first(lat_asc, CGAN_LAT), first(lon, CGAN_LON)


def to_cgan(x):
    """(n, 385, 353) on the 0.1 deg window -> (n, 384, 352): mean of 4 surrounding points."""
    b = x[:, :len(CGAN_LAT) + 1, :len(CGAN_LON) + 1]
    return 0.25 * (b[:, :-1, :-1] + b[:, 1:, :-1] + b[:, :-1, 1:] + b[:, 1:, 1:])


# ── one product ─────────────────────────────────────────────────────────────
def make(date8, hh, product, source, outdir, vd_dir, threads=THREADS, samples=8):
    """Build the virtual store, then read, reduce, check and write one product.
    Returns the file name."""
    import netCDF4 as nc
    P = PRODUCTS[product]
    steps = P["steps"]
    ny, nx = box_shape()
    wj, wi = cgan_window()
    nlat, nlon = len(CGAN_LAT) + 1, len(CGAN_LON) + 1
    t0 = time.time()
    init = np.datetime64(f"{date8[:4]}-{date8[4:6]}-{date8[6:]}T{hh}", "h")
    h1900 = int((init - np.datetime64("1900-01-01T00", "h")) / np.timedelta64(1, "h"))
    folder = os.path.join(outdir, P["folder"])
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, f"IFS_{date8}_{hh}Z.nc")
    repo, refs = build_virtual_store(date8, hh, product, source, vd_dir)
    r = nc.Dataset(out + ".part", "w", format="NETCDF4")
    try:
        write_header(r, P, steps, h1900, str(init))
        jobs = [(f, s) for f in FIELDS for s in steps]
        ahead, done, prev, problems = deque(), 0, {}, []
        trend = {f: [] for f in FIELDS}
        mean, sd = {}, {}                              # per field, while it is being read
        with ThreadPoolExecutor(threads) as ex:
            def submit(job):
                f, s = job
                ahead.append((job, [ex.submit(read_box, refs, f, s, m, source) for m in MEMBERS]))
            for job in jobs[:6]:                       # 6 (field, step) blocks in flight
                submit(job)
            nxt = 6
            while ahead:
                (f, s), futs = ahead.popleft()
                block = np.empty((len(MEMBERS), ny, nx), np.float32)
                for m, fu in enumerate(futs):
                    block[m] = fu.result()
                if nxt < len(jobs):
                    submit(jobs[nxt])
                    nxt += 1
                # float64 before any arithmetic (ssr reaches 4e7 J m-2, where float32 spacing
                # is the size of a night-time increment); latitude ascending; cGAN window only
                b = block.astype(np.float64)[:, ::-1, :][:, wj:wj + nlat, wi:wi + nlon]
                k = steps.index(s)
                if k == 0:
                    mean[f] = np.full((len(steps), len(CGAN_LAT), len(CGAN_LON)), np.nan, np.float32)
                    sd[f] = np.full_like(mean[f], np.nan)
                if not np.isfinite(b).all():
                    problems.append(f"{f} +{s}h not finite")
                trend[f].append(float(block.mean(dtype=np.float64)))
                if k == len(steps) - 1 and f != "mcc" and float(block.std(axis=0).mean()) == 0:
                    problems.append(f"{f} members identical")
                if f in ACCUMULATED:
                    if k > 0:                          # increment from the previous lead time
                        x = b - prev[f]
                        mean[f][k - 1] = to_cgan(x.mean(axis=0)[None])[0]
                        sd[f][k - 1] = to_cgan(x.std(axis=0, ddof=1)[None])[0]
                    prev[f] = b                        # the last index stays NaN (never read)
                else:
                    mean[f][k] = to_cgan(b.mean(axis=0)[None])[0]
                    sd[f][k] = to_cgan(b.std(axis=0, ddof=1)[None])[0]
                done += 1
                if k == len(steps) - 1:
                    write_field(r, f, mean.pop(f), sd.pop(f))
                    prev.pop(f, None)
                    print(f"  {f:5s} {len(steps)} lead times x {len(MEMBERS)} members  "
                          f"{time.time() - t0:5.0f}s", flush=True)
        for f in ACCUMULATED:                          # accumulations never go down
            t = trend[f]
            if steps[0] == 0 and abs(t[0]) > 0:
                problems.append(f"{f} not 0 at step 0")
            # 1e-3: at night GRIB packing noise of one quantum lowers the mean a little
            if np.any(np.diff(t) < -1e-3 * max(1.0, abs(t[-1]))):
                problems.append(f"{f} decreases with lead time")
        problems += exact_check(repo, refs, date8, hh, steps, source, samples)
        if problems:
            raise RuntimeError("checks failed: " + "; ".join(problems))
        r.close()
    except BaseException:
        r.close()
        os.remove(out + ".part")
        raise
    os.replace(out + ".part", out)
    print(f"wrote {out}  {os.path.getsize(out) / 1e6:.0f} MB in {time.time() - t0:.0f}s")
    return out


def exact_check(repo, refs, date8, hh, steps, source, n):
    """n random messages: the prefix read must equal the whole message read through the
    virtual store, bit for bit."""
    rng = random.Random(int(date8 + hh))
    bad = []
    for _ in range(n):
        f, s, m = rng.choice(list(FIELDS)), rng.choice(steps), rng.choice(MEMBERS)
        a = read_box(refs, f, s, m, source)
        b = read_box_from_store(repo, refs, f, s, m, steps, source)
        same = np.array_equal(a, b, equal_nan=True)
        print(f"  check {f:5s} +{s:3d}h m{m:<2d} {'equal' if same else 'DIFFERENT'}")
        if not same:
            bad.append(f"{f} +{s}h m{m} prefix read != whole message via the store")
    return bad


def code_version():
    try:
        return subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def write_header(r, P, steps, h1900, init):
    acc = "6 h" if P["accum"] == 6 else "24 h (7 days)"
    r.description = ("ECMWF IFS ENS 0.1 deg ensemble mean and standard deviation "
                     f"over East Africa, SEWAA cGAN input ({P['name']})")
    r.cgan_product = P["name"]
    r.members = f"{len(MEMBERS)}: {MEMBERS[0]}..{MEMBERS[-1]}"
    r.sd_ddof = 1
    r.sd_grid = "native: mean and sd over members on the 0.1 deg grid, then onto the frame"
    r.accumulated = ("tp cp ssr: index j holds the per-member increment valid_time j -> "
                     "j+1, then mean/sd over members; the last index is NaN")
    r.frame = ("TF cGAN frame 384x352, -13.65..24.65N 19.15..54.25E: mean of the "
               "4 surrounding 0.1 deg points")
    r.read_method = ("prefix of each GRIB2 message by HTTP range request, through the references "
                     "of a local virtual Icechunk store built from the .index files; libaec")
    r.workflow = "cGAN_tutorial/ifs-0p1-gik/compact/sewaa_ifs.py"
    attrs = {
        "title": f"ECMWF IFS ENS 0.1 deg ensemble mean and sd over East Africa, SEWAA cGAN {acc} input",
        "institution": "ICPAC (IGAD Climate Prediction and Applications Centre)",
        "project": "SEWAA, ACRIFI",
        "source": ("ECMWF IFS ensemble (ENS) forecasts at 0.1 deg from the ECMWF open data programme: "
                   "s3://ecmwf-forecasts (AWS) and gs://ecmwf-open-data (Google Cloud), "
                   f"control + 50 perturbed members, initialised {init} UTC"),
        "acknowledgement": ("Contains ECMWF open data. Source: www.ecmwf.int. ECMWF open data are "
                            "published under the Creative Commons Attribution 4.0 International "
                            "licence (CC BY 4.0); ECMWF accepts no liability for this derived product."),
        "license": "CC BY 4.0 (derived from ECMWF open data, https://creativecommons.org/licenses/by/4.0/)",
        "method": ("grib-index-kerchunk (GIK): a virtual Icechunk store of the run is built locally from "
                   "the GRIB2 .index files, with no data copied; through its references, for each needed "
                   "field and member, one HTTP range request reads only the prefix of the message that "
                   "holds the East Africa rows "
                   "(CCSDS-packed, decoded with libaec), checked bit-exact against whole messages. "
                   "Ensemble mean and sample sd (ddof 1) over the 51 members are taken on the native "
                   "0.1 deg grid, then put on the 384 x 352 cGAN frame (mean of the 4 surrounding "
                   "points); tp, cp and ssr are 6 h increments."),
        "references": ("https://github.com/icpac-igad/cGAN_tutorial (ifs-0p1-gik/compact); "
                       "https://github.com/nishadhka/grib-index-kerchunk; "
                       "https://www.ecmwf.int/en/forecasts/datasets/open-data"),
        "Conventions": "CF-1.8",
        "history": (f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ} written by "
                    f"cGAN_tutorial@{code_version()} ifs-0p1-gik/compact/sewaa_ifs.py"),
    }
    for k, v in attrs.items():
        r.setncattr(k, v)
    r.createDimension("time", 1)
    r.createDimension("valid_time", len(steps))
    r.createDimension("latitude", len(CGAN_LAT))
    r.createDimension("longitude", len(CGAN_LON))
    for name, dim, values, units in (
            ("time", "time", [h1900], "hours since 1900-01-01 00:00:00.0"),
            ("valid_time", "valid_time", [h1900 + s for s in steps], "hours since 1900-01-01 00:00:00.0"),
            ("latitude", "latitude", CGAN_LAT, "degrees_north"),
            ("longitude", "longitude", CGAN_LON, "degrees_east")):
        v = r.createVariable(name, "f8" if "time" in name else "f4", (dim,))
        v.units, v[:] = units, values


def write_field(r, f, mean, sd):
    for kind, arr in (("mean", mean), ("standard_deviation", sd)):
        v = r.createVariable(f"{f}_ensemble_{kind}", "f4", ("valid_time", "latitude", "longitude"),
                             zlib=True, complevel=1, shuffle=True,
                             chunksizes=(1, len(CGAN_LAT), len(CGAN_LON)))
        v.units = FIELDS[f][2]
        if f in ACCUMULATED:
            v.comment = "6 h increment from this valid time to the next"
        v[:] = arr


# ── SEWAA's bucket ──────────────────────────────────────────────────────────
def bucket():
    from google.cloud import storage
    key = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    client = storage.Client.from_service_account_json(key) if key else storage.Client()
    return client.bucket(BUCKET)


def object_name(product, date8, hh):
    return f"{BUCKET_PATH.format(accum=PRODUCTS[product]['accum'])}/IFS_{date8}_{hh}Z.nc"


def upload(path, product, date8, hh):
    """Create-only: a file already there (normally Oxford's) is never replaced."""
    from google.api_core.exceptions import PreconditionFailed
    name = object_name(product, date8, hh)
    blob = bucket().blob(name, chunk_size=64 << 20)
    blob.metadata = {"source": "ecmwf-open-data-gik", "code": f"cGAN_tutorial@{code_version()}"}
    try:
        blob.upload_from_filename(path, content_type="application/x-netcdf", timeout=1800,
                                  if_generation_match=0)
    except PreconditionFailed:
        print(f"PRESENT  gs://{BUCKET}/{name} is already there (normally Oxford's); not replaced")
        return
    blob.reload()
    if blob.size != os.path.getsize(path):
        sys.exit(f"size of gs://{BUCKET}/{name} is {blob.size}, local {os.path.getsize(path)}")
    print(f"UPLOADED gs://{BUCKET}/{name} ({blob.size} bytes)")


# ── command line ────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="YYYYMMDDHH, e.g. 2026120800")
    ap.add_argument("--product", choices=list(PRODUCTS), required=True)
    ap.add_argument("--outdir", default=os.path.join(HERE, "nc"))
    ap.add_argument("--upload", action="store_true",
                    help=f"skip if gs://{BUCKET} has the file, else make it and upload create-only")
    ap.add_argument("--source", choices=["auto", "gcs", "aws"], default="auto",
                    help="auto (default): GCS when it has the data, else an early attempt on AWS")
    ap.add_argument("--vd-dir", default=os.path.join(HERE, "virtual-store"),
                    help="where the local virtual Icechunk store of each run is kept "
                         "(default: virtual-store/ next to this script; never published)")
    ap.add_argument("--threads", type=int, default=THREADS)
    a = ap.parse_args()
    if len(a.run) != 10 or a.run[8:] not in ("00", "06", "12", "18"):
        sys.exit("run must be YYYYMMDDHH with HH 00, 06, 12 or 18")
    date8, hh, P = a.run[:8], a.run[8:], PRODUCTS[a.product]
    if a.product == "24h" and hh not in ("00", "12"):
        sys.exit("the 24h file needs +174 h: only 00z and 12z runs go that far")
    tag = f"{date8} {hh}z {a.product}"

    if a.upload and bucket().get_blob(object_name(a.product, date8, hh)) is not None:
        print(f"SKIP     {tag}: already in gs://{BUCKET}")
        return 10
    last = P["steps"][-1]
    if a.source == "auto":
        source = ("gcs" if published(date8, hh, last, GCS) else
                  "auto" if published(date8, hh, last, AWS) else None)
    else:
        source = a.source if published(date8, hh, last, GCS if a.source == "gcs" else AWS) else None
    if source is None:
        print(f"WAIT     {tag}: +{last} h not published yet")
        return 11
    print(f"MAKE     {tag}: from {'Google Cloud' if source == 'gcs' else 'AWS (early attempt)'}")
    try:
        path = make(date8, hh, a.product, source, a.outdir, a.vd_dir, a.threads)
    except Exception as e:                                    # noqa: BLE001
        if source == "auto" and a.source == "auto":
            print(f"LATER    {tag}: early attempt from AWS failed ({str(e)[:120]}); "
                  f"next time from Google Cloud")
            return 12
        print(f"FAILED   {tag}: {type(e).__name__}: {e}")
        return 1
    if a.upload:
        upload(path, a.product, date8, hh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
