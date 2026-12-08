#!/usr/bin/env python3
"""Make one SEWAA cGAN IFS input file from the ECMWF open data (IFS ENS 0.1 deg).

    python sewaa_ifs.py 2026120800 --product 6h              # make nc/cgan-ifs-6h-ens/IFS_20261208_00Z.nc
    python sewaa_ifs.py 2026120800 --product 24h --upload    # make it, then put it in SEWAA's bucket
    python sewaa_ifs.py 2026120800 --complete                # put the whole run in the virtual store
    python sewaa_ifs.py 2026120800 --repoint gcs             # point that run's references at GCS

RUN is YYYYMMDDHH (HH = 00, 06, 12 or 18). The 6h file holds +30..54 h and can be made
from every run; the 24h file holds +0..174 h and needs a 00z or 12z run.

The "grib-index-kerchunk" method, in three stores and a file:

  VIRTUAL STORE   ONE local virtual Icechunk store for ALL runs, virtual-store/ecmwf-ifs-0p1-vd/
  (references)    next to this script (--store), laid out as grib-index-kerchunk does: a group
                  per run hour (0p1/00z, 0p1/06z, 0p1/12z, 0p1/18z) with a time axis that
                  grows by one run each time, one array per parameter, one chunk per GRIB2
                  message. Each chunk is a REFERENCE (file, byte offset, length) into ECMWF's
                  data, taken from the .index files: every parameter and level, all 51
                  members. No weather data are copied, and it is NOT published.
                  A run goes in partly first (up to the lead time the product needs) and is
                  completed when ECMWF has published all of it (--complete; the hourly
                  script does this). The store records, per run, which bucket its
                  references point at: gs://ecmwf-open-data, or s3://ecmwf-forecasts for an
                  early attempt; if AWS throttles, that run is re-pointed to Google Cloud
                  (a new commit) and the work goes on. By hand: --repoint gcs|aws.
  REALIZED STORE  realized/<run>-<product>/: the 14 cGAN fields x 51 members x the product's
  (the data)      lead times over the East Africa box, read through the virtual store's
                  references (one HTTP range request per message for the part holding the
                  box, decoded with libaec). Deleted once the file is written (--keep-realized).
  CHECK           8 random messages read whole THROUGH THE VIRTUAL STORE must equal the
                  realized store exactly; values finite; members differ; tp/cp/ssr never decrease
  NETCDF          from the realized store: ensemble mean and sample sd (ddof 1) over the 51
                  members on the 0.1 deg grid, onto the cGAN 384 x 352 grid (mean of the 4
                  surrounding points), tp/cp/ssr as 6 h increments; with the ECMWF open-data
                  acknowledgement (CC BY 4.0)
  UPLOAD          with --upload: skipped if SEWAA's bucket already has the file (Oxford's or
                  ours); otherwise create-only, so a file already there is never replaced

Exit status: 0 done, 10 skipped (already there), 11 not published yet, 12 early attempt
from AWS failed (throttled; try later), 1 error. sewaa_hourly.sh runs this once an hour.
Settings are the constants just below. Credentials for --upload: a service-account key
file in GOOGLE_APPLICATION_CREDENTIALS, or the machine's own Google identity.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import fcntl
import glob
import json
import os
import random
import shutil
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
MIRRORS = {"gcs": "gs://ecmwf-open-data/", "aws": "s3://ecmwf-forecasts/"}
NOCACHE = f"?nocache={int(time.time())}"      # GCS caches public files 1 h: skip that cache

# The ECMWF 0.1 deg run, as grib-index-kerchunk lays it out (build_ecmwf_icechunk.py, grids.py)
STEPS_00_12 = list(range(0, 145, 3)) + list(range(150, 361, 6))    # 85 lead times
STEPS_06_18 = list(range(0, 145, 3))                              # 49 lead times
PRESSURE_LEVELS = [10, 50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
SOIL_LAYERS = [1, 2, 3, 4]                    # sot, vsw (grib-index-kerchunk keeps only one)
GRID = (1801, 3600)                           # 90N..90S, 180W..179.9E
SFC_RENAME = {"2t": "t2m", "10u": "u10", "10v": "v10"}

THREADS = 48                                  # HTTP range requests in flight
HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(HERE, "virtual-store", "ecmwf-ifs-0p1-vd")
REALIZED = os.path.join(HERE, "realized")
# icechunk warns that a store on local disk is not safe for CONCURRENT commits; here every
# write to the virtual store holds a lock file, and each realized store has one writer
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
    """{(param, levtype, level, member): (offset, length)} of one .index file, read once.
    level is the pressure level (pl) or soil level (sol), None at the surface (sfc)."""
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
        lt = d.get("levtype", "sfc")
        lev = int(d["levelist"]) if lt in ("pl", "sol") and "levelist" in d else None
        refs[(d["param"], lt, lev, int(d.get("number", 0)))] = (int(d["_offset"]), int(d["_length"]))
    with _LOCK:
        _INDEX[key] = (path + ".grib2", refs)        # a duplicate key keeps the LAST line
    return _INDEX[key]


def catalogue(date8, hh, steps, source):
    """Every reference of the run at these lead times, from the .index files:
    {(levtype, param): {(step, member, level): (object path, offset, length)}}."""
    jobs = [(st, stream, kind) for st in steps for stream in ("enfo", "oper") for kind in ("sfc", "pl")]
    with ThreadPoolExecutor(16) as ex:
        out = list(ex.map(lambda j: (j, index(date8, hh, *j, source)), jobs))
    cat = {}
    for (st, stream, _), (path, idx) in out:
        for (param, levtype, level, m), (off, length) in idx.items():
            if (stream == "oper") != (m == 0):   # control from oper, members 1..50 from enfo
                continue
            cat.setdefault((levtype, param), {})[(st, m, level)] = (path, off, length)
    return cat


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


def box_shape():
    ny = int(round((BOX["lat_max"] - BOX["lat_min"]) / BOX["deg"])) + 1
    nx = int(round((BOX["lon_max"] - BOX["lon_min"]) / BOX["deg"])) + 1
    return ny, nx


def box_offsets(K, ny):
    """(first row, first column, last row + 1) of the box in a message's grid."""
    dl = 180.0 / (K["nj"] - 1)
    lo1 = K["lo1"] - 360 if K["lo1"] >= 180 else K["lo1"]
    j0 = round((K["la1"] - BOX["lat_max"]) / dl)
    return j0, round((BOX["lon_min"] - lo1) / dl), j0 + ny


_SHARE = {}                                   # field -> share of the message the box needed


def read_box(ref, field, source):
    """One message -> the box (float32, 401 x 361, north to south), from a message prefix.

    `ref` is the message's reference in the virtual store: (object path, offset, length).
    The first request asks for the share this field needed last time plus 1.5 %; a short
    guess costs one more request, never a wrong value.
    """
    path, off, length = ref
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
            raise ValueError(f"{field} {path} @{off}: whole message gave {got} samples")
        more = min(length - len(msg), int(0.05 * length) + 4096)
        msg += get(path, source, (off + len(msg), off + len(msg) + more - 1))


# ── the virtual store: one for all runs ─────────────────────────────────────
def run_steps(hh):
    return STEPS_00_12 if hh in ("00", "12") else STEPS_06_18


def _containers():
    import icechunk as ic
    return {MIRRORS["aws"]: (ic.s3_store(region="eu-central-1", anonymous=True),
                             ic.s3_anonymous_credentials()),
            MIRRORS["gcs"]: (ic.gcs_store(), ic.GcsCredentials.Anonymous())}


def open_store(store, create=False):
    """The virtual store; created (both buckets registered, manifests split per run as
    grib-index-kerchunk does) if `create` and absent."""
    import icechunk as ic
    auth = ic.containers_credentials({p: c for p, (_, c) in _containers().items()})
    storage = ic.local_filesystem_storage(store)
    if ic.Repository.exists(storage) or not create:
        return ic.Repository.open(storage, authorize_virtual_chunk_access=auth)
    cfg = ic.RepositoryConfig.default()
    for p, (st, _) in _containers().items():
        cfg.set_virtual_chunk_container(ic.VirtualChunkContainer(p, st))
    cfg.manifest = ic.ManifestConfig(splitting=ic.ManifestSplittingConfig.from_dict({
        ic.ManifestSplitCondition.AnyArray(): {ic.ManifestSplitDimCondition.DimensionName("time"): 1}}))
    os.makedirs(os.path.dirname(store), exist_ok=True)
    return ic.Repository.create(storage, cfg, authorize_virtual_chunk_access=auth)


def array_name(levtype, param, cat):
    """grib-index-kerchunk's naming: pressure-level and soil parameters by shortName, a
    surface one renamed (2t -> t2m) and suffixed _sfc if the name is also on levels."""
    if levtype in ("pl", "sol"):
        return param
    z = SFC_RENAME.get(param, param)
    return f"{z}_sfc" if ("pl", param) in cat else z


def _ensure_group(root, hh):
    """0p1/<HH>z with its coordinates (grib-index-kerchunk's, plus soilLayer)."""
    g = root.require_group("0p1").require_group(f"{hh}z")
    if "time" in g:
        return g
    g.attrs.update(time_mode="append", references_on={}, steps_written={})
    lat = np.linspace(90.0, -90.0, GRID[0])
    lon = -180.0 + 0.1 * np.arange(GRID[1])
    for name, values, dtype, attrs in (
            ("time", [], "int64", {"units": "hours since 1970-01-01", "calendar": "proleptic_gregorian",
                                   "standard_name": "time"}),
            ("number", MEMBERS, "int16", {"long_name": "ensemble member number (0 = control)"}),
            ("step", run_steps(hh), "int32", {"units": "hours"}),
            ("isobaricInhPa", PRESSURE_LEVELS, "float64", {"units": "hPa"}),
            ("soilLayer", SOIL_LAYERS, "int16", {"long_name": "soil layer (sot, vsw)"}),
            ("latitude", lat, "float64", {"units": "degrees_north"}),
            ("longitude", lon, "float64", {"units": "degrees_east"})):
        a = g.create_array(name, shape=(len(values),), dtype=dtype, chunks=(max(1, len(values)),),
                           dimension_names=[name], attributes=attrs)
        if len(values):
            a[:] = np.asarray(values, dtype)
    return g


class _StoreLock:
    """One writer at a time on the virtual store (a lock file next to it)."""
    def __init__(self, store):
        os.makedirs(os.path.dirname(store), exist_ok=True)
        self.f = open(store + ".lock", "w")

    def __enter__(self):
        fcntl.flock(self.f, fcntl.LOCK_EX)

    def __exit__(self, *exc):
        fcntl.flock(self.f, fcntl.LOCK_UN)


def write_run(store, date8, hh, upto, source, quiet=False):
    """Put the run into the virtual store, every lead time up to +upto h, every parameter
    and level, references on the bucket `source` reads from (gs:// for "gcs", else s3://).

    A run already there is re-written at its own time index: extended to more lead times
    (partial -> complete), or re-pointed to the other bucket. Returns
    (repo, time index, lead times written, references on, snapshot)."""
    import icechunk as ic
    import zarr
    from gribberish.zarr.codec import GribberishCodec
    prefix = MIRRORS["gcs" if source == "gcs" else "aws"]
    steps_all = run_steps(hh)
    tv = int((np.datetime64(f"{date8[:4]}-{date8[4:6]}-{date8[6:]}T{hh}", "h")
              - np.datetime64("1970-01-01T00", "h")) / np.timedelta64(1, "h"))
    with _StoreLock(store):
        repo = open_store(store, create=True)
        session = repo.writable_session("main")
        root = zarr.open_group(session.store, mode="a", zarr_format=3)
        g = _ensure_group(root, hh)
        done = dict(g.attrs["steps_written"]).get(date8, -1)
        if upto < 0 and done < 0:
            raise RuntimeError(f"run {date8} {hh}z is not in the virtual store {store}")
        upto = max(upto, done)                    # never shrink what is there
        steps = [s for s in steps_all if s <= upto]
        on_before = dict(g.attrs["references_on"]).get(date8)
        if done >= upto and on_before == prefix:   # nothing new to write
            ti = [int(t) for t in g["time"][:]].index(tv)
            if not quiet:
                print(f"VIRTUAL  {store}  [0p1/{hh}z, time index {ti}]\n         local virtual "
                      f"Icechunk store, NOT published: run {date8} {hh}z already there, lead times "
                      f"0..{done} h on {prefix}", flush=True)
            return repo, ti, steps, prefix, None
        cat = catalogue(date8, hh, steps, source if source != "aws" else "auto")
        times = [int(t) for t in g["time"][:]]
        if tv in times:
            ti = times.index(tv)
        else:                                     # a new run: one more on the time axis
            ti = len(times)
            g["time"].resize((ti + 1,))
            g["time"][ti] = tv
            for name in g.array_keys():
                a = g[name]
                if a.ndim > 1 and a.shape[0] != ti + 1:
                    a.resize((ti + 1,) + a.shape[1:])
        n_time = g["time"].shape[0]
        sidx = {s: k for k, s in enumerate(steps_all)}
        n = 0
        for (levtype, param), r in sorted(cat.items()):
            name = array_name(levtype, param, cat)
            lev_axis = {"pl": ("isobaricInhPa", PRESSURE_LEVELS), "sol": ("soilLayer", SOIL_LAYERS)}.get(levtype)
            if name not in g:
                extra = (len(lev_axis[1]),) if lev_axis else ()
                g.create_array(name, shape=(n_time, len(MEMBERS), len(steps_all)) + extra + GRID,
                               chunks=(1, 1, 1) + (1,) * len(extra) + GRID, dtype="float32",
                               fill_value=float("nan"), serializer=GribberishCodec(var=name),
                               compressors=None, filters=None,
                               dimension_names=["time", "number", "step"]
                               + ([lev_axis[0]] if lev_axis else []) + ["latitude", "longitude"],
                               attributes={"grib_shortName": param, "levtype": levtype})
            specs = []
            for (st, m, lev), (path, off, length) in r.items():
                li = [] if not lev_axis else [lev_axis[1].index(lev)]
                specs.append(ic.VirtualChunkSpec(index=[ti, m, sidx[st]] + li + [0, 0],
                                                 location=prefix + path, offset=off, length=length))
            rejected = session.store.set_virtual_refs(f"0p1/{hh}z/{name}", specs)
            if rejected:
                raise RuntimeError(f"{name}: {len(rejected)} references rejected")
            n += len(specs)
        g.attrs.update(references_on={**dict(g.attrs["references_on"]), date8: prefix},
                       steps_written={**dict(g.attrs["steps_written"]), date8: upto})
        what = (f"re-pointed from {on_before} to {prefix}" if on_before and on_before != prefix
                else f"lead times 0..{upto} h on {prefix}")
        snap = session.commit(f"0p1/{hh}z {date8} (time index {ti}): {what}, {n} references")
    if not quiet:
        print(f"VIRTUAL  {store}  [0p1/{hh}z, time index {ti}]\n         local virtual Icechunk "
              f"store, NOT published: run {date8} {hh}z {what}, {n:,} references "
              f"({len(cat)} parameters, {len(steps)} lead times, {len(MEMBERS)} members)", flush=True)
    return repo, ti, steps, prefix, snap


def cgan_refs(date8, hh, product, source):
    """The references of the 14 cGAN fields for the product, (field, step, member) ->
    (object path, offset, length); the same .index entries write_run committed (icechunk
    has no public call to read a reference back). A missing one stops the run."""
    cat = catalogue(date8, hh, PRODUCTS[product]["steps"], source if source != "aws" else "auto")
    refs = {}
    for f, (param, level, _) in FIELDS.items():
        r = cat.get(("sfc" if level is None else "pl", param), {})
        for st in PRODUCTS[product]["steps"]:
            for m in MEMBERS:
                if (st, m, level) not in r:
                    raise RuntimeError(f"{f} (+{st}h, member {m}) is not in the .index files")
                refs[(f, st, m)] = r[(st, m, level)]
    return refs


def read_box_through_store(repo, hh, ti, field, step, member, ref, source):
    """The box from the WHOLE message read THROUGH the virtual store (Icechunk fetches the
    referenced bytes from the bucket the run points at; gribberish decodes them)."""
    import zarr
    param, level, _ = FIELDS[field]
    name = SFC_RENAME.get(param, param) if level is None else param
    g = zarr.open_group(repo.readonly_session("main").store, path=f"0p1/{hh}z", mode="r")
    if name not in g and f"{name}_sfc" in g:
        name = f"{name}_sfc"
    idx = (ti, member, list(g["step"][:]).index(step))
    if level is not None:
        idx += (PRESSURE_LEVELS.index(level),)
    K = grib_header(get(ref[0], source, (ref[1], ref[1] + 4095)))     # grid of the message
    j0, i0, j1 = box_offsets(K, box_shape()[0])
    for k in range(6):                       # AWS throttles bursts (SlowDown): retry
        try:
            full = np.asarray(g[name][idx])
            break
        except Exception:                                     # noqa: BLE001
            if k == 5:
                raise
            time.sleep(2 ** k + random.random())
    return full[j0:j1, i0:i0 + box_shape()[1]]


# ── the realized store ──────────────────────────────────────────────────────
def realize(date8, hh, product, source, refs, vd, realized_dir, threads=THREADS):
    """Read the 14 cGAN fields x 51 members x the product's lead times over the box,
    through the virtual store's references, into a local realized Icechunk store
    (as grib-index-kerchunk's step4: one chunk = one (field, lead time), all members).
    Also gathers the sanity checks. Returns (realized repo, its path, problems)."""
    import icechunk as ic
    import zarr
    steps = PRODUCTS[product]["steps"]
    ny, nx = box_shape()
    where = os.path.join(realized_dir, f"{date8}{hh}-{product}")
    shutil.rmtree(where, ignore_errors=True)
    os.makedirs(realized_dir, exist_ok=True)
    repo = ic.Repository.create(ic.local_filesystem_storage(where))
    session = repo.writable_session("main")
    vd_repo, ti, _, on, snap = vd
    root = zarr.open_group(session.store, mode="w", zarr_format=3, attributes=dict(
        title="ECMWF IFS ENS 0.1 deg, realized for cGAN inference (local)", cycle=f"{date8} {hh}z",
        product=PRODUCTS[product]["name"], box=BOX, fields=list(FIELDS),
        virtual_store=f"{STORE_PATH[0]} [0p1/{hh}z, time index {ti}]", references_on=on,
        read_method="prefix of each GRIB2 message by HTTP range request, libaec"))
    lat = np.round(BOX["lat_max"] - BOX["deg"] * np.arange(ny), 2)
    lon = np.round(BOX["lon_min"] + BOX["deg"] * np.arange(nx), 2)
    for name, values, dtype in (("step", steps, "int32"), ("number", MEMBERS, "int32"),
                                ("latitude", lat, "float64"), ("longitude", lon, "float64")):
        a = root.create_array(name, shape=(len(values),), dtype=dtype, dimension_names=[name])
        a[:] = np.asarray(values, dtype)
    arrs = {f: root.create_array(f, shape=(1, len(steps), len(MEMBERS), ny, nx),
                                 chunks=(1, 1, len(MEMBERS), ny, nx), dtype="float32",
                                 fill_value=float("nan"),
                                 dimension_names=["time", "step", "number", "latitude", "longitude"],
                                 attributes={"units": FIELDS[f][2]}) for f in FIELDS}
    jobs = [(f, s) for f in FIELDS for s in steps]
    ahead, problems, trend = deque(), [], {f: [] for f in FIELDS}
    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:
        def submit(job):
            f, s = job
            ahead.append((job, [ex.submit(read_box, refs[(f, s, m)], f, source) for m in MEMBERS]))
        for job in jobs[:6]:                       # 6 (field, lead time) blocks in flight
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
            k = steps.index(s)
            arrs[f][0, k] = block
            if not np.isfinite(block).all():
                problems.append(f"{f} +{s}h not finite")
            trend[f].append(float(block.mean(dtype=np.float64)))
            if k == len(steps) - 1:
                if f != "mcc" and float(block.std(axis=0).mean()) == 0:
                    problems.append(f"{f} members identical")
                print(f"  {f:5s} {len(steps)} lead times x {len(MEMBERS)} members  "
                      f"{time.time() - t0:5.0f}s", flush=True)
    for f in ACCUMULATED:                          # accumulations never go down
        t = trend[f]
        if steps[0] == 0 and abs(t[0]) > 0:
            problems.append(f"{f} not 0 at step 0")
        # 1e-3: at night GRIB packing noise of one quantum lowers the mean a little
        if np.any(np.diff(t) < -1e-3 * max(1.0, abs(t[-1]))):
            problems.append(f"{f} decreases with lead time")
    session.commit(f"{date8} {hh}z {product}: {len(jobs)} blocks from the virtual store "
                   f"[0p1/{hh}z, time index {ti}] on {on}")
    print(f"REALIZED {where}  ({len(jobs)} blocks x {len(MEMBERS)} members, "
          f"{time.time() - t0:.0f}s)", flush=True)
    return repo, where, problems


STORE_PATH = [STORE]                          # the virtual store in use (set by main)


def exact_check(vd, real_repo, date8, hh, product, refs, source, n=8):
    """n random messages: the realized store must equal the whole message read through
    the virtual store, bit for bit."""
    import zarr
    vd_repo, ti = vd[0], vd[1]
    steps = PRODUCTS[product]["steps"]
    real = zarr.open_group(real_repo.readonly_session("main").store, mode="r")
    rng = random.Random(int(date8 + hh))
    bad = []
    for _ in range(n):
        f, s, m = rng.choice(list(FIELDS)), rng.choice(steps), rng.choice(MEMBERS)
        a = np.asarray(real[f][0, steps.index(s), m])
        b = read_box_through_store(vd_repo, hh, ti, f, s, m, refs[(f, s, m)], source)
        same = np.array_equal(a, b, equal_nan=True)
        print(f"  check {f:5s} +{s:3d}h m{m:<2d} {'equal' if same else 'DIFFERENT'}")
        if not same:
            bad.append(f"{f} +{s}h m{m}: realized != whole message via the virtual store")
    return bad


# ── onto the cGAN grid, and the NetCDF ──────────────────────────────────────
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


def write_netcdf(real_repo, date8, hh, product, outdir, vd):
    """From the realized store: mean and sd over members, onto the cGAN grid, the NetCDF."""
    import netCDF4 as nc
    import zarr
    P = PRODUCTS[product]
    steps = P["steps"]
    wj, wi = cgan_window()
    nlat, nlon = len(CGAN_LAT) + 1, len(CGAN_LON) + 1
    init = np.datetime64(f"{date8[:4]}-{date8[4:6]}-{date8[6:]}T{hh}", "h")
    h1900 = int((init - np.datetime64("1900-01-01T00", "h")) / np.timedelta64(1, "h"))
    folder = os.path.join(outdir, P["folder"])
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, f"IFS_{date8}_{hh}Z.nc")
    real = zarr.open_group(real_repo.readonly_session("main").store, mode="r")
    r = nc.Dataset(out + ".part", "w", format="NETCDF4")
    try:
        write_header(r, P, steps, h1900, str(init))
        r.virtual_store = f"{STORE_PATH[0]} [0p1/{hh}z, time index {vd[1]}]"
        r.virtual_store_references = vd[3]
        for f in FIELDS:
            mean = np.full((len(steps), len(CGAN_LAT), len(CGAN_LON)), np.nan, np.float32)
            sd = np.full_like(mean, np.nan)
            prev = None
            for k in range(len(steps)):
                # float64 before any arithmetic (ssr reaches 4e7 J m-2, where float32 spacing
                # is the size of a night-time increment); latitude ascending; cGAN window only
                b = np.asarray(real[f][0, k]).astype(np.float64)[:, ::-1, :][:, wj:wj + nlat, wi:wi + nlon]
                if f in ACCUMULATED:
                    if k > 0:                      # increment from the previous lead time
                        x = b - prev
                        mean[k - 1] = to_cgan(x.mean(axis=0)[None])[0]
                        sd[k - 1] = to_cgan(x.std(axis=0, ddof=1)[None])[0]
                    prev = b                       # the last index stays NaN (never read)
                else:
                    mean[k] = to_cgan(b.mean(axis=0)[None])[0]
                    sd[k] = to_cgan(b.std(axis=0, ddof=1)[None])[0]
            write_field(r, f, mean, sd)
        r.close()
    except BaseException:
        r.close()
        os.remove(out + ".part")
        raise
    os.replace(out + ".part", out)
    print(f"wrote {out}  {os.path.getsize(out) / 1e6:.0f} MB", flush=True)
    return out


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
    r.read_method = ("virtual Icechunk store (references from the .index files) -> realized "
                     "Icechunk store (prefix of each GRIB2 message by HTTP range request, libaec) "
                     "-> this file")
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
        "method": ("grib-index-kerchunk (GIK): the run is added to a virtual Icechunk store built from "
                   "the GRIB2 .index files, with no data copied; through its references, for each needed "
                   "field and member, one HTTP range request reads only the prefix of the message that "
                   "holds the East Africa rows (CCSDS-packed, decoded with libaec) into a realized "
                   "Icechunk store, checked bit-exact against whole messages read through the virtual "
                   "store. Ensemble mean and sample sd (ddof 1) over the 51 members are taken on the "
                   "native 0.1 deg grid, then put on the 384 x 352 cGAN frame (mean of the 4 surrounding "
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


# ── one product: virtual store -> realized store -> check -> NetCDF ─────────
def make(date8, hh, product, source, a):
    t0 = time.time()
    vd = write_run(a.store, date8, hh, PRODUCTS[product]["steps"][-1], source)
    refs = cgan_refs(date8, hh, product, source)
    real_repo, where, problems = realize(date8, hh, product, source, refs, vd, a.realized, a.threads)
    problems += exact_check(vd, real_repo, date8, hh, product, refs, source)
    if problems:
        raise RuntimeError("checks failed: " + "; ".join(problems))
    path = write_netcdf(real_repo, date8, hh, product, a.outdir, vd)
    if not a.keep_realized:
        shutil.rmtree(where, ignore_errors=True)
        print(f"         realized store removed (the virtual store keeps the run; --keep-realized)")
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return path


# ── command line ────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="YYYYMMDDHH, e.g. 2026120800")
    ap.add_argument("--product", choices=list(PRODUCTS))
    ap.add_argument("--complete", action="store_true",
                    help="put the whole run in the virtual store, once ECMWF has published all "
                         "of it on Google Cloud (no file is made)")
    ap.add_argument("--repoint", choices=list(MIRRORS),
                    help="point the run's references in the virtual store at this bucket "
                         "(gcs = gs://ecmwf-open-data, aws = s3://ecmwf-forecasts), then stop")
    ap.add_argument("--outdir", default=os.path.join(HERE, "nc"))
    ap.add_argument("--upload", action="store_true",
                    help=f"skip if gs://{BUCKET} has the file, else make it and upload create-only")
    ap.add_argument("--source", choices=["auto", "gcs", "aws"], default="auto",
                    help="auto (default): GCS when it has the data, else an early attempt on AWS")
    ap.add_argument("--store", default=STORE,
                    help="the virtual Icechunk store for all runs (default: "
                         "virtual-store/ecmwf-ifs-0p1-vd next to this script; never published)")
    ap.add_argument("--realized", default=REALIZED, help="where realized stores are made")
    ap.add_argument("--keep-realized", action="store_true", help="keep the realized store")
    ap.add_argument("--threads", type=int, default=THREADS)
    a = ap.parse_args()
    if len(a.run) != 10 or a.run[8:] not in ("00", "06", "12", "18"):
        sys.exit("run must be YYYYMMDDHH with HH 00, 06, 12 or 18")
    if sum(map(bool, (a.product, a.complete, a.repoint))) != 1:
        sys.exit("give one of --product, --complete, --repoint")
    date8, hh = a.run[:8], a.run[8:]
    STORE_PATH[0] = a.store

    if a.repoint:
        write_run(a.store, date8, hh, -1, a.repoint)
        return 0
    if a.complete:
        last = run_steps(hh)[-1]
        if not published(date8, hh, last, GCS):
            print(f"WAIT     {date8} {hh}z: +{last} h not yet on Google Cloud; run not complete")
            return 11
        if dict(_group_attrs(a.store, hh).get("steps_written", {})).get(date8, -1) >= last:
            print(f"SKIP     {date8} {hh}z: already complete in the virtual store")
            return 10
        write_run(a.store, date8, hh, last, "gcs")
        return 0

    P = PRODUCTS[a.product]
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
        path = make(date8, hh, a.product, source, a)
    except Exception as e:                                    # noqa: BLE001
        if not (source == "auto" and a.source == "auto"):
            print(f"FAILED   {tag}: {type(e).__name__}: {e}")
            return 1
        # the early attempt from AWS failed (throttling): if GCS has the data by now, point
        # the run's references at gs://ecmwf-open-data and go on from there
        if not published(date8, hh, last, GCS):
            print(f"LATER    {tag}: early attempt from AWS failed ({str(e)[:120]}); "
                  f"next time from Google Cloud")
            return 12
        print(f"SWITCH   {tag}: AWS failed ({str(e)[:100]}); Google Cloud has the data now")
        try:
            path = make(date8, hh, a.product, "gcs", a)
        except Exception as e2:                               # noqa: BLE001
            print(f"FAILED   {tag}: {type(e2).__name__}: {e2}")
            return 1
    if a.upload:
        upload(path, a.product, date8, hh)
    return 0


def _group_attrs(store, hh):
    """The 0p1/<HH>z group's attributes, or {} if the store or group does not exist yet."""
    import zarr
    try:
        g = zarr.open_group(open_store(store).readonly_session("main").store, path=f"0p1/{hh}z", mode="r")
        return dict(g.attrs)
    except Exception:                                         # noqa: BLE001
        return {}


if __name__ == "__main__":
    sys.exit(main())
