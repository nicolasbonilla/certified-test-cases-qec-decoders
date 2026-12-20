#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
_util.py -- small shared helpers for the researcher's own pipeline.

Standard library + numpy only.  NOT imported by reference_dump.py (that script is
self-contained on purpose: it is the only one that touches NVIDIA's code).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

_T0 = time.time()


def log(*parts):
    """Timestamped, flushed progress line (UTC wall clock + seconds since start)."""
    msg = " ".join(str(p) for p in parts)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    sys.stdout.write("[%s +%8.1fs] %s\n" % (stamp, time.time() - _T0, msg))
    sys.stdout.flush()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_array(arr):
    """SHA-256 of an array's dtype, shape and bytes (C order)."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(("%s|%r|" % (a.dtype.str, a.shape)).encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


# The files whose content decides every number the researcher's pipeline produces.
_NUMERIC_SOURCES = ("_util.py", "st_reader.py", "circuit.py", "encode.py", "model.py", "pipeline.py")


def code_fingerprint(extra=()):
    """SHA-256 over the numerical source files of the pipeline (plus the named extra
    files of this folder).  Stored in every checkpoint and cache file, so that a result
    computed by an older version of the code is never reused silently."""
    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for name in tuple(_NUMERIC_SOURCES) + tuple(extra):
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        with open(os.path.join(here, name), "rb") as f:
            h.update(f.read())
        h.update(b"\0")
    return h.hexdigest()


def save_npz(path, **arrays):
    """Atomic uncompressed .npz write (temporary file + rename)."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    raise TypeError("not JSON serialisable: %r" % (type(o),))


def write_json(path, obj):
    """Atomic JSON write (temporary file + rename)."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_jsonable)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_npy(path, arr):
    """Atomic .npy write (temporary file + rename)."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, np.asarray(arr))
    os.replace(tmp, path)


def pack_bits(a):
    """(N, ...) array of 0/1 -> (N, ceil(n/8)) uint8, numpy 'big' bit order, row by row."""
    a = np.asarray(a)
    n = a.shape[0]
    return np.packbits(a.reshape(n, -1).astype(np.uint8), axis=1)


def unpack_bits(p, nbits):
    """Inverse of pack_bits: (N, ceil(nbits/8)) uint8 -> (N, nbits) uint8 of 0/1."""
    return np.unpackbits(np.asarray(p, dtype=np.uint8), axis=1, count=int(nbits))


def package_versions():
    """Versions of everything the researcher's own pipeline uses (no torch here)."""
    out = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
    }
    for name in ("stim", "pymatching", "mpmath"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except Exception as exc:  # recorded, not fatal here
            out[name] = "NOT IMPORTABLE: %r" % (exc,)
    return out


def parse_float_list(text):
    return [float(t) for t in str(text).split(",") if t.strip() != ""]


def parse_str_list(text):
    return [t.strip() for t in str(text).split(",") if t.strip() != ""]


def parse_int_list(text):
    return [int(t) for t in str(text).split(",") if t.strip() != ""]


def parse_weights_arg(items):
    """['fast=/path/a.safetensors', 'accurate=/path/b'] -> {'fast': '/path/a.safetensors', ...}."""
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit("--weights expects KEY=PATH (e.g. fast=/path/file.safetensors), got %r" % (item,))
        key, path = item.split("=", 1)
        key = key.strip().lower()
        if not key or key in out:
            raise SystemExit("--weights: empty or repeated key in %r" % (item,))
        if not os.path.isfile(path):
            raise SystemExit("--weights: file not found: %s" % (path,))
        out[key] = os.path.abspath(path)
    return out
