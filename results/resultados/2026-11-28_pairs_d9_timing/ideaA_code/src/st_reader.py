#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
st_reader.py -- reader for .safetensors files with no third-party library except numpy.

File layout (safetensors format):
    bytes 0..7      unsigned 64-bit little-endian integer N = length of the JSON header
    bytes 8..8+N-1  UTF-8 JSON object.  Key "__metadata__" (optional) maps strings to
                    strings.  Every other key is a tensor name mapping to
                    {"dtype": "F16", "shape": [..], "data_offsets": [begin, end]},
                    offsets counted from the first byte AFTER the header.
    rest            raw tensor bytes, little-endian, row-major (C order).

Nothing in this file executes code from the file being read (no pickle, no eval).

Command line (prints the keys, shapes, dtypes and the SHA-256 of the file):
    python st_reader.py FILE [--expect-sha256 HEX] [--expect-size BYTES] [--require-published]
                             [--json OUT.json] [--fractions KEY] [--allow-unknown]
Exit code 0 = file parsed and every expectation met, 1 = any problem.
The published files are recognised BY THEIR SHA-256, never by their name: a renamed copy
of a published file is recognised, and a different file carrying a published name is not.
--require-published fails unless the SHA-256 is one of the two published values.

Library use:
    stf = read_safetensors(path)      -> SafeTensorsFile (tensors as numpy arrays, file dtype)
    to_fractions(arr)                 -> same shape, exact fractions.Fraction entries
    f16_to_scaled_int64(arr)          -> (m, -24) with value == m * 2**-24 exactly
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
from fractions import Fraction

import numpy as np

MAX_HEADER_BYTES = 100 * 1000 * 1000

# dtype name -> (numpy little-endian dtype used to read the raw bytes, bytes per element)
_DTYPES = {
    "BOOL": ("|b1", 1),
    "U8": ("|u1", 1),
    "I8": ("|i1", 1),
    "I16": ("<i2", 2),
    "U16": ("<u2", 2),
    "F16": ("<f2", 2),
    "BF16": ("<u2", 2),  # decoded to float32 below
    "I32": ("<i4", 4),
    "U32": ("<u4", 4),
    "F32": ("<f4", 4),
    "I64": ("<i8", 8),
    "U64": ("<u8", 8),
    "F64": ("<f8", 8),
}

# Sizes and SHA-256 published by the Hugging Face public API on 2026-11-14
# (reports/02_protocol_and_reference_numbers.md, section 6).  Used only to say
# "this is the published file" or "this is some other file".
KNOWN_FILES = {
    "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors": {
        "size": 1826360,
        "sha256": "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05",
        "model_id": "1",
        "n_params": 912772,
    },
    "ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors": {
        "size": 3596688,
        "sha256": "a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b",
        "model_id": "4",
        "n_params": 1797764,
    },
}


def published_file_by_sha256(sha256):
    """(published file name, info) if sha256 is one of the published values, else (None, None)."""
    for name, info in KNOWN_FILES.items():
        if info["sha256"] == str(sha256).strip().lower():
            return name, info
    return None, None


class SafeTensorsError(ValueError):
    pass


class SafeTensorsFile(object):
    """Parsed file.  tensors: dict name -> numpy array (header order, file dtype;
    BF16 is returned as float32, which holds every bfloat16 value exactly)."""

    __slots__ = ("path", "file_size", "sha256", "header_len", "metadata", "entries", "tensors")

    def __init__(self, path, file_size, sha256, header_len, metadata, entries, tensors):
        self.path = path
        self.file_size = file_size
        self.sha256 = sha256
        self.header_len = header_len
        self.metadata = metadata
        self.entries = entries  # list of dicts: name, dtype, shape, begin, end
        self.tensors = tensors

    def n_elements(self):
        return int(sum(int(np.prod(e["shape"], dtype=np.int64)) for e in self.entries))


def _no_duplicate_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise SafeTensorsError("duplicate key in the JSON header: %r" % (k,))
        out[k] = v
    return out


def read_safetensors(path, strict=True):
    """Parse a .safetensors file.  strict=True also rejects holes or overlaps in the
    data section (the official format forbids them)."""
    with open(path, "rb") as f:
        blob = f.read()
    size = len(blob)
    digest = hashlib.sha256(blob).hexdigest()
    if size < 8:
        raise SafeTensorsError("%s: file is shorter than 8 bytes" % (path,))
    (n,) = struct.unpack("<Q", blob[:8])
    if n == 0 or n > MAX_HEADER_BYTES or 8 + n > size:
        raise SafeTensorsError(
            "%s: header length %d is invalid for a file of %d bytes" % (path, n, size)
        )
    raw = blob[8:8 + n]
    if raw[:1] != b"{":
        raise SafeTensorsError("%s: the JSON header does not start with '{'" % (path,))
    try:
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_keys)
    except UnicodeDecodeError as exc:
        raise SafeTensorsError("%s: header is not valid UTF-8: %s" % (path, exc))
    except json.JSONDecodeError as exc:
        raise SafeTensorsError("%s: header is not valid JSON: %s" % (path, exc))
    if not isinstance(header, dict):
        raise SafeTensorsError("%s: header is not a JSON object" % (path,))

    metadata = header.get("__metadata__", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict) or any(
        (not isinstance(k, str)) or (not isinstance(v, str)) for k, v in metadata.items()
    ):
        raise SafeTensorsError("%s: __metadata__ must map strings to strings" % (path,))

    buf = memoryview(blob)[8 + n:]
    buf_len = size - 8 - n
    entries = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise SafeTensorsError("%s: entry %r is not an object" % (path, name))
        for field in ("dtype", "shape", "data_offsets"):
            if field not in info:
                raise SafeTensorsError("%s: entry %r lacks %r" % (path, name, field))
        dtype = info["dtype"]
        if dtype not in _DTYPES:
            raise SafeTensorsError("%s: entry %r has unsupported dtype %r" % (path, name, dtype))
        shape = info["shape"]
        if not isinstance(shape, list) or any(
            (not isinstance(s, int)) or isinstance(s, bool) or s < 0 for s in shape
        ):
            raise SafeTensorsError("%s: entry %r has an invalid shape %r" % (path, name, shape))
        offs = info["data_offsets"]
        if (
            not isinstance(offs, list)
            or len(offs) != 2
            or any((not isinstance(o, int)) or isinstance(o, bool) for o in offs)
        ):
            raise SafeTensorsError("%s: entry %r has invalid data_offsets %r" % (path, name, offs))
        begin, end = offs
        if not (0 <= begin <= end <= buf_len):
            raise SafeTensorsError(
                "%s: entry %r offsets [%d, %d] fall outside the data section of %d bytes"
                % (path, name, begin, end, buf_len)
            )
        count = math.prod(shape)
        if end - begin != count * _DTYPES[dtype][1]:
            raise SafeTensorsError(
                "%s: entry %r has %d bytes but shape %r of %s needs %d"
                % (path, name, end - begin, shape, dtype, count * _DTYPES[dtype][1])
            )
        entries.append(
            {"name": name, "dtype": dtype, "shape": tuple(shape), "begin": begin, "end": end}
        )

    # Layout check: the tensors must tile the data section exactly.
    problems = []
    pos = 0
    for e in sorted(entries, key=lambda t: (t["begin"], t["end"])):
        if e["begin"] != pos:
            problems.append(
                "tensor %r starts at byte %d, expected %d (hole or overlap)"
                % (e["name"], e["begin"], pos)
            )
        pos = max(pos, e["end"])
    if pos != buf_len:
        problems.append("data section has %d bytes but the tensors cover %d" % (buf_len, pos))
    if problems and strict:
        raise SafeTensorsError("%s: %s" % (path, "; ".join(problems)))

    tensors = {}
    for e in entries:
        np_dt = np.dtype(_DTYPES[e["dtype"]][0])
        count = math.prod(e["shape"])
        arr = np.frombuffer(buf, dtype=np_dt, count=count, offset=e["begin"])
        if e["dtype"] == "BF16":
            # bfloat16 = the top 16 bits of an IEEE float32
            arr = (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
        else:
            arr = np.array(arr, dtype=np_dt.newbyteorder("="))  # native-endian private copy
        tensors[e["name"]] = arr.reshape(e["shape"])
    return SafeTensorsFile(path, size, digest, n, dict(metadata), entries, tensors)


def to_fractions(arr):
    """Exact rational value of every entry (object array of fractions.Fraction).
    Every finite binary float is a dyadic rational, so this conversion is exact."""
    a = np.asarray(arr)
    if a.dtype.kind == "f":
        if not np.isfinite(a.astype(np.float64)).all():
            raise SafeTensorsError("non-finite value: no exact rational exists")
        flat = [Fraction(float(v)) for v in a.ravel()]
    elif a.dtype.kind in "iub":
        flat = [Fraction(int(v)) for v in a.ravel()]
    else:
        raise SafeTensorsError("to_fractions: unsupported dtype %r" % (a.dtype,))
    out = np.empty(len(flat), dtype=object)
    for i, v in enumerate(flat):
        out[i] = v
    return out.reshape(a.shape)


def f16_to_scaled_int64(arr):
    """float16 array -> (m, -24) with value == m * 2**-24 exactly (m is int64).
    Every finite float16 is a multiple of 2**-24 (the smallest subnormal) and
    |m| <= 65504 * 2**24 < 2**41, so int64 holds it."""
    a = np.asarray(arr)
    if a.dtype != np.float16:
        raise SafeTensorsError("f16_to_scaled_int64 needs a float16 array, got %r" % (a.dtype,))
    f = a.astype(np.float64)
    if not np.isfinite(f).all():
        raise SafeTensorsError("non-finite float16 value")
    scale = float(1 << 24)
    m = np.rint(f * scale).astype(np.int64)
    if not np.array_equal(m.astype(np.float64) / scale, f):
        raise SafeTensorsError("float16 -> scaled integer conversion is not exact (unexpected)")
    return m, -24


def describe(stf):
    """Human-readable summary: one string."""
    lines = []
    lines.append("file        : %s" % (stf.path,))
    lines.append("size        : %d bytes" % (stf.file_size,))
    lines.append("sha256      : %s" % (stf.sha256,))
    lines.append("header      : %d bytes of JSON" % (stf.header_len,))
    base = os.path.basename(stf.path)
    pub_name, pub_info = published_file_by_sha256(stf.sha256)
    if pub_name is not None:
        lines.append("published   : YES, the sha256 is the published value of %s%s"
                     % (pub_name, "" if pub_name == base else " (this copy has another name)"))
        if pub_info["size"] != stf.file_size:
            lines.append("published   : WARNING: size %d differs from the published %d"
                         % (stf.file_size, pub_info["size"]))
    elif base in KNOWN_FILES:
        lines.append("published   : NO: the name is a published file name but the sha256 DOES NOT MATCH "
                     "the published %s" % (KNOWN_FILES[base]["sha256"],))
    else:
        lines.append("published   : NOT VERIFIED: the sha256 is not one of the two published values")
    lines.append("metadata    :")
    if stf.metadata:
        for k in sorted(stf.metadata):
            lines.append("    %-18s = %s" % (k, stf.metadata[k]))
    else:
        lines.append("    (none)")
    lines.append("tensors     : %d, %d elements in total" % (len(stf.entries), stf.n_elements()))
    lines.append(
        "    %-22s %-5s %-22s %10s %12s %12s %12s"
        % ("key", "dtype", "shape", "elements", "min", "max", "max|v|")
    )
    for e in stf.entries:
        a = stf.tensors[e["name"]]
        cnt = int(np.prod(e["shape"], dtype=np.int64))
        if cnt and a.dtype.kind in "fiu":
            af = a.astype(np.float64)
            stats = "%12.6g %12.6g %12.6g" % (af.min(), af.max(), np.abs(af).max())
        else:
            stats = "%12s %12s %12s" % ("-", "-", "-")
        lines.append(
            "    %-22s %-5s %-22s %10d %s" % (e["name"], e["dtype"], str(e["shape"]), cnt, stats)
        )
    return "\n".join(lines)


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Print keys, shapes, dtypes and SHA-256 of a .safetensors file.")
    ap.add_argument("file")
    ap.add_argument("--expect-sha256", default=None)
    ap.add_argument("--expect-size", type=int, default=None)
    ap.add_argument("--json", default=None, help="also write the summary as JSON to this path")
    ap.add_argument("--fractions", default=None, metavar="KEY",
                    help="print the first 8 entries of this tensor as exact rationals")
    ap.add_argument("--allow-unknown", action="store_true",
                    help="do not fail when a known release file name has an unexpected size or hash")
    ap.add_argument("--require-published", action="store_true",
                    help="fail unless the sha256 is one of the two published values (whatever the file name)")
    args = ap.parse_args(argv)

    try:
        stf = read_safetensors(args.file, strict=True)
    except (OSError, SafeTensorsError) as exc:
        print("ERROR: %s" % (exc,))
        return 1
    print(describe(stf))

    ok = True
    if args.expect_sha256 is not None and args.expect_sha256.strip().lower() != stf.sha256:
        print("ERROR: sha256 is %s, expected %s" % (stf.sha256, args.expect_sha256.strip().lower()))
        ok = False
    if args.expect_size is not None and args.expect_size != stf.file_size:
        print("ERROR: size is %d bytes, expected %d" % (stf.file_size, args.expect_size))
        ok = False
    base = os.path.basename(stf.path)
    pub_name, _pub_info = published_file_by_sha256(stf.sha256)
    if args.require_published and pub_name is None:
        print("ERROR: the sha256 %s is not one of the two published values" % (stf.sha256,))
        ok = False
    if base in KNOWN_FILES and not args.allow_unknown:
        k = KNOWN_FILES[base]
        if k["size"] != stf.file_size or k["sha256"] != stf.sha256:
            print("ERROR: %s does not have the published size/sha256 (%d bytes, %s)"
                  % (base, k["size"], k["sha256"]))
            ok = False
    for name, a in stf.tensors.items():
        if a.dtype.kind == "f" and not np.isfinite(a.astype(np.float64)).all():
            print("ERROR: tensor %r contains a non-finite value" % (name,))
            ok = False

    if args.fractions is not None:
        if args.fractions not in stf.tensors:
            print("ERROR: no tensor named %r" % (args.fractions,))
            ok = False
        else:
            fr = to_fractions(stf.tensors[args.fractions]).ravel()[:8]
            print("first exact rationals of %s:" % (args.fractions,))
            for v in fr:
                print("    %s  (= %.10g)" % (v, float(v)))

    if args.json is not None:
        summary = {
            "path": os.path.abspath(stf.path),
            "file_size": stf.file_size,
            "sha256": stf.sha256,
            "header_len": stf.header_len,
            "metadata": stf.metadata,
            "tensors": [
                {"name": e["name"], "dtype": e["dtype"], "shape": list(e["shape"]),
                 "begin": e["begin"], "end": e["end"]}
                for e in stf.entries
            ],
            "n_elements": stf.n_elements(),
            "ok": ok,
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
            f.write("\n")
    print("RESULT: %s" % ("OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
