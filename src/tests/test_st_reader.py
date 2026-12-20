# -*- coding: utf-8 -*-
"""Self-checks of st_reader.py on synthetic files written here by hand (struct + json)."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from fractions import Fraction

import numpy as np

import st_reader


def _write(path, tensors, metadata=None, header_len_override=None, shift_second=0, dup_key=False):
    """tensors: list of (name, dtype_name, little-endian numpy array)."""
    header_items = []
    blobs = []
    off = 0
    for idx, (name, dt, arr) in enumerate(tensors):
        raw = arr.tobytes()
        begin = off + (shift_second if idx == 1 else 0)
        header_items.append((name, {"dtype": dt, "shape": list(arr.shape), "data_offsets": [begin, begin + len(raw)]}))
        off = begin + len(raw)
        blobs.append((begin, raw))
    parts = []
    if metadata is not None:
        parts.append('"__metadata__":' + json.dumps(metadata, separators=(",", ":")))
    for name, info in header_items:
        parts.append(json.dumps(name) + ":" + json.dumps(info, separators=(",", ":")))
    if dup_key:
        parts.append(parts[-1])
    text = "{" + ",".join(parts) + "}"
    hjson = text.encode("utf-8")
    hjson += b" " * ((8 - len(hjson) % 8) % 8)          # official writers pad with spaces
    n = len(hjson) if header_len_override is None else header_len_override
    data = bytearray(off)
    for begin, raw in blobs:
        data[begin:begin + len(raw)] = raw
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", n))
        f.write(hjson)
        f.write(bytes(data))


def _sample_tensors():
    f16 = np.array([[0.1, -0.0, 2.0 ** -24], [65504.0, -1.5, 0.5]], dtype="<f2")
    f32 = np.array([1.0, -2.5, 3.25], dtype="<f4")
    f64 = np.array([[1e-300, 2.0]], dtype="<f8")
    i64 = np.array([-5, 7], dtype="<i8")
    u8 = np.array([0, 255, 3], dtype="|u1")
    bf = np.array([0x3DCD, 0x3F80], dtype="<u2")            # bfloat16 patterns of ~0.1 and 1.0
    return [("b.f16", "F16", f16), ("a.f32", "F32", f32), ("c.f64", "F64", f64),
            ("d.i64", "I64", i64), ("e.u8", "U8", u8), ("f.bf16", "BF16", bf)]


def test_round_trip_and_hash():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "synthetic.safetensors")
        tensors = _sample_tensors()
        _write(path, tensors, metadata={"model_id": "1", "quant_format": "fp16"})
        stf = st_reader.read_safetensors(path)
        with open(path, "rb") as f:
            blob = f.read()
        assert stf.sha256 == hashlib.sha256(blob).hexdigest()
        assert stf.file_size == len(blob)
        assert stf.header_len == struct.unpack("<Q", blob[:8])[0]
        assert stf.metadata == {"model_id": "1", "quant_format": "fp16"}
        assert list(stf.tensors.keys()) == [t[0] for t in tensors], "header order must be preserved"
        for name, dt, arr in tensors:
            got = stf.tensors[name]
            assert got.shape == arr.shape, name
            if dt == "BF16":
                assert got.dtype == np.float32
                assert float(got[0]) == 0.10009765625 and float(got[1]) == 1.0
            else:
                assert got.dtype == arr.dtype.newbyteorder("="), (name, got.dtype)
                assert np.array_equal(got, arr), name
        # the sign of zero and the subnormal survive
        a = stf.tensors["b.f16"]
        assert np.signbit(a[0, 1]) and float(a[0, 2]) == 2.0 ** -24 and float(a[1, 0]) == 65504.0
        assert stf.n_elements() == 6 + 3 + 2 + 2 + 3 + 2
        assert "sha256" in st_reader.describe(stf)
        assert st_reader.main([path]) == 0


def test_exact_rationals():
    a = np.array([0.1, 0.5, -1.5, 2.0 ** -24, 65504.0], dtype=np.float16)
    fr = st_reader.to_fractions(a)
    assert fr[0] == Fraction(819, 8192), fr[0]            # fp16(0.1) = 0.0999755859375
    assert fr[1] == Fraction(1, 2) and fr[2] == Fraction(-3, 2)
    assert fr[3] == Fraction(1, 2 ** 24) and fr[4] == Fraction(65504)
    m, e = st_reader.f16_to_scaled_int64(a)
    assert e == -24
    assert m.dtype == np.int64
    assert int(m[3]) == 1 and int(m[4]) == 65504 * 2 ** 24 and int(m[1]) == 2 ** 23
    for k in range(len(a)):
        assert Fraction(int(m[k]), 2 ** 24) == fr[k]
    f64 = st_reader.to_fractions(np.array([0.1], dtype=np.float64))
    assert f64[0] == Fraction(3602879701896397, 36028797018963968)


def test_rejects_bad_files():
    with tempfile.TemporaryDirectory() as tmp:
        tensors = _sample_tensors()
        cases = {
            "too_long_header": dict(header_len_override=10 ** 9),
            "hole": dict(shift_second=4),
            "duplicate": dict(dup_key=True),
        }
        for label, kw in cases.items():
            path = os.path.join(tmp, label + ".safetensors")
            _write(path, tensors, metadata={"k": "v"}, **kw)
            try:
                st_reader.read_safetensors(path, strict=True)
            except st_reader.SafeTensorsError:
                pass
            else:
                raise AssertionError("a file with defect %r was accepted" % (label,))
        # a hole is tolerated only when strict=False
        stf = st_reader.read_safetensors(os.path.join(tmp, "hole.safetensors"), strict=False)
        assert np.array_equal(stf.tensors["a.f32"], tensors[1][2])
        short = os.path.join(tmp, "short.safetensors")
        with open(short, "wb") as f:
            f.write(b"\x01\x02")
        try:
            st_reader.read_safetensors(short)
        except st_reader.SafeTensorsError:
            pass
        else:
            raise AssertionError("a 2-byte file was accepted")


def test_published_files_are_recognised_by_hash_not_by_name():
    fast = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
    name, info = st_reader.published_file_by_sha256(st_reader.KNOWN_FILES[fast]["sha256"].upper())
    assert name == fast and info["n_params"] == 912772
    assert st_reader.published_file_by_sha256("0" * 64) == (None, None)
    with tempfile.TemporaryDirectory() as tmp:
        # a synthetic file is not a published one: accepted without the flag, refused with it,
        # and refused when it carries a published NAME (its hash is not the published hash)
        other = os.path.join(tmp, "renamed_copy.safetensors")
        _write(other, _sample_tensors(), metadata={"k": "v"})
        assert st_reader.main([other]) == 0
        assert st_reader.main([other, "--require-published"]) == 1
        assert st_reader.main([other, "--expect-sha256", "0" * 64]) == 1
        with open(other, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        assert st_reader.main([other, "--expect-sha256", digest.upper()]) == 0
        impostor = os.path.join(tmp, fast)
        _write(impostor, _sample_tensors(), metadata={"k": "v"})
        assert st_reader.main([impostor]) == 1


def test_known_file_table_is_consistent():
    for name, info in st_reader.KNOWN_FILES.items():
        assert name.endswith(".safetensors") and len(info["sha256"]) == 64
        # size = 8 bytes + header + 2 bytes per fp16 parameter
        assert info["size"] - 8 - 2 * info["n_params"] > 0
    k = st_reader.KNOWN_FILES
    assert k["ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"]["n_params"] == \
        (4 * 128 * 27 + 128) + 2 * (128 * 128 * 27 + 128) + (128 * 4 * 27 + 4)
    assert k["ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors"]["n_params"] == \
        (4 * 128 * 27 + 128) + 4 * (128 * 128 * 27 + 128) + (128 * 4 * 27 + 4)
