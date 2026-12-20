# -*- coding: utf-8 -*-
"""Pure tests (no torch, temp dir only) of the checkpoint file logic of p6_resume.py: atomic write, sidecar order,
newest-valid selection with a missing sidecar, a truncated file, a wrong hash and stray temp files.
Run:  python -B test_p6_resume_io.py   (seconds)"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p6_resume as r  # noqa: E402


def main():
    ok = True
    with tempfile.TemporaryDirectory() as d:
        assert r.find_latest_valid(d) is None
        r.write_checkpoint_bytes(d, r.ckpt_name(200), b"A" * 1000, {"g": 200})
        r.write_checkpoint_bytes(d, r.ckpt_name(400), b"B" * 1000, {"g": 400})
        g, path, side = r.find_latest_valid(d)
        ok &= (g == 400 and side["sha256"] == r.sha256_bytes(b"B" * 1000))
        # newer checkpoint written but sidecar missing (preempted between the two writes) -> 400 is used
        r.atomic_write_bytes(os.path.join(d, r.ckpt_name(600)), b"C" * 1000)
        ok &= r.find_latest_valid(d)[0] == 400
        # sidecar present but file truncated (half-uploaded) -> skipped
        r.write_checkpoint_bytes(d, r.ckpt_name(800), b"D" * 1000, {"g": 800})
        with open(os.path.join(d, r.ckpt_name(800)), "wb") as f:
            f.write(b"D" * 10)
        ok &= r.find_latest_valid(d)[0] == 400
        # same size, different content -> hash mismatch -> skipped
        r.write_checkpoint_bytes(d, r.ckpt_name(1000), b"E" * 1000, {"g": 1000})
        with open(os.path.join(d, r.ckpt_name(1000)), "wb") as f:
            f.write(b"F" * 1000)
        ok &= r.find_latest_valid(d)[0] == 400
        # stray temp files and unrelated names are ignored
        for junk in (".p6_g000001200.ckpt.tmp-77", "p6_g12.ckpt", "notes.txt"):
            with open(os.path.join(d, junk), "wb") as f:
                f.write(b"x")
        ok &= r.find_latest_valid(d)[0] == 400
        # a valid newer one wins again
        r.write_checkpoint_bytes(d, r.ckpt_name(1200), b"G" * 1000, {"g": 1200})
        g, path, side = r.find_latest_valid(d)
        ok &= g == 1200 and json.load(open(path + ".json"))["g"] == 1200
        ok &= not any(fn.startswith(".p6_g000001200.ckpt.tmp-%d" % os.getpid()) for fn in os.listdir(d))
    print("p6_resume file logic: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
