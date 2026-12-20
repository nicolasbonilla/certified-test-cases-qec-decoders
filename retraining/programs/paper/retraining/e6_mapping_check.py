# -*- coding: utf-8 -*-
"""
e6_mapping_check.py -- driver of the registered mapping check of E6 (registration Section 6.6) on the public
hardware datasets.  Not a registered file (deviation note of 2026-12-13).  It involves no model: for every
surface-code experiment folder of a dataset it reads the folder's circuit and calls the frozen
eval_programs/e6_hardware.mapping_check unchanged.

Rules, fixed in the deviation note before the first run on a real file:
 (i)   the check of a folder is the frozen function's default: the detector error model that Stim derives from the
       folder's circuit.  The same call with the dataset's own model file is recorded beside it (descriptive).
 (ii)  the number of rounds T handed to the reference is the folder's number of rounds r, or r-1 or r+1 if only
       that value gives the reference the hardware circuit's number of detectors.
 (iii) each call is made on the circuit as it is and on a copy whose detector coordinates are turned by 45 degrees,
       (x, y) -> (x + y, x - y); a folder passes if either copy passes.

usage:
  python -I -B e6_mapping_check.py list   ARCHIVE                  names of the experiment folders, nothing else
  python -I -B e6_mapping_check.py check  ARCHIVE --dataset NAME --out OUT.json [--only REGEX]
ARCHIVE is a zip file on disk or an http(s) address of one (then only the byte ranges that are needed are read).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "eval_programs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# the two ways in which the datasets name an experiment folder (2023: one level; 2025: patch/basis/rounds)
FOLDER_2023 = re.compile(r"(?:^|/)(surface_code_b([XZ])_d(\d+)_r(\d+)_center_(\d+)_(\d+))/$")
FOLDER_2025 = re.compile(r"(?:^|/)(d(\d+)_at_q(\d+)_(\d+)/([XZ])/r(\d+))/$")
CIRCUIT_NAMES = ("circuit_noisy.stim", "circuit_noisy_si1000.stim")
DEM_NAMES = ("circuit_detector_error_model.dem",
             "decoding_results/correlated_matching_decoder_with_si1000_prior/error_model.dem")


def parse_folder(head):
    """(name, basis, d, rounds, row, col) of an experiment folder path that ends with a slash, or None."""
    m = FOLDER_2023.search(head)
    if m:
        return (m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6)))
    m = FOLDER_2025.search(head)
    if m:
        return (m.group(1), m.group(5), int(m.group(2)), int(m.group(6)), int(m.group(3)), int(m.group(4)))
    return None


class HttpFile(io.RawIOBase):
    """A read-only, seekable view of a remote file through HTTP byte ranges (so that zipfile can read single
    members of a large archive).  Blocks of 1 MiB are kept in memory."""
    BLOCK = 1 << 20

    def __init__(self, url):
        import urllib.request
        self._rq = urllib.request
        self.url = url
        self.pos = 0
        self.cache = {}
        self.fetched = 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=120) as r:
            self.url = r.geturl()
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _block(self, k):
        if k not in self.cache:
            a = k * self.BLOCK
            b = min(self.size, a + self.BLOCK) - 1
            for attempt in range(5):
                try:
                    req = self._rq.Request(self.url, headers={"Range": "bytes=%d-%d" % (a, b),
                                                              "User-Agent": "python-urllib"})
                    with self._rq.urlopen(req, timeout=180) as r:
                        if r.status != 206:
                            raise IOError("the server did not honour the byte range (status %s)" % r.status)
                        data = r.read()
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(3 * (attempt + 1))
            if len(self.cache) > 96:
                self.cache.pop(next(iter(self.cache)))
            self.cache[k] = data
            self.fetched += len(data)
        return self.cache[k]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            k, o = divmod(self.pos, self.BLOCK)
            chunk = self._block(k)[o:o + n]
            if not chunk:
                break
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def open_archive(src):
    if re.match(r"https?://", src):
        f = HttpFile(src)
        return zipfile.ZipFile(io.BufferedReader(f, buffer_size=HttpFile.BLOCK)), f
    return zipfile.ZipFile(src), None


def folders(z):
    """{folder path (with trailing slash): (name, basis, d, rounds, row, col)} for every surface-code folder."""
    out = {}
    for n in z.namelist():
        head = n.rsplit("/", 1)[0] + "/" if "/" in n else ""
        if head and head not in out:
            info = parse_folder(head)
            if info:
                out[head] = info
    return out


def turned(circuit):
    """A copy of the (flattened) circuit whose detector coordinates are turned by 45 degrees."""
    import stim
    new = stim.Circuit()
    for inst in circuit.flattened():
        if inst.name == "DETECTOR":
            a = inst.gate_args_copy()
            if len(a) >= 2:
                a = [a[0] + a[1], a[0] - a[1]] + list(a[2:])
            new.append("DETECTOR", inst.targets_copy(), a)
        else:
            new.append(inst)
    return new


def choose_T(E, d, r, basis, n_det):
    counts = {}
    for T in (r, r - 1, r + 1):
        if T < 1:
            continue
        try:
            counts[T] = len(E.reference_layout(d, T, basis))
        except Exception as e:                                           # the reference cannot be built at this (d, T)
            counts[T] = "error: %s" % (str(e)[:120])
    for T in (r, r - 1, r + 1):
        if counts.get(T) == n_det:
            return T, counts
    return None, counts


def one_call(E, circ, d, T, basis, hw_dem):
    try:
        r = E.mapping_check(circ, d, T, basis, hw_dem=hw_dem)
    except Exception as e:
        return {"passed": False, "reason": "the frozen function raised %s: %s" % (type(e).__name__, str(e)[:300])}
    return r


def check_folder(E, z, head, info, keep_perm=True):
    import stim
    name, basis, d, r = info[0], info[1], info[2], info[3]
    rec = {"folder": name, "basis": basis, "d": d, "rounds": r, "patch_center": [info[4], info[5]]}
    names = set(z.namelist())
    cpath = next((head + c for c in CIRCUIT_NAMES if head + c in names), None)
    if cpath is None:
        rec.update(passed=False, reason="no circuit file in the folder")
        return rec
    ctext = z.read(cpath)
    rec["circuit_file"] = cpath
    rec["circuit_sha256"] = hashlib.sha256(ctext).hexdigest()
    circ = stim.Circuit(ctext.decode("utf-8"))
    rec["hardware_detectors"] = circ.num_detectors
    T, counts = choose_T(E, d, r, basis, circ.num_detectors)
    rec["reference_detectors_by_T"] = {str(k): v for k, v in counts.items()}
    if T is None:
        rec.update(passed=False, T=None,
                   reason="the reference has a different number of detectors for T = r, r-1 and r+1")
        return rec
    rec["T"] = T
    dpath = next((head + c for c in DEM_NAMES if head + c in names), None)
    file_dem = None
    if dpath is not None:
        dtext = z.read(dpath)
        rec["dem_file"] = dpath
        rec["dem_file_sha256"] = hashlib.sha256(dtext).hexdigest()
        try:
            file_dem = stim.DetectorErrorModel(dtext.decode("utf-8"))
        except Exception as e:
            rec["dem_file_error"] = str(e)[:200]
    copies = (("as given", circ), ("turned by 45 degrees", turned(circ)))
    calls, passed, perm, why = [], False, None, None
    for label, c in copies:
        res = one_call(E, c, d, T, basis, None)
        calls.append({"coordinates": label, "model": "derived by Stim from the circuit (the registered check)",
                      "passed": bool(res["passed"]), "reason": res["reason"]})
        if res["passed"] and not passed:
            passed, perm, why = True, res.get("permutation"), "%s; coordinates %s" % (res["reason"], label)
        if file_dem is not None:
            res2 = one_call(E, c, d, T, basis, file_dem)
            calls.append({"coordinates": label, "model": "the dataset's own model file (descriptive)",
                          "passed": bool(res2["passed"]), "reason": res2["reason"]})
    rec["calls"] = calls
    rec["passed"] = passed
    rec["reason"] = why if passed else "; ".join("%s: %s" % (c["coordinates"], c["reason"]) for c in calls
                                                 if c["model"].startswith("derived"))
    if passed and keep_perm:
        rec["permutation"] = perm
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("list", "check"))
    ap.add_argument("archive")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--out")
    ap.add_argument("--only", default="", help="regular expression on the folder name")
    a = ap.parse_args(argv)
    z, remote = open_archive(a.archive)
    fs = folders(z)
    if a.only:
        fs = {h: i for h, i in fs.items() if re.search(a.only, i[0])}
    if a.cmd == "list":
        for h in sorted(fs):
            print(h)
        print("%d surface-code folders; archive entries: %d" % (len(fs), len(z.namelist())))
        if remote is not None:
            print("bytes read from the remote archive: %d of %d" % (remote.fetched, remote.size))
        return 0
    if not a.out:
        print("check needs --out")
        return 2
    import stim
    import e6_hardware as E
    here = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    out = {"what": "E6 mapping check (registration Section 6.6; deviation note of 2026-12-13)",
           "dataset": a.dataset, "archive": a.archive if remote is None else remote.url.split("?")[0],
           "stim": stim.__version__, "python": sys.version.split()[0],
           "e6_hardware_sha256": here(os.path.join(ROOT, "eval_programs", "e6_hardware.py")),
           "circuit_py_sha256": here(os.path.join(ROOT, "src", "circuit.py")),
           "driver_sha256": here(os.path.abspath(__file__)), "folders": []}
    t0 = time.time()
    for k, h in enumerate(sorted(fs)):
        rec = check_folder(E, z, h, fs[h])
        out["folders"].append(rec)
        print("%3d/%d %-46s T=%s  %s" % (k + 1, len(fs), rec["folder"], rec.get("T"),
                                         "PASS" if rec["passed"] else "no"), flush=True)
    out["n_folders"] = len(out["folders"])
    out["n_passed"] = sum(1 for r in out["folders"] if r["passed"])
    out["seconds"] = round(time.time() - t0, 1)
    if remote is not None:
        out["bytes_read_from_remote_archive"] = remote.fetched
        out["remote_archive_size"] = remote.size
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with io.open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print("passed: %d of %d folders -> %s" % (out["n_passed"], out["n_folders"], a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
