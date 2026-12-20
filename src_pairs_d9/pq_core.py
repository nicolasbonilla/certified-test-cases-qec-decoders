#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pq_core.py -- the PURE core of the separate study PLAN_ESTUDIO_PAREJAS_D9.md (written 2026-11-28, before this code):
every unordered pair of distinct mechanisms of each basis at d = T = 9, Fast model, p = 0.006 and 0.003.

NOT a stage of the audit; its own ledger, never added to the ledgers of rule 3.  Needs only numpy and the standard
library: no network, no circuit, no matcher (the pure tests run it on the laptop).

  ranks        the pair (i, j), i < j < n, has rank r = i(2n - i - 1)/2 + (j - i - 1)  (lexicographic order)
  blocks       consecutive ranks [k B, min((k+1) B, N)), B = 250,000; order X 0..K_X-1 then Z 0..K_Z-1
  sample       the audit's sample text 'b:i,j'; in the 1 % sample when the first 8 bytes of its SHA-256 (big-endian)
               are below floor(2^64 / 100)  (search4.sample_text / digest64, the same text)
  state        the checkpoint: the records of the blocks done, always a prefix of the fixed order
  ledger       every network pass, written to disk BEFORE the pass is made
  verdict      the sentences (a), (b), (c) of plan section 6
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time

import numpy as np

PLAN_NAME = "PLAN_ESTUDIO_PAREJAS_D9.md"
PLAN_SHA256 = "e0b713bf2db563de1df56429123fafd0671dee76faea522c712206ab28554788"
RULES_SHA256 = "e93c4866320142b1613825d9f8fb2e9373f166f0aa1ab92889d5f710ff58245a"
AMENDMENT_NAME = "PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_1.md"       # both cards from run 2 on (author, 2026-11-28)
AMENDMENT_SHA256 = "665535cf72fd52a8686b992a06e9f9be9205e76c289da08ee13e2fd9bdebba8e"
AMENDMENT3_NAME = "PLAN_ESTUDIO_PAREJAS_D9_ENMIENDA_3.md"      # run 1 never ran; the cross-check reference
AMENDMENT3_SHA256 = "07787ca406446dd0c53b8fc9e45dc584c495ab5039c9a3bca491052ef153d380"
CROSSCHECK_BLOCK = ("X", 0)                    # amendment 1, point 4: both cards evaluate it at every start
EXIT_CROSSCHECK = 16
D = 9
T = 9
PS = (0.006, 0.003)
REF_P = 0.006                         # mechanism index = position in the undecomposed model at p = 0.006
BASES = ("X", "Z")
N_MECH = {"X": 11899, "Z": 11898}
CIRCUIT_SHA256 = {   # session 1's single-fault scan (session1_inputs/fast_d9_T9_scan_summary.json)
    "X": {"0.003": "0fa86bd7b534da215f58cb4611236db52d60ddc588da819b0d547a91026195e2",
          "0.006": "2f0e9b8d357fd57b289185ce23ecf4550e66f399354cc35ea26865df8cf939fe"},
    "Z": {"0.003": "08fadb55e9b763334da2373c9e09baa95f5f1ce0d2f9558e9f72970387bc8bc6",
          "0.006": "31630d37b979a95bf322970d5bb05975b5248c649269d42683a07d8965b77fda"},
}
FAST_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
WEIGHTS_SHA256 = "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"
MARGIN_FAST = 0.014380839148401492    # margin of rule 1 of the Fast model (session 1; inclusive)
DELTA_NEAR_LIMIT = 1e-3
DELTA_ALL_LIMIT = 1e-2
NEAR_THRESHOLD = 1.0
BLOCK_PAIRS = 250000
SAMPLE_DENOMINATOR = 100
PORT_CHECK_PAIRS = 128                # per basis, at the start of every notebook
TOTAL_PAIRS = 141562404

R_FAIL = {"0.006": 1, "0.003": 2}     # reasons for a double-precision pass (bits)
R_MARGIN = 4
R_SAMPLE = 8
MODES = ("full", "timing", "selfcheck", "crosscheck")

SENTENCE_A = ("every pair of mechanisms at d=9 was evaluated at p=0.003 and 0.006 and none is a failing set; with "
              "the single mechanisms, also all evaluated, the smallest failing weight of the Fast pipeline at d=9 is "
              "three at both values of p, in the detector error model; that a screened pair is not a failing set "
              "rests on the measured agreement of the screen with double precision, not on a proof")


class StateError(RuntimeError):
    """The checkpoint is not a prefix of the fixed order, or belongs to another study or mode."""


def pk(p):
    return "%g" % (float(p),)


PS_KEYS = tuple(pk(p) for p in PS)


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ----------------------------------------------------------------------------
# ranks and blocks
# ----------------------------------------------------------------------------

def n_pairs(n):
    n = int(n)
    return n * (n - 1) // 2


def row_start(i, n):
    """Rank of (i, i + 1): the number of pairs whose first member is below i."""
    i = np.asarray(i, dtype=np.int64)
    return i * (2 * int(n) - i - 1) // 2


def rank(i, j, n):
    i = np.asarray(i, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    if np.any(i < 0) or np.any(j <= i) or np.any(j >= int(n)):
        raise ValueError("a pair must satisfy 0 <= i < j < n")
    return row_start(i, n) + (j - i - 1)


def unrank(r, n):
    """(i, j) int64 arrays of the ranks r (0 <= r < n(n-1)/2)."""
    n = int(n)
    r = np.atleast_1d(np.asarray(r, dtype=np.int64))
    N = n_pairs(n)
    if r.size and (r.min() < 0 or r.max() >= N):
        raise ValueError("a rank lies outside 0..%d" % (N - 1,))
    a = 2.0 * n - 1.0
    i = np.floor((a - np.sqrt(np.maximum(a * a - 8.0 * r.astype(np.float64), 0.0))) / 2.0).astype(np.int64)
    i = np.clip(i, 0, max(n - 2, 0))
    for _ in range(4):                                   # exact integer correction of the float estimate
        up = (i + 1 <= n - 2) & (row_start(i + 1, n) <= r)
        dn = row_start(i, n) > r
        if not (up.any() or dn.any()):
            break
        i = i + up.astype(np.int64) - dn.astype(np.int64)
    if np.any(row_start(i, n) > r) or np.any((i + 1 <= n - 2) & (row_start(i + 1, n) <= r)):
        raise AssertionError("unrank did not converge")
    j = r - row_start(i, n) + i + 1
    return i, j


def n_blocks(n, block=None):
    block = BLOCK_PAIRS if block is None else int(block)
    return int(math.ceil(n_pairs(n) / float(block)))


def block_range(n, k, block=None):
    block = BLOCK_PAIRS if block is None else int(block)
    N = n_pairs(n)
    k = int(k)
    if not (0 <= k < n_blocks(n, block)):
        raise ValueError("no block %d" % (k,))
    return k * int(block), min((k + 1) * int(block), N)


def schedule(n_mech=None, block=None):
    """The fixed order of the blocks: [(basis, k)], X 0..K_X-1 then Z 0..K_Z-1."""
    block = BLOCK_PAIRS if block is None else int(block)
    n_mech = n_mech or N_MECH
    return [(b, k) for b in BASES for k in range(n_blocks(n_mech[b], block))]


def block_id(basis, k):
    return "%s-%04d" % (basis, int(k))


# ----------------------------------------------------------------------------
# the hash sample, the port-check pairs, the margin in single precision
# ----------------------------------------------------------------------------

def sample_text(basis, i, j):
    a, b = sorted((int(i), int(j)))
    return "%s:%d,%d" % (basis, a, b)


def digest64(basis, i, j):
    return int.from_bytes(hashlib.sha256(sample_text(basis, i, j).encode("ascii")).digest()[:8], "big")


def in_sample_many(basis, I, J, denominator=None):
    denominator = SAMPLE_DENOMINATOR if denominator is None else denominator
    lim = (1 << 64) // int(denominator)
    sha = hashlib.sha256
    pre = ("%s:" % (basis,))
    out = np.zeros(len(I), dtype=bool)
    for q, (a, b) in enumerate(zip(np.asarray(I).tolist(), np.asarray(J).tolist())):
        if a > b:
            a, b = b, a
        out[q] = int.from_bytes(sha(("%s%d,%d" % (pre, a, b)).encode("ascii")).digest()[:8], "big") < lim
    return out


def port_check_ranks(N, count=None):
    count = PORT_CHECK_PAIRS if count is None else count
    """count ranks spread evenly over 0..N-1, the first and the last included."""
    N, count = int(N), int(count)
    if count <= 1 or N <= 1:
        return [0]
    return sorted(set((k * (N - 1)) // (count - 1) for k in range(count)))


def margin_as_float32(margin=MARGIN_FAST):
    """The largest float32 <= margin (f_measure.margin_as_float32): for float32 a >= 0, double(a) <= margin
    exactly when a <= this value."""
    m = float(margin)
    m32 = np.float32(m)
    if float(m32) > m:
        m32 = np.nextafter(m32, np.float32(-np.inf))
    nxt = np.nextafter(m32, np.float32(np.inf))
    if not (float(m32) <= m < float(nxt)):
        raise AssertionError("no float32 threshold for %r" % (m,))
    return np.float32(m32)


def reasons(fail_by_p, in_margin, in_sample):
    """uint8 reason bits of every pair: R_FAIL[p] | R_MARGIN | R_SAMPLE."""
    r = np.zeros(len(in_margin), dtype=np.uint8)
    for q in PS_KEYS:
        r |= np.where(np.asarray(fail_by_p[q], dtype=bool), R_FAIL[q], 0).astype(np.uint8)
    r |= np.where(np.asarray(in_margin, dtype=bool), R_MARGIN, 0).astype(np.uint8)
    r |= np.where(np.asarray(in_sample, dtype=bool), R_SAMPLE, 0).astype(np.uint8)
    return r


def failing(final, base, obs):
    """Failing set (paper's definition): the pipeline is wrong and PyMatching alone is right."""
    final, base, obs = (np.asarray(a, dtype=np.uint8) for a in (final, base, obs))
    return (final != obs) & (base == obs)


# ----------------------------------------------------------------------------
# files
# ----------------------------------------------------------------------------

def json_safe(obj):
    """numpy scalars and arrays to Python; a float that is not finite to its text; anything else unknown to repr."""
    if isinstance(obj, dict):
        return dict((str(k), json_safe(v)) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else repr(v)
    if obj is None or isinstance(obj, str):
        return obj
    return repr(obj)


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(json_safe(obj), f, indent=1, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# the state (checkpoint)
# ----------------------------------------------------------------------------

def new_state(mode, n_mech=None, block=None):
    block = BLOCK_PAIRS if block is None else int(block)
    if mode not in MODES:
        raise ValueError("mode %r" % (mode,))
    n_mech = dict(n_mech or N_MECH)
    return {"study": PLAN_NAME, "plan_sha256": PLAN_SHA256, "mode": mode, "block_pairs": int(block),
            "n_mech": n_mech, "blocks": [], "failing_pairs_f64": [], "runs": [], "stopped": None,
            "created_utc": now_utc()}


def validate_state(st, mode=None, n_mech=None, block=None):
    """Raises StateError unless st is a state of this study whose records are distinct blocks of the fixed order, each
    with its exact range, listed in the fixed order (amendment 1: with two cards the records of one card are those of
    its share, so a state may have gaps; with one card it is a prefix)."""
    block = BLOCK_PAIRS if block is None else int(block)
    if st.get("study") != PLAN_NAME or st.get("plan_sha256") != PLAN_SHA256:
        raise StateError("the checkpoint belongs to another study or plan")
    if mode is not None and st.get("mode") != mode:
        raise StateError("the checkpoint is of mode %r, not %r" % (st.get("mode"), mode))
    if int(st.get("block_pairs", -1)) != int(block):
        raise StateError("the checkpoint has blocks of %r pairs, not %d" % (st.get("block_pairs"), block))
    n_mech = dict(n_mech or N_MECH)
    if dict(st.get("n_mech") or {}) != n_mech:
        raise StateError("the checkpoint has %r mechanisms, not %r" % (st.get("n_mech"), n_mech))
    pos = dict((bk, q) for q, bk in enumerate(schedule(n_mech, block)))
    last = -1
    for rec in st.get("blocks") or []:
        bk = (rec.get("basis"), int(rec.get("k", -1)))
        if bk not in pos:
            raise StateError("record %r is not a block of the fixed order" % (bk,))
        if pos[bk] <= last:
            raise StateError("record %s is repeated or out of the fixed order" % (block_id(*bk),))
        last = pos[bk]
        lo, hi = block_range(n_mech[bk[0]], bk[1], block)
        if (int(rec.get("lo", -1)), int(rec.get("hi", -1)), int(rec.get("pairs", -1))) != (lo, hi, hi - lo):
            raise StateError("record %s is [%r, %r) with %r pairs, the fixed order has [%d, %d)"
                             % (block_id(*bk), rec.get("lo"), rec.get("hi"), rec.get("pairs"), lo, hi))
    return True


def assigned(k, part):
    """Amendment 1: block k (of either basis) belongs to card k mod 2; part None = one card takes every block."""
    return part is None or int(k) % 2 == int(part)


def next_block(st, n_mech=None, block=None, part=None):
    """The first block of the fixed order (of the share `part`) that has no record."""
    block = BLOCK_PAIRS if block is None else int(block)
    done = set((r["basis"], int(r["k"])) for r in st["blocks"])
    for bk in schedule(dict(n_mech or st["n_mech"]), block):
        if bk not in done and assigned(bk[1], part):
            return bk
    return None


def remaining(st, part=None, n_mech=None, block=None):
    """Every block of the share `part` without a record, in the fixed order."""
    done = set((r["basis"], int(r["k"])) for r in st["blocks"])
    return [bk for bk in schedule(dict(n_mech or st["n_mech"]), block) if bk not in done and assigned(bk[1], part)]


def record_block(st, rec, n_mech=None, block=None, part=None):
    """Records the next block of the share (any other block: StateError); the records stay in the fixed order."""
    block = BLOCK_PAIRS if block is None else int(block)
    nb = next_block(st, n_mech, block, part)
    if nb is None or (rec.get("basis"), int(rec.get("k", -1))) != nb:
        raise StateError("block %r is not the next one of the fixed order (%r)" % ((rec.get("basis"), rec.get("k")), nb))
    pos = dict((bk, q) for q, bk in enumerate(schedule(dict(n_mech or st["n_mech"]), block)))
    st["blocks"].append(rec)
    st["blocks"].sort(key=lambda r: pos[(r["basis"], int(r["k"]))])
    validate_state(st, None, n_mech, block)
    return st


def merge_states(states, n_mech=None, block=None):
    """Amendment 1: one state of mode 'full' from several (earlier notebooks, the two cards).  A block recorded in two
    states must have the same record file (an inherited record); two different records of one block: StateError (it
    would have been evaluated twice).  A stop in any state is kept."""
    full = [s for s in states if s.get("mode") == "full"]
    if not full:
        return None
    for s in full:
        validate_state(s, "full", n_mech, block)
    out = new_state("full", n_mech, block)
    out["created_utc"] = min(s.get("created_utc") or "" for s in full)
    by = {}
    for s in full:
        for r in s["blocks"]:
            bk = (r["basis"], int(r["k"]))
            if bk in by and by[bk]["file_sha256"] != r["file_sha256"]:
                raise StateError("block %s has two different records: evaluated twice" % (block_id(*bk),))
            by.setdefault(bk, r)
    pos = dict((bk, q) for q, bk in enumerate(schedule(dict(n_mech or N_MECH), block)))
    out["blocks"] = [by[bk] for bk in sorted(by, key=lambda x: pos[x])]
    seen = set()
    for s in full:
        for h in s.get("failing_pairs_f64") or []:
            if h["id"] not in seen:
                seen.add(h["id"])
                out["failing_pairs_f64"].append(h)
        for r in s.get("runs") or []:
            if r not in out["runs"]:
                out["runs"].append(r)
        if s.get("stopped") and not out["stopped"]:
            out["stopped"] = s["stopped"]
    validate_state(out, "full", n_mech, block)
    return out


def choose_prior(states):
    """Of several checkpoints of mode 'full' (from earlier notebooks), the one with the most blocks; every other must
    be a prefix of it (same records).  Returns the chosen state or None."""
    full = [s for s in states if s.get("mode") == "full"]
    if not full:
        return None
    full.sort(key=lambda s: len(s["blocks"]))
    best = full[-1]
    for s in full[:-1]:
        n = len(s["blocks"])
        if [r.get("file_sha256") for r in s["blocks"]] != [r.get("file_sha256") for r in best["blocks"][:n]]:
            raise StateError("two checkpoints of earlier notebooks disagree on their common blocks")
    return best


# ----------------------------------------------------------------------------
# the ledger
# ----------------------------------------------------------------------------

USES = ("screen:pairs", "screen:rule2", "screen:port_check", "screen:selfcheck",
        "f64:pairs", "f64:rule2", "f64:port_check", "f64:selfcheck", "interval",
        "screen:crosscheck", "f64:crosscheck")


class Ledger(object):
    """Every network pass of the study, on disk BEFORE it is made.  'open' holds, per block, the passes of the blocks
    in progress (one screened while the one before waits for double precision); a block whose record is never written
    moves them to 'interrupted_not_recorded' (at the end of the run, or at the next start)."""

    def __init__(self, path, prior=None, run_info=None):
        self.path = path
        if prior is not None:
            d = json.loads(json.dumps(prior))
            if d.get("study") != PLAN_NAME:
                raise StateError("the prior ledger belongs to another study")
        else:
            d = {"study": PLAN_NAME, "plan_sha256": PLAN_SHA256, "uses": dict((u, 0) for u in USES), "runs": [],
                 "open": {}, "interrupted_not_recorded": [], "timing_runs_included": [],
                 "never_added_to": "the ledgers of rule 3 of the audit (REGLAS_DE_PARADA.md): this study has its own"}
        self.d = d
        self.run = {"run": len(d["runs"]) + 1, "started_utc": now_utc(), "uses": dict((u, 0) for u in USES)}
        self.run.update(run_info or {})
        d["runs"].append(self.run)
        self.save()

    def settle_open(self, recorded_ids):
        """At a start: each 'open' block of an earlier notebook is closed if its record exists, else interrupted."""
        opened = self.d.get("open") or {}
        if opened:
            done = set(recorded_ids)
            for bid in sorted(opened):
                if bid not in done:
                    self.d["interrupted_not_recorded"].append({"block": bid, "uses": dict(opened[bid]),
                                                               "noted_utc": now_utc(),
                                                               "why": "an earlier notebook ended before its record"})
            self.d["open"] = {}
            self.save()

    def include_timing(self, timing_ledger):
        """The passes of the timing run (its own ledger) are added once, under their uses, and listed."""
        tag = (timing_ledger.get("runs") or [{}])[0].get("started_utc")
        if tag in self.d["timing_runs_included"]:
            return False
        for u, n in (timing_ledger.get("uses") or {}).items():
            self.d["uses"][u] = int(self.d["uses"].get(u, 0)) + int(n)
        self.d["timing_runs_included"].append(tag)
        self.save()
        return True

    def count(self, use, n, block=None):
        if use not in USES:
            raise ValueError("unknown use %r" % (use,))
        n = int(n)
        if n < 0:
            raise ValueError("negative count")
        self.d["uses"][use] = int(self.d["uses"].get(use, 0)) + n
        self.run["uses"][use] = int(self.run["uses"].get(use, 0)) + n
        if block is not None:
            if not isinstance(self.d.get("open"), dict):
                self.d["open"] = {}
            o = self.d["open"].setdefault(str(block), {})
            o[use] = int(o.get(use, 0)) + n
        self.save()

    def close_block(self, block):
        if str(block) in (self.d.get("open") or {}):
            del self.d["open"][str(block)]
            self.save()

    def abandon_open(self, why):
        opened = self.d.get("open") or {}
        if opened:
            for bid in sorted(opened):
                self.d["interrupted_not_recorded"].append({"block": bid, "uses": dict(opened[bid]), "why": str(why),
                                                           "noted_utc": now_utc()})
            self.d["open"] = {}
            self.save()

    def total(self, prefix=None):
        return sum(int(v) for u, v in self.d["uses"].items() if prefix is None or u.startswith(prefix))

    def finish(self, status):
        self.run["ended_utc"] = now_utc()
        self.run["status"] = str(status)
        self.save()

    def save(self):
        write_json_atomic(self.path, self.d)


def _run_key(r):
    return (r.get("started_utc"), r.get("notebook"), r.get("worker"), r.get("mode"), r.get("run"))


def merge_ledgers(ledgers, recorded_ids=None):
    """Amendment 1: one ledger from several (earlier notebooks, the two cards, the cross-checks).  Every run is
    counted once (a run inherited by both cards is the same run); the passes not attributed to a run (the timing run,
    added by include_timing) are counted once.  Blocks still 'open' whose record exists are closed, the others are
    written down as interrupted (when recorded_ids is given)."""
    ledgers = [L for L in ledgers if L]
    for L in ledgers:
        if L.get("study") != PLAN_NAME:
            raise StateError("a ledger belongs to another study")
    runs, extra, interrupted, opened, tags = {}, dict((u, 0) for u in USES), [], {}, []
    for L in ledgers:
        own = dict((u, 0) for u in USES)
        for r in L.get("runs") or []:
            k = _run_key(r)
            if k in runs:
                old = runs[k]
                merged = dict(old if old.get("ended_utc") else r)
                merged["uses"] = dict((u, max(int(old["uses"].get(u, 0)), int(r["uses"].get(u, 0))))
                                      for u in set(old["uses"]) | set(r["uses"]))
                runs[k] = merged
            else:
                runs[k] = json.loads(json.dumps(r))
            for u, n in (r.get("uses") or {}).items():
                own[u] = own.get(u, 0) + int(n)
        for u, n in (L.get("uses") or {}).items():
            extra[u] = max(int(extra.get(u, 0)), int(n) - int(own.get(u, 0)))
        for x in L.get("interrupted_not_recorded") or []:
            # the same entry inherited by several ledgers counts once; two cuts of one block are two entries
            if json.dumps(x, sort_keys=True) not in [json.dumps(y, sort_keys=True) for y in interrupted]:
                interrupted.append(x)
        last = list(_run_key((L.get("runs") or [{}])[-1]))
        for bid, uses in (L.get("open") or {}).items() if isinstance(L.get("open"), dict) else []:
            opened.setdefault((bid, json.dumps(last)), (bid, uses, last))
        for t in L.get("timing_runs_included") or []:
            if t not in tags:
                tags.append(t)
    ordered = sorted(runs.values(), key=lambda r: (str(r.get("started_utc")), str(r.get("worker"))))
    uses = dict((u, int(extra.get(u, 0)) + sum(int((r.get("uses") or {}).get(u, 0)) for r in ordered)) for u in USES)
    out = {"study": PLAN_NAME, "plan_sha256": PLAN_SHA256, "uses": uses, "runs": ordered, "open": {},
           "interrupted_not_recorded": interrupted, "timing_runs_included": tags,
           "passes_not_attributed_to_a_run (the timing run)": extra,
           "never_added_to": "the ledgers of rule 3 of the audit (REGLAS_DE_PARADA.md): this study has its own",
           "merged_utc": now_utc()}
    if recorded_ids is not None:
        done = set(recorded_ids)
        for key in sorted(opened):
            bid, uses, run = opened[key]
            if bid not in done:
                x = {"block": bid, "uses": dict(uses), "run": run,
                     "why": "a worker ended before its record (no record of the block exists)"}
                if json.dumps(x, sort_keys=True) not in [json.dumps(y, sort_keys=True) for y in interrupted]:
                    out["interrupted_not_recorded"].append(x)      # deterministic: merging again adds nothing
    else:
        out["open"] = dict((bid, uses) for bid, uses, _r in opened.values())
    return out


CROSSCHECK_ARRAYS = ("rank", "i", "j", "reason", "obs", "pre_L_screen", "pre_L_f64", "flips_inside")


def crosscheck_differences(results):
    """Amendment 1, point 4.  results: [(name, arrays, counts)] -- the stored block and the two cards' evaluations of
    the same block (arrays: the block file as a dict; counts: its record's counts).  Returns the list of differences
    in the per-pair outcomes, the re-evaluated pairs with their reasons, and the integer counts ([] = identical)."""
    diffs = []
    keys = list(CROSSCHECK_ARRAYS) + ["%s_%s" % (a, q) for q in PS_KEYS for a in ("base", "fin32", "fin64")]
    n0, a0, c0 = results[0]
    for name, a, c in results[1:]:
        for k in keys:
            if k not in a0 or k not in a:
                diffs.append("%s: array %s missing" % (name, k))
            elif not np.array_equal(np.asarray(a0[k]), np.asarray(a[k])):
                diffs.append("%s: array %s differs from %s" % (name, k, n0))
        for k in COUNT_KEYS + ("decisions_differing_inside_the_margin", "decisions_differing_outside_the_margin"):
            if int(c0.get(k, -1)) != int(c.get(k, -1)):
                diffs.append("%s: count %s is %r, %s has %r" % (name, k, c.get(k), n0, c0.get(k)))
        for q in PS_KEYS:
            for k in PER_P_KEYS:
                if int(c0[q][k]) != int(c[q][k]):
                    diffs.append("%s: count %s at p=%s is %r, %s has %r" % (name, k, q, c[q][k], n0, c0[q][k]))
    return diffs


# ----------------------------------------------------------------------------
# counts and the verdict
# ----------------------------------------------------------------------------

COUNT_KEYS = ("pairs", "empty_syndrome", "in_margin", "sample", "reevaluated", "nonzero_residual_screen")
PER_P_KEYS = ("screen_failing", "screen_both_wrong", "matcher_wrong", "final_failing", "final_both_wrong",
              "outcome_changed_by_f64")


def empty_counts():
    c = dict((k, 0) for k in COUNT_KEYS)
    for q in PS_KEYS:
        c[q] = dict((k, 0) for k in PER_P_KEYS)
    c["delta_near_max"] = 0.0
    c["delta_all_max"] = 0.0
    c["decisions_differing_inside_the_margin"] = 0
    c["decisions_differing_outside_the_margin"] = 0
    return c


def add_counts(a, b):
    out = json.loads(json.dumps(a))
    for k in COUNT_KEYS + ("decisions_differing_inside_the_margin", "decisions_differing_outside_the_margin"):
        out[k] = int(out[k]) + int(b[k])
    for q in PS_KEYS:
        for k in PER_P_KEYS:
            out[q][k] = int(out[q][k]) + int(b[q][k])
    for k in ("delta_near_max", "delta_all_max"):
        out[k] = max(float(out[k]), float(b[k]))
    return out


def verdict(st, n_mech=None, block=None):
    """Plan section 6.  Returns {'case': 'a'|'b'|'c', 'sentence', 'per_basis', 'complete', 'counts'}."""
    block = BLOCK_PAIRS if block is None else int(block)
    n_mech = dict(n_mech or st["n_mech"])
    validate_state(st, None, n_mech, block)
    per_basis = {}
    tot = empty_counts()
    for b in BASES:
        c = empty_counts()
        for rec in st["blocks"]:
            if rec["basis"] == b:
                c = add_counts(c, rec["counts"])
        done = int(c["pairs"])
        per_basis[b] = {"pairs_evaluated": done, "pairs_in_all": n_pairs(n_mech[b]),
                        "fraction_evaluated": done / float(n_pairs(n_mech[b])),
                        "blocks_done": sum(1 for r in st["blocks"] if r["basis"] == b),
                        "blocks_in_all": n_blocks(n_mech[b], block), "counts": c}
        tot = add_counts(tot, c)
    complete = len(st["blocks"]) == len(schedule(n_mech, block))
    n_fail = len(st.get("failing_pairs_f64") or [])
    fail_by = dict((b, dict((q, per_basis[b]["counts"][q]["final_failing"]) for q in PS_KEYS)) for b in BASES)
    if n_fail > 0:
        case = "b"
        sentence = ("failing pairs exist in double precision: %d distinct pairs (by basis and p: %s); the smallest "
                    "failing weight of the Fast pipeline at d=9 is two; certified: not decided before the two proofs "
                    "are made%s" % (n_fail, json.dumps(fail_by, sort_keys=True),
                                    "" if complete else "; the enumeration is NOT complete (fraction evaluated: %s)"
                                    % (", ".join("%s %.6f" % (b, per_basis[b]["fraction_evaluated"]) for b in BASES),)))
    elif complete:
        case = "a"
        sentence = SENTENCE_A
    else:
        case = "c"
        frac = int(tot["pairs"]) / float(sum(n_pairs(n_mech[b]) for b in BASES))
        sentence = ("the enumeration is incomplete: %d of %d pairs evaluated (fraction %.6f; X %.6f, Z %.6f) and none "
                    "of them is a failing set in double precision; no claim of exhaustiveness is made"
                    % (int(tot["pairs"]), sum(n_pairs(n_mech[b]) for b in BASES), frac,
                       per_basis["X"]["fraction_evaluated"], per_basis["Z"]["fraction_evaluated"]))
    return {"case": case, "sentence": sentence, "complete": complete, "per_basis": per_basis, "counts": tot,
            "failing_pairs_f64": n_fail, "mode": st.get("mode"),
            "note": ("results of a %s run: NOT part of the enumeration" % (st.get("mode"),)
                     if st.get("mode") != "full" else "the enumeration of plan section 1")}
