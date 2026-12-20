#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
g_vendor.py -- NVIDIA's rows of MEASUREMENT G (PLAN_MEDIDA_G.md section 2, "The vendor's outcome of a shot", "An order
has the vendor's outcomes", "Checks that stop"): the file handed to NVIDIA's code for one order, and, after the dump,
G's OWN comparison "from what the run stored for every shot of E"; it makes no forward pass of my copy and it imports
nothing from NVIDIA (it reads the dump's arrays with numpy, allow_pickle=False).  confirm_hits.py is not used.

    python src/g_vendor.py make-file --out DIR --order K     the file for NVIDIA's code and its index
    python src/g_vendor.py reserve   --out DIR --order K     the ledger, written BEFORE the dump (5 per row and basis)
    python src/g_vendor.py note      --out DIR --order K --key KEY --value VALUE   what the run script saw
    python src/g_vendor.py compare   --out DIR --order K --dump DUMP_DIR            the comparison and its checks
    python src/g_vendor.py passes    --out DIR               rows the driver repeated by itself, counted afterwards
    python src/g_vendor.py end-phase --out DIR               the mark that the vendor step reached its end

THE ROWS (g_core.row_plan; one explicit index, written next to the file as g_k<K>_rows_for_nvidia.json)
  row 0 of each basis is the zero syndrome; rows 1 .. n are the n shots of E of that basis, in the order (block,
  index in the block) -- shot s is first carried by row s + 1; the rows after them are copies, row r carrying shot
  (r - 1) mod n.  The two bases have the same number of rows, at least 256 (as sessions 2 to 7).  The array
  row_shot_<B> of the file says, for every row, which shot it carries (-1: the zero syndrome).

THE COMPARISON (compare), per basis, on EVERY row; "mine" is what the measurement stored for the shot of the row
  the rows      the dump's test shots and observables are the rows of the file (else DEFECT: the dump was not made
                from this file)
  rule 1a       NVIDIA's circuit is my circuit at the order's p; its network input is mine; PyMatching alone (the
                driver's, and the unmodified program's) is mine; in the double-precision tier every decision, the
                residual and the prediction are mine, and its logits on every decision equal mine to one millionth
                (|difference| <= 1e-6 + 1e-6 |logit|, the audit's tolerance)                       -> HARD, exit 11
  rule 1b       in a 16-bit run of the module (asshipped, asshipped_nocompile), a decision that differs from mine
                while my double-precision logit is outside the margin; the vendor's outcome (the unmodified program
                with torch.compile requested, first row of the shot) differing from mine on a shot with no decision
                inside the margin                                                                  -> HARD, exit 11
  rule 2        a correction on a zero-syndrome row, in any of the five runs                        -> HARD, exit 11
  reported      decisions that differ inside the margin; shots on which the vendor's outcome is not mine; shots on
                which the four as-shipped runs do not agree; copies of a shot that disagree inside a run (the first
                row decides)
  AN ORDER HAS THE VENDOR'S OUTCOMES only if, for both bases, the four as-shipped runs returned exactly the rows
  handed in, on the graphics card in the deployed 16-bit arithmetic, through the launcher for the unmodified program,
  the double-precision tier returned them too (graphics card or processor), and every check above was made on every
  row.  That torch.compile took effect is not required.

Exit codes of 'compare': 0 the order has the vendor's outcomes; 7 it has not (NVIDIA's code did not complete, or
did not return exactly the rows) and no check failed; 11 a check that stops failed; 10 DEFECT; 9 an unexpected
error.  Of 'make-file' and 'reserve': 0 done; 3 not done (the order is not complete or cut; the cap).

WHO FAILED (plan section 7, reading 20).  "NVIDIA's code did not complete" is said only of a failure recorded inside
one of NVIDIA's five runs (by the driver's record or by a missing output of that run), of a dump or a comparison that
ran out of its minutes (its elapsed time reached its limit), or of an order for which no time was left.  Every other
failure in the vendor step is an unexpected error of a program, G.07 for every order of the run: make-file or reserve
failing in any way (their time limits included), a comparison killed before its limit, a dump that ended by itself
before any of NVIDIA's runs was recorded (no MANIFEST.json, or no case.json), the guard of g_dump.py, an unreadable
index (a DEFECT), the list of the orders that go to NVIDIA's code not readable.  status_of_one() is the one rule.
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import g_core as G  # noqa: E402  (standard library only)
import g_ledger as GL  # noqa: E402
import g_stats as GS  # noqa: E402

LOGIT_ATOL, LOGIT_RTOL = 1e-6, 1e-6            # "to one millionth": as compare_reference.py and confirm_hits.py
CHUNK = 2048
LIST_MAX = 500                                 # entries listed one by one in the JSON; the rest are counted
E_ARRAYS = ("j", "kind", "dets", "obs", "m", "p32", "p64", "pre64", "res64", "dec64", "l64_dec")
FAILED_ATTEMPT_KEYS = ("error_of_the_attempt_with_the_configured_batch", "error_of_the_attempt_on_cuda")
EXIT_OK, EXIT_NOT_DONE, EXIT_INCOMPLETE, EXIT_ERROR, EXIT_DEFECT, EXIT_HARD = 0, 3, 7, 9, 10, 11
# the exit codes of MY OWN programs of the vendor step, as the run script notes them (g_vendor.py note); next to
# each, "<step>_timed_out" = 1 when the step's elapsed time reached its time limit (the run script measures it: an
# exit code 124 or 137 alone does not say that, since the kernel's out-of-memory kill also gives 137)
OWN_STEP_KEYS = ("file_rc", "reserve_rc", "compare_rc")
TIME_LIMIT_CODES = ("124", "137")
NOT_STARTED_CODE = "125"          # run_step: the session cap left no time for the step

np = None


class VendorDefect(Exception):
    """The program contradicts itself (the stored shots, the file and the dump do not correspond)."""


class OwnProgramError(Exception):
    """One of MY OWN programs of the vendor step failed (not NVIDIA's code): plan section 7, reading 20 -- an
    unexpected error of a program, G.07 for every order of the run."""


def _np():
    global np
    if np is None:
        import numpy as _numpy
        np = _numpy
    return np


def log(*parts):
    sys.stdout.write("[g_vendor %s] %s\n" % (G.now_utc(), " ".join(str(p) for p in parts)))
    sys.stdout.flush()


# ----------------------------------------------------------------------------
# small files: the state of the vendor step, the names
# ----------------------------------------------------------------------------

def file_names(k):
    return {"npz": "g_k%d_rows_for_nvidia.npz" % (int(k),), "index": "g_k%d_rows_for_nvidia.json" % (int(k),),
            "result": "g_vendor_k%d.json" % (int(k),), "shots": "g_vendor_k%d_shots.npz" % (int(k),),
            "config": "g_config_k%d.json" % (int(k),)}


def read_state(out):
    path = os.path.join(out, G.VENDOR_STATE_NAME)
    try:
        st = G.read_json(path)
    except (OSError, ValueError):
        st = {}
    st.setdefault("orders", {})
    st.setdefault("phase_ended", False)
    return st


def write_state(out, st):
    st["updated_utc"] = G.now_utc()
    G.write_json_strict(os.path.join(out, G.VENDOR_STATE_NAME), G.json_safe(st))


def update_order(out, k, **fields):
    st = read_state(out)
    rec = st["orders"].setdefault(str(int(k)), {})
    rec.update(fields)
    write_state(out, st)
    return rec


def own_programs_status(rec):
    """After the END of the vendor step, for an order that left no result file: who failed (plan section 7, readings
    11 and 20).  V_INCOMPLETE ("NVIDIA's code did not complete") only when nothing of MY OWN programs failed: the
    order was skipped for lack of time, a step was not started because the session cap left no time (125), or the
    comparison ran out of its minutes (its elapsed time reached its limit).  Any other exit code of make-file,
    reserve or compare -- a time limit of make-file or reserve, a kill before the limit (the kernel's out-of-memory
    kill gives 137 too), a Python error -- is an unexpected error of a program: V_ERROR."""
    rec = rec or {}
    for key in OWN_STEP_KEYS:
        v = str(rec.get(key, "")).strip()
        if v in ("", "0", NOT_STARTED_CODE):
            continue
        if (key == "compare_rc" and v in TIME_LIMIT_CODES
                and str(rec.get("compare_timed_out", "")).strip() == "1"):
            continue
        return GS.V_ERROR
    return GS.V_INCOMPLETE


def status_of_one(rec, result, st):
    """THE ONE RULE for what the vendor step left for one order, used by status_of_orders() and by g_summary.py.
      rec     the order's record in g_vendor_state.json ({} when none)
      result  the content of g_vendor_k<K>.json; None when there is no such file; a file that exists and cannot be
              read is passed as {'status': V_ERROR}
      st      the whole state (phase_ended, phase_error, run_defects)
    An order without a result file is V_NONE until the run script has marked the END of the vendor step: only then
    is "no result" known not to mean that the notebook was killed during the step.  A defect of the run's vendor step
    as a whole (st['run_defects']: a tracked file of NVIDIA's clone changed during the dumps) makes every order
    V_DEFECT, unless a check that stops failed on it (V_HARD stands: exit 11)."""
    rec = rec or {}
    st = st or {}
    if isinstance(result, dict):
        status = str(result.get("status") or GS.V_ERROR)
    elif rec.get("status") == GS.V_CAP:
        status = GS.V_CAP
    elif rec.get("defect"):
        status = GS.V_DEFECT
    elif st.get("phase_error"):
        status = GS.V_ERROR
    elif own_programs_status(rec) == GS.V_ERROR:
        # a failure of my own programs already recorded counts even if the notebook was killed before the end mark
        status = GS.V_ERROR
    elif st.get("phase_ended"):
        status = own_programs_status(rec)
    else:
        status = GS.V_NONE
    if status != GS.V_HARD and st.get("run_defects"):
        status = GS.V_DEFECT
    return status


def read_result(out, k):
    """g_vendor_k<K>.json as status_of_one() takes it."""
    path = os.path.join(out, file_names(k)["result"])
    if not os.path.isfile(path):
        return None
    try:
        res = G.read_json(path)
    except (OSError, ValueError) as exc:
        return {"status": GS.V_ERROR, "errors": ["the result file %s could not be read: %s" % (path, exc)],
                "check_failed": False}
    return res if isinstance(res, dict) else {"status": GS.V_ERROR, "errors": ["%s is not a JSON object" % (path,)],
                                              "check_failed": False}


def status_of_orders(out, orders):
    """{order: g_stats.V_*}: what the vendor step left for each order (status_of_one)."""
    st = read_state(out)
    return dict((int(k), status_of_one(st["orders"].get(str(int(k))), read_result(out, k), st)) for k in orders)


# ----------------------------------------------------------------------------
# what the measurement stored for the shots of E
# ----------------------------------------------------------------------------

def _ck(out):
    return G.read_json(os.path.join(out, G.CHECKPOINT_NAME))


def _geometry(ps):
    d, T = int(ps["d"]), int(ps["T"])
    h = (d * d - 1) // 2
    return d, T, 2 * T * h, 4 * T * d * d


def load_e(out, ps, basis):
    """The shots of E of one basis of one order, from the parts written when their blocks closed, in the order
    (block, index in the block).  Only CLOSED blocks count.  Every part is checked against the SHA-256 and the number
    of rows that the checkpoint holds for it (VendorDefect otherwise).  Returns a dict of arrays (those of
    g_measure.e_arrays, plus 'block'), or None when the basis has no shot."""
    _np()
    blocks = sorted([b for b in ps.get("blocks") or [] if b.get("basis") == basis and b.get("status") == "complete"],
                    key=lambda b: int(b["block"]))
    parts = []
    for b in blocks:
        want = sum(int(v) for v in (b.get("reevaluated") or {}).values())
        ep = b.get("e_part")
        if not ep:
            if want:
                raise VendorDefect("order %s basis %s block %s: %d shots were re-evaluated and none is stored"
                                   % (ps["order"], basis, b["block"], want))
            continue
        path = os.path.join(out, G.E_DIR_NAME, ep["file"])
        if not os.path.isfile(path) or G.sha256_file(path) != ep["sha256"]:
            raise VendorDefect("the stored shots %s are missing or are not those of the checkpoint" % (ep["file"],))
        with np.load(path, allow_pickle=False) as z:
            arr = dict((name, np.asarray(z[name])) for name in E_ARRAYS)
        n = int(arr["j"].shape[0])
        if n != int(ep["rows"]) or n != want or any(int(arr[name].shape[0]) != n for name in E_ARRAYS):
            raise VendorDefect("the stored shots %s hold %d rows; the checkpoint says %s and %d re-evaluated"
                               % (ep["file"], n, ep["rows"], want))
        if n > 1 and not bool((np.diff(arr["j"]) > 0).all()):
            raise VendorDefect("the stored shots %s are not in the order of their index in the block" % (ep["file"],))
        arr["block"] = np.full(n, int(b["block"]), dtype=np.int64)
        parts.append(arr)
    if not parts:
        return None
    return dict((name, np.concatenate([p[name] for p in parts], axis=0)) for name in E_ARRAYS + ("block",))


def load_zero(out, ps, basis):
    """What my copy gave on the zero syndrome of this order and basis (stored by stop rule 2 before the shots)."""
    _np()
    rec = (ps.get("zero_row") or {}).get(basis)
    if not rec:
        raise VendorDefect("order %s basis %s: the zero-syndrome row of my copy is not stored" % (ps["order"], basis))
    path = os.path.join(out, G.E_DIR_NAME, rec["file"])
    if not os.path.isfile(path) or G.sha256_file(path) != rec["sha256"]:
        raise VendorDefect("the stored zero-syndrome row %s is missing or is not that of the checkpoint" % (rec["file"],))
    with np.load(path, allow_pickle=False) as z:
        arr = dict((name, np.asarray(z[name])) for name in E_ARRAYS)
    if int(arr["j"].shape[0]) != 1 or int(np.unpackbits(arr["dets"], axis=1).sum()) != 0 or int(arr["obs"][0]) != 0:
        raise VendorDefect("the stored zero-syndrome row %s is not a zero syndrome" % (rec["file"],))
    return arr


def extended(e, zero):
    """The zero-syndrome record followed by the shots of E: row r of the file is entry row_shot(r) + 1 of it."""
    names = E_ARRAYS
    if e is None:
        return dict((name, zero[name]) for name in names), 0
    return dict((name, np.concatenate([zero[name], e[name]], axis=0)) for name in names), int(e["j"].shape[0])


def row_index(n_rows, n_shots):
    """ridx[r] = row_shot(r) + 1: the entry of extended() that row r carries (0: the zero syndrome)."""
    return np.asarray([G.row_shot(r, n_shots) + 1 for r in range(int(n_rows))], dtype=np.int64)


# ----------------------------------------------------------------------------
# make-file: the file handed to NVIDIA's code, and its index
# ----------------------------------------------------------------------------

def make_file(out, k):
    """Writes g_k<K>_rows_for_nvidia.npz (dets_<B> (rows, detectors), obs_<B> (rows, 1), row_shot_<B>, bases: the
    arrays reference_dump.py --shots-file reads) and its index g_k<K>_rows_for_nvidia.json.  Returns the index, or
    None when the order is neither complete nor cut."""
    _np()
    ck = _ck(out)
    ps = ck["ps"][str(int(k))]
    if ps.get("status") not in ("complete", "cut"):
        update_order(out, k, skipped="the order is neither complete nor cut (status: %s)" % (ps.get("status"),))
        return None
    d, T, ndet, _nvox = _geometry(ps)
    names = file_names(k)
    es = dict((b, load_e(out, ps, b)) for b in G.BASES)
    zeros = dict((b, load_zero(out, ps, b)) for b in G.BASES)
    n_shots = dict((b, 0 if es[b] is None else int(es[b]["j"].shape[0])) for b in G.BASES)
    plan = G.row_plan(n_shots, int((ck.get("config") or {}).get("nvidia_min_rows", G.NVIDIA_MIN_ROWS)))
    n_rows = plan["n_rows"]
    arrays = {"bases": np.array(list(G.BASES))}
    for b in G.BASES:
        ext, n = extended(es[b], zeros[b])
        ridx = row_index(n_rows, n)
        dets = np.unpackbits(ext["dets"], axis=1, count=ndet)[ridx]
        obs = ext["obs"][ridx]
        if dets.shape != (n_rows, ndet) or int(dets[0].sum()) != 0 or int(obs[0]) != 0:
            raise VendorDefect("order %s basis %s: the first row of the file is not the zero syndrome" % (k, b))
        arrays["dets_" + b] = np.ascontiguousarray(dets.astype(np.uint8))
        arrays["obs_" + b] = np.ascontiguousarray(obs.astype(np.uint8).reshape(-1, 1))
        arrays["row_shot_" + b] = ridx - 1
        plan["bases"][b]["blocks"] = [[int(blk["block"]), blk["e_part"]["sha256"], int(blk["e_part"]["rows"])]
                                      for blk in sorted(ps["blocks"], key=lambda x: int(x["block"]))
                                      if blk.get("basis") == b and blk.get("e_part")]
    path = os.path.join(out, names["npz"])
    with open(path + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(path + ".tmp", path)
    passes, warm = G.nvidia_passes(n_rows, len(G.BASES))
    model = ps["model"]
    index = {"order": int(k), "run": ck.get("run"), "technical_test": bool(ck.get("technical_test")),
             "model": model, "model_id": int(G.MODELS[model]["model_id"]), "d": d, "T": T, "p": float(ps["p"]),
             "n_rows": int(n_rows), "bases": plan["bases"], "file": names["npz"], "file_sha256": G.sha256_file(path),
             "case": G.case_name(model, d, float(ps["p"])),
             "config_name": G.config_name(k, bool(ck.get("technical_test"))),
             "passes_to_reserve": {"rows": passes, "warmup_rows": warm},
             "written_utc": G.now_utc(),
             "note": "row 0 of each basis is the zero syndrome; rows 1 .. n_shots are the shots of E of that basis in "
                     "the order (block, index in the block), shot s first carried by row s + 1; the rows after them "
                     "are copies, row r carrying shot (r - 1) mod n_shots (PLAN_MEDIDA_G.md section 2).  They are "
                     "sampled shots, the input of NVIDIA's code: none is a candidate, a hit or a case"}
    G.write_json_strict(os.path.join(out, names["index"]), G.json_safe(index))
    update_order(out, k, file={"n_rows": int(n_rows), "sha256": index["file_sha256"],
                               "shots": dict((b, plan["bases"][b]["n_shots"]) for b in G.BASES)})
    log("order %d: %d rows per basis for NVIDIA's code (shots of E: %s); %d passes to reserve and %d warm-up rows"
        % (int(k), n_rows, ", ".join("%s %d" % (b, n_shots[b]) for b in G.BASES), passes, warm))
    return index


def _ledger(out, ck):
    cfg = ck.get("config") or {}
    return GL.load(os.path.join(out, G.LEDGER_NAME), ck["run"], cfg["orders"], cfg["caps"])


def reserve(out, k):
    """The rows of order k in the run's ledger, in ONE write BEFORE the dump.  Returns True, or False when the cap of
    passes of NVIDIA's module leaves no room (then the dump is not made and the order has no vendor's outcomes)."""
    ck = _ck(out)
    index = G.read_json(os.path.join(out, file_names(k)["index"]))
    led = _ledger(out, ck)
    try:
        n = led.reserve_nvidia(k, int(index["n_rows"]))
    except GL.CapReached as exc:
        update_order(out, k, status=GS.V_CAP, cap=str(exc))
        log("order %d: THE CAP OF PASSES OF NVIDIA'S MODULE IS REACHED: %s" % (int(k), exc))
        return False
    update_order(out, k, reserved={"passes": int(n), "utc": G.now_utc()})
    log("order %d: %d passes of NVIDIA's module reserved in %s before the dump" % (int(k), n, G.LEDGER_NAME))
    return True


# ----------------------------------------------------------------------------
# compare
# ----------------------------------------------------------------------------

def _load(path, what, problems):
    if not os.path.isfile(path):
        problems.append("%s: the dump lacks %s" % (what, os.path.basename(path)))
        return None
    return np.load(path, allow_pickle=False, mmap_mode="r")


def _listed(lst, item, counter, key):
    if len(lst) < LIST_MAX:
        lst.append(item)
    else:
        counter[key] = counter.get(key, 0) + 1


def rows_per_second(info, n_rows, n_bases):
    """The rows per second of each of NVIDIA's five runs, from the driver's own records (plan section 5, G-T)."""
    out = {}
    for b, binfo in sorted((info.get("bases") or {}).items()):
        for name in G.VARIANTS:
            st = (binfo.get("variants") or {}).get(name) or {}
            sps = st.get("seconds_per_shot")
            out["%s/%s" % (name, b)] = (1.0 / float(sps)) if sps else None
    for tag in G.RUNNERS:
        r = (info.get("runner_unmodified") or {}).get(tag) or {}
        sec = r.get("seconds")
        out["runner_%s (both bases; its start-up and compilation included)" % (tag,)] = (
            (int(n_rows) * int(n_bases)) / float(sec) if sec else None)
    return out


def _flag_value(v):
    """'1', 'true', 'yes' -> True; '0', 'false', 'no' -> False; anything else (None included) -> None."""
    s = str(v).strip().lower() if v is not None else ""
    return True if s in ("1", "true", "yes") else (False if s in ("0", "false", "no") else None)


def compare(out, k, dump, dump_rc=None, dump_timed_out=None):
    """The comparison of one order.  Writes g_vendor_k<K>.json (and g_vendor_k<K>_shots.npz: per shot, the outcomes
    of the five runs).  dump_rc: the exit code of the dump step; dump_timed_out: whether its elapsed time reached its
    limit (both as the run script saw them).  Returns the exit code (module docstring)."""
    names = file_names(k)
    S = {"order": int(k), "status": None, "has_vendor_outcomes": False, "check_failed": False,
         "hard": [], "incomplete": [], "defect": [], "errors": [], "flags": [], "dump": os.path.abspath(dump),
         "dump_exit_code": None if dump_rc is None else str(dump_rc).strip(),
         "dump_ran_out_of_its_minutes": _flag_value(dump_timed_out), "started_utc": G.now_utc(),
         "what": "G's own comparison of NVIDIA's rows with what the run stored for every shot of E (PLAN_MEDIDA_G.md "
                 "section 2); no forward pass of my copy is made here"}
    try:
        _compare(out, int(k), dump, S)
    except VendorDefect as exc:
        S["defect"].append(str(exc))
    except OwnProgramError as exc:
        S["errors"].append("AN UNEXPECTED ERROR OF ONE OF MY OWN PROGRAMS (plan section 7, reading 20; not NVIDIA's "
                           "code): %s" % (exc,))
    except Exception:
        S["errors"].append(traceback.format_exc())
    if S["errors"]:
        S["status"] = GS.V_ERROR
    elif S["defect"]:
        S["status"] = GS.V_DEFECT
    elif S["hard"]:
        S["status"] = GS.V_HARD
    elif S["incomplete"]:
        S["status"] = GS.V_INCOMPLETE
    else:
        S["status"] = GS.V_OK
    S["check_failed"] = bool(S["hard"])
    S["has_vendor_outcomes"] = S["status"] == GS.V_OK
    if not S["has_vendor_outcomes"]:
        S["pairs_c_and_d"] = "do not exist: the order has no vendor's outcomes"
        if S["status"] != GS.V_OK and not S.get("technical_test"):
            S.pop("counts", None)          # counts of NVIDIA's runs are given only with the vendor's outcomes
    S["finished_utc"] = G.now_utc()
    G.write_json_strict(os.path.join(out, names["result"]), G.json_safe(S))
    update_order(out, k, result=names["result"], status=S["status"])
    for text in S["hard"]:
        log("HARD: " + text)
    for text in S["defect"]:
        log("DEFECT: " + text)
    for text in S["errors"]:
        log("ERROR: " + text)
    for text in S["incomplete"][:40]:
        log("incomplete: " + text)
    log("order %d: %s" % (int(k), {GS.V_OK: "the order HAS THE VENDOR'S OUTCOMES",
                                   GS.V_INCOMPLETE: "the order has NO vendor's outcomes (no check failed)",
                                   GS.V_HARD: "A CHECK THAT STOPS FAILED (exit 11)",
                                   GS.V_DEFECT: "DEFECT", GS.V_ERROR: "an unexpected error"}[S["status"]]))
    return {GS.V_OK: EXIT_OK, GS.V_INCOMPLETE: EXIT_INCOMPLETE, GS.V_HARD: EXIT_HARD, GS.V_DEFECT: EXIT_DEFECT,
            GS.V_ERROR: EXIT_ERROR}[S["status"]]


def _compare(out, k, dump, S):
    # Nothing heavy is imported before the dump as a whole has been judged (who failed: standard library only, so
    # that the pure self-checks exercise it); numpy, Stim and my circuit and encoder only once there is a case.
    names = file_names(k)
    ck = _ck(out)
    ps = ck["ps"][str(k)]
    technical = bool(ck.get("technical_test"))
    S["technical_test"] = technical
    index = G.read_json(os.path.join(out, names["index"]))
    d, T, ndet, nvox = _geometry(ps)
    p, model, margin = float(ps["p"]), ps["model"], float(ps["margin"])
    n_rows = int(index["n_rows"])
    npz_path = os.path.join(out, names["npz"])
    if G.sha256_file(npz_path) != index["file_sha256"]:
        raise VendorDefect("the file for NVIDIA's code is not the one of its index")
    S.update({"model": model, "d": d, "p": p, "margin_of_rule_1b": margin, "n_rows": n_rows,
              "file_sha256": index["file_sha256"], "case": index["case"], "config_name": index["config_name"]})
    try:
        S["added_configuration"] = G.read_json(os.path.join(out, names["config"]))
    except (OSError, ValueError):
        # written by my own set-up (g_dump.py add-configs) before any block: its absence is my programs' failure
        raise OwnProgramError("the record of the added configuration (%s), written by the set-up, is missing or "
                              "unreadable" % (names["config"],))
    # ---- the dump as a whole ------------------------------------------------------------------------------
    # Who failed (plan section 7, reading 20): "NVIDIA's code did not complete" is said only of a failure recorded
    # inside one of NVIDIA's runs, or of a dump that ran out of its minutes.  A dump that ended by itself before it
    # recorded anything of NVIDIA's runs ended in OUR driver (g_dump.py's guard, a usage error, a stop of
    # reference_dump.py on our arguments, our shots file refused, a crash outside the runs): an error of a program.
    rc = S.get("dump_exit_code")
    ran_out = S.get("dump_ran_out_of_its_minutes") is True or rc == NOT_STARTED_CODE
    if rc == "3":
        raise OwnProgramError("g_dump.py's guard ended the dump (exit 3): the driver would have run NVIDIA's code "
                              "with another configuration than the added file, which g_dump.py add-configs had "
                              "checked: my two programs disagree")
    man_path = os.path.join(dump, "MANIFEST.json")
    if not os.path.isfile(man_path):
        if ran_out:
            S["incomplete"].append("NVIDIA's code left no dump (no MANIFEST.json in %s): the dump ran out of its "
                                   "minutes" % (dump,))
            return
        raise OwnProgramError("the dump ended by itself (exit code %s) and left no MANIFEST.json in %s: it ended in "
                              "our driver before any of NVIDIA's runs was recorded" % (rc, dump))
    man = G.read_json(man_path)
    S["manifest"] = dict((key, man.get(key)) for key in ("device", "variants", "shots", "nvidia_commit", "problems",
                                                         "deployed_tier", "exact_tier_complete", "shots_file_sha256",
                                                         "no_zero_row", "driver_sha256", "finished_utc"))
    if man.get("shots_file_sha256") != index["file_sha256"]:
        raise VendorDefect("the dump was made from another file (SHA-256 %s, this order's %s)"
                           % (man.get("shots_file_sha256"), index["file_sha256"]))
    # what the dump was asked to do is fixed by MY arguments and checked by my set-up: a difference is my programs'
    if man.get("nvidia_commit") != G.NVIDIA_COMMIT:
        raise OwnProgramError("the dump does not say that NVIDIA's code was at the pinned commit (%s), which the "
                              "set-up had checked" % (man.get("nvidia_commit"),))
    if int(man.get("shots") or 0) != n_rows or man.get("no_zero_row") is not True:
        raise OwnProgramError("the dump was not asked for the %d rows of the file only (shots %s, no_zero_row %s): "
                              "the arguments of my run script" % (n_rows, man.get("shots"), man.get("no_zero_row")))
    try:
        S["versions"] = dict((key, v) for key, v in G.read_json(os.path.join(dump, "versions.json")).items()
                             if key in ("torch", "torch_cuda_version", "cudnn_version", "gpu_name",
                                        "gpu_compute_capability", "stim", "pymatching", "numpy", "nvidia_commit",
                                        "nvidia_files_sha256", "driver_sha256", "python"))
    except (OSError, ValueError):
        S["versions"] = None
    case_json = os.path.join(dump, index["case"], "case.json")
    if not os.path.isfile(case_json):
        crashed = [str(t) for t in (man.get("problems") or []) if str(t).startswith("case %s crashed" % (index["case"],))]
        if ran_out:
            S["incomplete"].append("NVIDIA's code did not finish the case %s (no case.json): the dump ran out of its "
                                   "minutes%s" % (index["case"], "" if not crashed else "; " + "; ".join(crashed)))
            return
        raise OwnProgramError("the case %s left no case.json and the dump did not run out of its minutes (exit code "
                              "%s; %s): it ended in our driver before any of NVIDIA's runs was recorded"
                              % (index["case"], rc, "; ".join(crashed) or "no crash recorded"))
    _np()
    import stim
    import circuit
    import encode
    info = G.read_json(case_json)
    cdir = os.path.join(dump, index["case"])
    if info.get("status") != "complete":
        S["incomplete"].append("the case %s is not complete (status %s)" % (index["case"], info.get("status")))
    if info.get("config_name") != index["config_name"] or info.get("p_override") is not None:
        raise OwnProgramError("NVIDIA's code was not run with the added configuration %s (it says config %s, "
                              "p_override %s): the guard of g_dump.py should have stopped it"
                              % (index["config_name"], info.get("config_name"), info.get("p_override")))
    S["rows_per_second"] = rows_per_second(info, n_rows, len(G.BASES))
    S["driver"] = {"runner_batch_size": info.get("runner_batch_size"), "device": info.get("device"),
                   "noise_model": info.get("noise_model"), "noise_model_sha256": info.get("noise_model_sha256")}

    with np.load(npz_path, allow_pickle=False) as z:
        file_rows = dict((b, {"dets": np.asarray(z["dets_" + b]).astype(np.uint8),
                              "obs": np.asarray(z["obs_" + b]).reshape(-1).astype(np.uint8),
                              "row_shot": np.asarray(z["row_shot_" + b]).astype(np.int64)}) for b in G.BASES)
    S["bases"], S["runs"] = {}, {}
    counts = {}
    shots_out = {}
    lists = {"vendor_differs_from_mine": [], "four_runs_disagree": [], "copies_disagree": [],
             "decisions_differing_inside_the_margin": []}
    not_listed = {}
    same_outcome = {"rows_of_shots": 0, "same": 0, "different": 0}
    inside_counts = {}
    for b in G.BASES:
        key = "order %d basis %s" % (k, b)
        problems = []
        e = load_e(out, ps, b)
        zero = load_zero(out, ps, b)
        ext, n = extended(e, zero)
        ridx = file_rows[b]["row_shot"] + 1
        if (int(index["bases"][b]["n_shots"]) != n or ridx.shape != (n_rows,)
                or not np.array_equal(ridx, row_index(n_rows, n))):
            raise VendorDefect("%s: the rows of the file are not the plan of rows for %d shots" % (key, n))
        dets = file_rows[b]["dets"]
        obs = file_rows[b]["obs"]
        if (dets.shape != (n_rows, ndet) or not np.array_equal(np.unpackbits(ext["dets"], axis=1, count=ndet)[ridx], dets)
                or not np.array_equal(ext["obs"][ridx], obs)):
            raise VendorDefect("%s: the rows of the file are not the stored shots" % (key,))
        zero_rows = np.flatnonzero(ridx == 0)
        first_rows = np.arange(1, n + 1, dtype=np.int64)
        dm = np.ascontiguousarray(encode.decision_voxel_mask(d, T, b).reshape(-1)).astype(bool)
        ndec = int(dm.sum())
        if ext["l64_dec"].shape[1] != ndec:
            raise VendorDefect("%s: %d stored logits per shot, the code has %d decisions" % (key, ext["l64_dec"].shape[1], ndec))
        m_rows, p64_rows, pre_rows = ext["m"][ridx], ext["p64"][ridx], ext["pre64"][ridx]
        has_in = np.zeros(n + 1, dtype=bool)                             # per entry: a decision inside the margin
        for lo in range(0, n + 1, CHUNK):
            has_in[lo:lo + CHUNK] = (np.abs(ext["l64_dec"][lo:lo + CHUNK]) <= margin).any(axis=1)
        binfo = (info.get("bases") or {}).get(b) or {}
        bdir = os.path.join(cdir, b)
        B = {"n_shots": n, "rows": n_rows, "copies": int(index["bases"][b]["copies"]), "zero_rows": int(zero_rows.size),
             "decisions_per_shot": ndec, "shots_with_a_decision_inside_the_margin": int(has_in[1:].sum())}
        S["bases"][b] = B
        R = {}
        S["runs"][b] = R
        # ---- the rows themselves ------------------------------------------------------------------------
        nv_dets = _load(os.path.join(bdir, "dets.npy"), key, problems)
        nv_obs = _load(os.path.join(bdir, "obs.npy"), key, problems)
        if nv_dets is not None and nv_obs is not None:
            if (tuple(nv_dets.shape) != dets.shape or not np.array_equal(np.asarray(nv_dets).astype(np.uint8), dets)
                    or not np.array_equal(np.asarray(nv_obs).reshape(-1).astype(np.uint8), obs)):
                raise VendorDefect("%s: the dump's test shots are not the rows of the file" % (key,))
        # ---- rule 1a: the circuit -----------------------------------------------------------------------
        c_path = os.path.join(bdir, "circuit_nvidia_raw.txt")
        if not os.path.isfile(c_path):
            problems.append("%s: the dump lacks NVIDIA's circuit" % (key,))
        else:
            with open(c_path, "r", encoding="utf-8") as f:
                ref_c = stim.Circuit(f.read())
            if circuit.build_circuit(d, T, b, p=p) != ref_c:
                S["hard"].append("CIRCUIT (rule 1a) %s: the circuit that NVIDIA's code built from the added "
                                 "configuration is not my circuit at p = %g" % (key, p))
            B["circuit_is_mine"] = not any(t.startswith("CIRCUIT") and key in t for t in S["hard"])
        # ---- rule 1a: the network input, on every row ---------------------------------------------------
        tx = _load(os.path.join(bdir, "trainX_all.npy"), key, problems)
        if tx is not None:
            if tuple(tx.shape) != (n_rows, 4, T, d, d):
                problems.append("%s: NVIDIA's network input was saved for %s rows, not for the %d handed in"
                                % (key, tx.shape[0] if tx.ndim else "?", n_rows))
            else:
                bad = 0
                for lo in range(0, n_rows, CHUNK):
                    hi = min(n_rows, lo + CHUNK)
                    mine_x = encode.encode(dets[lo:hi], d, T, b)
                    bad += int((np.asarray(tx[lo:hi]) != mine_x).reshape(hi - lo, -1).any(axis=1).sum())
                B["rows_whose_network_input_differs"] = bad
                if bad:
                    S["hard"].append("INPUT (rule 1a) %s: NVIDIA's network input differs from mine on %d rows" % (key, bad))
        # ---- rule 1a: PyMatching alone, by the driver ---------------------------------------------------
        nv_base = _load(os.path.join(bdir, "pm_baseline_pred.npy"), key, problems)
        if nv_base is not None:
            nv_base = np.asarray(nv_base).reshape(-1).astype(np.uint8)
            if nv_base.shape != (n_rows,):
                problems.append("%s: PyMatching alone was returned for %d rows, not %d" % (key, nv_base.shape[0], n_rows))
            else:
                bad = int((nv_base != m_rows).sum())
                B["rows_whose_pymatching_alone_differs"] = bad
                if bad:
                    S["hard"].append("MATCHER (rule 1a) %s: PyMatching alone of NVIDIA's code differs from mine on %d "
                                     "rows" % (key, bad))
        finals = {}
        # ---- the module called by the driver: double precision, 16 bits with and without compilation ----
        for name in G.VARIANTS:
            st = (binfo.get("variants") or {}).get(name) or {}
            run = {"status": st.get("status", "missing"), "device": st.get("device"),
                   "deployed_arithmetic": st.get("deployed_arithmetic"), "logits_dtype": st.get("logits_dtype"),
                   "torch_compile_called": st.get("torch_compile"),
                   "torch_compile_confirmed (not required)": st.get("torch_compile_confirmed"),
                   "attempts_made_again_by_the_driver": [key2 for key2 in FAILED_ATTEMPT_KEYS if st.get(key2)]}
            R[name] = run
            if st.get("status") != "ok" or int(st.get("n_shots", -1)) != n_rows:
                problems.append("%s: NVIDIA's run %s did not return the %d rows (status %s, %s rows; %s)"
                                % (key, name, n_rows, st.get("status", "missing"), st.get("n_shots"),
                                   str(st.get("error"))[:300]))
                continue
            if name != "fp64" and not (st.get("deployed_arithmetic") is True and str(st.get("device", "")).startswith("cuda")):
                problems.append("%s: NVIDIA's run %s was not on the graphics card in the deployed 16-bit arithmetic"
                                % (key, name))
            # rule 1a, the network input, in EVERY run of the module: trainX_all.npy (compared with mine on every row
            # above) is the input of the first run that succeeded; the driver compares every later run's input with
            # it on every row of both sets and records the answer
            same_x = st.get("trainX_identical_to_first_variant")
            run["network_input_identical_to_the_saved_one"] = same_x
            run["network_input_saved_from_run"] = binfo.get("trainX_from_variant")
            if same_x is not True:
                S["hard"].append("INPUT (rule 1a) %s %s: NVIDIA's network input in this run is not, on every row, the "
                                 "input saved from run %s, which is compared with mine (the driver records %r)"
                                 % (key, name, binfo.get("trainX_from_variant"), same_x))
            vd = os.path.join(bdir, name)
            before = len(problems)
            dec = _load(os.path.join(vd, "decisions_packed.npy"), key + " " + name, problems)
            res = _load(os.path.join(vd, "residual.npy"), key + " " + name, problems)
            fin = _load(os.path.join(vd, "final_pred.npy"), key + " " + name, problems)
            lg = _load(os.path.join(vd, "logits_first.npy"), key + " " + name, problems) if name == "fp64" else None
            if len(problems) > before:
                continue
            fin = np.asarray(fin).reshape(-1).astype(np.uint8)
            if (tuple(dec.shape) != (n_rows, (nvox + 7) // 8) or tuple(res.shape) != (n_rows, ndet)
                    or fin.shape != (n_rows,) or (lg is not None and (lg.shape[0] != n_rows
                                                                      or int(np.prod(lg.shape[1:])) != nvox))):
                problems.append("%s: NVIDIA's run %s returned arrays that are not those of the %d rows handed in%s"
                                % (key, name, n_rows, "" if lg is None or lg.shape[0] == n_rows else
                                   " (double-precision logits of %d rows only)" % (lg.shape[0],)))
                continue
            n_dec_diff = n_out = n_in = rows_res = rows_logit = 0
            largest = 0.0
            rows_inside = np.zeros(n_rows, dtype=bool)
            zero_on = 0
            for lo in range(0, n_rows, CHUNK):
                hi = min(n_rows, lo + CHUNK)
                rr = ridx[lo:hi]
                nvb = np.unpackbits(np.asarray(dec[lo:hi]), axis=1, count=nvox)[:, dm].astype(bool)
                mine_b = np.unpackbits(ext["dec64"][rr], axis=1, count=nvox)[:, dm].astype(bool)
                mine_l = ext["l64_dec"][rr]
                diff = nvb != mine_b
                inside = diff & (np.abs(mine_l) <= margin)
                n_dec_diff += int(diff.sum())
                n_in += int(inside.sum())
                n_out += int((diff & ~inside).sum())
                rows_inside[lo:hi] = inside.any(axis=1)
                zero_on += int(nvb[rr == 0].sum())
                if name == "fp64":
                    mine_res = np.unpackbits(ext["res64"][rr], axis=1, count=ndet)
                    rows_res += int((np.asarray(res[lo:hi]).astype(np.uint8) != mine_res).any(axis=1).sum())
                    nl = np.asarray(lg[lo:hi], dtype=np.float64).reshape(hi - lo, nvox)[:, dm]
                    dl = np.abs(nl - mine_l)
                    largest = max(largest, float(dl.max()) if dl.size else 0.0)
                    rows_logit += int((dl > LOGIT_ATOL + LOGIT_RTOL * np.abs(nl)).any(axis=1).sum())
            run.update({"decisions_differing_from_my_double_precision": n_dec_diff,
                        "of_which_inside_the_margin": n_in, "of_which_outside_the_margin": n_out,
                        "rows_with_a_decision_differing_inside_the_margin": int(rows_inside.sum()),
                        "decisions_equal_to_1_on_the_zero_syndrome_rows": zero_on})
            if zero_on:
                S["hard"].append("STOP RULE 2 %s %s: NVIDIA's module proposes a correction on the zero-syndrome row"
                                 % (key, name))
            if name == "fp64":
                rows_pred = int((fin != p64_rows).sum())
                run.update({"rows_whose_residual_differs": rows_res, "rows_whose_prediction_differs": rows_pred,
                            "largest_difference_of_a_logit_on_a_decision": largest,
                            "rows_whose_logits_differ_by_more_than_one_millionth": rows_logit})
                if n_dec_diff:
                    S["hard"].append("REAL DIFFERENCE (rule 1a) %s: %d decisions of NVIDIA's double precision differ "
                                     "from mine" % (key, n_dec_diff))
                if rows_res:
                    S["hard"].append("REAL DIFFERENCE (rule 1a) %s: the residual of NVIDIA's double precision differs "
                                     "from mine on %d rows" % (key, rows_res))
                if rows_pred:
                    S["hard"].append("REAL DIFFERENCE (rule 1a) %s: the prediction of NVIDIA's double precision "
                                     "differs from mine on %d rows" % (key, rows_pred))
                if rows_logit:
                    S["hard"].append("REAL DIFFERENCE (rule 1a) %s: NVIDIA's double-precision logits differ from mine "
                                     "by more than one millionth on %d rows (largest difference %.3e)"
                                     % (key, rows_logit, largest))
            else:
                if n_out:
                    S["hard"].append("REAL DIFFERENCE (rule 1b) %s %s: %d decisions differ from mine while my "
                                     "double-precision logit is outside the margin %.18g" % (key, name, n_out, margin))
                inside_counts[name] = inside_counts.get(name, 0) + n_in
                for r in np.flatnonzero(rows_inside[1:n + 1]).tolist():
                    _listed(lists["decisions_differing_inside_the_margin"],
                            {"run": name, "basis": b, "block": int(e["block"][r]), "index_in_block": int(e["j"][r])},
                            not_listed, "decisions_differing_inside_the_margin")
            finals[name] = fin
        # ---- NVIDIA's unmodified program, through its launcher: torch.compile requested, and not ---------
        for tag in G.RUNNERS:
            rname = "runner_" + tag
            r = (info.get("runner_unmodified") or {}).get(tag) or {}
            run = {"status": r.get("status", "missing"), "method": r.get("method"),
                   "compile_reported_on (not required)": r.get("compile_reported_on"), "seconds": r.get("seconds"),
                   "attempts": r.get("attempts")}
            R[rname] = run
            if r.get("status") != "ok" or r.get("method") != "launcher" or int(r.get("n_shots", -1)) != n_rows:
                problems.append("%s: NVIDIA's unmodified program (%s) did not return the %d rows through its launcher "
                                "(status %s, method %s, %s rows; %s)"
                                % (key, tag, n_rows, r.get("status", "missing"), r.get("method"), r.get("n_shots"),
                                   str(r.get("error"))[:300]))
                continue
            rdir = os.path.join(cdir, "runner_unmodified_%s" % (tag,))
            before = len(problems)
            obs_r = _load(os.path.join(rdir, "%s_observables.npy" % (b,)), key + " " + rname, problems)
            base_r = _load(os.path.join(rdir, "%s_pymatching_predictions.npy" % (b,)), key + " " + rname, problems)
            fin_r = _load(os.path.join(rdir, "%s_ising_decoding_pymatching_predictions.npy" % (b,)), key + " " + rname,
                          problems)
            res_r = _load(os.path.join(rdir, "%s_predecoder_residual_detectors.npy" % (b,)), key + " " + rname, problems)
            if len(problems) > before:
                continue
            obs_r = np.asarray(obs_r).reshape(-1).astype(np.uint8)
            base_r = np.asarray(base_r).reshape(-1).astype(np.uint8)
            fin_r = np.asarray(fin_r).reshape(-1).astype(np.uint8)
            if (obs_r.shape != (n_rows,) or base_r.shape != (n_rows,) or fin_r.shape != (n_rows,)
                    or tuple(res_r.shape) != (n_rows, ndet) or not np.array_equal(obs_r, obs)):
                problems.append("%s: NVIDIA's unmodified program (%s) did not return exactly the rows handed in"
                                % (key, tag))
                continue
            bad = int((base_r != m_rows).sum())
            run["rows_whose_pymatching_alone_differs"] = bad
            if bad:
                S["hard"].append("MATCHER (rule 1a) %s %s: PyMatching alone of NVIDIA's unmodified program differs "
                                 "from mine on %d rows" % (key, rname, bad))
            zr_bad = int((fin_r[zero_rows] != 0).sum()) + int(np.asarray(res_r)[zero_rows].astype(np.uint8).any(axis=1).sum())
            run["zero_syndrome_rows_with_a_correction"] = zr_bad
            if zr_bad:
                S["hard"].append("STOP RULE 2 %s %s: NVIDIA's unmodified program changes the zero-syndrome row"
                                 % (key, rname))
            if rname == G.VENDOR_RUN:
                pv = fin_r[first_rows]
                wrong = (pv != ext["p64"][1:]) & ~has_in[1:]
                run["shots_without_a_decision_inside_the_margin_whose_outcome_differs"] = int(wrong.sum())
                if bool(wrong.any()):
                    S["hard"].append("REAL DIFFERENCE (rule 1b) %s: the vendor's outcome differs from mine on %d "
                                     "shots with no decision inside the margin" % (key, int(wrong.sum())))
            finals[rname] = fin_r
        S["incomplete"].extend(problems)
        # ---- per shot: the first row decides; copies that disagree and runs that disagree are listed -----
        shots_out["block_" + b] = e["block"] if n else np.zeros(0, dtype=np.int64)
        shots_out["j_" + b] = e["j"] if n else np.zeros(0, dtype=np.int64)
        for name in ("kind", "obs", "m", "p32", "p64"):
            shots_out["%s_%s" % (name, b)] = ext[name][1:]
        per_run = {}
        for rname, fin in finals.items():
            first = fin[first_rows]
            per_run[rname] = first
            shots_out["pred_%s_%s" % (rname, b)] = first
            later = np.flatnonzero((ridx > 0) & (np.arange(n_rows) > n))
            bad_copies = later[fin[later] != fin[ridx[later]]] if later.size else later
            R[rname]["copies_that_disagree_with_the_first_row"] = int(bad_copies.size)
            for r in bad_copies.tolist():
                s = int(ridx[r] - 1)
                _listed(lists["copies_disagree"], {"run": rname, "basis": b, "row": int(r), "first_row": s + 1,
                                                   "block": int(e["block"][s]), "index_in_block": int(e["j"][s])},
                        not_listed, "copies_disagree")
        if n and all(rn in per_run for rn in G.AS_SHIPPED_RUNS):
            stack = np.stack([per_run[rn] for rn in G.AS_SHIPPED_RUNS], axis=0)
            for s in np.flatnonzero((stack != stack[0]).any(axis=0)).tolist():
                _listed(lists["four_runs_disagree"], {"basis": b, "block": int(e["block"][s]),
                                                      "index_in_block": int(e["j"][s])},
                        not_listed, "four_runs_disagree")
            B["shots_on_which_the_four_as_shipped_runs_do_not_agree"] = int((stack != stack[0]).any(axis=0).sum())
        if n and G.VENDOR_RUN in per_run:
            differs = per_run[G.VENDOR_RUN] != ext["p64"][1:]
            same_outcome["rows_of_shots"] += n
            same_outcome["same"] += int((~differs).sum())
            same_outcome["different"] += int(differs.sum())
            for s in np.flatnonzero(differs).tolist():
                _listed(lists["vendor_differs_from_mine"],
                        {"basis": b, "block": int(e["block"][s]), "index_in_block": int(e["j"][s]),
                         "a_decision_inside_the_margin": bool(has_in[s + 1])},
                        not_listed, "vendor_differs_from_mine")
        # ---- the counts of every arithmetic (plan section 2), by the one function the summary and the tests use
        if n:
            kinds = ext["kind"][1:].tolist()
            mw = (ext["m"][1:] != ext["obs"][1:]).tolist()
            cb = {"64": GS.count_groups(zip(kinds, mw, (ext["p64"][1:] != ext["obs"][1:]).tolist()))}
            for rname, first in per_run.items():
                cb[rname] = GS.count_groups(zip(kinds, mw, (first != ext["obs"][1:]).tolist()))
        else:
            cb = {"64": GS.count_groups([])}
        counts[b] = cb
        if not technical:
            got = GS.count_groups([])
            for blk in ps["blocks"]:
                if blk.get("basis") == b and blk.get("groups"):
                    got = GS.add_counts(got, blk["groups"])
            if any(int(got.get(key2, 0)) != int(cb["64"].get(key2, 0)) for key2 in ("n10", "n01", "y", "d10", "s", "c")):
                raise VendorDefect("%s: the counts of my double precision made from the stored shots (%r) are not "
                                   "those of the blocks of the checkpoint (%r)" % (key, cb["64"], got))
    np.savez(os.path.join(out, names["shots"]), **shots_out)
    S["vendor_outcome_against_mine"] = same_outcome
    S["decisions_differing_inside_the_margin_by_run"] = inside_counts
    S["listed"] = {"vendor_differs_from_mine": lists["vendor_differs_from_mine"],
                   "four_runs_disagree": lists["four_runs_disagree"], "copies_disagree": lists["copies_disagree"],
                   "decisions_differing_inside_the_margin": lists["decisions_differing_inside_the_margin"],
                   "not_listed_one_by_one": not_listed}
    if technical:
        # plan section 5: the technical test reports no count of logical errors by decoder, and the decoders'
        # outcomes on its shots are not reported: not even shot by shot against each other (reports/54, m-e).  The
        # results of the stopping checks (above, per basis and run) are what it gives.
        S["counts"] = None
        S["vendor_outcome_against_mine"] = None
        S["listed"] = {"note": "technical test: no shot is listed (plan section 5)"}
        S["note"] = "technical test: no count by decoder and no outcome shot by shot are reported"
    else:
        both = {}
        for b in G.BASES:
            for rname, c in counts[b].items():
                both[rname] = GS.add_counts(both[rname], c) if rname in both else dict(c)
        S["counts"] = {"per_basis": counts, "both": both}


# ----------------------------------------------------------------------------
# rows that NVIDIA's driver passed again by itself: counted afterwards
# ----------------------------------------------------------------------------

def rows_passed_again(info, n_rows):
    """From the driver's own record of one case (case.json of reference_dump.py): the passes that NVIDIA's code made
    beyond the 5 per row and basis that were reserved.  A hooked run records each failed attempt that the driver made
    again by itself (an out-of-memory error with the configured batch; the double-precision tier moved from the
    graphics card to the processor): each is taken as every row of that run (an upper bound), plus the warm-up row of
    a compiled run.  (The rule of session 7, s7_core.rows_passed_again.)  Returns (passes, [what was found])."""
    extra, found = 0, []
    bases = (info or {}).get("bases") or {}
    for b, binfo in sorted(bases.items()):
        for name, st in sorted(((binfo or {}).get("variants") or {}).items()):
            st = st or {}
            failed = [key for key in FAILED_ATTEMPT_KEYS if st.get(key)]
            if not failed:
                continue
            # after "out of memory, the smaller batch fails too, the processor" only the second key is left: it stands
            # for TWO attempts made before the last one (an upper bound); the first key alone for one
            attempts = 2 if st.get("error_of_the_attempt_on_cuda") else 1
            rows =int(st.get("n_shots") or n_rows) + int(st.get("n_aux") or 0)
            compiled = bool(st.get("torch_compile", name == "asshipped"))
            passes = attempts * (rows + (1 if compiled else 0))
            extra += passes
            found.append({"basis": b, "run": name, "attempts_made_again": attempts, "passes_taken": passes,
                          "why": [str(st.get(x))[:300] for x in failed]})
    for tag, r in sorted(((info or {}).get("runner_unmodified") or {}).items()):
        started = [a for a in ((r or {}).get("attempts") or []) if (a or {}).get("status") != "skipped"]
        if len(started) > 1:
            passes = (len(started) - 1) * int(n_rows) * max(len(bases), 1)
            extra += passes
            found.append({"run": "the unmodified program (%s)" % (tag,), "attempts_made_again": len(started) - 1,
                          "passes_taken": passes, "why": [str((a or {}).get("error"))[:300] for a in started[:-1]]})
    return int(extra), found


def count_passes_after(out, dumps):
    """For every order whose dump left a case.json: the rows passed again are written to the ledger AFTER they were
    made (once).  dumps: {order: dump folder}.  Never refuses and never stops anything (plan section 3)."""
    ck = _ck(out)
    st = read_state(out)
    total = 0
    for k, dump in sorted(dumps.items()):
        rec = st["orders"].setdefault(str(int(k)), {})
        if rec.get("counted_after") is not None:
            continue
        try:
            index = G.read_json(os.path.join(out, file_names(k)["index"]))
            info = G.read_json(os.path.join(dump, index["case"], "case.json"))
        except (OSError, ValueError):
            continue
        passes, found = rows_passed_again(info, int(index["n_rows"]))
        if passes:
            _ledger(out, ck).count_nvidia_after(k, passes, found)
            log("order %d: NVIDIA's driver passed rows again by itself: %d passes counted AFTER they were made"
                % (int(k), passes))
        rec["counted_after"] = {"passes": passes, "found": found}
        total += passes
        write_state(out, st)
    return total


# ----------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="NVIDIA's rows of measurement G (PLAN_MEDIDA_G.md section 2).")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("make-file", "reserve", "note", "compare", "passes", "end-phase", "start-phase", "phase-error",
                 "run-defect"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        if name in ("make-file", "reserve", "note", "compare"):
            q.add_argument("--order", type=int, required=True)
        if name == "note":
            q.add_argument("--key", required=True)
            q.add_argument("--value", required=True)
        if name == "compare":
            q.add_argument("--dump", required=True)
            q.add_argument("--dump-rc", default=None)
            q.add_argument("--dump-timed-out", default=None, help="1 when the dump's elapsed time reached its limit")
        if name == "passes":
            q.add_argument("--dump", action="append", default=[], metavar="ORDER=DIR")
        if name in ("phase-error", "run-defect"):
            q.add_argument("--why", required=True)
    args = ap.parse_args(argv)
    if args.cmd in ("phase-error", "run-defect"):
        # phase-error: the vendor step could not even start (which orders go to NVIDIA's code could not be read):
        # an unexpected error of a program.  run-defect: a defect of the vendor step as a whole (a tracked file of
        # NVIDIA's clone changed during the dumps).  Both: G.07 for every order of the run (status_of_one).
        st = read_state(args.out)
        if args.cmd == "phase-error":
            st["phase_error"] = str(args.why)
            st["phase_ended"] = True
            st["phase_ended_utc"] = G.now_utc()
        else:
            st.setdefault("run_defects", []).append(str(args.why))
        write_state(args.out, st)
        log("%s: %s" % ("AN UNEXPECTED ERROR OF THE VENDOR STEP" if args.cmd == "phase-error" else "DEFECT", args.why))
        return EXIT_OK
    if args.cmd == "make-file":
        try:
            return EXIT_OK if make_file(args.out, args.order) is not None else EXIT_NOT_DONE
        except VendorDefect as exc:
            update_order(args.out, args.order, status=GS.V_DEFECT, defect=str(exc))
            G.write_json_strict(os.path.join(args.out, file_names(args.order)["result"]), G.json_safe(
                {"order": args.order, "status": GS.V_DEFECT, "defect": [str(exc)], "has_vendor_outcomes": False,
                 "check_failed": False, "hard": [], "incomplete": [], "errors": []}))
            log("DEFECT: %s" % (exc,))
            return EXIT_DEFECT
    if args.cmd == "reserve":
        return EXIT_OK if reserve(args.out, args.order) else EXIT_NOT_DONE
    if args.cmd == "note":
        update_order(args.out, args.order, **{args.key: args.value})
        return EXIT_OK
    if args.cmd == "compare":
        return compare(args.out, args.order, args.dump, args.dump_rc, args.dump_timed_out)
    if args.cmd == "passes":
        dumps = {}
        for item in args.dump:
            key, path = item.split("=", 1)
            dumps[int(key)] = path
        count_passes_after(args.out, dumps)
        return EXIT_OK
    if args.cmd in ("end-phase", "start-phase"):
        st = read_state(args.out)
        if args.cmd == "start-phase":
            st["phase_started_utc"] = G.now_utc()
        else:
            st["phase_ended"] = True
            st["phase_ended_utc"] = G.now_utc()
        write_state(args.out, st)
        return EXIT_OK
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
