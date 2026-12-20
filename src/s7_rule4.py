#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s7_rule4.py -- rule 4 on the hits of session 7, part A (PLAN_SESION_7.md section 4, fourth text of 2026-11-25,
written before anything of it ran): R4.3 and R4.4 "exactly as session 6 does them".  It is a THIN WRAPPER: the two
steps are s6_rule4.run_r43 and s6_rule4.run_r44, imported and called as they are (the same certify_interval.py,
exact_matching.py and s5a_radius.py, the same pin of gmpy2, the same checkpoints, the same memory guard through the
clock the driver gives).  What session 7 fixes differently is given as arguments:

  * the distance d = 21 and the hits of s7_hits.json, in the order of plan section 4 (number of faults, basis X then
    Z, order of the file), computed again here and compared with the order the candidates step wrote;
  * the pins of the circuits come from the pinned input of session 5, part B (s7_eval.search_stub), not from a
    search's summary; there is no search and so no check of the search to rely on: R4.3 makes the two-path check
    (circuit.verify_two_paths, by fault injection) on EVERY hit itself;
  * the ledger is s7_ledger.Ledger7 (same methods): a first certificate counts under 'rule4_reevaluation' and
    'r43_passes'; one made again after the memory guard is counted too, within what the table leaves unused (241);
    the 'passes' object session 6's functions ask for is a search4.PassCounter without a file: nothing is counted
    apart in session 7;
  * R4.3's budget and step limit are 150 minutes, R4.4's limit 40 minutes.

After each step the result file that s6_rule4.py wrote (rule4/r43_results.json, rule4/r44_results.json) is written
again with session 7's plan, order and ledger in its header; its items are untouched.  A reason inside an item that
names PLAN_SESION_6.md is session 6's wording ('no pass left': for session 7 read 'the passes of the 3,543 that no
row of PLAN_SESION_7.md section 3 plans are used').
"""
from __future__ import annotations

import os

import s6_rule4 as R6         # first: s5b_rule4 / search5 / screen_torch set CUBLAS_WORKSPACE_CONFIG before cuBLAS
import s7_core as K
import s7_eval as E
from _util import read_json

RULE4_DIR, R43_FILE, R44_FILE = R6.RULE4_DIR, R6.R43_FILE, R6.R44_FILE
Rule4Defect = R6.Rule4Defect
ORDER_TEXT = "number of faults, basis X then Z, order of the candidates file (PLAN_SESION_7.md section 4)"
EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_NOTHING, EXIT_DEFECT, EXIT_NOT_FINISHED = 0, 1, 2, 3, 5, 6
write_json = K.write_json_strict


def load_hits(folder):
    """(the hits in the order of rule 4, the document) from <folder>/s7_hits.json ([] when the file is absent).  The
    order is computed again here and must be the one the candidates step wrote (else Rule4Defect)."""
    path = os.path.join(folder, K.HITS_FILE)
    if not os.path.isfile(path):
        return [], {}
    doc = read_json(path)
    order = K.rule4_order(list(doc.get("hits") or []))
    ids = [K.hit_id(K.D, h) for h in order]
    if len(set(ids)) != len(ids):
        raise Rule4Defect("a hit is listed twice in %s" % (path,))
    if doc.get("order") is not None and ids != list(doc["order"]):
        raise Rule4Defect("the order of rule 4 computed here is not the order written in %s" % (path,))
    return order, doc


def _ledger_view(ledger):
    return {"total_counted": ledger.total(), "counted_by_session_7": ledger.session_total(),
            "by_use": dict(ledger.d["by_use"]), "by_use_in_prior": dict(ledger.d["by_use_in_prior"]),
            "left_of_the_passes_no_row_plans": ledger.unplanned_room(),
            "never_above": int(ledger.table["guard_total"])}


def _rewrite(out, name, res, step, ledger, d=K.D):
    """Session 7's header on a result that s6_rule4.py wrote (its items are untouched)."""
    res = dict(res)
    res["written_by"] = ("s6_rule4.%s, imported and called as it is by s7_rule4.py; session 7 gave the hits, the "
                         "distance, the order, the limits and the ledger" % (step,))
    res["plan_of_session_6_text"] = res.get("plan")
    res["plan"] = "%s section 4, %s (as session 6 does it)" % (K.PLAN_NAME, "R4.3" if step == "run_r43" else
                                                              "R4.4 with the comparison with W_min / 2")
    res["plan_sha256"] = K.PLAN7_SHA256
    res["order"] = ORDER_TEXT
    res["distance"] = int(d)
    if "ledger" in res or step == "run_r43":
        res["ledger"] = _ledger_view(ledger)
    write_json(os.path.join(out, RULE4_DIR, name), res)
    return res


def run_r43(out, net, order, said, ledger, passes, time_limit_min=0.0, budget_min=K.R43_BUDGET_MIN, restart=False,
            clock=None, check_pins=True, model_key="fast", states=None, d=K.D, search=None):
    """R4.3 on the hits, in the order `order` (load_hits): s6_rule4.run_r43 with session 7's arguments.  Returns
    (exit code, results): 0 the step ended; 6 a signal or the memory guard (the checkpoint is written).  Rule4Defect
    and s3_common.CertificateDefect propagate.  d, states, search, check_pins, model_key: for the self-checks."""
    search = search if search is not None else E.search_stub(said)
    code, res = R6.run_r43(out, net, order, search, ledger, passes, d=int(d), time_limit_min=float(time_limit_min or 0.0),
                           budget_min=float(budget_min), restart=bool(restart), clock=clock, prior_dir=None,
                           check_pins=bool(check_pins), model_key=model_key, states=states)
    return code, _rewrite(out, R43_FILE, res, "run_r43", ledger, d)


def run_r44(out, order, said, ledger, passes, max_events, memory_info=None, time_limit_min=0.0, net_loader=None,
            restart=False, clock=None, check_pins=True, states=None, d=K.D, search=None, radius=None,
            oracle_factory=None):
    """R4.4 at each p on every hit, then the comparison of the right class of the raw syndrome with W_min / 2 by part
    A's module of session 5 only: s6_rule4.run_r44 with session 7's arguments.  Returns (exit code, results).
    Raises s6_core.Refused (= s7_core.Refused) without src/s5a_radius.py."""
    search = search if search is not None else E.search_stub(said)
    code, res = R6.run_r44(out, order, search, ledger, passes, int(max_events), d=int(d), memory_info=memory_info,
                           time_limit_min=float(time_limit_min or 0.0), net_loader=net_loader, restart=bool(restart),
                           clock=clock, prior_dir=None, check_pins=bool(check_pins), states=states, radius=radius,
                           oracle_factory=oracle_factory, ps=K.PS)
    return code, _rewrite(out, R44_FILE, res, "run_r44", ledger, d)


# ----------------------------------------------------------------------------
# part B: the rows for NVIDIA's module, built again from the members of the hits
# ----------------------------------------------------------------------------

def hits_for_part_b(hits, r43, r44):
    """Plan section 4, part B, and the brief: the hits that satisfy the two proofs AT p = 0.006 (the only p at which
    part B can certify), in the order of rule 4.  hits: s7_hits.json's; r43, r44: part A's result files."""
    r43_items = dict((e["id"], e) for e in ((r43 or {}).get("items") or []))
    vs = K.verdicts(K.rule4_order(hits), r43_items, (r44 or {}).get("items") or {}, None)
    keep = set(v["id"] for v in vs if v["per_p"][K.PB_KEY]["two_proofs"] is True)
    return [h for h in K.rule4_order(hits) if K.hit_id(K.D, h) in keep], vs


def write_hits_for_nvidia(out_dir, sent, r43, said, check_pins=True, states=None, d=K.D):
    """The syndromes of the hits sent to NVIDIA's module, in session 4's format (reference_dump.py --shots-file
    --no-zero-row, confirm_hits.py): hit rows ONLY; every basis with hits has max(256, its hits) rows (row r is hit r
    mod k, in the order of rule 4).  The syndromes are built again from the members with the pinned circuits
    (s5b_rule4.LightState through s5b_rule4.States) and must be, event for event, the raw syndrome that part A's R4.3
    re-evaluated and certified (else Rule4Defect: a defect, exit 13).  Returns the meta dict, or None without hits."""
    import numpy as np
    import s5b_rule4 as R
    from _util import sha256_file
    per = dict((b, [h for h in sent if str(h["basis"]) == b]) for b in K.BASES)
    bases, n_rows, passes = K.nvidia_rows(dict((b, len(per[b])) for b in K.BASES))
    if not bases:
        return None
    r43_items = dict((e["id"], e) for e in ((r43 or {}).get("items") or []))
    states = states if states is not None else R.States({int(d): E.search_stub(said)}, check_pins=bool(check_pins))
    arrays = {"bases": np.array(bases)}
    meta = {"bases": bases, "n_rows": n_rows, "model": "fast", "distance": int(d), "rounds": int(d), "ps": [K.P_PART_B],
            "hits_per_basis": {}, "hits_sent_per_basis": {}, "truncated": {}, "rows": {},
            "ledger_passes_to_reserve": passes,
            "note": "hit rows only (no zero syndrome, no calibration row); row r of a basis is hit r mod k, the hits "
                    "with the two proofs at p = 0.006 in the order of rule 4 (PLAN_SESION_7.md section 4); 'record' is "
                    "the index of the candidate in the candidates file"}
    for b in bases:
        st = states.get(int(d), b)
        rows_d, rows_o = [], []
        for h in per[b]:
            hid = K.hit_id(d, h)
            dd, oo = st.dets_obs(h["members"])
            ev = [int(x) for x in np.flatnonzero(dd[0])]
            rec = (r43_items.get(hid) or {}).get("reevaluation") or {}
            if ev != [int(x) for x in (rec.get("events_s") or [])] or int(oo[0]) != int(rec.get("obs", -1)) \
                    or int(oo[0]) != int(h["obs"]) or len(ev) != int(h["symptom_weight"]):
                raise Rule4Defect("hit %s: the syndrome built again from its members is not the one part A re-evaluated "
                                  "and certified (events %d against %s, observable %d against %s)"
                                  % (hid, len(ev), len(rec.get("events_s") or []), int(oo[0]), rec.get("obs")))
            rows_d.append(dd[0])
            rows_o.append(int(oo[0]))
        dets = np.asarray(rows_d, dtype=np.uint8)
        if (dets.sum(axis=1) == 0).any():
            raise Rule4Defect("basis %s: a hit has an empty syndrome: NVIDIA's code must run on hits only" % (b,))
        idx = np.arange(n_rows) % len(per[b])
        arrays["dets_" + b] = np.ascontiguousarray(dets[idx])
        arrays["obs_" + b] = np.ascontiguousarray(np.asarray(rows_o, dtype=np.uint8)[idx].reshape(-1, 1))
        arrays["row_record_" + b] = np.asarray([int(h["record"]) for h in per[b]], dtype=np.int64)[idx]
        meta["hits_per_basis"][b] = meta["hits_sent_per_basis"][b] = len(per[b])
        meta["truncated"][b] = False
        meta["rows"][b] = [{"record": int(h["record"]), "members": sorted(int(m) for m in h["members"]),
                            "family": h["family"], "id": h.get("id")} for h in per[b]]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "%s_hits_for_nvidia.npz" % (K.NVIDIA_TAG,))
    with open(path + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(path + ".tmp", path)
    meta["file"] = os.path.basename(path)
    meta["file_sha256"] = sha256_file(path)
    write_json(os.path.join(out_dir, "%s_hits_for_nvidia.json" % (K.NVIDIA_TAG,)), meta)
    return meta
