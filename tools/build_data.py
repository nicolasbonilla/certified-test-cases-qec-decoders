#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_data.py -- writes data/ from the stored session results in results/.  Standard library only.

    python -I -B tools/build_data.py            # rewrite data/
    python -I -B tools/build_data.py --check    # rebuild in memory and compare with data/ byte for byte

Nothing is simulated, decoded or evaluated here: every value is copied from a stored result file, and each
data file names the files it was copied from with their SHA-256 ("sources").  The meaning of every field is
in docs/DATA_FORMAT.md.  The only derived values are sums, counts and the "status" words, which are spelled
out in the functions below.

Outputs
    data/certified_fast_d9.json            490 failing sets of the Fast pipeline, d = 9 (480 certified at both p)
    data/certified_fast_d11.json           11 certified images at d = 11
    data/certified_fast_d13.json           1 certified image at d = 13
    data/certified_accurate_d13.json       584 certified failing sets of the Accurate pipeline, d = 13
    data/uncertified_accurate_d13.csv      the other 21,441 failing sets of the Accurate pipeline, with status
    data/two_proofs_only_fast_d9_time_translations.json
                                           translations in time of the d = 9 sets (vendor's code not run on them)
    data/transferred_images.csv            the 48 images at d = 11 and 13 and what each pipeline did on them
    data/floor_fast_d9.csv                 the certified floor on the 61 grid values
    data/sessions.json                     per-session summary (status, digests, versions, key counts)
    data/ledgers.json                      the candidate ledgers of rule 3, session by session
    (added 2026-11-28; stages 4, 5 and 6 of the paper are sessions 5B, 6 and 7)
    data/certified_fast_d13_search.json    stage 4: the 184 failing sets of the search at d = 13 (Fast model), all
                                           certified at p = 0.006, 172 at both p
    data/certified_fast_d17.json           stage 5: the 256 certified failing sets of the path search at d = 17
    data/failing_fast_d17.csv              stage 5: all 367 failing sets of that search, certified or not examined
    data/certified_fast_d21.json           stage 6: the 66 failing sets among the 148 fixed in advance at d = 21,
                                           certified at p = 0.006 (the vendor's code was run at that p only)
    data/candidates_fast_d21.csv           stage 6: the 148 sets fixed in advance, prediction and outcome
    data/rates_measure_f.csv               measurement F (exploratory): counts, rates, ratio, sign test per p and basis
    data/rates_measure_g.csv               measurement G (pre-specified): the same per order and basis, with the
                                           vendor's outcome on the shots given to it
    data/pairs_d9_study.json               (added 2026-11-29) the study of all pairs of mechanisms at d = 9: totals
                                           per basis and per run, re-evaluations, failing pairs (none), ledger
    data/MANIFEST.sha256                   SHA-256 of every file of data/ (session5/ included)
"""
import csv
import hashlib
import io
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
PS = ("0.003", "0.006")
VARIANTS = ("mine_f64", "nvidia_fp64", "asshipped", "asshipped_nocompile", "runner_compile1", "runner_compile0")
WEIGHTS = {
    "fast": {"file": "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors", "bytes": 1826360,
             "sha256": "22db7ad25b584d7588493d6ef815381c8d1263cfb29f212391a591b285ad0a05"},
    "accurate": {"file": "ising_decoder_surface_code_1_accurate_r13_v1.0.86_fp16.safetensors", "bytes": 3596688,
                 "sha256": "a78bc059543aca37a56ca6c7c4ebb791df7830f274a3bfc773e6605ce07e925b"},
}
RUN = {
    "S1": "resultados/2026-11-17_154931/ideaA_results_small",
    "S2": "resultados/2026-11-18_144215_sesion2/ideaA_results_small",
    "S3first": "resultados/2026-11-19_204218_sesion3/ideaA_results_small",
    "S3": "resultados/2026-11-19_211645_sesion3/ideaA_results_small",
    "S4a": "resultados/2026-11-20_182753_sesion4/ideaA_results_small",
    "S4": "resultados/2026-11-20_225137_sesion4/ideaA_results_small",
    # added 2026-11-28 (stages 4, 5 and 6 of the paper; measurements F and G)
    "S5B": "resultados/2026-11-21_233515_sesion5b/ideaA_results_small",
    "S6": "resultados/2026-11-25_174319_sesion6/ideaA_results_small",
    "S7A": "resultados/2026-11-26_043712_sesion7a/ideaA_results_small",
    "S7B": "resultados/2026-11-26_152851_sesion7b/ideaA_results_small",
    "C7": "resultados/2026-11-26_045500_analisis_c7",
    "F": "resultados/2026-11-26_145359_medidaF/ideaA_results_small",
    "GA": "resultados/2026-11-27_182404_medidaG_a/ideaA_results_small",
    "GB": "resultados/2026-11-27_222329_medidaG_b/ideaA_results_small",
    "GC": "resultados/2026-11-28_034748_medidaG_c/ideaA_results_small",
    # added 2026-11-29: the study of all pairs at d = 9 (merged results of runs 2 to 4; the timing run)
    "PQ": "resultados/2026-11-29_pairs_d9_run4_small/pairs_out",
    "PQT": "resultados/2026-11-28_pairs_d9_timing/pairs_small",
}
PRIOR = "dataset_code/session4_prior"
S7_CANDIDATES = "dataset_code/session7_inputs/s7_candidates.json"      # the 148 sets fixed in advance


# ---------------------------------------------------------------------------------------------------------
# reading, with the provenance of every file read
# ---------------------------------------------------------------------------------------------------------

class MissingLarge(Exception):
    """A source is one of the large result files (results/LARGE_FILES.tsv) and is not on disk as a plain file:
    a clone of the Git repository before "tools/large_results.py unpack"."""


def large_files():
    """The paths (relative to results/) of the large result files, which the Git repository does not hold."""
    path = os.path.join(RES, "LARGE_FILES.tsv")
    if not os.path.isfile(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return set(line.split("\t")[0][len("results/"):] for line in f.read().splitlines()[1:] if line.strip())


class Reader(object):
    """Opens files of results/ and remembers which ones (path relative to the deposit, SHA-256)."""

    def __init__(self):
        self.seen = {}

    def path(self, rel):
        return os.path.join(RES, *rel.split("/"))

    def _note(self, rel):
        if rel not in self.seen:
            if not os.path.isfile(self.path(rel)) and rel in large_files():
                raise MissingLarge("results/" + rel)
            h = hashlib.sha256()
            with open(self.path(rel), "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            self.seen[rel] = h.hexdigest()

    def json(self, rel):
        self._note(rel)
        with open(self.path(rel), encoding="utf-8") as f:
            return json.load(f)

    def csv(self, rel):
        self._note(rel)
        with open(self.path(rel), encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def sources(self, rels):
        return [{"path": "results/" + r, "sha256": self.seen[r]} for r in rels]


def as_bool(text):
    if text in ("True", "False"):
        return text == "True"
    raise ValueError("not a stored boolean: %r" % (text,))


def interval_summary(r43):
    """The summary of a stored interval certificate (R4.3 of the plans)."""
    if not r43 or r43.get("holds") is None:
        return {"holds": None, "reason": (r43 or {}).get("reason")}
    return {"holds": bool(r43["holds"]), "min_ratio": r43["min_margin_over_radius"], "max_radius": r43["max_radius"],
            "min_abs_centre": r43["min_abs_centre"], "min_gap": r43["min_gap"],
            "n_decisions": r43["n_decision_voxels"], "n_positive": r43["n_certified_positive"],
            "n_negative": r43["n_certified_negative"], "n_uncertain": r43["n_uncertain"],
            "n_contradicting": r43["n_contradicting"], "library": r43.get("r43_backend")}


def exact_summary(r44):
    """The summary of a stored exact-weight certificate (R4.4 of the plans) at one p."""
    if not r44 or not r44.get("decided"):
        return {"holds": None, "reason": (r44 or {}).get("reason")}
    return {"holds": bool(r44["holds"]),
            "raw": {"right_class": r44["right_class_s"], "W_right": r44["W_s_right"], "W_wrong": r44["W_s_wrong"],
                    "gap": r44["gap_s"], "delta": r44["delta_s"], "n_events": r44["n_events_s"]},
            "residual": {"right_class": r44["right_class_sp"], "W_right": r44["W_sp_right"],
                         "W_wrong": r44["W_sp_wrong"], "gap": r44["gap_sp"], "delta": r44["delta_sp"],
                         "n_events": r44["n_events_sp"]},
            "pymatching_agrees": bool(r44["crosscheck_information"]["s"]["classes_agree"]
                                      and r44["crosscheck_information"]["s_prime"]["classes_agree"])}


def vendor_summary(row):
    """One row of a confirm_hits.csv (strings) or one per_p entry of a confirm_summary.json (booleans)."""
    get = (lambda k: as_bool(row[k])) if isinstance(row.get("mine_f64"), str) else (lambda k: bool(row[k]))
    out = dict((v, get(v)) for v in VARIANTS)
    out["confirmed_as_shipped"] = get("confirmed_as_shipped")
    return out


def events_of(r44_by_p):
    """(syndrome, residual, logical flip, pre-decoder frame) from the stored certificates; equal at every p."""
    seen = set()
    for p in PS:
        v = r44_by_p.get(p)
        if v and v.get("decided"):
            seen.add((tuple(v["events_s"]), tuple(v["events_sp"]), v["obs"], v["pre_L"]))
    if len(seen) != 1:
        raise RuntimeError("the stored certificates do not give one syndrome: %r" % (sorted(seen),))
    s, sp, obs, pre = seen.pop()
    return list(s), list(sp), obs, pre


RX_DET = re.compile(r"^D(\d+)\(")


def detector_index(text):
    m = RX_DET.match(text)
    if not m:
        raise ValueError("not a stored detector label: %r" % (text,))
    return int(m.group(1))


# ---------------------------------------------------------------------------------------------------------
# Fast model, d = 9
# ---------------------------------------------------------------------------------------------------------

def build_fast_d9(rd):
    f_hits = RUN["S2"] + "/work/session2/search_fast_d9/fast_d9_T9_multi_hits.json"
    f_conf = RUN["S2"] + "/work/session2/confirm_hits/confirm_hits.csv"
    f_sec1 = RUN["S3"] + "/work/session3/section1_results.json"
    hits2, sec1, conf = rd.json(f_hits), rd.json(f_sec1), rd.csv(f_conf)
    # every mechanism described in some detailed record of its basis (the first 200 failing sets per basis)
    table = {"X": {}, "Z": {}}
    for rec in hits2["details_of_the_first_200_per_basis"]:
        for m in rec["members"]:
            entry = {"index": m["index"], "representative_circuit_fault": m["representative_circuit_fault"],
                     "detectors": [detector_index(t) for t in m["detectors"]], "detector_labels": m["detectors"],
                     "flips_observable": bool(m["flips_observable"]), "probability": m["probability"]}
            old = table[rec["basis"]].setdefault(m["index"], entry)
            if old != entry:
                raise RuntimeError("two stored descriptions of mechanism %s:%d differ" % (rec["basis"], m["index"]))
    # the accepted proposals of the network, as text, for the sets that have a detailed record of their own
    proposals = dict(("%s:%d" % (rec["basis"], rec["record"]), rec["decisions_f64"])
                     for rec in hits2["details_of_the_first_200_per_basis"])
    vendor = {}
    for row in conf:
        vendor[("%s:%s" % (row["basis"], row["record"]), row["p"])] = vendor_summary(row)
    sets = []
    for h in sec1["hits"]:
        syndrome, residual, obs, pre = events_of(h["r44"])
        per_p = {}
        for p in PS:
            per_p[p] = {"certified": h["per_p"][p]["verdict"] == "demonstrated",
                        "failing_set_in_double_precision": bool(h["reevaluation"][p]["hit"]),
                        "pipeline_correct": bool(h["reevaluation"][p]["pipeline_correct"]),
                        "pymatching_alone_correct": bool(h["reevaluation"][p]["pymatching_alone_correct"]),
                        "exact_weights": exact_summary(h["r44"][p]),
                        "vendor_runs": vendor[(h["id"], p)],
                        "failing_steps": h["per_p"][p]["failing_steps"],
                        "undecided_steps": h["per_p"][p]["undecided_steps"]}
        sets.append({"label": h["id"], "basis": h["basis"], "n_faults": h["n_faults"], "family": h["family"],
                     "origin": {"record": h["record"], "order": h["order"]},
                     "members": h["members"],
                     "member_faults": [table[h["basis"]].get(m) for m in h["members"]],
                     "syndrome": syndrome, "residual": residual, "logical_flip": obs, "predecoder_frame": pre,
                     "decision_margin": h["decision_margin_f64"],
                     "accepted_proposals": proposals.get(h["id"]),
                     "interval_certificate": interval_summary(h["r43"]),
                     "per_p": per_p, "certified_at": sorted(p for p in PS if per_p[p]["certified"])})
    head = {"schema": "certified-failing-sets/1", "model": "fast", "distance": 9, "rounds": 9,
            "weights": WEIGHTS["fast"], "mechanism_index": "index in Stim's undecomposed detector error model of "
            "circuit.build_circuit(9, 9, basis, p=0.006)", "p_values": list(PS),
            "matching_graphs": sec1["oracles"], "library_of_the_interval_certificate": sec1["r43_backend"],
            "software": sec1["versions"],
            "counts": {"sets": len(sets), "certified_at_both_p": sum(1 for s in sets if len(s["certified_at"]) == 2),
                       "certified_at_some_p": sum(1 for s in sets if s["certified_at"]),
                       "with_the_circuit_fault_of_every_member": sum(1 for s in sets if all(s["member_faults"])),
                       "with_the_text_of_the_accepted_proposals": sum(1 for s in sets if s["accepted_proposals"] is not None)},
            "sources": rd.sources([f_hits, f_conf, f_sec1])}
    return head, sets


# ---------------------------------------------------------------------------------------------------------
# Fast model, images at d = 11 and 13 (the "transfer"); the 48 images and both pipelines
# ---------------------------------------------------------------------------------------------------------

def build_transfer(rd):
    f_tr = RUN["S3"] + "/work/session3/transfer_results.json"
    f_sum = RUN["S3"] + "/work/session3/session3_summary.json"
    f_c = dict((d, RUN["S3"] + "/work/session3/confirm_nvidia_fast_d%d/confirm_hits.csv" % d) for d in (11, 13))
    tr, summ = rd.json(f_tr), rd.json(f_sum)
    conf = dict((d, rd.csv(f_c[d])) for d in (11, 13))
    out, rows = {}, []
    for d in (11, 13):
        vendor = {}
        for row in conf[d]:
            vendor[(row["basis"], row["members"], row["p"])] = vendor_summary(row)
        verdict = dict((tuple(im["members"]), im) for im in summ["images"]["fast_d%d" % d])
        sets = []
        for case in tr["cases"]:
            image = case["images"]["d%d" % d]["image"]
            for model, ev in sorted(case["images"]["d%d" % d]["evaluation"].items()):
                rows.append({"source_set": case["id"], "basis": case["basis"], "n_faults": case["n_faults"],
                             "distance": d, "model": model, "image_possible": image["possible"],
                             "image_members": " ".join(str(m) for m in ev["members"]),
                             "decision_margin": repr(ev["decision_margin_f64"]),
                             "failing_set_at_0.003": ev["per_p"]["0.003"]["hit"],
                             "failing_set_at_0.006": ev["per_p"]["0.006"]["hit"],
                             "pymatching_alone_correct_at_0.003": ev["per_p"]["0.003"]["pymatching_alone_correct"],
                             "pymatching_alone_correct_at_0.006": ev["per_p"]["0.006"]["pymatching_alone_correct"]})
            ev = case["images"]["d%d" % d]["evaluation"]["fast"]
            if not ev["hit_at_some_p"]:
                continue
            if [m for _, m in image["member_map"]] != ev["members"] or len(image["image_faults"]) != len(ev["members"]):
                raise RuntimeError("image of %s at d = %d: the stored faults and members do not line up" % (case["id"], d))
            syndrome, residual, obs, pre = events_of(ev["r44"])
            stored = verdict[tuple(ev["members"])]
            key = " ".join(str(m) for m in ev["members"])
            per_p = {}
            for p in PS:
                per_p[p] = {"certified": stored["per_p"][p]["verdict"] == "demonstrated",
                            "failing_set_in_double_precision": bool(ev["per_p"][p]["hit"]),
                            "pipeline_correct": bool(ev["per_p"][p]["pipeline_correct"]),
                            "pymatching_alone_correct": bool(ev["per_p"][p]["pymatching_alone_correct"]),
                            "exact_weights": exact_summary(ev["r44"][p]),
                            "vendor_runs": vendor[(case["basis"], key, p)],
                            "failing_steps": stored["per_p"][p]["failing_steps"],
                            "undecided_steps": stored["per_p"][p]["undecided_steps"]}
            faults = []
            for (source_member, member), fault in zip(image["member_map"], image["image_faults"]):
                faults.append({"index": member, "image_of_member": source_member, "representative_circuit_fault": {
                    "pauli": fault["pauli"], "gate": fault["gate"], "round": fault["round"],
                    "position_in_round": fault["position_in_round"], "instruction_offset": fault["instruction_offset"],
                    "gate_qubits": fault["gate_qubits"]}})
            sets.append({"label": "%s@d%d" % (case["id"], d), "basis": case["basis"], "n_faults": case["n_faults"],
                         "family": "T",
                         "origin": {"source_set": case["id"], "source_members": case["members_d9"],
                                    "corner": image["corner"], "round_shift": image["dround"]},
                         "members": ev["members"], "member_faults": faults,
                         "syndrome": syndrome, "residual": residual, "logical_flip": obs, "predecoder_frame": pre,
                         "decision_margin": ev["decision_margin_f64"],
                         "interval_certificate": interval_summary(ev["r43"]),
                         "per_p": per_p, "certified_at": sorted(p for p in PS if per_p[p]["certified"])})
        graphs = dict((k, v) for k, v in tr["oracles"].items() if k.startswith("d%d_" % d))
        head = {"schema": "certified-failing-sets/1", "model": "fast", "distance": d, "rounds": d,
                "weights": WEIGHTS["fast"], "mechanism_index": "index in Stim's undecomposed detector error model of "
                "circuit.build_circuit(%d, %d, basis, p=0.006)" % (d, d), "p_values": list(PS),
                "matching_graphs": graphs, "library_of_the_interval_certificate": tr["r43_backend"],
                "note": "images of failing sets found at d = 9, placed at the same position relative to the nearest "
                        "corner of the patch and in the same round; no search was run at this distance",
                "counts": {"images_evaluated": len(tr["cases"]), "sets": len(sets),
                           "certified_at_both_p": sum(1 for s in sets if len(s["certified_at"]) == 2),
                           "certified_at_some_p": sum(1 for s in sets if s["certified_at"])},
                "sources": rd.sources([f_tr, f_sum, f_c[d]])}
        out[d] = (head, sets)
    return out, rows


# ---------------------------------------------------------------------------------------------------------
# Accurate model, d = 13
# ---------------------------------------------------------------------------------------------------------

def step_status(entry, step):
    """'holds', 'fails' or 'not decided' for one step of the stored verdict of a (set, p)."""
    if any(s.startswith(step) for s in entry["failing_steps"]):
        return "fails"
    if any(s.startswith(step) for s in entry["undecided_steps"]):
        return "not decided"
    return "holds"


def build_accurate(rd):
    f_sum = RUN["S4"] + "/work/session4/session4_summary.json"
    f_r43 = RUN["S4"] + "/work/session4/rule4/r43_results.json"
    f_hits = RUN["S4"] + "/work/session4/search/s4_accurate_d13_hits.json"
    f_conf = RUN["S4"] + "/work/session4/confirm_nvidia/confirm_hits.csv"
    f_r44 = PRIOR + "/r44_checkpoint.json"
    f_s4a = RUN["S4a"] + "/work/session4/session4_summary.json"
    summ, r43, hits, conf, ck = rd.json(f_sum), rd.json(f_r43), rd.json(f_hits), rd.csv(f_conf), rd.json(f_r44)
    first = rd.json(f_s4a)
    r43_by = dict((it["id"], it) for it in r43["items"])
    search = dict(("%s:%d" % (b, h["record"]), h) for b in ("X", "Z") for h in hits["hits"][b])
    vendor = {}
    for row in conf:
        vendor[("%s:%s" % (row["basis"], row["record"]), row["p"])] = vendor_summary(row)
    certified, rows = [], []
    for h in summ["hits"]:
        sid = h["id"]
        s = search[sid]
        if s["members"] != h["members"]:
            raise RuntimeError("%s: the members of the search and of the summary differ" % (sid,))
        cert43 = r43_by[sid].get("r43") or {}
        r44 = dict((p, ck["items"].get("r44:%s:%s" % (sid, p))) for p in PS)
        if h.get("demonstrated_at_both_p"):
            syndrome, residual, obs, pre = events_of(r44)
            re_ev = r43_by[sid]["reevaluation"]
            if (re_ev["events_s"], re_ev["events_sp"], re_ev["obs"], re_ev["pre_L"]) != (syndrome, residual, obs, pre):
                raise RuntimeError("%s: the two certificates were computed on different syndromes" % (sid,))
            per_p = {}
            for p in PS:
                per_p[p] = {"certified": h["per_p"][p]["verdict"] == "demonstrated",
                            "failing_set_in_double_precision": bool(re_ev["per_p"][p]["hit"]),
                            "pipeline_correct": bool(re_ev["per_p"][p]["pipeline_correct"]),
                            "pymatching_alone_correct": bool(re_ev["per_p"][p]["pymatching_alone_correct"]),
                            "exact_weights": exact_summary(r44[p]),
                            "vendor_runs": vendor[(sid, p)],
                            "failing_steps": h["per_p"][p]["failing_steps"],
                            "undecided_steps": h["per_p"][p]["undecided_steps"]}
            origin = {"record": h["record"]}
            if h["family"] == "D":
                origin.update({"pattern": h["case"], "placement": h["placement"]})
            certified.append({"label": sid, "basis": h["basis"], "n_faults": h["n_faults"], "family": h["family"],
                              "origin": origin, "members": h["members"], "member_faults": None,
                              "syndrome": syndrome, "residual": residual, "logical_flip": obs, "predecoder_frame": pre,
                              "decision_margin": h["margin_f64"],
                              "interval_certificate": interval_summary(cert43),
                              "per_p": per_p, "certified_at": sorted(p for p in PS if per_p[p]["certified"])})
            continue
        steps = dict((p, dict((k, step_status(h["per_p"][p], k)) for k in ("R4.2", "R4.3", "R4.4", "a hit")))
                     for p in PS)
        interval = "holds" if h["r43_holds"] is True else ("fails" if h["r43_holds"] is False else "not reached")
        two_proofs = interval == "holds" and all(steps[p]["R4.4"] == "holds" and steps[p]["a hit"] == "holds" for p in PS)
        submitted = (sid, "0.003") in vendor
        if not all(s["per_p"][p]["HIT"] for p in PS):
            status = "a failing set at one value of p only; not certified at the other"
        elif any(steps[p]["R4.2"] == "fails" for p in PS):
            status = "the vendor's code does not return the failure in every run"
        elif any(h["per_p"][p]["verdict"] == "not demonstrated" for p in PS):
            status = "a certificate fails"
        elif two_proofs:
            status = "both proofs hold at both p; not submitted to the vendor's code"
        else:
            status = "undecided: a certificate was not reached"
        rows.append({"label": sid, "basis": h["basis"], "record": h["record"], "family": h["family"],
                     "n_faults": h["n_faults"], "members": " ".join(str(m) for m in h["members"]),
                     "pattern": h.get("case", ""), "syndrome_weight": h["symptom_weight"],
                     "residual_weight": h["residual_weight"], "logical_flip": s["obs"], "predecoder_frame": s["pre_L"],
                     "decision_margin": repr(h["margin_f64"]),
                     "failing_set_at_0.003": s["per_p"]["0.003"]["HIT"], "failing_set_at_0.006": s["per_p"]["0.006"]["HIT"],
                     "interval_certificate": interval,
                     "exact_weights_at_0.003": steps["0.003"]["R4.4"], "exact_weights_at_0.006": steps["0.006"]["R4.4"],
                     "submitted_to_vendor_code": submitted,
                     "confirmed_as_shipped_at_0.003": vendor[(sid, "0.003")]["confirmed_as_shipped"] if submitted else "",
                     "confirmed_as_shipped_at_0.006": vendor[(sid, "0.006")]["confirmed_as_shipped"] if submitted else "",
                     "verdict_at_0.003": h["per_p"]["0.003"]["verdict"], "verdict_at_0.006": h["per_p"]["0.006"]["verdict"],
                     "status": status})
    head = {"schema": "certified-failing-sets/1", "model": "accurate", "distance": 13, "rounds": 13,
            "weights": WEIGHTS["accurate"], "mechanism_index": "index in Stim's undecomposed detector error model of "
            "circuit.build_circuit(13, 13, basis, p=0.006)", "p_values": list(PS),
            "matching_graphs": first["r44"]["oracles"], "library_of_the_interval_certificate": summ["r43"]["backend"],
            "max_events_of_the_exact_weight_certificate": summ["r44"]["max_events"],
            "note": "member_faults is null: the stored results of this search keep the mechanism indices only; "
                    "verify.py level 1 prints one circuit fault per mechanism from the rebuilt circuit",
            "counts": {"failing_sets_in_double_precision": len(summ["hits"]), "sets": len(certified),
                       "certified_at_both_p": sum(1 for s in certified if len(s["certified_at"]) == 2),
                       "examined_by_the_interval_certificate": summ["r43"]["certified"] + summ["r43"]["failed"],
                       "interval_certificate_holds": summ["r43"]["certified"]},
            "sources": rd.sources([f_sum, f_r43, f_hits, f_conf, f_r44, f_s4a])}
    return head, certified, rows


# ---------------------------------------------------------------------------------------------------------
# the floor of Sec. V.F (session 3, section 4): translations in time and the 61 grid values
# ---------------------------------------------------------------------------------------------------------

def build_floor(rd):
    f_sec4 = RUN["S3"] + "/work/session3/section4_results.json"
    sec4 = rd.json(f_sec4)
    sets = []
    for s in sec4["pipeline_sets"]:
        if s["kind"] != "translation":
            continue
        g = s.get("grid_input") or {}
        sets.append({"label": s["key"], "basis": s["basis"], "n_faults": len(s["members"]), "family": s["family"],
                     "origin": {"source_set": s["source"], "round_shift": s.get("dround")},
                     "members": s["members"], "syndrome": g.get("events_s"), "residual": g.get("events_sp"),
                     "logical_flip": g.get("obs"), "predecoder_frame": g.get("pre_L"),
                     "interval_certificate_holds": s.get("r43_holds"),
                     "both_proofs_hold_at": sorted(s.get("certified_at") or []),
                     "counted_in_the_floor": bool(s["in_grid_universe"]),
                     "reason": s.get("grid_universe_reason")})
    head = {"schema": "two-proofs-only/1", "model": "fast", "distance": 9, "rounds": 9, "weights": WEIGHTS["fast"],
            "note": "translations in time of failing sets of the Fast pipeline at d = 9.  The vendor's code was NOT "
                    "run on them: they are not certified failing sets in the sense of the paper, and enter only the "
                    "bound of Sec. V.F, at the grid values where both proofs hold",
            "counts": {"translations_that_are_valid_fault_sets": len(sets),
                       "counted_in_the_floor": sum(1 for s in sets if s["counted_in_the_floor"]),
                       "sets_of_the_floor_in_all": sec4["n_pipeline_sets_certified"]},
            "sources": rd.sources([f_sec4])}
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["k", "p", "F_pipe_X", "F_pipe_Z", "F_pipe", "n_sets_X", "n_sets_Z", "ln_F_pipe_X", "ln_F_pipe_Z"])
    for r in sorted(sec4["grid_values"]["rows"], key=lambda r: r["k"]):
        x, z = r["per_basis"]["X"], r["per_basis"]["Z"]
        fx, fz = math.exp(x["log_F_pipe"]), math.exp(z["log_F_pipe"])
        w.writerow([r["k"], repr(r["p"]), repr(fx), repr(fz), repr(fx + fz), x["n_pipe"], z["n_pipe"],
                    repr(x["log_F_pipe"]), repr(z["log_F_pipe"])])
    return head, sets, out.getvalue()


# ---------------------------------------------------------------------------------------------------------
# per-session summaries and ledgers
# ---------------------------------------------------------------------------------------------------------

def build_sessions(rd):
    sessions, used = [], []

    def status(run):
        rel = RUN[run] + "/STATUS.json"
        used.append(rel)
        s = rd.json(rel)
        return {"status": s.get("status"), "session_exit_code": s.get("session_exit_code"),
                "started_utc": s.get("started_utc"), "written_utc": s.get("written_utc"),
                "minutes": round(s["seconds_total"] / 60.0, 1) if s.get("seconds_total") else None,
                "rules_sha256": s.get("rules_sha256"), "rules_accepted": s.get("rules_accepted"),
                "plan_sha256": s.get("plan_sha256"), "graphics_card": s.get("gpu_text"),
                "python": (s.get("machine") or {}).get("python"), "torch": (s.get("machine") or {}).get("torch")}

    # session 1: the validation of the copy (rule 1), the empty syndrome (rule 2), all single mechanisms at d = 9
    one = {"session": 1, "what": "validation of the independent copy against the vendor's code; all single "
                                 "mechanisms of the Fast model at d = 9", "run": RUN["S1"], "record": status("S1")}
    for model, tag in (("fast", "fast_d9_T9"), ("accurate", "accurate_d13_T13")):
        rel = RUN["S1"] + "/work/session1/compare_%s/compare_summary.json" % tag.rsplit("_", 1)[0]
        used.append(rel)
        c = rd.json(rel)
        pm = c["per_model"][model]
        one[model] = {"rule1": c["rule1"], "rule1a": c["rule1a"], "rule1b": c["rule1b"], "rule2": c["rule2"],
                      "margin": c["margins"][tag], "largest_calibration_difference": c["largest_calibration_difference"][tag],
                      "shots_compared_in_double_precision": pm["exact_shots"], "shots_compared_as_shipped": pm["deployed_shots"],
                      "decisions_compared": pm["decisions"], "decisions_inside_the_margin": pm["in_margin_decisions"]}
    rel = RUN["S1"] + "/work/session1/scan_fast_d9/fast_d9_T9_summary.json"
    used.append(rel)
    scan = rd.json(rel)
    one["single_mechanisms_fast_d9"] = dict((b, {"mechanisms": scan["bases"][b]["num_mechanisms"],
                                                 "abnormal": scan["bases"][b]["abnormal_count"]}) for b in ("X", "Z"))
    one["largest_decision_logit_on_the_empty_syndrome_fast_d9"] = dict(
        (b, scan["zero_syndrome"][b]["f64"]["largest_decision_logit"]) for b in ("X", "Z"))
    sessions.append(one)

    # session 2: the search at d = 9
    rel = RUN["S2"] + "/work/session2/search_fast_d9/fast_d9_T9_multi_summary.json"
    used.append(rel)
    s2 = rd.json(rel)
    two = {"session": 2, "what": "search for failing sets of two to four faults, Fast model, d = 9; the vendor's "
                                 "code on the failing sets", "run": RUN["S2"], "record": status("S2"), "per_basis": {}}
    for b in ("X", "Z"):
        sb = s2["bases"][b]
        two["per_basis"][b] = {"mechanisms": sb["num_mechanisms"], "detectors": sb["num_detectors"],
                               "candidates": sb["evaluated"], "failing_sets": sb["hits_any_p"],
                               "candidates_by_family": dict((f, v["evaluated"]) for f, v in sb["per_family"].items()),
                               "candidates_by_family_and_weight": dict((f, v["by_size"]) for f, v in sb["per_family"].items()),
                               "failing_sets_by_family": dict((f, v["hits"]) for f, v in sb["per_family"].items()),
                               "pymatching_alone_failures": dict((p, sb["per_p"][p]["pymatching_alone_failures"]) for p in PS),
                               "both_fail": dict((p, sb["per_p"][p]["both_fail_f64"]) for p in PS)}
    two["smallest_weight_of_a_logical_path_at_0.006"] = {}
    for b in ("X", "Z"):
        rel = RUN["S2"] + "/work/session2/search_fast_d9/fast_d9_T9_multi_%s_paths.json" % b
        used.append(rel)
        two["smallest_weight_of_a_logical_path_at_0.006"][b] = rd.json(rel)["w_min"]
    sessions.append(two)

    # session 3: the two proofs at d = 9, the images at d = 11 and 13, the floor
    rel = RUN["S3"] + "/work/session3/session3_summary.json"
    used.append(rel)
    s3 = rd.json(rel)
    rel = RUN["S3"] + "/work/session3/transfer_results.json"
    used.append(rel)
    tr3 = rd.json(rel)
    sessions.append({"session": 3, "what": "the two proofs for the 490 failing sets at d = 9; their images at d = 11 "
                                           "and 13 with both models; the certified floor",
                     "run": RUN["S3"], "record": status("S3"),
                     "first_push": {"run": RUN["S3first"], "record": status("S3first"),
                                    "note": "stopped at its self-checks; no certificate was computed"},
                     "section1_counts": s3["section1"]["counts"],
                     "certified_images": dict((k, len(v)) for k, v in s3["images"].items()),
                     "rule5": {"a": s3["rule5"]["a"], "b": s3["rule5"]["b"], "c": s3["rule5"].get("c")},
                     "largest_decision_logit_on_the_empty_syndrome": dict(
                         (k, v["largest_decision_logit"]) for k, v in sorted(tr3["zero_syndrome"].items())),
                     "code_hash_of_src_and_vm": s3["code_hash_of_src_and_vm"]})

    # session 4: the search for the Accurate model at d = 13 and its certificates (two runs)
    rels = [RUN["S4"] + "/work/session4/session4_summary.json", RUN["S4"] + "/work/session4/search/s4_accurate_d13_summary.json",
            RUN["S4"] + "/work/session4/confirm_nvidia/confirm_summary.json", RUN["S4"] + "/work/session4/rule4/r43_starts.json"]
    used.extend(rels)
    s4, srch, conf, starts = [rd.json(r) for r in rels]
    rel = RUN["S4a"] + "/work/session4/search/s4_accurate_d13_summary.json"
    used.append(rel)
    first_srch = rd.json(rel)
    by_weight = dict((str(n), {"candidates": 0, "failing_sets": 0}) for n in range(1, 7))
    by_family = {}
    for b in ("X", "Z"):
        for fam, v in srch["bases"][b]["per_family"].items():
            by_family.setdefault(fam, {"candidates": 0, "failing_sets": 0})
            by_family[fam]["candidates"] += v["evaluated"]
            by_family[fam]["failing_sets"] += v["hits"]
            for n in by_weight:
                by_weight[n]["candidates"] += v["by_size"][n]
                by_weight[n]["failing_sets"] += v["hits_by_size"][n]
    path_subsets = dict((n, {"candidates": sum(srch["bases"][b]["per_family"]["A"]["by_size"][n] for b in ("X", "Z")),
                             "failing_sets": sum(srch["bases"][b]["per_family"]["A"]["hits_by_size"][n] for b in ("X", "Z"))})
                        for n in ("3", "4", "5", "6"))
    sessions.append({"session": 4, "what": "search for failing sets of one to six faults, Accurate model, d = 13; "
                                           "the three certificates on its failing sets",
                     "run": RUN["S4"], "record": status("S4"),
                     "first_run": {"run": RUN["S4a"], "record": status("S4a"),
                                   "note": "ended when the process of the interval certificate ran out of memory; the "
                                           "second run reused its search, its certificates and its ledger"},
                     "candidates": srch["evaluated_total"], "failing_sets_in_double_precision": s4["hits_total"],
                     "by_weight": by_weight, "by_family": by_family, "path_subsets_by_weight": path_subsets,
                     "reevaluated_in_double_precision": sum(v["reevaluated"] for b in ("X", "Z")
                                                            for v in srch["bases"][b]["per_family"].values()),
                     "interval_certificate": {"holds": s4["r43"]["certified"], "fails": s4["r43"]["failed"],
                                              "not_reached": s4["r43"]["not_reached"],
                                              "seconds": s4["r43"]["certificate_seconds"],
                                              "seconds_of_the_first_run": s4["r43"]["certificate_seconds_of_earlier_runs"],
                                              "starts_of_its_process_in_the_second_run": len(starts["starts"])},
                     "exact_weights": {"pairs_set_p": s4["r44"]["n_hit_p"], "holds": s4["r44"]["holds"],
                                       "does_not_hold": s4["r44"]["does_not_hold"], "not_reached": s4["r44"]["not_reached"]},
                     "vendor_code": {"sets_submitted": conf["hits_examined"],
                                     "confirmed_as_shipped": conf["hits_confirmed_as_shipped"]},
                     "certified_at_both_p": s4["demonstrated_at_both_p"],
                     "pymatching_alone_failures": dict((b, dict((p, srch["bases"][b]["per_p"][p]["pymatching_alone_failures"])
                                                                for p in PS)) for b in ("X", "Z")),
                     "both_fail": dict((b, dict((p, srch["bases"][b]["per_p"][p]["both_fail"]) for p in PS))
                                       for b in ("X", "Z")),
                     "mechanisms": dict((b, srch["bases"][b]["num_mechanisms"]) for b in ("X", "Z")),
                     "detectors": dict((b, srch["bases"][b]["num_detectors"]) for b in ("X", "Z")),
                     "smallest_weight_of_a_logical_path_at_0.006": dict((b, first_srch["path_finder"][b]["w_min"])
                                                                        for b in ("X", "Z")),
                     "passes_that_are_not_candidates": s4["passes_not_candidates"],
                     "code_hash_of_src_and_vm": s4["code_hash_of_src_and_vm"], "rule5a": s4["rule5"]["a"]})
    sessions.append({"session": 5, "what": "planned (rules/PLAN_SESION_5.md), NOT RUN when this file was built",
                     "run": None, "record": None})
    return {"schema": "sessions/1", "sessions": sessions, "sources": rd.sources(used)}


def build_ledgers(rd):
    files = [("fast", "session 2", RUN["S2"] + "/work/session2/search_fast_d9/fast_d9_T9_multi_rule3_ledger.json"),
             ("fast", "session 3", RUN["S3"] + "/work/session3/s3_rule3_ledger_fast.json"),
             ("accurate", "session 3", RUN["S3"] + "/work/session3/s3_rule3_ledger_accurate.json"),
             ("accurate", "session 4, first run", PRIOR + "/s4_rule3_ledger_accurate.json"),
             ("accurate", "session 4, second run", RUN["S4"] + "/work/session4/search/s4_rule3_ledger_accurate.json")]
    rows = []
    for model, where, rel in files:
        led = rd.json(rel)
        rows.append({"model": model, "written_by": where, "file": "results/" + rel, "cap": led["cap"],
                     "prior_evaluations": led["prior_evaluations"], "evaluations_started": led["evaluations_started"],
                     "total": led["prior_evaluations"] + led["evaluations_started"],
                     "weights_sha256": led["weights_sha256"]})
    final = {"fast": rows[1]["total"], "accurate": rows[4]["total"]}
    return {"schema": "ledgers/1", "cap_per_model": 500000, "ledgers": rows, "counted_when_this_file_was_built": final,
            "note": "sessions 2 and 3 counted every forward pass of the copy for the Fast model; session 4 counted each "
                    "candidate of the Accurate model once (rules/PLAN_SESION_4.md, section 1)",
            "sources": rd.sources([r for _, _, r in files])}


# ---------------------------------------------------------------------------------------------------------
# stages 4, 5 and 6 of the paper (sessions 5B, 6 and 7): the Fast model at d = 13, 17 and 21  (added 2026-11-28)
# ---------------------------------------------------------------------------------------------------------

def key_of(basis, members):
    return "%s:%s" % (basis, " ".join(str(m) for m in members))


def confirm_rows(rd, rel):
    """{(basis:members, p): vendor_summary} from a confirm_hits.csv."""
    out = {}
    for row in rd.csv(rel):
        out[("%s:%s" % (row["basis"], row["members"]), row["p"])] = vendor_summary(row)
    return out


NOT_RUN = dict([(v, False) for v in VARIANTS] + [("confirmed_as_shipped", False), ("not_run", True)])


def guarantee_summary(a2):
    """The matcher's guarantee (Sec. 'Margins and the matcher's guarantee'): the right class of the raw syndrome
    against half the smallest weight of a logical path, on the part of the graph that carries the observable."""
    if not a2:
        return None
    return {"verdict": a2.get("verdict"), "W_right": a2.get("W_right"), "w_min": a2.get("w_min"),
            "ratio_right": a2.get("ratio_right"), "scope": a2.get("scope")}


def stage_set(rec, r43_item, r44_by_p, vendor, steps_of, distance):
    """One set of a stage-4/5/6 file, in the schema of certified-failing-sets/1 (docs/DATA_FORMAT.md)."""
    syndrome, residual, obs, pre = events_of(r44_by_p)
    re_ev = r43_item["reevaluation"]
    if (re_ev["events_s"], re_ev["events_sp"], re_ev["obs"], re_ev["pre_L"]) != (syndrome, residual, obs, pre):
        raise RuntimeError("%s: the two certificates were computed on different syndromes" % (rec["id"],))
    if list(re_ev["members"]) != list(rec["members"]) or list(r43_item["members"]) != list(rec["members"]):
        raise RuntimeError("%s: the members of the record and of the certificates differ" % (rec["id"],))
    per_p = {}
    for p in PS:
        certified, failing_steps, undecided_steps, a2 = steps_of(rec, p)
        per_p[p] = {"certified": certified,
                    "failing_set_in_double_precision": bool(re_ev["per_p"][p]["hit"]),
                    "pipeline_correct": bool(re_ev["per_p"][p]["pipeline_correct"]),
                    "pymatching_alone_correct": bool(re_ev["per_p"][p]["pymatching_alone_correct"]),
                    "exact_weights": exact_summary(r44_by_p.get(p)),
                    "vendor_runs": vendor.get((key_of(rec["basis"], rec["members"]), p), NOT_RUN),
                    "failing_steps": failing_steps, "undecided_steps": undecided_steps,
                    "matcher_guarantee": guarantee_summary(a2)}
    origin = {"record": rec["record"]}
    for k in ("case", "placement", "boundary_distance", "positions_on_path_1", "parent_record", "source", "prediction",
              "candidate"):
        if rec.get(k) is not None:
            origin[k] = rec[k]
    return {"label": rec["id"], "basis": rec["basis"], "n_faults": rec["n_faults"], "family": rec["family"],
            "origin": origin, "members": rec["members"], "member_faults": None,
            "syndrome": syndrome, "residual": residual, "logical_flip": obs, "predecoder_frame": pre,
            "decision_margin": rec["margin_f64"], "interval_certificate": interval_summary(r43_item.get("r43")),
            "per_p": per_p, "certified_at": sorted(p for p in PS if per_p[p]["certified"])}


def stage_head(distance, r44, sources, counts, note):
    return {"schema": "certified-failing-sets/1", "model": "fast", "distance": distance, "rounds": distance,
            "weights": WEIGHTS["fast"], "mechanism_index": "index in Stim's undecomposed detector error model of "
            "circuit.build_circuit(%d, %d, basis, p=0.006)" % (distance, distance), "p_values": list(PS),
            "max_events_of_the_exact_weight_certificate": r44.get("max_events"), "counts": counts, "note": note,
            "sources": sources}


def steps_from_record(rec, p):
    """Sessions 5B and 6: the session's own per-p record of the four steps (hit, R4.2, R4.3, R4.4)."""
    e = rec["per_p"][p]
    return (e["verdict"] == "certified", list(e.get("failing_steps") or []), list(e.get("undecided_steps") or []),
            e.get("a2"))


def build_stage4(rd):
    base = RUN["S5B"] + "/work/session5b"
    f_sum, f_r43, f_r44 = base + "/session5b_summary.json", base + "/rule4/r43_results.json", base + "/rule4/r44_results.json"
    f_conf = base + "/nvidia_d13/confirm_nvidia/confirm_hits.csv"
    summ, r43, r44 = rd.json(f_sum), rd.json(f_r43), rd.json(f_r44)
    vendor = confirm_rows(rd, f_conf)
    d13 = summ["per_distance"]["13"]
    r43_by = dict((it["id"], it) for it in r43["items"])
    sets = [stage_set(h, r43_by[h["id"]], r44["items"][h["id"]], vendor, steps_from_record, 13) for h in d13["hits_of_the_list"]]
    for s, h in zip(sets, d13["hits_of_the_list"]):
        if s["certified_at"] != sorted(h["certified_at"]):
            raise RuntimeError("%s: certified_at differs from the session's record" % (h["id"],))
    counts = {"candidates": d13["candidates"], "failing_sets_in_double_precision": d13["hits"], "sets": len(sets),
              "certified": sum(1 for s in sets if s["certified_at"]),
              "certified_at_0.006": sum(1 for s in sets if "0.006" in s["certified_at"]),
              "certified_at_both_p": sum(1 for s in sets if len(s["certified_at"]) == 2),
              "by_family": dict((f, sum(1 for s in sets if s["family"] == f)) for f in sorted(set(s["family"] for s in sets))),
              "by_n_faults": dict((str(n), sum(1 for s in sets if s["n_faults"] == n)) for n in sorted(set(s["n_faults"] for s in sets))),
              "session_says": {"certified": d13["certified"], "certified_at_both_p": d13["certified_at_both_p"],
                               "certified_by_size": d13["certified_by_size"]}}
    head = stage_head(13, r44, rd.sources([f_sum, f_r43, f_r44, f_conf]), counts,
                      "stage 4 of the paper (session 5, part B): the search at d = T = 13 over 90,000 candidates of two "
                      "to four faults; member_faults is null (the stored results keep the mechanism indices)")
    return head, sets


def build_stage5(rd):
    base = RUN["S6"] + "/work/session6"
    f_sum, f_hits = base + "/session6_summary.json", base + "/search_d17/s6_fast_d17_hits.json"
    f_r43, f_r44 = base + "/rule4/r43_results.json", base + "/rule4/r44_results.json"
    f_conf = base + "/nvidia_d17/confirm_nvidia/confirm_hits.csv"
    summ, hits, r43, r44 = rd.json(f_sum), rd.json(f_hits), rd.json(f_r43), rd.json(f_r44)
    vendor = confirm_rows(rd, f_conf)
    r43_by = dict((it["id"], it) for it in r43["items"])
    listed = summ["hits_of_the_list"]
    sets = [stage_set(h, r43_by[h["id"]], r44["items"][h["id"]], vendor, steps_from_record, 17) for h in listed]
    for s, h in zip(sets, listed):
        if s["certified_at"] != sorted(h["certified_at"]):
            raise RuntimeError("%s: certified_at differs from the session's record" % (h["id"],))
    certified = dict((s["label"], s) for s in sets)
    rows = []
    for basis in ("X", "Z"):
        for h in hits["hits"][basis]:
            sid = "d17:%s:%d" % (basis, h["record"])
            s = certified.get(sid)
            rows.append({"label": sid, "basis": basis, "record": h["record"], "family": h["family"],
                         "n_faults": h["n_faults"], "members": " ".join(str(m) for m in h["members"]),
                         "positions_on_path_1": " ".join(str(x) for x in h["positions_on_path_1"]),
                         "parent_record": "" if h.get("parent_record") is None else h["parent_record"],
                         "syndrome_weight": h["symptom_weight"], "residual_weight": h["residual_weight"],
                         "logical_flip": h["obs"], "predecoder_frame": h["pre_L"], "decision_margin": repr(h["margin_f64"]),
                         "failing_set_at_0.003": h["per_p"]["0.003"]["HIT"], "failing_set_at_0.006": h["per_p"]["0.006"]["HIT"],
                         "certified_at": " ".join(s["certified_at"]) if s else "",
                         "status": ("certified at both p" if s and len(s["certified_at"]) == 2 else
                                    "certified at p = %s only" % s["certified_at"][0] if s and s["certified_at"] else
                                    "a certificate fails" if s else
                                    "not examined by the certificates (beyond the list of the plan)")})
    rows.sort(key=lambda r: (r["basis"], r["record"]))
    if len(rows) != summ["hits_total"] or set(certified) - set(r["label"] for r in rows):
        raise RuntimeError("session 6: the hits file and the summary do not agree")
    fam_basis = sorted(set((r["family"], r["basis"]) for r in rows))
    counts = {"candidates": summ["search"]["evaluated_total"],
              "candidates_by_n_faults": summ["search"]["by_size"]["candidates"],
              "failing_by_family_and_basis": dict(("%s %s" % fb, sum(1 for r in rows if (r["family"], r["basis"]) == fb))
                                                  for fb in fam_basis),
              "sampled_by_family_and_basis": summ["search"]["samples"]["drawn"],
              "evaluated_by_family_and_basis": dict(
                  (fam, dict((b, summ["search"]["checks"][b]["plan_checks"]["families"][fam]["evaluated"]) for b in ("X", "Z")))
                  for fam in sorted(summ["search"]["checks"]["X"]["plan_checks"]["families"])),
              "failing_sets_in_double_precision": len(rows), "sets": len(sets),
              "certified_at_both_p": sum(1 for s in sets if len(s["certified_at"]) == 2),
              "certified_by_n_faults": dict((str(n), sum(1 for s in sets if s["n_faults"] == n and s["certified_at"]))
                                            for n in sorted(set(s["n_faults"] for s in sets))),
              "failing_by_n_faults": dict((str(n), sum(1 for r in rows if r["n_faults"] == n))
                                          for n in sorted(set(r["n_faults"] for r in rows))),
              "not_examined": sum(1 for r in rows if r["status"].startswith("not examined")),
              "session_says": {"certified_failing_sets": summ["certified_failing_sets"],
                               "certified_at_both_p": summ["certified_at_both_p"], "certified_by_size": summ["certified_by_size"],
                               "hits_by_size": summ["hits_by_size"], "hits_total": summ["hits_total"]}}
    head = stage_head(17, r44, rd.sources([f_sum, f_hits, f_r43, f_r44, f_conf]), counts,
                      "stage 5 of the paper (session 6): subsets of five to eight edges of one minimum-weight logical "
                      "path per basis at d = T = 17; the failing sets not on the list of the plan were not examined "
                      "(data/failing_fast_d17.csv)")
    return head, sets, rows


def build_stage6(rd):
    a, b = RUN["S7A"] + "/work/session7a", RUN["S7B"] + "/session7b"
    f_res, f_hits = a + "/candidates/s7_candidates_results.json", a + "/candidates/s7_hits.json"
    f_r43, f_r44 = a + "/rule4/r43_results.json", a + "/rule4/r44_results.json"
    f_b, f_conf = b + "/session7b_summary.json", b + "/nvidia_d21/confirm_nvidia/confirm_hits.csv"
    f_c7 = RUN["C7"] + "/mechanism_c7/mechanism_c7_candidates.csv"
    res, hits, r43, r44, sb = rd.json(f_res), rd.json(f_hits), rd.json(f_r43), rd.json(f_r44), rd.json(f_b)
    vendor = confirm_rows(rd, f_conf)
    c7 = dict((r["id"], r) for r in rd.csv(f_c7))
    rd.json(S7_CANDIDATES)
    r43_by = dict((it["id"], it) for it in r43["items"])
    by_b = dict((h["id"], h) for h in sb["hits"])

    def steps_7(rec, p):
        e = rec["per_p"][p]
        if p == "0.006":
            ok = bool(e.get("certified"))
            failing = [k for k in ("hit", "R4.2", "R4.3", "R4.4") if e.get(k) is False]
            return ok, failing, [], None
        # p = 0.003: the plan ran the vendor's code at p = 0.006 only; the two proofs are recorded
        failing = [k for k in ("hit", "R4.3", "R4.4") if e.get(k) is False]
        return False, failing, ["R4.2 (the vendor's code was not run at p = 0.003)"], None

    sets = []
    for h in hits["hits"]:
        sid = "d21:%s:%d" % (h["basis"], h["record"])
        rec = dict(by_b[sid])
        rec.update({"record": h["record"], "id": sid, "candidate": h["id"]})
        if list(rec["members"]) != list(h["members"]):
            raise RuntimeError("%s: parts A and B do not give the same members" % (sid,))
        s = stage_set(rec, r43_by[sid], r44["items"][sid], vendor, steps_7, 21)
        for p in PS:
            s["per_p"][p]["two_proofs"] = bool(rec["per_p"][p].get("two_proofs"))
            s["per_p"][p]["matcher_guarantee"] = {"verdict": rec["per_p"][p].get("a2_verdict")}
        if bool(rec["certified_at_p0.006"]) != ("0.006" in s["certified_at"]):
            raise RuntimeError("%s: certified_at differs from part B's record" % (sid,))
        sets.append(s)
    cert = dict((s["origin"]["candidate"], s) for s in sets)
    rows = []
    for r in res["results"]:
        m = c7.get(r["id"]) or {}
        s = cert.get(r["id"])
        pp = r["per_p"]
        rows.append({"id": r["id"], "family": r["family"], "basis": r["basis"], "n_faults": r["n_faults"],
                     "positions_on_path_1": " ".join(str(x) for x in r["positions"]),
                     "members": " ".join(str(x) for x in r["members"]), "source_at_d17": r["source"],
                     "prediction": r["prediction"], "outcome": r["outcome"], "prediction_holds": r["prediction_holds"],
                     "failing_set_at_0.003": pp["0.003"]["HIT"], "failing_set_at_0.006": pp["0.006"]["HIT"],
                     "decision_margin": repr(r["margin_f64"]), "string_left_edges": m.get("string_edges", ""),
                     "string_left_one_run_from_a_boundary": m.get("one_run_from_a_boundary", ""),
                     "string_weight_over_path_at_0.006": ("%.6f" % (float(m["w_string_p0.006"]) / (2 * float(m["half_path_p0.006"])))
                                                          if m else ""),
                     "certified_at": " ".join(s["certified_at"]) if s else "",
                     "two_proofs_at_0.003": s["per_p"]["0.003"]["two_proofs"] if s else ""})
    counts = {"candidates": len(rows), "failing_sets_in_double_precision": len(sets),
              "certified_at_0.006": sum(1 for s in sets if "0.006" in s["certified_at"]),
              "two_proofs_at_0.003": sum(1 for s in sets if s["per_p"]["0.003"]["two_proofs"]),
              "by_family": dict((f, {"candidates": sum(1 for r in rows if r["family"] == f),
                                     "failing_at_both_p": sum(1 for r in rows if r["family"] == f and r["failing_set_at_0.003"]
                                                              and r["failing_set_at_0.006"]),
                                     "failing_at_some_p": sum(1 for r in rows if r["family"] == f and (r["failing_set_at_0.003"]
                                                              or r["failing_set_at_0.006"])),
                                     "certified_at_0.006": sum(1 for s in sets if s["family"] == f and "0.006" in s["certified_at"])})
                                for f in sorted(set(r["family"] for r in rows))),
              "session_says": {"n_hits": sb["n_hits"], "hits_certified_at_p0.006": sb["hits_certified_at_p0.006"],
                               "hits_with_the_two_proofs": sb["hits_with_the_two_proofs"]}}
    head = stage_head(21, r44, rd.sources([S7_CANDIDATES, f_res, f_hits, f_r43, f_r44, f_b, f_conf, f_c7]), counts,
                      "stage 6 of the paper (session 7): 148 sets fixed in advance (results/" + S7_CANDIDATES + "), each with "
                      "a predicted outcome; certified at p = 0.006, the one value at which the vendor's code was run; at "
                      "p = 0.003 the failing sets satisfy the two proofs (per_p['0.003']['two_proofs'])")
    return head, sets, rows


# ---------------------------------------------------------------------------------------------------------
# measurements F (exploratory) and G (pre-specified): sampled logical error rates  (added 2026-11-28)
# ---------------------------------------------------------------------------------------------------------

RATE_FIELDS = ("shots", "both_right", "pipeline_wrong_only", "matcher_wrong_only", "both_wrong", "err_pipeline",
               "err_matcher", "rate_pipeline", "rate_pipeline_lo", "rate_pipeline_hi", "rate_matcher", "rate_matcher_lo",
               "rate_matcher_hi", "ratio", "ratio_lo", "ratio_hi", "sign_p", "sign_rejects")


def rate_cells(st, sign):
    """The stored statistics of one basis (or of both together): copied, not recomputed."""
    c = st["counts"]
    if (st["n10"], st["n01"], st["n11"]) != (c["pipeline_wrong_only"], c["matcher_wrong_only"], c["both_wrong"]):
        raise RuntimeError("the stored statistics do not agree with their counts")
    if (st["pipeline"]["errors"], st["matcher"]["errors"]) != (st["n10"] + st["n11"], st["n01"] + st["n11"]):
        raise RuntimeError("the stored errors are not n10 + n11 and n01 + n11")
    return {"shots": st["shots"], "both_right": c["both_right"], "pipeline_wrong_only": c["pipeline_wrong_only"],
            "matcher_wrong_only": c["matcher_wrong_only"], "both_wrong": c["both_wrong"],
            "err_pipeline": st["pipeline"]["errors"], "err_matcher": st["matcher"]["errors"],
            "rate_pipeline": repr(st["pipeline"]["rate"]), "rate_pipeline_lo": repr(st["pipeline"]["interval"][0]),
            "rate_pipeline_hi": repr(st["pipeline"]["interval"][1]), "rate_matcher": repr(st["matcher"]["rate"]),
            "rate_matcher_lo": repr(st["matcher"]["interval"][0]), "rate_matcher_hi": repr(st["matcher"]["interval"][1]),
            "ratio": repr(st["ratio"]["value"]), "ratio_lo": repr(st["ratio"]["interval"][0]),
            "ratio_hi": repr(st["ratio"]["interval"][1]), "sign_p": repr(sign["p_value"]), "sign_rejects": sign["rejects"]}


def build_rates_f(rd):
    f_res = RUN["F"] + "/f_results.json"
    d = rd.json(f_res)
    rows = []
    for pk in sorted(d["per_p"], key=float, reverse=True):
        e = d["per_p"][pk]
        for basis in ("X", "Z", "both"):
            st = e[basis]["statistics"]
            sign = st["sign_test"]
            if basis == "both":
                tp = e["three_pairs"]
                if not all(q["n10"] == st["n10"] and q["n01"] == st["n01"] for q in tp["pairs"]):
                    raise RuntimeError("measurement F, p = %s: the three pairs differ from the final counts" % pk)
            row = {"p": pk, "basis": basis, "status": e["status"], "shots_planned": e["shots_planned"] if basis == "both" else ""}
            row.update(rate_cells(st, sign))
            row["decision_at_0.0125"] = e["three_pairs"]["decision"] if basis == "both" else "descriptive"
            rows.append(row)
    return rows, rd.sources([f_res])


def build_rates_g(rd):
    rels = [RUN[k] + "/g_results.json" for k in ("GA", "GB", "GC")]
    rows = []
    for rel in rels:
        g = rd.json(rel)
        for key in g["order_list"]:
            o = g["orders"][str(key)]
            five = o["pairs"]["pairs"]
            vend = o.get("vendor") or {}
            vo = vend.get("vendor_outcome_against_mine") or {}
            for basis in ("X", "Z", "both"):
                st = o[basis]["statistics"]
                sign = five["a"] if basis == "both" else o["pairs_per_basis"][basis]["pairs"]["a"]
                row = {"run": g["run"], "order": o["order"], "role": o["role"], "role_kind": o["role_kind"],
                       "model": o["model"], "d": o["d"], "p": repr(o["p"]), "basis": basis, "status": o["status"],
                       "shots_planned": o["shots_planned"] if basis == "both" else ""}
                row.update(rate_cells(st, sign))
                if basis == "both":
                    pairs = [five[i] for i in "abcde" if five[i]["available"]]
                    row.update({"five_pairs_coincide": len(pairs) == 5 and len(set((q["n10"], q["n01"]) for q in pairs)) == 1,
                                "five_pairs_all_reject": len(pairs) == 5 and all(q["rejects"] for q in pairs),
                                "decision": "%s %s" % (o["decision"]["outcome"], o["decision"]["word"]),
                                "shots_given_to_the_vendor": o["shots_given_to_nvidias_code"],
                                "vendor_same": vo.get("same"), "vendor_different": vo.get("different"),
                                "vendor_decisions_differing_inside_the_margin": json.dumps(
                                    vend.get("decisions_differing_inside_the_margin_by_run"), sort_keys=True)})
                else:
                    row.update({"five_pairs_coincide": "", "five_pairs_all_reject": "", "decision": "descriptive",
                                "shots_given_to_the_vendor": "", "vendor_same": "", "vendor_different": "",
                                "vendor_decisions_differing_inside_the_margin": ""})
                rows.append(row)
    return rows, rd.sources(rels)


def build_pairs(rd):
    """The study of all pairs of mechanisms at d = 9 (PLAN_ESTUDIO_PAREJAS_D9.md): copied from the merged summary,
    state and ledger of its last run and from the failing-pairs files of every run that has one."""
    f_sum, f_led, f_state = RUN["PQ"] + "/pq_summary.json", RUN["PQ"] + "/pq_ledger.json", RUN["PQ"] + "/pq_state.json"
    f_fail = [RUN["PQ"] + "/pq_failing_pairs_f64.json", RUN["PQ"] + "/cc0/pq_failing_pairs_f64.json",
              RUN["PQ"] + "/cc1/pq_failing_pairs_f64.json", RUN["PQT"] + "/pq_failing_pairs_f64.json"]
    f_tsum = RUN["PQT"] + "/pq_summary.json"
    summ, led, state, tsum = rd.json(f_sum), rd.json(f_led), rd.json(f_state), rd.json(f_tsum)
    fails = dict((f, rd.json(f)) for f in f_fail)
    v = summ["verdict"]
    per_basis = {}
    for b in ("X", "Z"):
        pb = v["per_basis"][b]
        n = state["n_mech"][b]
        if pb["pairs_in_all"] != n * (n - 1) // 2 or pb["pairs_evaluated"] != pb["pairs_in_all"]:
            raise RuntimeError("pairs of basis %s: %r against C(%d, 2)" % (b, pb, n))
        c = pb["counts"]
        per_basis[b] = {"mechanisms": n, "pairs": pb["pairs_in_all"], "pairs_evaluated": pb["pairs_evaluated"],
                        "blocks_done": pb["blocks_done"], "blocks_in_all": pb["blocks_in_all"],
                        "reevaluated_in_double_precision": c["reevaluated"], "in_margin": c["in_margin"],
                        "sample": c["sample"], "failing_at": dict((p, c[p]["final_failing"]) for p in PS),
                        "screen_failing_at": dict((p, c[p]["screen_failing"]) for p in PS),
                        "decisions_differing_outside_the_margin": c["decisions_differing_outside_the_margin"]}
    runs = []
    for r in led["runs"]:
        runs.append({"notebook": r["notebook"], "worker": r["worker"], "mode": r["mode"], "status": r["status"],
                     "started_utc": r.get("started_utc"), "ended_utc": r.get("ended_utc"),
                     "screen_pairs": r["uses"]["screen:pairs"], "f64_pairs": r["uses"]["f64:pairs"],
                     "screen_crosscheck": r["uses"]["screen:crosscheck"], "f64_crosscheck": r["uses"]["f64:crosscheck"]})
    timing = led["passes_not_attributed_to_a_run (the timing run)"]
    hits = []
    for f, x in sorted(fails.items()):
        hits.extend(x.get("hits") or [])
    hits.extend(state.get("failing_pairs_f64") or [])
    full = [r for r in runs if r["mode"] == "full"]
    head = {"schema": "pairs-d9-study/1", "model": "fast", "distance": 9, "rounds": 9, "weights": WEIGHTS["fast"],
            "study": summ["study"], "plan_sha256": state["plan_sha256"], "p_values": list(PS),
            "complete": v["complete"], "case": v["case"], "sentence": v["sentence"],
            "totals": {"pairs": v["counts"]["pairs"], "reevaluated_in_double_precision": v["counts"]["reevaluated"],
                       "in_margin": v["counts"]["in_margin"], "sample": v["counts"]["sample"],
                       "failing_in_double_precision": v["failing_pairs_f64"],
                       "blocks_recorded": summ["blocks_recorded"], "block_pairs": state["block_pairs"],
                       "screen_pairs_of_the_full_runs": sum(r["screen_pairs"] for r in full),
                       "f64_pairs_of_the_full_runs": sum(r["f64_pairs"] for r in full)},
            "per_basis": per_basis, "runs": runs,
            "timing_run": {"blocks_recorded": tsum["blocks_recorded"], "uses": timing,
                           "note": "its blocks are not part of the enumeration (blocks_recorded 0)"},
            "ledger_of_the_study": led["uses"], "ledger_never_added_to": led["never_added_to"],
            "hits": hits, "sources": rd.sources([f_sum, f_led, f_state, f_tsum] + f_fail)}
    return head


def csv_with_sources(rows, sources):
    """A CSV whose first lines, starting with '#', name its sources with their SHA-256."""
    head = "".join("# source: %s sha256 %s\n" % (s["path"], s["sha256"]) for s in sources)
    return head + csv_text(rows)


# ---------------------------------------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------------------------------------

def dump(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False)


def json_with_sets(head, sets):
    """A JSON object with the header fields first and one set per line (stable, easy to diff)."""
    lines = ["{"]
    for k in sorted(head):
        lines.append(" %s: %s," % (json.dumps(k), dump(head[k])))
    lines.append(' "sets": [')
    for i, s in enumerate(sets):
        lines.append("  " + dump(s) + ("," if i + 1 < len(sets) else ""))
    lines.append(" ]")
    lines.append("}")
    return "\n".join(lines) + "\n"


def csv_text(rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0].keys()), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return out.getvalue()


def group_fast_d9():
    head, sets = build_fast_d9(Reader())
    return {"certified_fast_d9.json": json_with_sets(head, sets)}


def group_transfer():
    transfer, image_rows = build_transfer(Reader())
    out = dict(("certified_fast_d%d.json" % d, json_with_sets(*transfer[d])) for d in (11, 13))
    out["transferred_images.csv"] = csv_text(image_rows)
    return out


def group_accurate():
    head, certified, rows = build_accurate(Reader())
    return {"certified_accurate_d13.json": json_with_sets(head, certified), "uncertified_accurate_d13.csv": csv_text(rows)}


def group_floor():
    head, sets, floor = build_floor(Reader())
    return {"two_proofs_only_fast_d9_time_translations.json": json_with_sets(head, sets), "floor_fast_d9.csv": floor}


def group_sessions():
    return {"sessions.json": json.dumps(build_sessions(Reader()), sort_keys=True, indent=1, ensure_ascii=True) + "\n"}


def group_ledgers():
    return {"ledgers.json": json.dumps(build_ledgers(Reader()), sort_keys=True, indent=1, ensure_ascii=True) + "\n"}


def group_stage4():
    return {"certified_fast_d13_search.json": json_with_sets(*build_stage4(Reader()))}


def group_stage5():
    rd = Reader()
    head, sets, rows = build_stage5(rd)
    return {"certified_fast_d17.json": json_with_sets(head, sets), "failing_fast_d17.csv": csv_with_sources(rows, head["sources"])}


def group_stage6():
    rd = Reader()
    head, sets, rows = build_stage6(rd)
    return {"certified_fast_d21.json": json_with_sets(head, sets), "candidates_fast_d21.csv": csv_with_sources(rows, head["sources"])}


def group_pairs():
    return {"pairs_d9_study.json": json.dumps(build_pairs(Reader()), sort_keys=True, indent=1, ensure_ascii=True) + "\n"}


def group_rates():
    return {"rates_measure_f.csv": csv_with_sources(*build_rates_f(Reader())),
            "rates_measure_g.csv": csv_with_sources(*build_rates_g(Reader()))}


# the outputs of each group, so that a group that cannot be built says which files it would have written
GROUPS = [
    (group_stage4, ("certified_fast_d13_search.json",)),
    (group_stage5, ("certified_fast_d17.json", "failing_fast_d17.csv")),
    (group_stage6, ("certified_fast_d21.json", "candidates_fast_d21.csv")),
    (group_rates, ("rates_measure_f.csv", "rates_measure_g.csv")),
    (group_pairs, ("pairs_d9_study.json",)),
    (group_fast_d9, ("certified_fast_d9.json",)),
    (group_transfer, ("certified_fast_d11.json", "certified_fast_d13.json", "transferred_images.csv")),
    (group_accurate, ("certified_accurate_d13.json", "uncertified_accurate_d13.csv")),
    (group_floor, ("two_proofs_only_fast_d9_time_translations.json", "floor_fast_d9.csv")),
    (group_sessions, ("sessions.json",)),
    (group_ledgers, ("ledgers.json",)),
]


def build_all():
    """(built, skipped): built = {file name: bytes}; skipped = {file name: the large source that is not on
    disk}.  Nothing is skipped when the large result files are in place."""
    built, skipped = {}, {}
    for group, outputs in GROUPS:
        try:
            files = group()
        except MissingLarge as exc:
            for name in outputs:
                skipped[name] = str(exc)
            continue
        if sorted(files) != sorted(outputs):
            raise RuntimeError("%s wrote %r, not %r" % (group.__name__, sorted(files), sorted(outputs)))
        built.update((k, v.encode("utf-8")) for k, v in files.items())
    return built, skipped


def manifest_text(built):
    """SHA-256 of every file of data/: the built ones, and the hand-written ones already there."""
    entries = dict((name, hashlib.sha256(raw).hexdigest()) for name, raw in built.items())
    for dp, _, fn in os.walk(DATA):
        for f in fn:
            rel = os.path.relpath(os.path.join(dp, f), DATA).replace("\\", "/")
            if rel in entries or rel == "MANIFEST.sha256":
                continue
            with open(os.path.join(dp, f), "rb") as fh:
                entries[rel] = hashlib.sha256(fh.read()).hexdigest()
    return "".join("%s  %s\n" % (entries[k], k) for k in sorted(entries))


def main(argv):
    check = "--check" in argv[1:]
    built, skipped = build_all()
    for name in sorted(skipped):
        print("%-9s data/%s (it needs %s: python -I -B tools/large_results.py unpack)" % ("skipped", name, skipped[name]))
        if not os.path.isfile(os.path.join(DATA, name)):
            print("          and data/%s is not on disk: the manifest of data/ cannot be written" % name)
            return 1
    built["MANIFEST.sha256"] = manifest_text(built).encode("utf-8")
    bad = []
    for name in sorted(built):
        path = os.path.join(DATA, name)
        if check:
            same = False
            if os.path.isfile(path):
                with open(path, "rb") as f:
                    same = f.read() == built[name]
            print("%-9s data/%s" % ("identical" if same else "DIFFERENT", name))
            if not same:
                bad.append(name)
        else:
            os.makedirs(DATA, exist_ok=True)
            with open(path, "wb") as f:
                f.write(built[name])
            print("wrote data/%s (%d bytes)" % (name, len(built[name])))
    if check:
        print("build_data --check: %s%s" % ("PASS" if not bad else "FAIL (%d files differ)" % len(bad),
                                             "; %d files not rebuilt (large result files absent)" % len(skipped) if skipped else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
