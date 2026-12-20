#!/usr/bin/env python3
"""make_session7a_numbers.py -- the numbers of session 7, part A, counted again from its raw result files and
compared with its own summary.  No network, circuit or matching is evaluated here.

    python -I -B make_session7a_numbers.py <.../ideaA_results_small/work/session7a> <candidates json> <output folder>

Writes session7a_numbers.md in the output folder.
"""
import collections
import json
import os
import statistics
import sys

PS = ("0.006", "0.003")
FAMS = ("P21-CTRL", "P21-E1", "P21-E2", "P21-T")
PRED = {"P21-CTRL": "does not fail", "P21-E1": "fails", "P21-E2": "fails", "P21-T": "fails"}


def load(*p):
    with open(os.path.join(*p), "r", encoding="utf-8") as f:
        return json.load(f)


def main(src, cand_file, out):
    L = []
    say = L.append
    problems = []

    def need(c, text):
        if not c:
            problems.append(text)

    s = load(src, "session7a_summary.json")
    res = load(src, "candidates", "s7_candidates_results.json")
    hits = load(src, "candidates", "s7_hits.json")
    r43 = load(src, "rule4", "r43_results.json")
    r44 = load(src, "rule4", "r44_results.json")
    led = load(src, "s7_rule3_ledger_fast.json")
    cands = load(os.path.dirname(cand_file), os.path.basename(cand_file))
    plan = dict((c["id"], c) for c in cands["candidates"] if c["distance"] == 21)

    say("# Session 7, part A: the numbers, counted again from the raw files")
    say("")
    say("Source: `%s`. Plan SHA-256 `%s`; candidates file SHA-256 `%s`; weights `%s`; precision: %s."
        % (src.replace(os.sep, "/"), res["plan_sha256"], res["candidates_file_sha256"], res["weights_sha256"], res["precision"]))
    say("")
    rows = res["results"]
    need(len(rows) == 148 and res["n_evaluated"] == 148 and res["complete"], "not exactly 148 candidates evaluated")
    seen = set()
    tab = dict((f, collections.Counter()) for f in FAMS)
    by_id = {}
    for r in rows:
        cid = r["id"]
        need(cid in plan, "%s is not a candidate of the file" % cid)
        need(cid not in seen, "%s evaluated twice" % cid)
        seen.add(cid)
        by_id[cid] = r
        c = plan.get(cid, {})
        need(sorted(r["positions"]) == sorted(c.get("positions_on_path_1", [])), "%s: positions differ from the file" % cid)
        need(r["n_faults"] == len(r["members"]) == len(r["positions"]) == c.get("n_faults"), "%s: number of faults differs" % cid)
        need(r["prediction"] == c.get("prediction") and r["source"] == c.get("source"), "%s: prediction or source differ" % cid)
        need(bool(r["hit"]) == bool(r["per_p"]["0.006"]["HIT"] or r["per_p"]["0.003"]["HIT"]), "%s: the row's hit flag differs from its per-p flags" % cid)
        need(r["family"] == c.get("family") and r["basis"] == c.get("basis"), "%s: family or basis differ" % cid)
        t = tab[r["family"]]
        b = r["basis"]
        t["n", b] += 1
        h = {}
        for p in PS:
            pp = r["per_p"][p]
            hit = (not pp["pipeline_f64_correct"]) and pp["pymatching_alone_correct"]
            need(bool(pp["HIT"]) == hit, "%s p=%s: the hit flag is not (pipeline wrong, matcher right)" % (cid, p))
            h[p] = hit
            t["hit_" + p, b] += int(hit)
            t["pm_wrong", b] += int(not pp["pymatching_alone_correct"])
        t["hit_any", b] += int(any(h.values()))
        t["hit_both", b] += int(all(h.values()))
        t["faults_%d" % r["n_faults"], b] += 1
    need(seen == set(plan), "the candidates evaluated are not the 148 of the file")
    say("## The 148 candidates, by family and basis (recount)")
    say("")
    say("| family | predicted | basis | candidates | faults | hits at some p | at p = 0.006 | at p = 0.003 | at both | PyMatching alone wrong |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for f in FAMS:
        t = tab[f]
        for b in ("X", "Z"):
            fa = ", ".join("%s: %d" % (k[0][7:], v) for k, v in sorted(t.items()) if k[0].startswith("faults_") and k[1] == b)
            say("| %s | %s | %s | %d | %s | %d | %d | %d | %d | %d |"
                % (f, PRED[f], b, t["n", b], fa, t["hit_any", b], t["hit_0.006", b], t["hit_0.003", b], t["hit_both", b], t["pm_wrong", b]))
    say("")
    # ---- the two proofs, hit by hit
    r43_by = dict((e["id"], e) for e in r43["items"])
    hit_list = hits["hits"]
    need(len(hit_list) == sum(tab[f]["hit_any", b] for f in FAMS for b in "XZ"), "the hits file does not hold the hits counted")
    proofs = dict((f, collections.Counter()) for f in FAMS)
    ratios = collections.defaultdict(list)
    margins = collections.defaultdict(list)
    ev = collections.Counter()
    radii, mor, gaps = [], [], []
    seven = []
    for h in hit_list:
        hid = "d21:%s:%d" % (h["basis"], h["record"])
        f = h["family"]
        e43 = r43_by.get(hid)
        need(e43 is not None and sorted(e43["members"]) == sorted(h["members"]), "%s: R4.3 not made on this set" % hid)
        ok43 = bool(e43 and e43["r43"]["holds"] and e43["r43"]["n_uncertain"] == 0 and e43["r43"]["f64_logits_inside"])
        both = True
        for p in PS:
            e44 = r44["items"][hid][p]
            need(sorted(e44["members"]) == sorted(h["members"]), "%s p=%s: R4.4 not made on this set" % (hid, p))
            ok44 = bool(e44["holds"] and e44["decided"] and e44["W_s_right"] < e44["W_s_wrong"] and e44["W_sp_wrong"] < e44["W_sp_right"])
            two = ok43 and ok44 and bool(h["per_p"][p]["HIT"])
            proofs[f]["two_" + p] += int(two)
            both = both and two
            if two:
                need(e44["a2"]["verdict"] == "below" and e44["a2"]["ratio_right"] < 0.5, "%s p=%s: not below W_min/2" % (hid, p))
                ratios[(h["n_faults"], p)].append(e44["a2"]["ratio_right"])
                gaps.append((min(e44["gap_s"], e44["gap_sp"]) / max(e44["delta_s"], e44["delta_sp"]), min(e44["gap_s"], e44["gap_sp"]), hid, p))
                if p == "0.006":
                    ev[(h["n_faults"], e44["n_events_s"], e44["n_events_sp"])] += 1
        proofs[f]["two_both"] += int(both)
        proofs[f]["hits"] += 1
        margins[f].append(h["margin_f64"])
        if e43:
            radii.append(e43["r43"]["max_radius"])
            mor.append((e43["r43"]["min_margin_over_radius"], hid))
        if h["n_faults"] == 7 and both:
            seven.append((h["id"], h["basis"], h["positions_on_path_1"], h["source"], round(h["margin_f64"], 4)))
    say("## The two proofs (R4.3 and R4.4), recounted hit by hit")
    say("")
    say("| family | hits | two proofs at p = 0.006 | at p = 0.003 | at both |")
    say("|---|---|---|---|---|")
    for f in FAMS:
        t = proofs[f]
        say("| %s | %d | %d | %d | %d |" % (f, t["hits"], t["two_0.006"], t["two_0.003"], t["two_both"]))
    say("")
    say("R4.3: certified %s, failed %s, not decided %s of %s; library %s %s, fallback %s; largest radius of a decision logit %.3g; "
        "smallest margin over radius %.4g (%s); decisions per input %s; seconds per certificate mean %.1f."
        % (r43["certified"], r43["failed"], r43["not_decided"], r43["n_hits"], r43["backend"]["name"], r43["backend"].get("version"),
           r43["backend"]["fallback"], max(radii), min(mor)[0], min(mor)[1],
           sorted(set(e["r43"]["n_decision_voxels"] for e in r43["items"])), r43["seconds_per_certificate"]["mean"]))
    g = min(gaps)
    say("R4.4: holds %s, does not hold %s, not decided %s of %s pairs; smallest gap between the two classes %.4g (%s, p = %s), %.3g times its bound."
        % (r44["holds"], r44["does_not_hold"], r44["not_decided"], r44["n_hit_p"], g[1], g[2], g[3], g[0]))
    say("Right class of the raw syndrome over W_min, by number of faults and p: %s."
        % "; ".join("%d faults, p = %s: %.4f to %.4f (%d)" % (k[0], k[1], min(v), max(v), len(v)) for k, v in sorted(ratios.items())))
    say("W_min of the four graphs at d = 21: %s."
        % json.dumps(dict((k, [round(v["w_min"], 6), v["w_min_edges"], v["components_joining_X_and_Z_detectors"]])
                          for k, v in r44["a2"]["per_graph"].items()), sort_keys=True))
    say("Decision margins (double precision) of the hits, by family: %s."
        % "; ".join("%s: smallest %.4g, median %.4g (%d)" % (f, min(v), statistics.median(v), len(v)) for f, v in sorted(margins.items())))
    say("(faults, events of the raw syndrome, events of the residual): sets, at p = 0.006: %s."
        % ", ".join("(%d, %d, %d): %d" % (k + (v,)) for k, v in sorted(ev.items())))
    say("")
    say("## The seven-fault sets with the two proofs at both p (%d)" % len(seven))
    say("")
    for x in sorted(seven):
        say("- %s, basis %s, edges %s (from %s), margin %s" % (x[0], x[1], x[2], x[3], x[4]))
    say("")
    # ---- predictions against outcomes
    say("## Predictions against outcomes")
    say("")
    for f in FAMS:
        t = tab[f]
        n = t["n", "X"] + t["n", "Z"]
        k = t["hit_any", "X"] + t["hit_any", "Z"]
        say("- %s (predicted: %s): %d of %d fail; prediction right for %d of %d."
            % (f, PRED[f], k, n, (n - k) if PRED[f] == "does not fail" else k, n))
    say("")
    # ---- ledger
    total = led["prior_evaluations"] + led["evaluations_started"] if "prior_evaluations" in led else None
    say("## Rule 3 (Fast model)")
    say("")
    say("Ledger file: `%s`." % json.dumps(dict((k, v) for k, v in led.items() if not isinstance(v, (dict, list)) or k in ("by_use",)), sort_keys=True)[:900])
    bu = r43["ledger"]["by_use"]
    need(sum(bu.values()) == r43["ledger"]["counted_by_session_7"], "the uses do not add up to what session 7 counted")
    need(r43["ledger"]["total_counted"] == 493165 + r43["ledger"]["counted_by_session_7"], "total is not prior + session 7")
    say("By use (as R4.3 saw it at its end): %s; counted by session 7: %d; total %d; never above %d."
        % (json.dumps(bu, sort_keys=True), r43["ledger"]["counted_by_session_7"], r43["ledger"]["total_counted"], r43["ledger"]["never_above"]))
    say("")
    say("## The session's own totals")
    say("")
    for k in ("exit_code", "exit_meaning", "status", "code_hash", "minutes", "n_hits", "hits_with_the_two_proofs", "not_decided",
              "counted_after_being_made", "plan_sha256_of_the_file", "plan_sha256_pinned", "rules_sha256"):
        if k in s:
            say("- %s: %s" % (k, json.dumps(s[k], sort_keys=True)[:600]))
    need(s.get("plan_sha256_of_the_file") == s.get("plan_sha256_pinned") == res["plan_sha256"], "the plan's hashes differ")
    need(led["prior_evaluations"] + led["evaluations_started"] == r43["ledger"]["total_counted"], "the ledger file and R4.3's view of it differ")
    need(led["by_use"] == bu, "the ledger's uses differ from R4.3's view")
    need(bu.get("candidates_f64") == 148 and bu.get("rule4_reevaluation") == len(hit_list) and bu.get("r43_passes") == 2 * len(hit_list),
         "the uses are not 148 candidates, one re-evaluation and two R4.3 passes per hit")
    say("")
    say("## Consistency of this recount")
    say("")
    say("Problems found: %s." % ("none" if not problems else "; ".join(problems)))
    with open(os.path.join(out, "session7a_numbers.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("written: session7a_numbers.md (%d lines)" % len(L))
    print("problems:", "none" if not problems else problems)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
