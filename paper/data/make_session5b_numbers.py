#!/usr/bin/env python3
"""make_session5b_numbers.py -- the numbers of part B of session 5 that the paper quotes, read from the session's
own result files.  Nothing is recomputed here; the per-set records are tallied and the tallies are compared with
the session's own totals and with the files of the three certificates.

    python -I -B make_session5b_numbers.py <.../ideaA_results_small/work/session5b> <output folder>
                                           [<.../work/session4 of session 4>] [<transfer_results.json of session 3>]

Writes session5b_numbers.md and larger_distances.csv in the output folder.
"""
import collections
import csv
import json
import os
import statistics
import sys

PS = ("0.006", "0.003")
FAMILY_ORDER = ("T", "A", "D", "B")


def load(folder, *rel):
    with open(os.path.join(folder, *rel), "r", encoding="utf-8") as f:
        return json.load(f)


def key_of(basis, members):
    return (basis, tuple(sorted(int(m) for m in members)))


def main(src, out, s4_folder=None, transfer_file=None):
    s = load(src, "session5b_summary.json")
    r43 = load(src, "rule4", "r43_results.json")
    r44 = load(src, "rule4", "r44_results.json")
    L = []
    say = L.append
    problems = []

    say("# Session 5, part B: the numbers the paper quotes")
    say("")
    say("Source: `%s` (session exit code %s, status %s, %s minutes; plan SHA-256 `%s`, equal to the pin: %s)."
        % (src.replace(os.sep, "/"), s["exit_code"], s["status"], s["minutes"], s["plan_sha256"],
           s["plan_sha256"] == s["plan_sha256_pinned_in_the_code"]))
    say("Graphics card: %s. Code hash of src and vm: `%s`. Earlier runs declared: %s."
        % (s["gpu"], s["code_hash_of_src_and_vm"], s["declared_earlier_runs"]))
    say("Defects: `%s`. Incomplete: %s. Hits in all %s; on the list %s; certified failing sets %s; smallest "
        "number of faults of a certified set %s."
        % (json.dumps(s["defects"], sort_keys=True), s["incomplete"] or "none", s["hits_total"],
           s["hits_on_the_list"], s["certified_failing_sets"], s["smallest_weight_of_a_certified_set"]))
    say("")

    # ---------------------------------------------------------------- the searches
    say("## The searches (candidates and hits per distance, family, basis and number of faults)")
    say("")
    say("| d' | family | basis | budget | evaluated | 2 faults | 3 faults | 4 faults | hits (2 / 3 / 4 faults) | end |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    rows_csv = []
    totals = {}
    for dist in ("13", "17", "21"):
        d = s["per_distance"][dist]
        tot = collections.Counter()
        for fam in FAMILY_ORDER:
            for basis in ("X", "Z"):
                f = d["families"][fam][basis]
                cw = d["candidates_per_family_basis_weight"][basis][fam]
                hw = d["hits_per_family_basis_weight"][basis][fam]
                c = [int(cw.get(k, 0)) for k in ("2", "3", "4")]
                h = [int(hw.get(k, 0)) for k in ("2", "3", "4")]
                if sum(c) != f["evaluated"]:
                    problems.append("d'=%s %s %s: candidates by weight %d != evaluated %d"
                                    % (dist, fam, basis, sum(c), f["evaluated"]))
                say("| %s | %s' | %s | %s | %s | %d | %d | %d | %d / %d / %d | %s |"
                    % (dist, fam, basis, f["budget"], f["evaluated"], c[0], c[1], c[2], h[0], h[1], h[2], f["end"]))
                rows_csv.append([dist, fam + "'", basis, f["budget"], f["evaluated"], c[0], c[1], c[2],
                                 h[0], h[1], h[2]])
                tot["candidates"] += f["evaluated"]
                tot["fam_" + fam] += f["evaluated"]
                tot["w2"] += c[0]
                tot["w3"] += c[1]
                tot["w4"] += c[2]
                tot["hits"] += sum(h)
                tot["hits_" + fam] += sum(h)
        totals[dist] = tot
        if tot["candidates"] != d["candidates"] or tot["hits"] != d["hits"]:
            problems.append("d'=%s: totals %r against the summary's candidates %s, hits %s"
                            % (dist, dict(tot), d["candidates"], d["hits"]))
    say("")
    say("| d' | candidates | T' | A' | D' | B' | with 2 faults | 3 faults | 4 faults | hits | certified | certified at both p | mechanisms X / Z | search ended | cut |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for dist in ("13", "17", "21"):
        d = s["per_distance"][dist]
        t = totals[dist]
        say("| %s | %d | %d | %d | %d | %d | %d | %d | %d | %d | %s | %s | %s / %s | %s | %s |"
            % (dist, t["candidates"], t["fam_T"], t["fam_A"], t["fam_D"], t["fam_B"], t["w2"], t["w3"], t["w4"],
               t["hits"], d["certified"], d["certified_at_both_p"], d["num_mechanisms"]["X"],
               d["num_mechanisms"]["Z"], d["search_ended"], d["cut"]))
    with open(os.path.join(out, "larger_distances.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["distance", "family", "basis", "budget", "evaluated", "with_2_faults", "with_3_faults",
                    "with_4_faults", "hits_2_faults", "hits_3_faults", "hits_4_faults"])
        w.writerows(rows_csv)
    say("")
    for dist in ("13", "17", "21"):
        d = s["per_distance"][dist]
        pf = d["path_finder"]
        say("d' = %s: PyMatching alone fails on %s candidates, both fail on %s; hits beyond the list %s; "
            "candidates counted in the ledger %s; numbers as planned %s; W_min of the matching graph at p = 0.006 "
            "(X / Z) %.4f / %.4f with paths of %s / %s edges; paths kept %s / %s."
            % (dist, json.dumps(d["pymatching_alone_fails"]), json.dumps(d["both_fail"]),
               json.dumps(d["hits_beyond_the_list"]), d["candidates_counted_in_the_ledger"],
               d["numbers_as_planned"], pf["X"]["w_min"], pf["Z"]["w_min"], pf["X"]["exact_path_edges"],
               pf["Z"]["exact_path_edges"], pf["X"]["kept_paths"], pf["Z"]["kept_paths"]))
    say("")

    # ---------------------------------------------------------------- the screen and the port check
    say("## The float32 screen against the double-precision copy")
    say("")
    say("| d' | port check passed | Delta_near largest (X / Z) | Delta_all largest (X / Z) | re-evaluated in the search | screen hits | inside the margin | the 1 % sample | Delta_near largest | Delta_all largest | screened, not re-evaluated |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    for dist in ("13", "17", "21"):
        d = s["per_distance"][dist]
        pc = d["port_check"]
        sr = d["screen_report"]
        say("| %s | %s | %.3g / %.3g | %.3g / %.3g | %s | %s | %s | %s | %.3g | %.3g | %s |"
            % (dist, pc["passed"], pc["bases"]["X"]["delta_near"]["largest"], pc["bases"]["Z"]["delta_near"]["largest"],
               pc["bases"]["X"]["delta_all"]["largest"], pc["bases"]["Z"]["delta_all"]["largest"],
               d["f64_allowance"]["used_at_this_distance"], sr["total"]["screen_hit"],
               sr["total"]["screen_decision_inside_the_margin"], sr["total"]["sample_1_percent"],
               sr["delta_near"]["largest"], sr["delta_all"]["largest"], sr["screened_not_reevaluated"]["total"]))
        if sr["total"]["reevaluated"] != d["f64_allowance"]["used_at_this_distance"]:
            problems.append("d'=%s: re-evaluated %s against the allowance used %s"
                            % (dist, sr["total"]["reevaluated"], d["f64_allowance"]["used_at_this_distance"]))
    say("")
    say("Totals of the screen reports: `%s`."
        % (json.dumps({dist: s["per_distance"][dist]["screen_report"]["total"] for dist in ("13", "17", "21")},
                      sort_keys=True),))
    say("Zero syndrome (stop rule 2), decisions switched on by my copy / by the port, per distance and basis: %s."
        % (json.dumps({dist: {b: [s["per_distance"][dist]["zero_syndrome"][b]["my_copy_f64"]["n_decisions_on"],
                                  s["per_distance"][dist]["zero_syndrome"][b]["port"]["n_decisions_on"]]
                              for b in ("X", "Z")} for dist in ("13", "17", "21")}, sort_keys=True),))
    say("Checks after each search (fault injection of D' placements; two paths to the detection events): %s."
        % (json.dumps({dist: {b: {k: [v["checked"], v["passed"]]
                                  for k, v in s["per_distance"][dist]["checks"][b].items()}
                              for b in ("X", "Z")} for dist in ("13", "17", "21")}, sort_keys=True),))
    say("")

    # ---------------------------------------------------------------- the hits of d' = 13, tallied one by one
    d13 = s["per_distance"]["13"]
    hits = d13["hits_of_the_list"]
    say("## The %d hits at d' = 13, tallied from their own records" % (len(hits),))
    say("")
    r43_by_id = {e["id"]: e for e in r43["items"]}
    r44_items = r44["items"]
    conf = load(src, "nvidia_d13", "confirm_nvidia", "confirm_summary.json")
    conf_by_key = {}
    for basis, lst in conf["hits"].items():
        for e in lst:
            conf_by_key[key_of(basis, e["members"])] = e
    tab = collections.OrderedDict()
    steps = collections.Counter()
    ratios = {p: [] for p in PS}
    ratios_whole = {p: [] for p in PS}
    verd = collections.Counter()
    verd_whole = collections.Counter()
    shape = collections.Counter()
    margins = []
    radii = []
    mor = []
    seen = collections.Counter()
    for h in hits:
        k = (h["family"], h["basis"])
        t = tab.setdefault(k, collections.Counter())
        t["n"] += 1
        at = set(h["certified_at"])
        t["certified"] += int(bool(at))
        t["at_0.006"] += int("0.006" in at)
        t["at_0.003"] += int("0.003" in at)
        t["both"] += int(at == set(PS))
        t["faults_%d" % h["n_faults"]] += 1
        seen[key_of(h["basis"], h["members"])] += 1
        margins.append((h["margin_f64"], h["id"]))
        radii.append(h["r43_max_radius"])
        mor.append((h["r43_min_margin_over_radius"], h["id"]))
        shape[(h["symptom_weight"], h["residual_weight"])] += 1
        e43 = r43_by_id.get(h["id"])
        if e43 is None or bool(e43["r43"]["holds"]) != bool(h["r43_holds"]) or list(e43["members"]) != list(h["members"]):
            problems.append("%s: the R4.3 file does not agree with the hit's record" % (h["id"],))
        e44 = r44_items.get(h["id"])
        ck = conf_by_key.get(key_of(h["basis"], h["members"]))
        for p in PS:
            pp = h["per_p"][p]
            st = pp["steps"]
            steps[(p, "hit", st["hit"])] += 1
            steps[(p, "R4.2", st["R4.2"])] += 1
            steps[(p, "R4.3", st["R4.3"])] += 1
            steps[(p, "R4.4", st["R4.4"])] += 1
            steps[(p, "verdict", pp["verdict"])] += 1
            cert = bool(st["hit"] and st["R4.2"] and st["R4.3"] and st["R4.4"])
            if cert != (p in at):
                problems.append("%s p=%s: the steps say %s, certified_at says %s" % (h["id"], p, cert, p in at))
            if e44 is None or bool(e44[p]["holds"]) != bool(st["R4.4"]):
                problems.append("%s p=%s: the R4.4 file does not agree with the hit's record" % (h["id"], p))
            if ck is None or bool(ck["per_p"][p]["confirmed_as_shipped"]) != bool(st["R4.2"]):
                problems.append("%s p=%s: NVIDIA's comparison does not agree with the hit's record" % (h["id"], p))
            a2 = pp["a2"]
            if p in at:
                ratios[p].append((a2["ratio_right"], h["id"]))
                ratios_whole[p].append(a2["whole"]["ratio_right"])
                verd[(p, a2["verdict"])] += 1
                verd_whole[(p, a2["whole"]["verdict_right"])] += 1
            verd[(p, "every decided pair: " + str(a2["verdict"]))] += 1
    say("| family | basis | hits | certified at some p | at p = 0.006 | at p = 0.003 | at both | number of faults |")
    say("|---|---|---|---|---|---|---|---|")
    grand = collections.Counter()
    for (fam, basis), t in tab.items():
        say("| %s' | %s | %d | %d | %d | %d | %d | %s |"
            % (fam, basis, t["n"], t["certified"], t["at_0.006"], t["at_0.003"], t["both"],
               ", ".join("%s: %d" % (k[7:], v) for k, v in sorted(t.items()) if k.startswith("faults_"))))
        for k, v in t.items():
            grand[k] += v
        grand["fam_" + fam] += t["certified"]
    say("| all | X, Z | %d | %d | %d | %d | %d | %s |"
        % (grand["n"], grand["certified"], grand["at_0.006"], grand["at_0.003"], grand["both"],
           ", ".join("%s: %d" % (k[7:], v) for k, v in sorted(grand.items()) if k.startswith("faults_"))))
    say("")
    if grand["certified"] != d13["certified"] or grand["both"] != d13["certified_at_both_p"]:
        problems.append("tally %r against the summary's certified %s, at both p %s"
                        % (dict(grand), d13["certified"], d13["certified_at_both_p"]))
    say("Certified by family (tally): %s; the summary says `%s`."
        % (json.dumps({f + "'": grand["fam_" + f] for f in FAMILY_ORDER}, sort_keys=True),
           json.dumps(d13["certified_by_family_and_weight"], sort_keys=True)))
    say("Distinct sets (basis, members): %d of %d records; sets appearing more than once: %d."
        % (len(seen), len(hits), sum(1 for v in seen.values() if v > 1)))
    say("Steps per p (tally of the records): %s."
        % ("; ".join("p=%s %s %s: %d" % (k[0], k[1], k[2], v) for k, v in sorted(steps.items(), key=str)),))
    say("Files of the certificates: R4.3 certified %s, failed %s, not decided %s (of %s); R4.4 holds %s, does not "
        "hold %s, not decided %s (of %s pairs; at most %s events); NVIDIA's comparison: examined %s, confirmed as "
        "shipped at some p %s, hard-check failures %s, errors %s."
        % (r43["certified"], r43["failed"], r43["not_decided"], r43["n_hits"], r44["holds"], r44["does_not_hold"],
           r44["not_decided"], r44["n_hit_p"], r44["max_events"], conf["hits_examined"],
           conf["hits_confirmed_as_shipped"], len(conf["hard"]), len(conf["errors"])))
    say("NVIDIA's code: commit `%s`; compiled mode confirmed %s; deployed tier %s; flags of the comparison: %s."
        % (d13["nvidia_manifest"]["nvidia_commit"], d13["nvidia_manifest"]["compiled_mode_confirmed"],
           d13["nvidia_manifest"]["deployed_tier"], json.dumps(conf["flags"])))
    for name, case in sorted(conf["cases"].items()):
        say("  - %s: %s"
            % (name, "; ".join("%s: differing decisions %s (inside the margin %s, outside %s), pipeline failures %s"
                               % (rn, rv.get("decisions_differing_from_my_f64"), rv.get("of_which_inside_the_margin"),
                                  rv.get("of_which_outside_the_margin"), rv.get("pipeline_failures"))
                               for rn, rv in sorted(case["runs"].items()))))
    say("")
    say("The pairs (set, p) on which a step fails (all at p = 0.003; the set is certified at p = 0.006 only):")
    say("")
    n_dis = 0
    for h in hits:
        for p in PS:
            pp = h["per_p"][p]
            if pp["verdict"] != "certified":
                n_dis += 1
                e44 = r44_items[h["id"]][p]
                say("- %s (family %s', pattern %s), p = %s: steps %s; residual: right class %.4f, wrong class %.4f "
                    "(R4.4 holds: %s)"
                    % (h["id"], h["family"], h.get("case"), p, json.dumps(pp["steps"], sort_keys=True),
                       e44["W_sp_right"], e44["W_sp_wrong"], e44["holds"]))
    say("")
    say("Pairs not certified: %d (the summary lists %d disagreements between the certificates)."
        % (n_dis, len(d13["certificates_disagree"])))
    say("")
    say("Events of the raw syndrome and of the residual syndrome (events of s, events of s'): %s."
        % (", ".join("(%d, %d): %d sets" % (k[0], k[1], v) for k, v in sorted(shape.items())),))
    say("Smallest decision margin of a hit in double precision: %.6g (%s); the margin of rule 1b is %.10g. Hits "
        "with a margin below it: %d."
        % (min(margins)[0], min(margins)[1], conf["margin"], sum(1 for m in margins if m[0] < conf["margin"])))
    say("R4.3: largest radius of a decision logit %.3g; smallest margin over radius %.6g (%s); library %s %s, "
        "exact rounding %s, fallback %s."
        % (max(radii), min(mor)[0], min(mor)[1], r43["backend"]["name"], r43["backend"]["version"],
           r43["backend"]["exact_rounding"], r43["backend"]["fallback"]))
    say("")

    # ---------------------------------------------------------------- the matcher's guarantee
    say("## The matcher's guarantee on the certified pairs (right class, part of the graph that carries the observable)")
    say("")
    say("| p | certified pairs | below | ratio W/W_min: min | median | max | whole weight: below | max ratio |")
    say("|---|---|---|---|---|---|---|---|")
    for p in PS:
        r = sorted(x[0] for x in ratios[p])
        say("| %s | %d | %d | %.4f | %.4f | %.4f | %d | %.4f |"
            % (p, len(r), verd[(p, "below")], r[0], statistics.median(r), r[-1], verd_whole[(p, "below")],
               max(ratios_whole[p])))
    say("")
    say("All verdicts on the certified pairs: %s. On every decided pair (368): %s. The session's own counts: `%s`."
        % (json.dumps({"p=%s %s" % k: v for k, v in verd.items() if not k[1].startswith("every")}, sort_keys=True),
           json.dumps({"p=%s %s" % (k[0], k[1][20:]): v for k, v in verd.items() if k[1].startswith("every")},
                      sort_keys=True),
           json.dumps(d13["a2"], sort_keys=True)))
    say("W_min of the four graphs at d = 13 (R4.4's step): %s."
        % (json.dumps({k: [round(v["w_min"], 6), v["w_min_edges"], v["components_joining_X_and_Z_detectors"]]
                       for k, v in r44["a2"]["per_graph"].items()}, sort_keys=True),))
    say("")

    # ---------------------------------------------------------------- family D'
    say("## Family D' at d' = 13: which patterns of d = 9 fail when placed elsewhere")
    say("")
    for basis in ("X", "Z"):
        pat = collections.Counter(h["case"] for h in hits if h["family"] == "D" and h["basis"] == basis)
        say("Basis %s: %d hits from %d distinct patterns of the %s placed: %s."
            % (basis, sum(pat.values()), len(pat), d13["families"]["D"][basis]["stats"]["depth"]["patterns"],
               ", ".join("%s: %d" % kv for kv in pat.most_common())))
        pin, free = ("a", "b") if basis == "X" else ("b", "a")
        for case, n in pat.most_common():
            pl = [h["placement"] for h in hits if h["family"] == "D" and h["basis"] == basis and h["case"] == case]
            if n >= 5:
                say("  - %s (%d failing placements): %s in %s; %s in %s; dt in %s"
                    % (case, n, pin, sorted(set(p[pin] for p in pl)), free, sorted(set(p[free] for p in pl)),
                       sorted(set(p["dt"] for p in pl))))
    say("")
    say("Hits and candidates of D' by distance from the nearest boundary (circuit.py's coordinates, one data-qubit "
        "step = 2), all three distances:")
    say("")
    say("| d' | basis | distance from the boundary: candidates | hits |")
    say("|---|---|---|---|")
    for dist in ("13", "17", "21"):
        bd = s["per_distance"][dist]["d_by_distance_from_the_nearest_boundary"]
        for basis in ("X", "Z"):
            c = bd[basis]["candidates"]
            h = bd[basis]["hits"]
            say("| %s | %s | %s | %s |"
                % (dist, basis, ", ".join("%s: %s" % (k, c[k]) for k in sorted(c, key=int)),
                   ", ".join("%s: %s" % (k, h[k]) for k in sorted(h, key=int)) or "none"))
    say("")
    say("| d' | basis | candidates at a distance of at most 5 | hits there | candidates farther | hits there |")
    say("|---|---|---|---|---|---|")
    for dist in ("13", "17", "21"):
        bd = s["per_distance"][dist]["d_by_distance_from_the_nearest_boundary"]
        for basis in ("X", "Z"):
            c = bd[basis]["candidates"]
            h = bd[basis]["hits"]
            say("| %s | %s | %d | %d | %d | %d |"
                % (dist, basis, sum(v for k, v in c.items() if int(k) <= 5), sum(v for k, v in h.items() if int(k) <= 5),
                   sum(v for k, v in c.items() if int(k) > 5), sum(v for k, v in h.items() if int(k) > 5)))
    say("")
    say("Hits of D' by time shift at d' = 13: X %s; Z %s."
        % (json.dumps(d13["d_by_time_shift"]["X"]["hits"], sort_keys=True),
           json.dumps(d13["d_by_time_shift"]["Z"]["hits"], sort_keys=True)))
    say("Fraction of D' candidates with four faults that are hits, over completed batches: %s."
        % (json.dumps({dist: {b: s["per_distance"][dist]["hit_fraction_by_weight_over_completed_batches"]["D"][b]["4"]
                              for b in ("X", "Z")} for dist in ("13", "17", "21")}, sort_keys=True),))
    say("Depth of the round-robin over the patterns (placements given per pattern), X / Z: %s."
        % (json.dumps({dist: {b: s["per_distance"][dist]["families"]["D"][b]["stats"].get("depth")
                              for b in ("X", "Z")} for dist in ("13", "17", "21")}, sort_keys=True)[:1500],))
    say("")

    # ---------------------------------------------------------------- earlier sessions
    say("## Against the sets of the earlier sessions")
    say("")
    mine = {key_of(h["basis"], h["members"]): h for h in hits}
    if transfer_file:
        t = load(os.path.dirname(transfer_file), os.path.basename(transfer_file))
        old = {}
        for case in t["cases"]:
            ev = case["images"].get("d13", {}).get("evaluation", {}).get("fast")
            if ev and ev.get("hit_at_some_p"):
                old[key_of(case["basis"], ev["members"])] = case["id"]
        both = [(mine[k]["id"], old[k]) for k in old if k in mine]
        say("Session 3 (Fast model, d = 13, images of the corner rule): %d hit(s); of them among the %d sets of "
            "this session: %s." % (len(old), len(mine), both))
    if s4_folder:
        s4 = load(s4_folder, "session4_summary.json")
        h4 = {key_of(x["basis"], x["members"]): x for x in s4["hits"]}
        common = [k for k in mine if k in h4]
        cert4 = [k for k in common if h4[k].get("demonstrated_at_some_p")]
        cert_both = [k for k in cert4 if mine[k]["certified"]]
        say("Session 4 (Accurate model, d = 13): %d hits, %d certified. Sets of this session (Fast model) that are "
            "also hits of the Accurate model: %d; also certified for the Accurate model: %d; certified for both "
            "models: %d (by family of this session: %s)."
            % (len(h4), sum(1 for x in s4["hits"] if x.get("demonstrated_at_some_p")), len(common), len(cert4),
               len(cert_both), dict(collections.Counter(mine[k]["family"] + "'" for k in cert_both))))
        say("(The comparison is by basis and mechanism indices of the same undecomposed model at d = 13; the set "
            "of session 3 above has the same indices in both sessions.)")
    say("")

    # ---------------------------------------------------------------- the ledger
    say("## Rule 3 (Fast model)")
    say("")
    led = s["ledger"]
    say("Prior %s + started in this run %s = %s of %s; left %s."
        % (led["prior_evaluations"], led["evaluations_started"], led["prior_evaluations"] + led["evaluations_started"],
           led["cap"], led["cap"] - led["prior_evaluations"] - led["evaluations_started"]))
    say("Planned for part B %s; counted in this run %s; beyond the plan %s."
        % (s["ledger_table"]["planned_part_b"], s["ledger_table"]["counted_this_run"],
           s["ledger_table"]["beyond_the_plan"]))
    say("Counted apart: `%s`." % (json.dumps(s["passes_counted_apart"], sort_keys=True),))
    say("")
    say("## What the plan lets the result say (section 5, evaluated by the session)")
    say("")
    for dist in ("13", "17", "21"):
        for r in s["readings"]["per_distance"][dist]:
            if isinstance(r, dict) and r.get("applies", True):
                say("- d' = %s: %s" % (dist, r.get("text")))
            elif isinstance(r, str):
                say("- d' = %s: %s" % (dist, r))
    for r in s["readings"]["across"]:
        if r.get("applies", True):
            say("- %s" % (r["text"],))
    for r in s["readings"]["always"]:
        say("- %s" % (r,))
    say("")
    say("## Consistency of this extraction")
    say("")
    say("Problems found: %s." % ("none" if not problems else "; ".join(problems)))
    with open(os.path.join(out, "session5b_numbers.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("written: session5b_numbers.md (%d lines), larger_distances.csv (%d rows)" % (len(L), len(rows_csv)))
    print("problems:", "none" if not problems else problems)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None,
         sys.argv[4] if len(sys.argv) > 4 else None)
