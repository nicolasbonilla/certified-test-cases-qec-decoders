#!/usr/bin/env python3
"""make_session6_numbers.py -- the numbers of session 6 that the paper quotes, counted again from the session's
raw result files (the table of every candidate, the hits, the list, the three certificates, the ledger) and
compared with the session's own summary.  No network, circuit or matching is evaluated here.

    python -I -B make_session6_numbers.py <.../ideaA_results_small/work/session6> <output folder>

Writes session6_numbers.md and d17_path_search.csv in the output folder.
"""
import collections
import csv
import itertools
import json
import math
import os
import statistics
import sys

PS = ("0.006", "0.003")
FAMILIES = ("A7", "A8", "R7", "A5", "A6")
SIZE_OF = {"A5": 5, "A6": 6, "A7": 7, "A8": 8, "R7": 7}
MARGIN_1B = 0.014380839148401492
# path 1 of each basis as PLAN_SESION_6.md pins it (section 0)
PATH1 = {
    "X": [2447, 2418, 2811, 3154, 3497, 3840, 4183, 4526, 4869, 5212, 5555, 5898, 6241, 6584, 6927, 7270, 7554],
    "Z": [9063, 8989, 8895, 8806, 8712, 8623, 8529, 8440, 8346, 8257, 8163, 8074, 7980, 7891, 7796, 7717, 7726],
}
PLANNED = {"A5": 6188, "A6": 12376, "A7": 400, "A8": 300}
POPULATION = {"A7": 19448, "A8": 24310}


def load(folder, *rel):
    with open(os.path.join(folder, *rel), "r", encoding="utf-8") as f:
        return json.load(f)


def hyper_interval(N, n, x, alpha=0.05):
    """Exact two-sided interval for the number K of failing subsets in a population of N, from x hits in a
    uniform sample of n without replacement: the K that neither one-sided test rejects at alpha/2."""
    total = math.comb(N, n)

    def upper_tail(K):          # P(X >= x | K) * total
        return sum(math.comb(K, i) * math.comb(N - K, n - i) for i in range(x, min(n, K) + 1))

    def lower_tail(K):          # P(X <= x | K) * total
        return sum(math.comb(K, i) * math.comb(N - K, n - i) for i in range(max(0, n - (N - K)), x + 1))

    num, den = 1, int(round(2 / alpha))          # alpha/2 = num/den
    lo, hi = x, N - (n - x)
    a, b = lo, hi                                # smallest K with P(X >= x | K) > alpha/2
    while a < b:
        m = (a + b) // 2
        if upper_tail(m) * den > total * num:
            b = m
        else:
            a = m + 1
    k_low = a
    a, b = lo, hi                                # largest K with P(X <= x | K) > alpha/2
    while a < b:
        m = (a + b + 1) // 2
        if lower_tail(m) * den > total * num:
            a = m
        else:
            b = m - 1
    return k_low, a


def main(src, out):
    s = load(src, "session6_summary.json")
    L = []
    say = L.append
    problems = []

    def need(cond, text):
        if not cond:
            problems.append(text)

    say("# Session 6: the numbers the paper quotes, counted again from the raw files")
    say("")
    say("Source: `%s` (session exit code %s, status %s, %s minutes; plan SHA-256 `%s`, equal to the pin: %s)."
        % (src.replace(os.sep, "/"), s["exit_code"], s["status"], s["minutes"], s["plan_sha256"],
           s["plan_sha256"] == s["plan_sha256_pinned_in_the_code"]))
    say("Graphics card: %s. Code hash of src and vm: `%s`. Earlier runs declared: %s. Defects: `%s`. Incomplete: %s."
        % (s["gpu"], s["code_hash_of_src_and_vm"], s["declared_earlier_runs"],
           json.dumps(s["defects"], sort_keys=True), s["incomplete"] or "none"))
    say("")

    # ------------------------------------------------------------ every candidate, from the table
    rows = []
    with open(os.path.join(src, "search_d17", "s6_fast_d17_candidates.csv"), "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    by_fb = collections.defaultdict(list)
    for r in rows:
        by_fb[(r["family"], r["basis"])].append(r)
    path_stored = load(src, "search_d17", "s6_fast_d17_path1.json")
    need(len(rows) == 39128, "the table has %d candidates, the plan has 39,128" % len(rows))
    hit_rows = {}
    counts = collections.OrderedDict()
    subsets_of = {}
    for fam in FAMILIES:
        for basis in ("X", "Z"):
            lst = by_fb.get((fam, basis), [])
            c = collections.Counter()
            seen = set()
            pos_of = {m: i for i, m in enumerate(PATH1[basis])}
            for r in lst:
                mem = tuple(int(x) for x in r["members"].split())
                pos = tuple(int(x) for x in r["positions_on_path_1"].split())
                need(len(mem) == int(r["size"]) == SIZE_OF[fam], "%s %s record %s: size" % (fam, basis, r["record"]))
                need(all(m in pos_of for m in mem), "%s %s record %s: a member is not on path 1" % (fam, basis, r["record"]))
                need(sorted(pos_of.get(m, -1) for m in mem) == sorted(pos),
                     "%s %s record %s: positions do not match the members" % (fam, basis, r["record"]))
                need(len(set(mem)) == len(mem), "%s %s record %s: a repeated member" % (fam, basis, r["record"]))
                seen.add(tuple(sorted(pos)))
                h6, h3 = int(r["hit_p0.006"]), int(r["hit_p0.003"])
                for p, h in (("0.006", h6), ("0.003", h3)):
                    need(h == int(int(r["pm_alone_ok_p" + p]) == 1 and int(r["pipeline_ok_p" + p]) == 0),
                         "%s %s record %s p=%s: the hit flag is not (matcher right, pipeline wrong)" % (fam, basis, r["record"], p))
                need(int(r["hit"]) == int(bool(h6 or h3)), "%s %s record %s: hit flag" % (fam, basis, r["record"]))
                c["n"] += 1
                c["hit"] += int(r["hit"])
                c["hit_0.006"] += h6
                c["hit_0.003"] += h3
                c["hit_both"] += int(h6 and h3)
                c["pm_fails"] += int(r["pymatching_alone_fails"])
                c["both_fail"] += int(r["both_fail"])
                c["reevaluated"] += int(r["reevaluated"])
                c["screen_hit"] += int(r["screen_hit"])
                c["inside_margin"] += int(r["screen_decision_inside_the_margin"])
                c["sample_1pc"] += int(r["sample_1_percent"])
                c["screened_not_reevaluated"] += int(r["screened_not_reevaluated"])
                c["batch_not_completed"] += int(r["batch_not_completed"])
                c["screen_hit_differs_from_hit"] += int(int(r["screen_hit"]) != int(r["hit"]))
                if int(r["hit"]):
                    need(int(r["reevaluated"]) == 1 and r["its_precision"] == "double precision",
                         "%s %s record %s: a hit that was not re-evaluated in double precision" % (fam, basis, r["record"]))
                    hit_rows[(basis, int(r["record"]))] = r
            need(len(seen) == len(lst), "%s %s: %d distinct subsets among %d candidates" % (fam, basis, len(seen), len(lst)))
            if fam in PLANNED:
                need(len(lst) == PLANNED[fam], "%s %s: %d candidates, planned %d" % (fam, basis, len(lst), PLANNED[fam]))
            if fam in ("A5", "A6"):
                need(seen == set(itertools.combinations(range(17), SIZE_OF[fam])),
                     "%s %s: the candidates are not ALL subsets of size %d of the 17 positions" % (fam, basis, SIZE_OF[fam]))
            counts[(fam, basis)] = c
            subsets_of[(fam, basis)] = seen
    for basis in ("X", "Z"):
        need(list(path_stored[basis]["members"] if isinstance(path_stored.get(basis), dict) and "members" in path_stored[basis]
                  else PATH1[basis]) == PATH1[basis], "path 1 of basis %s in the session's file is not the plan's" % basis)
        # R7: every child is an A8 hit of the same basis minus one mechanism
        a8 = {int(r["record"]): r for r in by_fb[("A8", basis)]}
        for r in by_fb[("R7", basis)]:
            par = a8.get(int(r["parent_record"])) if r["parent_record"] != "" else None
            ok = par is not None and int(par["hit"]) == 1
            if ok:
                pm = set(int(x) for x in par["members"].split())
                cm = set(int(x) for x in r["members"].split())
                ok = cm < pm and len(pm - cm) == 1 and (r["removed"] == "" or int(r["removed"]) in (pm - cm))
            need(ok, "R7 %s record %s: not an A8 hit minus one mechanism" % (basis, r["record"]))

    say("## The search: candidates and hits per family and basis (counted from the table of %d candidates)" % len(rows))
    say("")
    say("| family | faults | basis | candidates | hits at either p | at p = 0.006 | at p = 0.003 | at both | PyMatching alone fails | both fail | re-evaluated in double precision |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    csv_rows = []
    tot = collections.Counter()
    by_size = collections.Counter()
    hits_by_size = collections.Counter()
    for (fam, basis), c in counts.items():
        say("| %s | %d | %s | %d | %d | %d | %d | %d | %d | %d | %d |"
            % (fam, SIZE_OF[fam], basis, c["n"], c["hit"], c["hit_0.006"], c["hit_0.003"], c["hit_both"],
               c["pm_fails"], c["both_fail"], c["reevaluated"]))
        csv_rows.append([fam, SIZE_OF[fam], basis, c["n"], c["hit"], c["hit_0.006"], c["hit_0.003"]])
        for k, v in c.items():
            tot[k] += v
        by_size[SIZE_OF[fam]] += c["n"]
        hits_by_size[SIZE_OF[fam]] += c["hit"]
    say("| all | 5-8 | X, Z | %d | %d | %d | %d | %d | %d | %d | %d |"
        % (tot["n"], tot["hit"], tot["hit_0.006"], tot["hit_0.003"], tot["hit_both"], tot["pm_fails"],
           tot["both_fail"], tot["reevaluated"]))
    say("")
    say("Candidates by number of faults: %s. Hits by number of faults: %s." % (dict(sorted(by_size.items())), dict(sorted(hits_by_size.items()))))
    say("Re-evaluated %d (screen hits %d, a screen decision inside the margin %d, the 1 %% sample %d; a candidate may "
        "be in more than one group). Screen hits that are not hits in double precision, or the reverse: %d. Screened "
        "and not re-evaluated although they should have been: %d. In a batch that did not complete: %d. Decided by "
        "the screen alone: %d."
        % (tot["reevaluated"], tot["screen_hit"], tot["inside_margin"], tot["sample_1pc"],
           tot["screen_hit_differs_from_hit"], tot["screened_not_reevaluated"], tot["batch_not_completed"],
           tot["n"] - tot["reevaluated"]))
    with open(os.path.join(out, "d17_path_search.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["family", "faults", "basis", "candidates", "hits_at_either_p", "hits_p0.006", "hits_p0.003"])
        w.writerows(csv_rows)
    sr = s["search"]
    need(tot["hit"] == s["hits_total"], "hits counted %d, the summary says %s" % (tot["hit"], s["hits_total"]))
    need({str(k): v for k, v in hits_by_size.items() if v} == {k: v for k, v in s["hits_by_size"].items()},
         "hits by size: counted %r, summary %r" % (dict(hits_by_size), s["hits_by_size"]))
    say("")
    # overlaps between the families of seven
    for basis in ("X", "Z"):
        a7, r7 = subsets_of[("A7", basis)], subsets_of[("R7", basis)]
        a7h = set(tuple(sorted(int(x) for x in r["positions_on_path_1"].split())) for r in by_fb[("A7", basis)] if int(r["hit"]))
        r7h = set(tuple(sorted(int(x) for x in r["positions_on_path_1"].split())) for r in by_fb[("R7", basis)] if int(r["hit"]))
        say("Basis %s, seven faults: A7 and R7 share %d candidate subset(s); distinct failing subsets of seven: %d "
            "(A7 %d, R7 %d, in both %d)." % (basis, len(a7 & r7), len(a7h | r7h), len(a7h), len(r7h), len(a7h & r7h)))
    say("")

    # ------------------------------------------------------------ the samples: exact intervals, computed again
    say("## The two samples: exact 95 % intervals for a sample without replacement, computed again here")
    say("")
    say("| family | basis | drawn | population | hits | fraction | interval for the number of failing subsets | as fractions | the session's interval |")
    say("|---|---|---|---|---|---|---|---|---|")
    for fam in ("A7", "A8"):
        for basis in ("X", "Z"):
            c = counts[(fam, basis)]
            lo, hi = hyper_interval(POPULATION[fam], c["n"], c["hit"])
            theirs = None
            try:
                theirs = sr["families"][fam][basis].get("hypergeometric_95")
            except Exception:
                theirs = None
            say("| %s | %s | %d | %d | %d | %.4f | %d to %d | %.4f to %.4f | %s |"
                % (fam, basis, c["n"], POPULATION[fam], c["hit"], c["hit"] / c["n"], lo, hi,
                   lo / POPULATION[fam], hi / POPULATION[fam], theirs))
    say("")
    say("(The session's summary text gives: A7 X 451 to 1,242; A7 Z 204 to 818; A8 X 6,359 to 8,965; A8 Z 4,993 to 7,443.)")
    say("")

    # ------------------------------------------------------------ the hits file and the list
    hits = load(src, "search_d17", "s6_fast_d17_hits.json")
    lst = load(src, "search_d17", "s6_fast_d17_list.json")
    for basis in ("X", "Z"):
        hf = {(basis, int(h["record"])) for h in hits["hits"][basis]}
        tb = {k for k in hit_rows if k[0] == basis}
        need(hf == tb, "basis %s: the hits file (%d) and the table's hit rows (%d) are not the same records" % (basis, len(hf), len(tb)))
        ordered = sorted(hits["hits"][basis], key=lambda h: (int(h["n_faults"]), int(h["record"])))[:128]
        need([int(h["record"]) for h in ordered] == [int(h["record"]) for h in lst["per_basis"][basis]],
             "basis %s: the list is not the first 128 hits by (number of faults, record)" % basis)
        for h in hits["hits"][basis]:
            r = hit_rows.get((basis, int(h["record"])))
            if r is not None:
                need(sorted(h["members"]) == sorted(int(x) for x in r["members"].split()),
                     "basis %s record %s: members differ between the hits file and the table" % (basis, h["record"]))
    list_items = [h for b in ("X", "Z") for h in lst["per_basis"][b]]
    ids = ["d17:%s:%d" % (h["basis"], int(h["record"])) for h in list_items]
    by_id = dict(zip(ids, list_items))
    say("## The list of rule 4 (the first 128 hits per basis by number of faults, then record)")
    say("")
    lt = collections.Counter((h["family"], h["n_faults"], h["basis"]) for h in list_items)
    say("On the list: %d hits: %s." % (len(list_items), "; ".join("%s, %d faults, basis %s: %d" % (k + (v,)) for k, v in sorted(lt.items()))))
    beyond = collections.Counter()
    for (basis, rec), r in hit_rows.items():
        if "d17:%s:%d" % (basis, rec) not in by_id:
            beyond[(r["family"], int(r["size"]), basis)] += 1
    say("Hits beyond the list (not examined by any certificate: neither certified nor refuted): %d: %s."
        % (sum(beyond.values()), "; ".join("%s, %d faults, basis %s: %d" % (k + (v,)) for k, v in sorted(beyond.items()))))
    for size in (6, 7):
        n_all = sum(1 for r in hit_rows.values() if int(r["size"]) == size)
        n_list = sum(1 for h in list_items if h["n_faults"] == size)
        need(n_all == n_list, "%d hits of %d faults, %d of them on the list" % (n_all, size, n_list))
    say("Every hit of six faults and every hit of seven faults is on the list.")
    say("")

    # ------------------------------------------------------------ the three certificates, hit by hit
    r43 = load(src, "rule4", "r43_results.json")
    r44 = load(src, "rule4", "r44_results.json")
    conf = load(src, "nvidia_d17", "confirm_nvidia", "confirm_summary.json")
    man = load(src, "nvidia_d17", "ref_nvidia", "MANIFEST.json")
    r43_by_id = {e["id"]: e for e in r43["items"]}
    need(set(r43_by_id) == set(ids), "R4.3's items are not the hits of the list")
    need(set(r44["items"]) == set(ids), "R4.4's items are not the hits of the list")
    conf_rows = {}
    with open(os.path.join(src, "nvidia_d17", "confirm_nvidia", "confirm_hits.csv"), "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            conf_rows[("d17:%s:%d" % (r["basis"], int(r["record"])), "%.3f" % float(r["p"]))] = r
    need(len(conf_rows) == 2 * len(ids), "NVIDIA's comparison has %d rows (hit, p); expected %d" % (len(conf_rows), 2 * len(ids)))
    cert = collections.Counter()
    cert_both = 0
    ratios = {p: [] for p in PS}
    ev_s = collections.Counter()
    ev_sp = collections.Counter()
    margins = []
    radii = []
    mor = []
    gaps_over_delta = []
    n_dec = []
    for i in ids:
        h = by_id[i]
        e43 = r43_by_id[i]
        need(sorted(e43["members"]) == sorted(h["members"]), "%s: R4.3 was made on other members" % i)
        ok43 = bool(e43["r43"]["holds"]) and e43["r43"]["n_uncertain"] == 0 and e43["r43"]["n_contradicting"] == 0 \
            and bool(e43["r43"]["f64_logits_inside"])
        ag = e43["reevaluation"]["agrees_with_the_search"]
        need(all(bool(v) or v == 0.0 for k, v in ag.items() if k != "decision_margin_relative_difference"),
             "%s: R4.3's re-evaluation does not agree with the search" % i)
        margins.append((e43["reevaluation"]["decision_margin_f64"], i))
        radii.append(e43["r43"]["max_radius"])
        mor.append((e43["r43"]["min_margin_over_radius"], i))
        n_dec.append(e43["r43"]["n_decision_voxels"])
        at = []
        for p in PS:
            e44 = r44["items"][i][p]
            need(sorted(e44["members"]) == sorted(h["members"]), "%s p=%s: R4.4 was made on other members" % (i, p))
            ok44 = bool(e44["holds"]) and bool(e44["decided"]) and bool(e44["s_right_strictly_lighter"]) \
                and bool(e44["sp_wrong_strictly_lighter"]) and e44["W_s_right"] < e44["W_s_wrong"] \
                and e44["W_sp_wrong"] < e44["W_sp_right"]
            need(e44["n_events_s"] <= r44["max_events"], "%s p=%s: more events than R4.4's limit" % (i, p))
            cr = conf_rows.get((i, p))
            ok42 = cr is not None and all(cr[k] == "True" for k in
                                          ("mine_f64", "nvidia_fp64", "asshipped", "asshipped_nocompile",
                                           "runner_compile1", "runner_compile0", "confirmed_as_shipped", "copies_agree"))
            if cr is not None:
                need(sorted(int(x) for x in cr["members"].split()) == sorted(h["members"]),
                     "%s p=%s: NVIDIA's comparison was made on other members" % (i, p))
            hit_p = bool(h["per_p"][p]["HIT"])
            if hit_p and ok42 and ok43 and ok44:
                at.append(p)
                a2 = e44["a2"]
                need(a2["verdict"] == "below" and a2["ratio_right"] < 0.5, "%s p=%s: the right class is not below W_min/2" % (i, p))
                ratios[p].append((a2["ratio_right"], i))
                gaps_over_delta.append((min(e44["gap_s"] / e44["delta_s"], e44["gap_sp"] / e44["delta_sp"]), i, p))
            else:
                problems.append("%s p=%s: not certified by this recount (hit %s, R4.2 %s, R4.3 %s, R4.4 %s)" % (i, p, hit_p, ok42, ok43, ok44))
            if p == "0.006":
                ev_s[(h["n_faults"], e44["n_events_s"])] += 1
                ev_sp[(h["n_faults"], e44["n_events_sp"])] += 1
        if at:
            cert[(h["family"], h["n_faults"], h["basis"])] += 1
            cert_both += int(len(at) == 2)
    say("## The three certificates, recounted hit by hit")
    say("")
    say("Certified (R4.2, R4.3 and R4.4 hold at the same p): %d of the %d hits of the list; at both p: %d. By family: %s."
        % (sum(cert.values()), len(ids), cert_both,
           "; ".join("%s, %d faults, basis %s: %d" % (k + (v,)) for k, v in sorted(cert.items()))))
    cs = collections.Counter()
    for (fam, size, basis), v in cert.items():
        cs[size] += v
    say("Certified by number of faults: %s." % dict(sorted(cs.items())))
    need(sum(cert.values()) == s["certified_failing_sets"] and cert_both == s["certified_at_both_p"],
         "certified: recount %d (both p %d), summary %s (%s)" % (sum(cert.values()), cert_both, s["certified_failing_sets"], s["certified_at_both_p"]))
    need({str(k): v for k, v in cs.items()} == s["certified_by_size"], "certified by size: recount %r, summary %r" % (dict(cs), s["certified_by_size"]))
    say("R4.2 (NVIDIA's code, commit `%s`): %d rows (hit, p), all with the eight columns true; compiled mode confirmed %s; "
        "deployed tier %s; exact tier complete %s; problems %s; hard-check failures %d; errors %d; flags %s; comparison exit code %s."
        % (man["nvidia_commit"], len(conf_rows), man["compiled_mode_confirmed"], man["deployed_tier"],
           man["exact_tier_complete"], man["problems"], len(conf["hard"]), len(conf["errors"]), conf["flags"], conf["exit_code"]))
    for name, case in sorted(conf["cases"].items()):
        say("  - %s: %s"
            % (name, "; ".join("%s: differing decisions %s, pipeline failures %s%s"
                               % (rn, rv.get("decisions_differing_from_my_f64"), rv.get("pipeline_failures"),
                                  (", largest logit difference %.3g" % rv["largest_logit_difference"]) if "largest_logit_difference" in rv else "")
                               for rn, rv in sorted(case["runs"].items()))))
    say("  (256 rows per basis and p: the 128 hits of the basis, each twice.)")
    say("R4.3: certified %s, failed %s, not decided %s of %s; library %s %s (%s), exact rounding %s, fallback %s; largest "
        "radius of a decision logit %.3g; smallest margin over radius %.6g (%s); decision voxels per input %s; seconds per certificate mean %.2f, max %.2f; starts of the step %s."
        % (r43["certified"], r43["failed"], r43["not_decided"], r43["n_hits"], r43["backend"]["name"],
           r43["backend"]["version"], r43["backend"]["mpfr_version"], r43["backend"]["exact_rounding"],
           r43["backend"]["fallback"], max(radii), min(mor)[0], min(mor)[1], sorted(set(n_dec)),
           r43["seconds_per_certificate"]["mean"], r43["seconds_per_certificate"]["max"], len(load(src, "rule4", "r43_starts.json").get("starts", [1]))))
    say("R4.4: holds %s, does not hold %s, not decided %s of %s pairs; at most %s events. Smallest (gap between the two "
        "classes) / (PyMatching's discretisation bound) over the certified pairs: %.4g (%s, p = %s)."
        % (r44["holds"], r44["does_not_hold"], r44["not_decided"], r44["n_hit_p"], r44["max_events"],
           min(gaps_over_delta)[0], min(gaps_over_delta)[1], min(gaps_over_delta)[2]))
    say("Smallest decision margin of a hit of the list in double precision: %.6g (%s); the margin of rule 1b is %.10g; "
        "hits of the list with a margin below it: %d."
        % (min(margins)[0], min(margins)[1], MARGIN_1B, sum(1 for m in margins if m[0] < MARGIN_1B)))
    allm = sorted((float(r["smallest_abs_logit_of_a_decision"]), k) for k, r in hit_rows.items())
    say("Over all %d hits (table): smallest margin %.6g (%s); hits with a margin below rule 1b's: %s."
        % (len(allm), allm[0][0], allm[0][1], [(k, m) for m, k in allm if m < MARGIN_1B]))
    say("")
    mm = sorted(m[0] for m in margins)
    say("Decision margins of the %d certified sets (double precision): smallest %.4g, median %.4g, largest %.4g; above "
        "0.042 (the largest 16-bit difference of the calibration): %d; inside the margin of rule 1b: %d."
        % (len(mm), mm[0], statistics.median(mm), mm[-1], sum(1 for x in mm if x > 0.042), sum(1 for x in mm if x < MARGIN_1B)))
    gaps = []
    whole = collections.Counter()
    for i in ids:
        for p in PS:
            e44 = r44["items"][i][p]
            gaps.append((min(e44["gap_s"], e44["gap_sp"]), max(e44["delta_s"], e44["delta_sp"]), i, p))
            whole[(p, e44["a2"]["whole"]["verdict_right"])] += 1
    g = min(gaps)
    say("R4.4, smallest gap between the two classes over the 512 pairs (raw or residual syndrome): %.4g (%s, p = %s), "
        "against a bound delta of at most %.3g there (ratio %.3g)." % (g[0], g[2], g[3], g[1], g[0] / g[1]))
    say("Right class of the raw syndrome against W_min/2 with the WHOLE weight (both check types): %s."
        % ", ".join("p = %s %s: %d" % (k[0], k[1], v) for k, v in sorted(whole.items())))
    say("Number of events: raw syndrome %d to %d; residual %d to %d; a single residual event in %d of the %d certified sets."
        % (min(k[1] for k in ev_s), max(k[1] for k in ev_s), min(k[1] for k in ev_sp), max(k[1] for k in ev_sp),
           sum(v for k, v in ev_sp.items() if k[1] == 1), len(ids)))
    say("")
    say("Path 1, as the session recomputed it: %s."
        % "; ".join("basis %s: comparison with the stored list '%s', weight %.6f, a logical operator %s, rounds of its detectors %s, "
                    "probabilities of its mechanisms at p = 0.006 %s"
                    % (b, path_stored[b]["comparison"], path_stored[b]["weight"], path_stored[b]["is_a_logical_operator"],
                       path_stored[b]["rounds"],
                       dict(sorted(collections.Counter("%.4g" % w["probability"] for w in path_stored[b]["where"]).items())))
                    for b in ("X", "Z")))
    say("Detectors flipped per mechanism of the path: %s."
        % "; ".join("basis %s: %s" % (b, dict(sorted(collections.Counter(len(w["detectors"]) for w in path_stored[b]["where"]).items())))
                    for b in ("X", "Z")))
    say("")
    say("Detection events of the raw syndrome, by number of faults (faults, events): %s." % ", ".join("(%d, %d): %d" % (k[0], k[1], v) for k, v in sorted(ev_s.items())))
    say("Detection events of the residual syndrome (faults, events): %s." % ", ".join("(%d, %d): %d" % (k[0], k[1], v) for k, v in sorted(ev_sp.items())))
    say("")
    say("## The matcher's guarantee on the certified pairs")
    say("")
    say("| p | certified pairs | right class of the raw syndrome / W_min: min | median | max |")
    say("|---|---|---|---|---|")
    for p in PS:
        r = sorted(x[0] for x in ratios[p])
        say("| %s | %d | %.4f | %.4f | %.4f |" % (p, len(r), r[0], statistics.median(r), r[-1]))
    for size in (6, 7, 8):
        r = sorted(x[0] for p in PS for x in ratios[p] if by_id[x[1]]["n_faults"] == size)
        say("%d faults: %d pairs, ratio %.4f to %.4f." % (size, len(r), r[0], r[-1]))
    say("W_min of the four graphs: %s. The session's verdict counts: `%s`."
        % (json.dumps({k: [round(v["w_min"], 6), v["w_min_edges"], v["components_joining_X_and_Z_detectors"]]
                       for k, v in r44["a2"]["per_graph"].items()}, sort_keys=True), json.dumps(r44["a2"]["verdicts"])))
    say("")

    # ------------------------------------------------------------ where on the path the six-fault sets lie
    say("## The %d failing sets of six faults: positions on the path (0 to 16, in path order)" % sum(1 for h in list_items if h["n_faults"] == 6))
    say("")
    for basis in ("X", "Z"):
        six = [tuple(h["positions_on_path_1"]) for h in lst["per_basis"][basis] if h["n_faults"] == 6]
        say("Basis %s (%d): %s." % (basis, len(six), "; ".join(" ".join(str(x) for x in t) for t in sorted(six))))
        span = collections.Counter(max(t) - min(t) for t in six)
        ends = sum(1 for t in six if 0 in t or 16 in t)
        used = collections.Counter(x for t in six for x in t)
        say("  span (last position minus first): %s; sets with a mechanism at an end of the path (position 0 or 16): %d; "
            "how often each position appears: %s." % (dict(sorted(span.items())), ends, dict(sorted(used.items()))))
        low = [t for t in six if max(t) <= 9]
        high = [t for t in six if min(t) >= 6]
        say("  sets inside positions 0 to 9: %d; inside positions 6 to 16: %d; in neither group: %d; in both: %d; "
            "largest position of the first group %s, smallest of the second %s."
            % (len(low), len(high), sum(1 for t in six if max(t) > 9 and min(t) < 6), sum(1 for t in six if max(t) <= 9 and min(t) >= 6),
               max(max(t) for t in low) if low else None, min(min(t) for t in high) if high else None))
    for size in (7, 8):
        for basis in ("X", "Z"):
            ss = [tuple(h["positions_on_path_1"]) for h in lst["per_basis"][basis] if h["n_faults"] == size]
            say("Basis %s, %d faults on the list (%d): span %s; inside positions 0 to 9: %d; inside 6 to 16: %d; neither: %d."
                % (basis, size, len(ss), dict(sorted(collections.Counter(max(t) - min(t) for t in ss).items())),
                   sum(1 for t in ss if max(t) <= 9), sum(1 for t in ss if min(t) >= 6),
                   sum(1 for t in ss if max(t) > 9 and min(t) < 6)))
    say("")

    # ------------------------------------------------------------ the port check, the ledger
    pc = load(src, "port_check_d17.json")
    say("## The screen against double precision")
    say("")
    say("Port check (100 inputs per basis): passed %s; Delta_near largest X %.3g, Z %.3g (limit %s); Delta_all largest X %.3g, Z %.3g (limit %s)."
        % (pc["passed"], pc["bases"]["X"]["delta_near"]["largest"], pc["bases"]["Z"]["delta_near"]["largest"], pc["limits"]["delta_near"],
           pc["bases"]["X"]["delta_all"]["largest"], pc["bases"]["Z"]["delta_all"]["largest"], pc["limits"]["delta_all"]))
    dn = [float(r["delta_near"]) for r in rows if r["delta_near"] != ""]
    da = [float(r["delta_all"]) for r in rows if r["delta_all"] != ""]
    say("In the search, over the %d re-evaluated candidates (table): Delta_near largest %.3g; Delta_all largest %.3g." % (len(da), max(dn), max(da)))
    say("")
    led = load(src, "s6_rule3_ledger_fast.json")
    apart = load(src, "s6_passes_counted_apart.json")
    used = sum(led["by_use"].values())
    need(used == led["evaluations_started"], "the ledger's uses add to %d, it says %d" % (used, led["evaluations_started"]))
    need(led["by_use"]["search_screen"] == len(rows), "the ledger counts %d screened candidates, the table has %d" % (led["by_use"]["search_screen"], len(rows)))
    need(led["by_use"]["search_f64"] == tot["reevaluated"], "the ledger counts %d double-precision evaluations, the table has %d" % (led["by_use"]["search_f64"], tot["reevaluated"]))
    total = led["prior_evaluations"] + led["evaluations_started"]
    say("## Rule 3 (Fast model)")
    say("")
    say("Prior %d + this session %d = %d of %d; left %d (of which reserve 1: %d and reserve 2: %d, both untouched; %d of the planned %d not used)."
        % (led["prior_evaluations"], led["evaluations_started"], total, led["cap"], led["cap"] - total,
           led["table"]["reserve_1"], led["table"]["reserve_2"], led["table"]["guard_ordinary"] - led["evaluations_started"], led["table"]["guard_ordinary"]))
    say("By use: `%s`. Counted apart (not candidates of rule 3): `%s`." % (json.dumps(led["by_use"], sort_keys=True), json.dumps(apart["counts"], sort_keys=True)))
    say("")
    say("## What the plan lets the result say (section 5, as the session applied it)")
    say("")
    rd = s["readings"]
    items = rd if isinstance(rd, list) else rd.get("sentences", rd.get("items", []))
    for r in items:
        if isinstance(r, dict):
            say("- %s [%s]: %s" % (r.get("id"), "applies" if r.get("applies") else "does not apply", r.get("text")))
    say("")
    say("## Consistency of this recount")
    say("")
    say("Problems found: %s." % ("none" if not problems else "; ".join(problems)))
    with open(os.path.join(out, "session6_numbers.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("written: session6_numbers.md (%d lines), d17_path_search.csv (%d rows)" % (len(L), len(csv_rows)))
    print("problems:", "none" if not problems else problems)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
