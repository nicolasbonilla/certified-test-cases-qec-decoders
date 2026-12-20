#!/usr/bin/env python3
"""make_measure_f_numbers.py -- the numbers of measurement F (PLAN_MEDIDA_F.md), counted again from the blocks
stored in f_results.json and compared with the run's own totals, tests and intervals.  Nothing is sampled, no
circuit, network or matching is evaluated here: sums of stored counts, exact binomial tails, bisection.

    python -I -B make_measure_f_numbers.py <.../ideaA_results_small> <output folder>

Writes measure_f_numbers.md and measure_f_rates.csv in the output folder.
"""
import json
import math
import os
import sys
from fractions import Fraction

SEED_BASE = 20277000
ALPHA = 0.05 / 4
ORDER = ("0.003", "0.002", "0.0015", "0.001")
KEYS = ("both_right", "pipeline_wrong_only", "matcher_wrong_only", "both_wrong")


def sign_test(a, b):
    """Exact two-sided sign test: 2 * sum_{i <= min(a, b)} C(a + b, i) / 2^(a + b), at most 1."""
    m, k = a + b, min(a, b)
    if m == 0:
        return 1.0
    s = sum(math.comb(m, i) for i in range(k + 1))
    return float(min(Fraction(1), Fraction(2 * s, 2 ** m)))


def logpmf(n, i, p):
    return (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p))


def cdf(n, k, p):
    """P(X <= k), X binomial(n, p), 0 < p < 1."""
    if k < 0:
        return 0.0
    return min(1.0, math.fsum(math.exp(logpmf(n, i, p)) for i in range(k + 1)))


def bisect(f, lo, hi, it=200):
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        if f(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson(k, n, conf=0.95):
    """Exact two-sided interval, (1 - conf) / 2 in each tail.  Uses the smaller tail of the binomial, so that
    k may be large when n - k is small and the other way round."""
    a = (1.0 - conf) / 2.0

    def below(kk, p):                       # P(X <= kk)
        if kk <= n // 2:
            return cdf(n, kk, p)
        return 1.0 - cdf(n, n - kk - 1, 1.0 - p)

    lo = 0.0 if k == 0 else bisect(lambda p: 1.0 - below(k - 1, p) < a, 1e-300, 1.0 - 1e-16)
    hi = 1.0 if k == n else bisect(lambda p: below(k, p) > a, 1e-300, 1.0 - 1e-16)
    return lo, hi


def ratio_interval(n10, n01, n11):
    """The plan's conditional interval of (n10 + n11) / (n01 + n11): the exact interval of n10 / (n10 + n01),
    with the number of discordant shots and n11 held fixed."""
    m = n10 + n01
    lo, hi = clopper_pearson(n10, m)
    f = lambda th: (th * m + n11) / ((1.0 - th) * m + n11)
    return f(lo), f(hi)


def close(a, b, rel=2e-4):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


def main(src, out):
    d = json.load(open(os.path.join(src, "f_results.json"), "r", encoding="utf-8"))
    led = json.load(open(os.path.join(src, "f_ledger.json"), "r", encoding="utf-8"))
    L, problems, rows = [], [], []
    say = L.append

    def need(c, text):
        if not c:
            problems.append(text)

    say("# Measurement F: the numbers, counted again from the stored blocks")
    say("")
    say("Source: `%s`. Exit code %s (%s). Plan SHA-256 `%s`; code hash `%s`; flags: %s; numbers as planned: %s."
        % (src.replace(os.sep, "/"), d["exit_code"], d.get("exit_meaning"), json.dumps(d.get("plan"))[:200],
           json.dumps(d.get("hashes"))[:260], d.get("flags"), d.get("numbers_as_planned")))
    say("")
    say("| p | shots made (planned) | pipeline errors | matcher errors | n10 | n01 | n11 | sign test (two bases) | ratio | conditional 95 % interval | decision at 0.0125 |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    seeds, shas = set(), set()
    tot_shots = 0
    for pk in ORDER:
        e = d["per_p"][pk]
        k_order = int(e["order"])
        sums = {"X": dict.fromkeys(KEYS, 0), "Z": dict.fromkeys(KEYS, 0)}
        nb = {"X": 0, "Z": 0}
        reev = 0
        for b in e["blocks"]:
            c = b["counts"]
            need(b["status"] == "complete", "p=%s block %s %s is not complete" % (pk, b["basis"], b["block"]))
            need(sum(c[k] for k in KEYS) == b["shots"] == 100000, "p=%s block %s %s: counts do not add up to 100000 shots" % (pk, b["basis"], b["block"]))
            bi = 0 if b["basis"] == "X" else 1
            need(b["seed"] == SEED_BASE + 100000 * k_order + 50000 * bi + b["block"], "p=%s block %s %s: seed %s is not the plan's" % (pk, b["basis"], b["block"], b["seed"]))
            need(b["seed"] not in seeds and b["shots_sha256"] not in shas, "p=%s block %s %s: a seed or a block of shots repeated" % (pk, b["basis"], b["block"]))
            seeds.add(b["seed"])
            shas.add(b["shots_sha256"])
            need(b["changed"]["discordant"] == 0 and b["changed"]["sample"] == 0, "p=%s block %s %s: an outcome changed in double precision" % (pk, b["basis"], b["block"]))
            need(b["counts"] == b["counts_by_the_screen"], "p=%s block %s %s: counts differ from the screen's" % (pk, b["basis"], b["block"]))
            need(b["reevaluated"]["discordant"] == c["pipeline_wrong_only"] + c["matcher_wrong_only"], "p=%s block %s %s: not every discordant shot was re-evaluated" % (pk, b["basis"], b["block"]))
            reev += b["reevaluated"]["discordant"] + b["reevaluated"]["sample"]
            nb[b["basis"]] += 1
            for k in KEYS:
                sums[b["basis"]][k] += c[k]
        need(not e.get("blocks_not_counted"), "p=%s: blocks not counted" % pk)
        for bs in "XZ":
            need(sums[bs] == e[bs]["counts"], "p=%s basis %s: my sums differ from the run's" % (pk, bs))
            need(led["screened"][str(k_order)][bs] == 100000 * nb[bs], "p=%s basis %s: the ledger's screened shots differ" % (pk, bs))
        both = dict((k, sums["X"][k] + sums["Z"][k]) for k in KEYS)
        need(both == e["both"]["counts"], "p=%s: my sums for the two bases differ from the run's" % pk)
        need(reev == sum(led["f64"][str(k_order)][bs][u] for bs in "XZ" for u in ("discordant", "rest", "sample")), "p=%s: re-evaluations differ from the ledger" % pk)
        n = sum(both.values())
        tot_shots += n
        n10, n01, n11 = both["pipeline_wrong_only"], both["matcher_wrong_only"], both["both_wrong"]
        pv = sign_test(n10, n01)
        tp = e["three_pairs"]
        need(all(q["n10"] == n10 and q["n01"] == n01 for q in tp["pairs"]), "p=%s: the three pairs are not all equal to the final counts" % pk)
        need(all(close(pv, x, 1e-9) for x in tp["p_values"]), "p=%s: sign test %r differs from the run's %r" % (pk, pv, tp["p_values"]))
        ep, em = n10 + n11, n01 + n11
        ratio = ep / em
        rl, rh = ratio_interval(n10, n01, n11)
        pl, ph = clopper_pearson(ep, n)
        ml, mh = clopper_pearson(em, n)
        dec = ("more" if n10 > n01 else "fewer") if pv < ALPHA else "not significant"
        need(dec == {"more": "more", "fewer": "fewer"}.get(tp["decision"], "not significant"), "p=%s: decision %s differs from the run's %s" % (pk, dec, tp["decision"]))
        said = [s["id"] for s in e["sentences"] if s.get("applies")]
        want = (["F.01"] if dec == "more" else ["F.02"] if dec == "fewer" else ["F.03"]) + (["F.04"] if e["status"] == "cut" else [])
        need(sorted(said) == sorted(want), "p=%s: sentences %s, expected %s" % (pk, said, want))
        txt = " ".join(s["text"] for s in e["sentences"] if s.get("applies"))
        need(("%d against %d in %d shots" % (ep, em, n)) in txt, "p=%s: the sentence does not carry my counts" % pk)
        if dec != "not significant":
            need(("ratio %.3g (95 %% conditional interval %.3g to %.3g)" % (ratio, rl, rh)) in txt,
                 "p=%s: the sentence's ratio or interval differs from mine (%.4g, %.4g to %.4g)" % (pk, ratio, rl, rh))
        say("| %s | %d (%d) | %d | %d | %d | %d | %d | %.4g | %.4g | %.4g to %.4g | %s |"
            % (pk, n, e["shots_planned"], ep, em, n10, n01, n11, pv, ratio, rl, rh, dec))
        rows.append((pk, n, e["shots_planned"], ep, em, n10, n01, n11, pv, ep / n, pl, ph, em / n, ml, mh, ratio, rl, rh, dec,
                     e["status"], e.get("cut_by"), e["seconds"] / 60.0, e["limit_min"]))
        e["_mine"] = {"per_basis": dict((bs, (sums[bs]["pipeline_wrong_only"], sums[bs]["matcher_wrong_only"], sums[bs]["both_wrong"],
                                              sign_test(sums[bs]["pipeline_wrong_only"], sums[bs]["matcher_wrong_only"]), 100000 * nb[bs])) for bs in "XZ"),
                      "sample": e["sample"], "agree": e["both"]["agreement_with_the_screen"]}
    say("")
    say("## Rates with their exact 95 % intervals (two bases together)")
    say("")
    say("| p | pipeline rate | interval | matcher rate | interval | status | minutes (limit) |")
    say("|---|---|---|---|---|---|---|")
    for r in rows:
        say("| %s | %.4g | %.4g to %.4g | %.4g | %.4g to %.4g | %s by %s | %.1f (%.0f) |"
            % (r[0], r[9], r[10], r[11], r[12], r[13], r[14], r[19], r[20], r[21], r[22]))
    say("")
    say("## Per basis (descriptive only: the two bases together decide a sentence)")
    say("")
    say("| p | basis | shots | n10 | n01 | n11 | sign test |")
    say("|---|---|---|---|---|---|---|")
    for pk in ORDER:
        for bs in "XZ":
            a, b, c, pv, n = d["per_p"][pk]["_mine"]["per_basis"][bs]
            say("| %s | %s | %d | %d | %d | %d | %.4g |" % (pk, bs, n, a, b, c, pv))
    say("")
    say("## The screen against double precision")
    say("")
    for pk in ORDER:
        m = d["per_p"][pk]["_mine"]
        s, a = m["sample"], m["agree"]
        say("- p = %s: concordant shots with a screen decision inside the margin %s; shots re-evaluated in all %s; "
            "largest difference of a logit %.3g (near the threshold %.3g); decisions differing inside the margin %s, outside %s; "
            "shots with a differing decision %s; outcomes changed 0."
            % (pk, s.get("concordant_shots_with_a_screen_decision_inside_the_margin"), a["shots"], a["delta_all_max"], a["delta_near_max"],
               a["decisions_differing_inside_the_margin"], a["decisions_differing_outside_the_margin"], a["shots_with_a_differing_decision"]))
    say("")
    say("## The ledger of the measurement (not the ledger of rule 3)")
    say("")
    t = led["totals"]
    need(t["screened_shots"] == tot_shots, "the ledger's screened shots differ from the blocks'")
    say("Screened shots %d of the cap %d; double-precision passes %d of the cap %d (of the measurement %d; port check and stop rule 2: %s)."
        % (t["screened_shots"], led["caps"]["screened_shots"], t["double_precision_passes"], led["caps"]["double_precision_passes"],
           t["double_precision_passes_of_the_measurement"], json.dumps(led["apart"], sort_keys=True)))
    say("Blocks: %d, all with their own seed and their own SHA-256 of shots." % len(seeds))
    say("")
    f5 = d.get("F.05")
    say("F.05 as the run gives it: %s" % json.dumps(f5, sort_keys=True)[:700])
    say("")
    say("Port check: %s." % json.dumps(dict((k, v) for k, v in d["port_check"].items() if k != "limits"), sort_keys=True)[:600])
    say("")
    say("## Consistency of this recount")
    say("")
    say("Problems found: %s." % ("none" if not problems else "; ".join(problems)))
    with open(os.path.join(out, "measure_f_numbers.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(out, "measure_f_rates.csv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("p,shots,shots_planned,err_pipeline,err_matcher,n10,n01,n11,sign_p,rate_pipeline,rate_pipeline_lo,rate_pipeline_hi,"
                "rate_matcher,rate_matcher_lo,rate_matcher_hi,ratio,ratio_lo,ratio_hi,decision\n")
        for r in rows:
            f.write("%s,%d,%d,%d,%d,%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%s\n" % r[:19])
    print("written: measure_f_numbers.md (%d lines), measure_f_rates.csv" % len(L))
    print("problems:", "none" if not problems else problems)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
