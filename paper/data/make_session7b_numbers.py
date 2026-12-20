#!/usr/bin/env python3
"""make_session7b_numbers.py -- session 7, part B (NVIDIA's unmodified code on the failing sets of d = 21, at
p = 0.006), counted again from its raw files and joined with the hits of part A.  Nothing is evaluated here.

    python -I -B make_session7b_numbers.py <.../ideaA_results_small of part B> <.../work/session7a of part A> <output folder>

Writes session7b_numbers.md in the output folder.
"""
import collections
import csv
import json
import os
import sys

FAMS = ("P21-CTRL", "P21-E1", "P21-E2", "P21-T")
RUNS = ("asshipped", "asshipped_nocompile", "runner_compile0", "runner_compile1", "nvidia_fp64", "mine_f64", "copies_agree",
        "confirmed_as_shipped")


def load(*p):
    with open(os.path.join(*p), "r", encoding="utf-8") as f:
        return json.load(f)


def main(b, a, out):
    L, problems = [], []
    say = L.append

    def need(c, text):
        if not c:
            problems.append(text)

    hits = load(a, "candidates", "s7_hits.json")["hits"]
    by_key = dict(((h["basis"], int(h["record"])), h) for h in hits)
    cs = load(b, "session7b", "nvidia_d21", "confirm_nvidia", "confirm_summary.json")
    oc = load(b, "session7b", "nvidia_d21", "r42_outcome.json")
    led = load(b, "ledger_of_part_B", "s7_rule3_ledger_fast.json")
    sm = load(b, "session7b_summary.json")
    say("# Session 7, part B: the numbers, counted again from the raw files")
    say("")
    say("Source: `%s`. Exit code %s; plan SHA-256 pinned `%s`; code hash `%s`; NVIDIA's commit `%s`; outcome of R4.2: %s."
        % (b.replace(os.sep, "/"), sm.get("exit_code"), sm.get("plan_sha256_pinned"), sm.get("code_hash"),
           sm.get("r42", {}).get("nvidia_commit"), oc.get("outcome")))
    say("")
    fam = dict((f, collections.Counter()) for f in FAMS)
    seen = set()
    rows = []
    for basis in sorted(cs["hits"]):
        for r in cs["hits"][basis]:
            r = dict(r)
            r["basis"] = basis
            rows.append(r)
    need(len(rows) == len(hits) == cs["hits_examined"], "the comparison did not examine exactly the hits of part A")
    for r in rows:
        key = (r["basis"], int(r["record"]))
        h = by_key.get(key)
        need(h is not None, "hit %r of the comparison is not a hit of part A" % (key,))
        need(key not in seen, "hit %r compared twice" % (key,))
        seen.add(key)
        if h is None:
            continue
        need(sorted(r["members"]) == sorted(h["members"]), "hit %r: members differ from part A's" % (key,))
        pp = r["per_p"] if "per_p" in r else r
        q = pp.get("0.006", pp)
        f = fam[h["family"]]
        f["sent"] += 1
        ok_all = True
        for k in RUNS:
            v = bool(q.get(k))
            f[k] += int(v)
            ok_all = ok_all and v
        f["all_true"] += int(ok_all)
        f["n%d" % h["n_faults"]] += int(bool(q.get("confirmed_as_shipped")))
    need(seen == set(by_key), "not every hit of part A was compared")
    say("## NVIDIA's code on the hits of part A, by family (p = 0.006)")
    say("")
    say("| family | hits of part A | sent | reproduced by the code as shipped | all of its runs and both copies agree | of seven faults | of eight faults |")
    say("|---|---|---|---|---|---|---|")
    for fname in FAMS:
        f = fam[fname]
        na = sum(1 for h in hits if h["family"] == fname)
        say("| %s | %d | %d | %d | %d | %d | %d |" % (fname, na, f["sent"], f["confirmed_as_shipped"], f["all_true"], f["n7"], f["n8"]))
    say("")
    say("Runs of NVIDIA's code per hit (each must return the failure): %s." % ", ".join(RUNS[:5]))
    say("Hard checks failed: %s; errors: %s; incomplete: %s; flags: %s."
        % (json.dumps(cs.get("hard"))[:300], json.dumps(cs.get("errors"))[:200], json.dumps(cs.get("incomplete"))[:200], json.dumps(cs.get("flags"))[:400]))
    say("r42_outcome.json: %s." % json.dumps(oc, sort_keys=True)[:600])
    say("Margin of rule 1b used: %s. Versions: %s." % (cs.get("margin"), json.dumps(cs.get("versions"), sort_keys=True)[:400]))
    say("")
    say("## Rule 3 (Fast model)")
    say("")
    bu = led["by_use"]
    need(led["prior_evaluations"] == 493513 and led["evaluations_started"] == sum(bu.values()), "the ledger of part B does not start at 493,513 or its uses do not add up")
    total = led["prior_evaluations"] + led["evaluations_started"]
    need(total == 496143 and total <= 496708, "total is not 496,143")
    say("Prior (after part A) %d + part B %d = **%d** (guard 496,708; cap 500,000). By use: %s."
        % (led["prior_evaluations"], led["evaluations_started"], total, json.dumps(bu, sort_keys=True)))
    say("Counted after being made: %s. Left under the cap: %d, of which the two reserves of the plan of session 6 are %s."
        % (json.dumps(sm.get("counted_after_being_made"), sort_keys=True), 500000 - total, json.dumps(sm.get("ledger", {}).get("reserves_of_session_6"))))
    say("")
    say("## The session's own totals")
    say("")
    for k in ("exit_code", "hits_certified_at_p0.006", "hits_with_the_two_proofs", "not_decided", "reported_apart_r42_does_not_hold", "minutes"):
        say("- %s: %s" % (k, json.dumps(sm.get(k), sort_keys=True)[:300]))
    need(sm.get("hits_certified_at_p0.006") == sum(fam[f]["confirmed_as_shipped"] for f in FAMS), "the session's count of certified hits differs from mine")
    say("")
    say("## Consistency of this recount")
    say("")
    say("Problems found: %s." % ("none" if not problems else "; ".join(problems)))
    with open(os.path.join(out, "session7b_numbers.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("written: session7b_numbers.md (%d lines)" % len(L))
    print("problems:", "none" if not problems else problems)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
