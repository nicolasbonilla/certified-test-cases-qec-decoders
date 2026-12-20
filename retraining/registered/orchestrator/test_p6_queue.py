# -*- coding: utf-8 -*-
"""Pure tests (no network, no Kaggle, no gcloud) of the rule for f (the literal reading fixed by the preregistration, Section 4.3)
and of the job-id and gate logic of gcp_kit/study_gates.py (with temporary gate files).
Run: python -B orchestrator/test_p6_queue.py"""
import importlib.util
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


Q = load(os.path.join(HERE, "p6_queue.py"), "q")
G = Q.GATES


def check(name, cond):
    print("%-70s %s" % (name, "ok" if cond else "FAIL"))
    return cond


def main():
    ok = True
    n = {0.01: 294, 0.05: 294}
    f = lambda a1, b1, b5, x1, x5: Q.choose_f(a1, {0.01: b1, 0.05: b5}, {0.01: x1, 0.05: x5}, n)[0]  # noqa: E731
    ok &= check("both pass -> 5 %", f(0.0034, 0.00341, 0.00345, 280, 290) == 0.05)
    ok &= check("5 % BCE +5.9 % -> 1 %", f(0.0034, 0.00341, 0.00360, 280, 290) == 0.01)
    ok &= check("5 % BCE -5.9 % (two-sided reading) -> 1 %", f(0.0034, 0.00341, 0.00320, 280, 290) == 0.01)
    ok &= check("fix rate below 90 % at 5 % -> 1 %", f(0.0034, 0.00341, 0.00341, 280, 264) == 0.01)
    ok &= check("neither passes -> 1 %", f(0.0034, 0.00360, 0.00360, 250, 250) == 0.01)
    ok &= check("1.5 % BCE difference and 265/294 = 90.1 % pass", f(1.0, 1.015, 1.015, 265, 265) == 0.05)
    det = Q.choose_f(0.0034, {0.01: 0.0034, 0.05: 0.0034}, {0.01: 280, 0.05: 280}, n)[1]
    ok &= check("no judgement branch, no second reading", "judgement_needed" not in det and
                not any("one_sided" in k for v in det["per_f"].values() for k in v))
    ok &= check("job ids", Q.job_id("A3", 1101, 0.05, "gcp-l4x1-shared") == "train-a3-s1101-f5-ws2s" and
                Q.job_id("A3L2SP", 1102, 0.01) == "train-a3l2sp-s1102-f1" and
                Q.job_id("A2", 1101, None, "kaggle-t4x2", True) == "train-a2-s1101-rep")
    p = G.parse("train-a3pct-s1103-f5-ws2s")
    ok &= check("parse a variant on the shared venue", p and p["arm"] == "A3PCT" and p["shared"] and p["frac"] == 0.05)
    ok &= check("parse refuses a malformed id", G.parse("train-a6-s1101") is None)
    with tempfile.TemporaryDirectory() as d:          # gates with temporary files (the real ones are untouched)
        man = os.path.join(d, "MANIFEST.sha256")
        open(man, "w").write("x\n")
        sha = G.sha256_file(man)
        G.PKG_MANIFEST, G.REGISTERED = man, os.path.join(d, "REG.txt")
        G.STUDY_VENUE, G.VENUE_LOCK, G.F_CHOSEN = (os.path.join(d, n) for n in ("SV.txt", "VL.json", "F.json"))
        ok &= check("G1 refuses without the registration file", not G.check("train-a1-s1100", "kaggle-t4x2")[0])
        open(G.REGISTERED, "w").write("https://osf.io/abcd1/\n")
        ok &= check("G1 refuses a URL without the MANIFEST hash", not G.check("train-a1-s1100", "kaggle-t4x2")[0])
        open(G.REGISTERED, "w").write("https://osf.io/abcd1/\n%s\n" % sha)
        ok &= check("G2 refuses without STUDY_VENUE.txt", not G.check("train-a1-s1100", "kaggle-t4x2")[0])
        open(G.STUDY_VENUE, "w").write("kaggle-t4x2\n")
        ok &= check("pilot A1 on the study venue allowed", G.check("train-a1-s1100", "kaggle-t4x2")[0])
        ok &= check("study run on the other venue refused", not G.check("train-a1-s1100-ws2s", "gcp-l4x1-shared")[0])
        ok &= check("G4 pilot A4 refused", not G.check("train-a4-s1100-f5", "kaggle-t4x2")[0])
        ok &= check("G4 main A3 without F_CHOSEN refused", not G.check("train-a3-s1101-f5", "kaggle-t4x2")[0])
        json.dump({"f": 0.05}, open(G.F_CHOSEN, "w"))
        ok &= check("G4 main A3 with the chosen f allowed", G.check("train-a3-s1101-f5", "kaggle-t4x2")[0])
        ok &= check("G4 main A3 with the other f refused", not G.check("train-a3-s1101-f1", "kaggle-t4x2")[0])
        ok &= check("G4 variant at seed 1104 refused", not G.check("train-a3l2sp-s1104-f5", "kaggle-t4x2")[0])
        ok &= check("replication on the other venue allowed",
                    G.check("train-a3-s1101-f5-ws2s-rep", "gcp-l4x1-shared", "standard")[0])
        ok &= check("G5 Spot on Google Cloud without a gate PASS refused",
                    not G.check("train-a3-s1101-f5-ws2s-rep", "gcp-l4x1-shared", "spot")[0])
        G.lock("train-a1-s1101", "kaggle-t4x2")
        json.dump(dict(json.load(open(G.VENUE_LOCK)), **{"1102": "gcp-l4x1-shared"}), open(G.VENUE_LOCK, "w"))
        ok &= check("G3 a seed locked to another venue is refused", not G.check("train-a1-s1102", "kaggle-t4x2")[0])
    # attempt numbering and the human override (preregistration Section 8.7)
    rows = [{"event": "push", "job": "j", "attempt": 1}, {"event": "failed", "job": "j"},
            {"event": "push", "job": "j", "attempt": 2}, {"event": "failed", "job": "j"},
            {"event": "failures_reset", "job": "j", "reason": "no cause field (legacy row)"}]
    real = Q.ledger
    Q.ledger = lambda: list(rows)                                    # noqa: E731
    st = Q.state()
    ok &= check("reset without an infrastructure/tooling cause is ignored", len(st["failed"]["j"]) == 2)
    rows.append({"event": "failures_reset", "job": "j", "cause": "tooling", "reason": "pin check read a stale dist-info"})
    st = Q.state()
    ok &= check("reset with a written tooling cause clears the failures", "j" not in st["failed"])
    ok &= check("attempt numbers keep growing after a reset", Q.next_attempt(st, "j") == 3)
    rows.append({"event": "push", "job": "j", "attempt": 3})
    ok &= check("next attempt counts pushes", Q.next_attempt(Q.state(), "j") == 4)
    rows.append({"event": "failures_reset", "job": "j", "cause": "bad loss", "reason": "the BCE looked too high"})
    ok &= check("a numerical cause is not an allowed reset cause", "bad loss" not in Q.RESET_CAUSES and
                len(Q.state()["ignored_resets"]) == 2)
    Q.ledger = real
    with tempfile.TemporaryDirectory() as d:                         # launch-time self-check against a MANIFEST
        LC = load(os.path.join(os.path.dirname(HERE), "gcp_kit", "launch_check.py"), "lc")
        os.makedirs(os.path.join(d, "a"))
        open(os.path.join(d, "a", "x.txt"), "w").write("gcp-l4x1-shared\n")
        man = os.path.join(d, "M.sha256")
        open(man, "w").write("%s  a/x.txt\n" % LC.sha256_file(os.path.join(d, "a", "x.txt")))
        ok &= check("launch check passes for registered files", LC.check(d, man, ("a/x.txt",))[0])
        open(os.path.join(d, "a", "x.txt"), "w").write("kaggle-t4x2\n")
        ok &= check("launch check refuses an edited STUDY_VENUE-like file", not LC.check(d, man, ("a/x.txt",))[0])
        ok &= check("launch check refuses a file missing from the MANIFEST", not LC.check(d, man, ("a/y.txt",))[0])
    print("p6_queue / study_gates: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
