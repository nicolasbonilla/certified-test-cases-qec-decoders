# -*- coding: utf-8 -*-
"""Self-checks of the session-4 driver (session4.py, s4_rule4.py, s4_summary.py) and of the session-4 switches of
reference_dump.py (--no-zero-row), confirm_hits.py (--no-zero-row, --no-emulation) and exact_matching.py (the
event limit as an argument), on small codes (d = 3, 5) with small synthetic networks.  Nothing from NVIDIA is
imported or run, and no weight file is read.  About one to two minutes on Kaggle (estimate).

    the plan's numbers in the driver: the step limits of section 5 (540 minutes in all, also in the run script),
        R4.3's 180 minutes, R4.4's 20 minutes and 24 / 20 events, the plan's SHA-256 pin
    the declaration of earlier runs (SESSION4_EARLIER_RUNS.txt): read, and refused when malformed or missing
    the order of rule 4: fewest faults first, then evaluation order (family, basis, record)
    the verdicts per (hit, p), rule 5(a), the status of rule 3 and the exit codes on constructed inputs
    the file for NVIDIA's module: at most N distinct hits per basis (the first in evaluation order; the truncation
        counted), hit rows only, no all-zero row; NVIDIA's step skipped without hits; NVIDIA's passes counted apart,
        once
    R4.4's event limit: decided from the memory available (24 / 20), exact_matching's argument (21 events decided
        with 24, not with the default 20), the cross-check skipped above 20 events
    rule 4 end to end at d = 3 (a network built to fail): the search, R4.3 (rigorous) in rule 4's order with the
        passes counted apart and an exact resume, a time limit and a spent budget leaving hits 'not reached', R4.4
        with and without R4.3's re-evaluations, NVIDIA's module played by my copy on a dump without the zero row
        (confirm_hits.py --no-zero-row), the summary and its exit code
    reference_dump.py --no-zero-row (parsing and the layout of the auxiliary rows, without running NVIDIA's code)
    run_all.py's lists (session 4 runs every self-check, old and new)
    the inputs of session 4 when the code dataset carries them next to src/
    review round 3: the cap of rule 3 reached exactly as every family ends on its own is not a cut (a search at
        d = 3 filling the cap exactly, and one cut by the guard after an earlier run); without the hit file the
        summary's exit code is 14 (whether there are hits is not known), not 0; the run script reads the search's
        own exit code and its DEFECT / SCREEN_DISAGREES files after step 02, before step 03
    R4.3's memory guard (2026-11-20, after the first run): the readers of /proc, the limits, the guard's stop before
        and inside a certificate (checkpoint and results written, the cut the run script reads), a later start that
        makes the cut certificate once with the verdict of a run without the guard; the run script's restarts"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import types

import search4 as S4                       # first: screen_torch sets CUBLAS_WORKSPACE_CONFIG before torch is used
import numpy as np

import certify_interval as ci
import circuit
import confirm_hits
import exact_matching as em
import s3_common as C
import s4_rule4 as R
import s4_summary as SUM
import screen_torch as ST
import session4
from _util import read_json, sha256_file, write_json

XZ = ("X", "Z")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)


def _tmp():
    return tempfile.mkdtemp(prefix="ideaA_s4drv_test_")


def _hit(basis, record, family, n_faults, members=None, hit=(True, True), sym=4, obs=1, pre_L=0, res_w=2):
    return {"basis": basis, "record": record, "family": family, "n_faults": n_faults,
            "members": list(members if members is not None else range(record * 10, record * 10 + n_faults)),
            "symptom_weight": sym, "obs": obs, "pre_L": pre_L, "residual_weight": res_w, "margin_f64": 0.5,
            "per_p": {"0.006": {"HIT": bool(hit[0]), "pymatching_alone_correct": True, "pipeline_f64_correct": not hit[0]},
                      "0.003": {"HIT": bool(hit[1]), "pymatching_alone_correct": True, "pipeline_f64_correct": not hit[1]}}}


def _args(**kw):
    a = dict(status="test", reason="", rules_sha="", plan_sha="", plan_pin="", code_hash="", steps_tsv=None, flags=None,
             gpu="", minutes="", declared="0")
    a.update(kw)
    return types.SimpleNamespace(**a)


# ----------------------------------------------------------------------------

def test_the_plan_numbers_of_the_driver():
    limits = [v for _k, v in session4.STEP_LIMITS_MIN]
    assert limits == [15, 30, 240, 45, 180, 20, 10] and sum(limits) == 540
    assert R.R43_BUDGET_MIN == 180.0 and R.R44_LIMIT_MIN == 20.0
    assert R.R44_MAX_EVENTS_HIGH == 24 and R.R44_MAX_EVENTS_LOW == 20 == em.MAX_EVENTS
    assert R.R44_TABLE_PEAK_BYTES_24 == 700000000 and R.R44_MEMORY_NEEDED_BYTES == 4 * 700000000
    assert (1 << 24) * 2 * 8 < R.R44_TABLE_PEAK_BYTES_24          # the table itself; the peak adds the temporaries
    assert em.MAX_EVENTS_ALLOWED == 32 and 2 * em.MAX_EVENTS_ALLOWED <= 64   # the bound gamma_(N + 64)
    assert re.fullmatch(r"[0-9a-f]{64}", session4.PLAN4_SHA256)
    assert session4.NVIDIA_PASSES_PER_ROW == 5 and S4.NVIDIA_MAX_HITS == 2000 and S4.NVIDIA_MIN_ROWS == 256
    assert SUM.TAG == S4.DEFAULT_TAG and SUM.LEDGER_NAME == S4.LEDGER_NAME and SUM.PASSES_NAME == S4.PASSES_NAME
    assert session4.SEARCH_TAG == S4.DEFAULT_TAG and session4.PASSES_NAME == S4.PASSES_NAME       # round 2
    assert "nvidia-passes" in session4.COMMANDS and SUM.STOP_CODES == (10, 11, 13, 15)
    assert SUM.SEARCH_DIR == session4.SEARCH_DIR and SUM.PORT_CHECK_FILE == session4.PORT_CHECK_FILE
    assert SUM.FAM_CODE == S4.FAM_CODE and tuple(SUM.BASES) == tuple(S4.BASES)
    assert list(SUM.PS_KEYS) == [S4.pk(p) for p in S4.PLAN_PS]
    plan = os.path.join(ROOT, "PLAN_SESION_4.md")
    if os.path.isfile(plan):
        assert sha256_file(plan) == session4.PLAN4_SHA256, "PLAN_SESION_4.md is not the pinned plan"
    else:
        print("INFO PLAN_SESION_4.md not next to src/: its pin is checked in step 00")
    script = os.path.join(ROOT, "vm", "run_session4.sh")
    if os.path.isfile(script):
        with open(script, "r", encoding="utf-8") as f:
            text = f.read()
        want = {"SETUP_WINDOW_MIN": 15, "LIMIT_01": 30, "LIMIT_SEARCH": 240, "LIMIT_NVIDIA": 45, "LIMIT_R43": 180,
                "LIMIT_R44": 20, "LIMIT_SUMMARY": 10}
        for name, v in want.items():
            m = re.search(r"^%s=(\d+)" % (name,), text, re.M)
            assert m and int(m.group(1)) == v, (name, m.group(0) if m else None)
        # review round 2: the summary knows the stop code; NVIDIA's code gets the machine's own cuBLAS setting; its
        # passes are counted after it ran; R4.3 gets session3_inputs/ for family D's injection check
        for piece in ('--stop-code "${stop_code}"', 'write_summary "STOPPED" "$*" "${code}"', "restore_cublas",
                      "03e_nvidia_passes", 'r43 --out "${OUT}" --accurate "${ACC}" --s3-dir "${S3_DIR}"',
                      "NV_KILL_MARGIN_MIN=2", "CONF_RESERVE",
                      # coordinator 2026-11-20: the strict reading of plan section 5, and the checks not made
                      "STEP_LIMIT_FIRED=1", 'if [ "${STEP_LIMIT_FIRED}" = "1" ]; then',
                      "skipped*) INCOMPLETE=1; flag", "None|unreadable) INCOMPLETE=1; flag",
                      # 2026-11-20, after the first run: R4.3 started again after its memory guard, inside its limit
                      "R43_RESTART_MIN_MIN=4", "R43_PY_RESERVE_MIN=%d" % (int(R.R43_STEP_RESERVE_MIN),),
                      'R43_LEFT=$(( L_R43 - ( $(date +%s) - R43_T0 + 59 ) / 60 ))',
                      'run_step 04_r43 "${R43_LEFT}"', '[ "${LAST_RC}" = "6" ] || break',
                      '"%s"*) ;;' % (session4.R43_MEMORY_CUT_PREFIX,),
                      'json_get "${OUT}/rule4/%s" last certificates_finished_in_this_start' % (session4.R43_STARTS_FILE,),
                      "- R43_RESERVE_MIN - R43_PY_RESERVE_MIN )) -lt \"${R43_RESTART_MIN_MIN}\" ]; then",
                      'R43_RESULTS_FRESH=1                    # the last start was stopped by the guard'):
            assert piece in text, piece
        assert float(R.R43_STEP_RESERVE_MIN) == int(R.R43_STEP_RESERVE_MIN)
        # review round 3 (R2-R2-r2-m1): after step 02 the script reads the search's own exit code and tests its
        # DEFECT and SCREEN_DISAGREES files BEFORE deciding (timeout's 124 / 137 alone do not decide), before step 03;
        # (R1-R1-r2-m1) the cap reached and a family cut by the guard are flagged apart
        order = ["run_step 02_search", 'SEARCH_EXIT="$(json_get "${SEARCH_SUMMARY}" exit_code)"',
                 'if [ -f "${SEARCH_OUT}/${TAG}_SCREEN_DISAGREES.json" ]; then',
                 'elif [ -f "${SEARCH_OUT}/${TAG}_DEFECT.json" ]; then', 'case "${SEARCH_CODE}" in',
                 '  5) stop_session 13 ', 'json_get "${SEARCH_SUMMARY}" cap_cut', "run_step 03a_nvidia_rows"]
        at = [text.find(piece) for piece in order]
        assert all(i >= 0 for i in at) and at == sorted(at), list(zip(order, at))
    else:
        print("INFO vm/run_session4.sh not next to src/: its limits are not compared here")


def test_the_declaration_of_earlier_runs():
    P = session4.parse_declaration
    assert P("earlier_runs_of_session4: 0") == 0
    assert P("# first run of session 4\n\nearlier_runs_of_session4: 0\n") == 0
    assert P("earlier_runs_of_session4:2\n# a comment") == 2
    for bad in ("", "# nothing", "earlier_runs: 1", "earlier_runs_of_session4: -1", "earlier_runs_of_session4: one",
                "earlier_runs_of_session4: 1\nearlier_runs_of_session4: 1", "earlier_runs_of_session4 1"):
        try:
            P(bad)
        except ValueError:
            continue
        raise AssertionError("a malformed declaration was accepted: %r" % (bad,))
    tmp = _tmp()
    try:
        path = os.path.join(tmp, session4.DECLARATION_NAME)
        with open(path, "w", encoding="utf-8") as f:
            f.write("earlier_runs_of_session4: 0\n")
        assert session4.main(["declaration", "--file", path]) == 0
        assert session4.main(["declaration", "--file", os.path.join(tmp, "absent.txt")]) == session4.EXIT_USAGE
        with open(path, "w", encoding="utf-8") as f:
            f.write("earlier_runs_of_session4: yes\n")
        assert session4.main(["declaration", "--file", path]) == session4.EXIT_USAGE
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_order_of_rule_4():
    hits = {"X": [_hit("X", 5, "A", 6), _hit("X", 0, "S", 1), _hit("X", 2, "T", 4)],
            "Z": [_hit("Z", 9, "B", 3), _hit("Z", 1, "S", 1), _hit("Z", 3, "D", 3)]}
    assert [R.hit_id(h) for h in R.ordered_hits(hits)] == ["X:0", "Z:1", "Z:3", "Z:9", "X:2", "X:5"]
    ev = sorted(R.flat_hits(hits), key=R.evaluation_order_key)
    assert [R.hit_id(h) for h in ev] == ["X:0", "Z:1", "X:2", "Z:3", "X:5", "Z:9"]
    assert [R.hit_id(h) for h in R.flat_hits(hits)] == ["X:0", "X:2", "X:5", "Z:1", "Z:3", "Z:9"]
    try:
        R.flat_hits({"X": [_hit("X", 1, "S", 1), _hit("X", 1, "S", 1)]})
    except ValueError:
        pass
    else:
        raise AssertionError("a hit listed twice was accepted")
    # the search's two-path check covers the first hits_checked hits of each basis in record order
    summ = {"checks": {"X": {"two_paths": {"passed": True, "hits_checked": 2}}, "Z": {"two_paths": {"passed": False}}}}
    cov, note = R.two_path_coverage(summ, hits)
    assert cov == {"X:0", "X:2"} and "basis Z" in note
    cov, note = R.two_path_coverage({"checks": "skipped (signal)"}, hits)
    assert cov == set() and "did not run" in note


def _r43_item(h, holds, hit=(True, True)):
    return {"id": R.hit_id(h), "basis": h["basis"], "record": h["record"], "family": h["family"],
            "n_faults": h["n_faults"], "members": h["members"],
            "r43": {"holds": holds, "reason": None if holds is not None else "not reached: the step's time limit",
                    "min_margin_over_radius": 1e5, "max_radius": 1e-8},
            "reevaluation": None if holds is None else {"per_p": {"0.006": {"hit": hit[0]}, "0.003": {"hit": hit[1]}}}}


def test_the_verdicts_rule_5a_and_the_exit_codes_on_constructed_inputs():
    hA, hB, hC, hD = _hit("X", 0, "S", 1), _hit("X", 4, "D", 4), _hit("Z", 2, "A", 6), _hit("Z", 7, "B", 5)
    hits = {"X": [hA, hB], "Z": [hC, hD]}
    meta = {"rows": {"X": [{"record": 0, "members": hA["members"]}, {"record": 4, "members": hB["members"]}],
                     "Z": [{"record": 2, "members": hC["members"]}]}, "truncated": {"X": False, "Z": True}}
    conf = {"hits": {"X": [{"record": 0, "members": hA["members"], "per_p": {"0.006": {"confirmed_as_shipped": True},
                                                                          "0.003": {"confirmed_as_shipped": True}}},
                           {"record": 4, "members": hB["members"], "per_p": {"0.006": {"confirmed_as_shipped": False},
                                                                          "0.003": {"confirmed_as_shipped": True}}}],
                     "Z": [{"record": 2, "members": hC["members"], "per_p": {"0.006": {"confirmed_as_shipped": True},
                                                                          "0.003": {"confirmed_as_shipped": None}}}]}}
    r43 = {"items": [_r43_item(hA, True), _r43_item(hB, True), _r43_item(hC, True), _r43_item(hD, None)]}
    ok = {"holds": True, "decided": True}
    r44 = {"items": {"X:0": {"0.006": ok, "0.003": ok}, "X:4": {"0.006": ok, "0.003": ok},
                     "Z:2": {"0.006": ok, "0.003": {"holds": None, "decided": False, "reason": "more than 24 events (25)"}},
                     "Z:7": {"0.006": ok, "0.003": ok}}}
    look = SUM.r42_lookup(meta, conf)
    items = SUM.verdicts(hits, r43, r44, look)
    by = dict((it["id"], it) for it in items)
    # evaluation order: family S (X:0), D (X:4), A (Z:2), B (Z:7)
    assert [it["id"] for it in items] == ["X:0", "X:4", "Z:2", "Z:7"]
    assert by["X:0"]["demonstrated_at"] == ["0.006", "0.003"] and by["X:0"]["demonstrated_at_both_p"]
    assert by["X:4"]["per_p"]["0.006"]["verdict"] == "not demonstrated"
    assert by["X:4"]["per_p"]["0.006"]["failing_steps"] == [SUM.VERDICT_STEPS[1]]
    assert by["X:4"]["demonstrated_at"] == ["0.003"]
    assert by["Z:2"]["per_p"]["0.006"]["verdict"] == "demonstrated"
    assert by["Z:2"]["per_p"]["0.003"]["verdict"] == "not decided"
    assert set(by["Z:2"]["per_p"]["0.003"]["undecided_steps"]) == {SUM.VERDICT_STEPS[1], SUM.VERDICT_STEPS[3]}
    z7 = by["Z:7"]["per_p"]["0.006"]
    assert z7["verdict"] == "not decided" and "beyond the first" in z7["notes"]["R4.2"]
    assert "not reached" in z7["notes"]["R4.3"] and "search's double-precision record" in z7["notes"]["hit_from"]
    exhausted, _t = SUM.search_state(dict(_CHECKS_PASSED, finished=True, all_families_ended=True, cap_reached=False,
                                          ledger={}))
    assert exhausted
    assert SUM.rule5a(items, exhausted) == (True, None)
    assert SUM.session_code(_g(), items, True) == 21
    # nothing demonstrated: a hit 'not decided' makes 5(a) not decided; all decided 'not demonstrated' and the search
    # exhausted: no; the search not exhausted: not decided
    und = [dict(it, demonstrated_at=[], demonstrated_at_some_p=False) for it in items]
    r, why = SUM.rule5a(und, True)
    assert r is None and "not decided" in why
    nd = [{"id": "X:1", "demonstrated_at_some_p": False, "per_p": {"0.006": {"verdict": "not demonstrated"},
                                                                  "0.003": {"verdict": "not demonstrated"}}}]
    assert SUM.rule5a(nd, True) == (False, None)
    r, why = SUM.rule5a(nd, False)
    assert r is None and "not exhausted" in why
    assert SUM.rule5a([], True) == (False, None)
    assert SUM.session_code(_g(), nd, False) == 20 and SUM.session_code(_g(), [], False) == 0
    assert SUM.session_code(_g(confirm={"hard": ["REAL DIFFERENCE"]}), items, True) == 11
    assert SUM.session_code(_g(search={"rule2_violated": True}), [], None) == 11
    assert SUM.session_code(_g(search={"exit_code": 15}), [], None) == 15
    assert SUM.session_code(_g(port_check={"passed": False, "bases": {}}), [], None) == 15
    assert SUM.session_code(_g(search_defect={"defect": "x"}), [], None) == 13
    # rule 3
    ex, t = SUM.search_state(dict(_CHECKS_PASSED, finished=True, cap_reached=True, ledger={"cap": 500000}))
    assert ex and "CAP" in t
    ex, t = SUM.search_state({"finished": False, "all_families_ended": False, "stop_reason": "time limit of 228 min",
                              "families": {}})
    assert not ex and "NOT exhausted" in t
    ex, t = SUM.search_state(None)
    assert not ex
    # the members of the file for NVIDIA's module must be the hit's
    v, why = look("X", 0, [999], "0.006")
    assert v is None and "inconsistent" in why
    v, why = SUM.r42_lookup(None, None)("X", 0, hA["members"], "0.006")
    assert v is None and "not sent" in why


def _g(**kw):
    g = {"search": {}, "port_check": {}, "confirm": {}, "screen_disagrees": None, "search_defect": None,
         "rule4_defects": []}
    g.update(kw)
    return g


# the checks after the families passed on both bases (review round 2: rule 3 needs them)
_CHECKS_PASSED = {"configuration": {"bases": ["X", "Z"]},
                  "checks": {"X": {"two_paths": {"passed": True}}, "Z": {"two_paths": {"passed": True}}}}


def _write_search(out, summary, hits=True, defect=None):
    sd = os.path.join(out, SUM.SEARCH_DIR)
    os.makedirs(sd, exist_ok=True)
    write_json(os.path.join(sd, "%s_summary.json" % (SUM.TAG,)), summary)
    write_json(os.path.join(sd, SUM.LEDGER_NAME), {"weights_sha256": "w", "cap": 500000, "prior_evaluations": 48,
                                                   "evaluations_started": 10, S4.LEDGER_RUNS_KEY: 0})
    hp = os.path.join(sd, "%s_hits.json" % (SUM.TAG,))
    if hits:
        write_json(hp, {"hits_total": 0, "hits": {"X": [], "Z": []}, "per_basis": {"X": 0, "Z": 0}})
    elif os.path.isfile(hp):
        os.remove(hp)
    dp = os.path.join(sd, "%s_DEFECT.json" % (SUM.TAG,))
    if defect:
        write_json(dp, {"defect": defect, "when": "during the search (the checks after the search)"})
    elif os.path.isfile(dp):
        os.remove(dp)


def test_nothing_is_concluded_when_the_session_stopped():
    """Review round 2 (R2-R2-r1-M1, R2-R2-r1-m5): with a defect (or another stop) rule 3 and rule 5(a) are 'not
    decided'; a search whose checks after the families did not all pass, or that wrote no hit file, is not
    exhausted; without the hit file the summary says that whether there are hits is not known."""
    ended = dict(_CHECKS_PASSED, finished=True, all_families_ended=True, cap_reached=False, exit_code=0,
                 ledger={"cap": 500000, "total_counted": 499000, "allowance_left": 1000},
                 families={"D": {"X": {"evaluated": 0}, "Z": {"evaluated": 0}}},
                 bases={"X": {"evaluated": 5}, "Z": {"evaluated": 5}})
    tmp = _tmp()
    try:
        # the plain case: exhausted, no hit -> rule 5(a) no, exit 0
        _write_search(tmp, ended)
        code, S = SUM.summarize(tmp, _args())
        assert code == 0 and S["rule3"]["search_exhausted"] is True and S["rule5"]["a"] is False, (code, S["rule3"])
        # a defect found by the checks after the families (finished, every family ended, no hit): NOT DECIDED
        _write_search(tmp, dict(ended, exit_code=5, error="DEFECT: x"), defect="the two paths disagree")
        code, S = SUM.summarize(tmp, _args())
        assert code == 13 and S["rule5"]["a"] is None and S["rule3"]["search_exhausted"] is False, (code, S["rule3"])
        assert "NOT DECIDED" in S["rule3"]["text"] and "not decided" in S["rule5"]["a_reason"]
        with open(os.path.join(tmp, SUM.SUMMARY_TXT), "r", encoding="utf-8") as f:
            text = f.read()
        assert "RULE 5(a): a demonstrated case in the Accurate model (d = 13): NOT DECIDED" in text
        assert "exhausted; without a demonstrated case rule 3 stops" not in text
        # the run script stopped (e.g. 10, 11, 13, 15) without a file the summary sees: NOT DECIDED as well
        _write_search(tmp, ended)
        code, S = SUM.summarize(tmp, _args(stop_code="11"))
        assert code == 11 and S["rule5"]["a"] is None and S["rule3"]["search_exhausted"] is False
        # a defect of the file for NVIDIA's module (written into nvidia_plan.json): 13, not decided
        write_json(os.path.join(tmp, SUM.NVIDIA_PLAN_FILE), {"run": False, "defect": "an all-zero row"})
        code, S = SUM.summarize(tmp, _args())
        assert code == 13 and S["rule5"]["a"] is None
        os.remove(os.path.join(tmp, SUM.NVIDIA_PLAN_FILE))
        # the checks after the families did not run (killed during them) or did not all pass: not exhausted
        for bad in ({"checks": None}, {"checks": "skipped (signal)"},
                    {"checks": {"X": {"two_paths": {"passed": True}}}},
                    {"checks": {"X": {"two_paths": {"passed": True}}, "Z": {"two_paths": {"passed": True}}},
                     "families": {"D": {"X": {"evaluated": 3}, "Z": {"evaluated": 0}}}}):
            ex, t = SUM.search_state(dict(ended, **bad))
            assert ex is False and "NOT DECIDED" in t, (bad, t)
        ok = dict(ended, checks={"X": {"two_paths": {"passed": True}, "family_d_injection": {"passed": True}},
                                 "Z": {"two_paths": {"passed": True}}},
                  families={"D": {"X": {"evaluated": 3}, "Z": {"evaluated": 0}}})
        assert SUM.search_state(ok)[0] is True
        assert SUM.search_state(dict(ended, cap_reached=True, checks=None))[0] is False
        # no hit file: not exhausted, and whether there are hits is not known
        _write_search(tmp, dict(ended, finished=False, exit_code=None, stop_reason="killed"), hits=False)
        code, S = SUM.summarize(tmp, _args())
        assert S["rule3"]["search_exhausted"] is False and S["rule5"]["a"] is None and not S["hits_file_present"]
        with open(os.path.join(tmp, SUM.SUMMARY_TXT), "r", encoding="utf-8") as f:
            text = f.read()
        assert "whether there are hits is NOT KNOWN" in text and "no hit: NVIDIA" not in text
        assert any("no hit file" in t for t in S["incomplete"])
        # review round 3 (R2-R2-r2-m2): the exit code says the same as the text, not 0 'no hit'
        assert code == 14 and S["exit_code"] == 14 and S["exit_meaning"] == SUM.EXIT_TEXT[14] and S["hits_not_known"]
        assert "Exit code of this summary: 14 (" in text and "(no hit)" not in text
        assert SUM.search_state(ended, hits_file_present=False)[0] is False
        # before any candidate was counted (no ledger: stop rule 2, a refusal), there can be no hit, and it is said
        _write_search(tmp, {"exit_code": 2, "error": "refused: a test", "finished": False}, hits=False)
        os.remove(os.path.join(tmp, SUM.SEARCH_DIR, SUM.LEDGER_NAME))
        code, S = SUM.summarize(tmp, _args())
        with open(os.path.join(tmp, SUM.SUMMARY_TXT), "r", encoding="utf-8") as f:
            text = f.read()
        assert "the search counted no candidate" in text and "NOT KNOWN" not in text
        assert not any("no hit file" in t for t in S["incomplete"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_step_limit_of_the_search_is_not_exhausted():
    """Coordinator, 2026-11-20 (plan section 5 read literally: "If the search's step limit is reached, ... the search
    is then not exhausted"): when the last line of step 02 in steps.tsv is 124 or 137, the search is not exhausted
    even if it ended on its own after the signal; rule 3 is not applied, rule 5(a) is not decided without a
    demonstrated case and the summary's exit code is 14.  A later line of step 02 that did not fire decides."""
    ended = dict(_CHECKS_PASSED, finished=True, all_families_ended=True, cap_reached=False, exit_code=0,
                 ledger={"cap": 500000, "total_counted": 499000, "allowance_left": 1000},
                 families={"D": {"X": {"evaluated": 0}, "Z": {"evaluated": 0}}},
                 bases={"X": {"evaluated": 5}, "Z": {"evaluated": 5}})
    tmp = _tmp()
    try:
        _write_search(tmp, ended)
        tsv = os.path.join(tmp, "steps.tsv")
        assert SUM.step_limit_fired(None) is None and SUM.step_limit_fired(tsv) is None
        for rc in ("124", "137"):
            with open(tsv, "w", encoding="utf-8") as f:
                f.write("00_setup\t0\t60\n01_selfchecks\t0\t600\n02_search\t%s\t14400\n" % (rc,))
            assert SUM.step_limit_fired(tsv) == int(rc)
            code, S = SUM.summarize(tmp, _args(steps_tsv=tsv))
            assert code == 14 and S["exit_code"] == 14 and S["search_step_limit_fired"] == int(rc), (code, S["rule3"])
            assert S["rule3"]["search_exhausted"] is False and "NOT DECIDED" in S["rule3"]["text"]
            assert "step limit" in S["rule3"]["text"] and S["rule5"]["a"] is None
            assert S["incomplete"][0] == SUM.STEP_LIMIT_REASON % (int(rc),)
        with open(tsv, "a", encoding="utf-8") as f:
            f.write("02_search\t0\t900\n")
        assert SUM.step_limit_fired(tsv) is None
        code, S = SUM.summarize(tmp, _args(steps_tsv=tsv))
        assert code == 0 and S["rule3"]["search_exhausted"] is True and S["rule5"]["a"] is False, (code, S["rule3"])
        assert S["search_step_limit_fired"] is None
        assert SUM.session_code(_g(), [], None, fired=124) == 14 and SUM.session_code(_g(), [], False) == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_cap_reached_exactly_is_not_a_cut():
    """Review round 3 (R1-R1-r2-m1): budgets that fill the cap exactly, every family ending on its own, give
    cap_reached True and cap_cut False and a rule-3 text without 'cut' (no family was stopped by the guard), as the
    plan's own budgets do (they add up to the allowance).  The same budgets after an earlier run of session 4 that
    counted 5: the guard of rule 3 stops family S in basis Z (cap_cut True, 'the last family in the order was
    cut').  A summary without the key 'cap_cut' gets the same rule."""
    from test_search4 import _net
    net = _net(seed=11)
    tmp = _tmp()
    try:
        budgets = {"S": {"X": 12, "Z": 12}, "T": {"X": 0, "Z": 0}, "D": {"X": 0, "Z": 0}, "A": {"X": 0, "Z": 0},
                   "B": {"X": 0, "Z": 0}}
        cap = 24 + 48

        def run(name, **kw):
            out = os.path.join(tmp, name)
            cfg = S4.make_config(d=3, T=3, budgets=budgets, cap=cap, out=os.path.join(out, session4.SEARCH_DIR),
                                 tag=S4.DEFAULT_TAG, check_pins=False, cases=[], batch=5, checkpoint_min=0.0,
                                 margin=0.05, a_max_paths=5, a_max_runs=40, b_seeds=3, b_max_steps=3,
                                 two_path_sample=5, nvidia_min_rows=8, **kw)
            code, s = S4.run_search4(net, ST.TorchScreen(net, device="cpu"), cfg)
            assert code in (S4.EXIT_OK, S4.EXIT_HITS), (name, code, s.get("error"))
            return out, s

        # exactly at the cap: family S used its budget in both bases, T, D, A and B had none; nothing was cut
        out, s = run("exact")
        assert s["evaluated_total"] == 24 and s["ledger"]["allowance_left"] == 0, s["ledger"]
        assert s["cap_reached"] is True and s["cap_cut"] is False and s["all_families_ended"] is True, (
            s["stop_reason"], s["families"])
        assert s["stop_reason"] is None and s["finished"] is True
        assert all(s["families"]["S"][b]["end"] == "budget used" for b in XZ), s["families"]["S"]
        ex, t = SUM.search_state(s)
        assert ex is True and "cut" not in t and "no family was stopped by the guard" in t, t
        code, S = SUM.summarize(out, _args())
        assert S["rule3"]["search_exhausted"] is True and "cut" not in S["rule3"]["text"], S["rule3"]
        assert S["search"]["cap_cut"] is False and code in (0, 20), code
        with open(os.path.join(out, SUM.SUMMARY_TXT), "r", encoding="utf-8") as f:
            lines = [ln for ln in f.read().splitlines() if ln.startswith("RULE 3:")]
        assert len(lines) == 1 and "cut" not in lines[0], lines
        with open(os.path.join(out, session4.SEARCH_DIR, "%s_SUMMARY.txt" % (S4.DEFAULT_TAG,)), "r",
                  encoding="utf-8") as f:
            assert "(a family stopped by its guard: False)" in f.read()
        # an earlier run of session 4 counted 5 (its ledger travels): the guard stops family S in basis Z after 7
        pdir = os.path.join(tmp, "prior")
        os.makedirs(pdir)
        write_json(os.path.join(pdir, S4.LEDGER_NAME), {"weights_sha256": str(net.sha256), "cap": cap,
                                                        "prior_evaluations": 48, "evaluations_started": 5,
                                                        S4.LEDGER_RUNS_KEY: 0})
        out, s = run("cut", s4_prior_dir=pdir, earlier_run_declared=True, earlier_runs=1)
        assert s["evaluated_total"] == 19 and s["ledger"]["allowance_left"] == 0, s["ledger"]
        assert s["cap_reached"] is True and s["cap_cut"] is True and s["stop_reason"] == "cap of rule 3", s["stop_reason"]
        assert s["families"]["S"]["X"]["end"] == "budget used" and s["families"]["S"]["Z"]["done"] is False
        ex, t = SUM.search_state(s)
        assert ex is True and "(the last family in the order was cut" in t and "S Z" in t, t
        # a summary written without the key: the same rule
        old = dict((k, v) for k, v in s.items() if k != "cap_cut")
        assert SUM.cap_cut_of(old) is True
        assert SUM.cap_cut_of(dict(old, stop_reason=None, all_families_ended=True)) is False
        assert SUM.cap_cut_of(dict(old, stop_reason=None, all_families_ended=False)) is True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_file_for_nvidia_truncation_hit_rows_and_the_step_skipped_without_hits():
    tmp = _tmp()
    try:
        st = S4.build_state(3, 3, "X")
        sd = os.path.join(tmp, session4.SEARCH_DIR)
        os.makedirs(sd)
        # without hits: NVIDIA's step is skipped and says why
        code, plan = session4.nvidia_plan(tmp)
        assert code == session4.EXIT_NOTHING and plan["run"] is False and "not downloaded or run" in plan["reason"]
        assert read_json(os.path.join(tmp, session4.NVIDIA_PLAN_FILE))["run"] is False
        # five hits, at most three sent: the first three in evaluation order, repeated to at least 8 rows
        cfg = S4.make_config(d=3, T=3, out=sd, nvidia_max_hits=3, nvidia_min_rows=8, check_pins=False)
        search = types.SimpleNamespace(cfg=cfg, bases=["X"], states={"X": st}, out=sd, tag=S4.DEFAULT_TAG)
        sets = [(0,), (1,), (2,), (3,), (4,)]                  # single mechanisms: never an all-zero symptom
        hl = [{"record": 10 * i + 1, "members": list(s), "family": "S"} for i, s in enumerate(sets)]
        meta = S4.write_hits_for_nvidia(search, {"X": hl})
        assert meta["truncated"] == {"X": True} and meta["hits_sent_per_basis"] == {"X": 3} and meta["n_rows"] == 8
        full = read_json(os.path.join(sd, "%s_hits_for_nvidia.json" % (S4.DEFAULT_TAG,)))
        assert [r["record"] for r in full["rows"]["X"]] == [1, 11, 21]
        pc = S4.PassCounter(os.path.join(sd, S4.PASSES_NAME))
        code, plan = session4.nvidia_plan(tmp, passes=pc)
        assert code == 0 and plan["run"] and plan["n_rows"] == 8 and plan["bases"] == "X" and plan["distinct_hits_sent"] == 3
        assert plan["emulation"] is True and plan["nvidia_passes_planned"] == 8 * 1 * 2 * 5
        # review round 2, R2-R2-r1-m1: nothing is counted before NVIDIA's code ran; without its records nothing is
        # counted afterwards either, and it is said
        assert S4.PassCounter(os.path.join(sd, S4.PASSES_NAME)).counts() == {}
        code, res = session4.nvidia_passes(tmp)
        assert code == 0 and res["added_now"] == {} and any("no MANIFEST" in t for t in res["notes"]), res
        assert S4.PassCounter(os.path.join(sd, S4.PASSES_NAME)).counts() == {}
        code, plan = session4.nvidia_plan(tmp)                           # a re-run of the step keeps what was counted
        assert code == 0 and isinstance(plan["passes_counted"], dict)
        look = SUM.r42_lookup(full, None)
        v, why = look("X", 31, [3], "0.006")
        assert v is None and "beyond the first 3" in why
        v, why = look("X", 1, [0], "0.006")
        assert v is None and "did not run" in why
        # an all-zero row is refused (NVIDIA's code runs on hits only)
        npz = os.path.join(sd, "%s_hits_for_nvidia.npz" % (S4.DEFAULT_TAG,))
        with np.load(npz, allow_pickle=False) as z:
            arrays = dict((k, z[k].copy()) for k in z.files)
        arrays["dets_X"][2] = 0
        with open(npz, "wb") as f:
            np.savez(f, **arrays)
        full["file_sha256"] = sha256_file(npz)
        write_json(os.path.join(sd, "%s_hits_for_nvidia.json" % (S4.DEFAULT_TAG,)), full)
        code, plan = session4.nvidia_plan(tmp)
        assert code == session4.EXIT_DEFECT and "all-zero row" in plan["defect"], plan
        # the defect is written where the summary sees it (round 2): the session's code is then 13, nothing concluded
        assert "all-zero row" in read_json(os.path.join(tmp, session4.NVIDIA_PLAN_FILE))["defect"]
        assert SUM.stop_code(_g(nvidia_plan=read_json(os.path.join(tmp, session4.NVIDIA_PLAN_FILE)))) == 13
        assert session4.nvidia_passes(tmp)[0] == session4.EXIT_NOTHING
        # a file whose .npz is not the one its .json names is a defect too
        full["file_sha256"] = "0" * 64
        write_json(os.path.join(sd, "%s_hits_for_nvidia.json" % (S4.DEFAULT_TAG,)), full)
        code, plan = session4.nvidia_plan(tmp)
        assert code == session4.EXIT_DEFECT and "SHA-256" in plan["defect"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_event_limit_of_r44_and_the_memory_condition():
    assert R.max_events_from_memory(None)[0] == 20
    assert R.max_events_from_memory(2799999999)[0] == 20
    me, info = R.max_events_from_memory(2800000000)
    assert me == 24 and info["condition_holds"] and info["memory_needed_bytes"] == 2800000000
    assert R.max_events_from_memory(30 * 2 ** 30)[0] == 24
    assert R.mem_available_bytes("MemTotal: 100 kB\nMemAvailable:    3000000 kB\n") == 3000000 * 1024
    assert R.mem_available_bytes("MemTotal: 100 kB\n") is None
    print("INFO memory available on this machine: %s bytes -> R4.4 up to %d events"
          % (R.mem_available_bytes(), R.max_events_from_memory(R.mem_available_bytes())[0]))
    g = em.MatchingGraph(2, [0, 1], [-1, -1], [0, 1], [1.0, 2.0])
    assert em.MatchingOracle(graph=g).max_events == 20
    for bad in (0, 33):
        try:
            em.MatchingOracle(graph=g, max_events=bad)
        except ValueError:
            continue
        raise AssertionError("max_events=%d was accepted" % (bad,))
    circ = circuit.build_circuit(5, 5, "X", p=0.006)
    o20 = em.MatchingOracle.from_circuit(circ)
    o24 = em.MatchingOracle.from_circuit(circ, max_events=24)
    assert o20.max_events == 20 and o24.max_events == 24 and o24.discretisation["max_events"] == 24
    nd = o24.num_detectors
    reach = []
    for k in range(nd):
        dist = o24.distances_from(k)
        if np.isfinite(dist[2 * nd]) or np.isfinite(dist[2 * nd + 1]):
            reach.append(k)
        if len(reach) == 21:
            break
    assert len(reach) == 21
    a = o20.class_weights(events=reach, with_matching=False)
    b = o24.class_weights(events=reach, with_matching=False)
    assert not a["decided"] and "more than 20 events" in a["reason"]
    assert b["decided"] and np.isfinite(min(b["W"])), b
    dets = np.zeros(nd, dtype=np.uint8)
    dets[reach] = 1
    v24 = R.r44_one(o24, dets, 0, 0, dets)
    assert v24["decided"] is True and v24["max_events"] == 24 and "skipped" in v24["crosscheck_information"]
    v20 = R.r44_one(o20, dets, 0, 0, dets)
    assert v20["decided"] is False and v20["holds"] is None
    small = np.zeros(nd, dtype=np.uint8)
    small[reach[:4]] = 1
    v = R.r44_one(o24, small, 0, 0, small)
    assert v["decided"] is True and "s" in v["crosscheck_information"]


def _strip_zero_rows(dump):
    """The fake dump of test_search_multi made as reference_dump.py --no-zero-row would write it: no auxiliary row."""
    man_path = os.path.join(dump, "MANIFEST.json")
    man = read_json(man_path)
    man["no_zero_row"] = True
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(man, f)
    for case in man["cases"]:
        cpath = os.path.join(dump, case, "case.json")
        info = read_json(cpath)
        for b, binfo in info["bases"].items():
            binfo["n_aux"] = 0
            for name, st in binfo["variants"].items():
                st["n_aux"] = 0
                vd = os.path.join(dump, case, b, name)
                for fn in ("aux_decisions_packed.npy", "aux_residual.npy", "aux_preL.npy", "aux_pm_residual_pred.npy",
                           "aux_final_pred.npy", "aux_logits.npy"):
                    p = os.path.join(vd, fn)
                    np.save(p, np.load(p, allow_pickle=False)[:0])
        with open(cpath, "w", encoding="utf-8") as f:
            json.dump(info, f)


def test_rule_4_end_to_end_at_d3_on_a_network_built_to_fail():
    from test_search4 import _event_z_net
    from test_search_multi import _fake_hits_dump
    net = _event_z_net()
    ci.register("s4drv_test", net)
    tmp = _tmp()
    try:
        sd = os.path.join(tmp, session4.SEARCH_DIR)
        budgets = {"S": {"X": 60, "Z": 60}, "T": {"X": 0, "Z": 0}, "D": {"X": 0, "Z": 0}, "A": {"X": 20, "Z": 20},
                   "B": {"X": 10, "Z": 10}}
        cfg = S4.make_config(d=3, T=3, budgets=budgets, cap=180 + 48, out=sd, tag=S4.DEFAULT_TAG, check_pins=False,
                             cases=[], batch=16, checkpoint_min=0.0, margin=0.05, a_max_paths=5, a_max_runs=40, b_seeds=3,
                             b_max_steps=3, two_path_sample=5, nvidia_min_rows=8)
        code, s = S4.run_search4(net, ST.TorchScreen(net, device="cpu"), cfg)
        assert code == S4.EXIT_HITS and s["hits_total"] > 0 and s["finished"], (code, s.get("error"))
        hits = S4.load_hits(sd, S4.DEFAULT_TAG)
        summary = read_json(os.path.join(sd, "%s_summary.json" % (S4.DEFAULT_TAG,)))
        bases = [b for b in XZ if hits.get(b)]
        states = R.build_states(bases, d=3, T=3, check_pins=False)
        order = R.ordered_hits(hits)
        n = len(order)
        pc = S4.PassCounter(os.path.join(sd, S4.PASSES_NAME))
        before = pc.counts()
        # R4.3 in rule 4's order, the passes counted apart
        code, r43 = R.run_r43(tmp, net, "s4drv_test", states, hits, summary, pc)
        assert code == R.EXIT_OK and r43["complete"] and r43["n_hits"] == n, (code, r43.get("cut"))
        assert [e["id"] for e in r43["items"]] == [R.hit_id(h) for h in order]
        assert all(e["r43"]["holds"] in (True, False) and e["r43"]["f64_logits_inside"] is True for e in r43["items"])
        assert all(e["two_path"] in ("the search's check", "this step") for e in r43["items"])
        after = pc.counts()
        assert after.get("rule4_reevaluation", 0) - before.get("rule4_reevaluation", 0) == n
        assert after.get("r43_passes", 0) - before.get("r43_passes", 0) == 2 * n
        assert read_json(os.path.join(sd, S4.LEDGER_NAME))["evaluations_started"] == s["evaluated_total"]  # untouched
        for e in r43["items"]:
            assert e["reevaluation"]["symptom_weight"] == next(h for h in order if R.hit_id(h) == e["id"])["symptom_weight"]
        # an exact resume: nothing is certified again
        code, again = R.run_r43(tmp, net, "s4drv_test", states, hits, summary, pc)
        assert code == 0 and pc.counts().get("r43_passes") == after.get("r43_passes")
        assert [e["r43"]["holds"] for e in again["items"]] == [e["r43"]["holds"] for e in r43["items"]]
        # an earlier run's checkpoint that travels (session4_prior/) is adopted: nothing is certified again and the new
        # run has its own budget; one made with other arguments (another model name) is not used
        pdir = os.path.join(tmp, "prior")
        os.makedirs(pdir)
        shutil.copyfile(os.path.join(tmp, R.RULE4_DIR, R.R43_CKPT), os.path.join(pdir, R.R43_CKPT))
        before4 = pc.counts().get("r43_passes", 0)
        code, ad = R.run_r43(os.path.join(tmp, "later"), net, "s4drv_test", states, hits, summary, pc, prior_dir=pdir)
        assert code == 0 and ad["adopted_from_an_earlier_run"] and ad["certificate_seconds"] == 0.0, ad.get("cut")
        assert ad["certificate_seconds_of_earlier_runs"] > 0.0 and pc.counts().get("r43_passes", 0) == before4
        assert [e["r43"]["holds"] for e in ad["items"]] == [e["r43"]["holds"] for e in r43["items"]]
        ci.register("s4drv_other", net)
        code, other = R.run_r43(os.path.join(tmp, "other"), net, "s4drv_other", states, hits, summary, pc, prior_dir=pdir)
        assert code == 0 and not other["adopted_from_an_earlier_run"]
        assert pc.counts().get("r43_passes", 0) == before4 + 2 * n
        # a time limit, and a spent budget, leave every hit 'not reached'; the step still ends
        t2, t3 = os.path.join(tmp, "cut"), os.path.join(tmp, "budget")
        code, cut = R.run_r43(t2, net, "s4drv_test", states, hits, summary, pc, time_limit_min=1e-4)
        assert code == 0 and cut["step_ended"] and not cut["complete"] and cut["not_reached"] == n, cut["cut"]
        code, bud = R.run_r43(t3, net, "s4drv_test", states, hits, summary, pc, budget_min=0.0)
        assert code == 0 and bud["not_reached"] == n and "budget" in str(bud["cut"])
        # R4.4: with R4.3's re-evaluations, and (in the cut folder) with its own
        code, r44 = R.run_r44(tmp, states, hits, pc, 24, memory_info={"test": True})
        assert code == 0 and r44["complete"] and r44["n_hit_p"] == 2 * n and r44["reevaluated_in_this_step"] == 0
        n_decided = 0
        for e in r43["items"]:
            for q, v in r44["items"][e["id"]].items():
                assert v["decided"] in (True, False) and v["max_events"] == 24
                n_decided += int(bool(v["decided"]))
                if v["holds"]:
                    assert e["reevaluation"]["per_p"][q]["hit"], "R4.4 holds only where the pipeline fails and PM is right"
        assert n_decided > 0
        code, r44b = R.run_r44(t2, states, hits, pc, 24, net_loader=lambda: net)
        assert code == 0 and r44b["reevaluated_in_this_step"] == n
        assert all(r44b["items"][k][q]["holds"] == r44["items"][k][q]["holds"] for k in r44["items"] for q in r44["items"][k])
        # R4.2: NVIDIA's module played by my copy, on a dump without the zero-syndrome row
        npz = os.path.join(sd, "%s_hits_for_nvidia.npz" % (S4.DEFAULT_TAG,))
        hj = os.path.join(sd, "%s_hits_for_nvidia.json" % (S4.DEFAULT_TAG,))
        dump = _fake_hits_dump(os.path.join(tmp, "ref_nvidia"), net, {"d": 3, "T": 3, "ps": [0.006, 0.003]}, npz)
        _strip_zero_rows(dump)
        code, CS = confirm_hits.confirm(net, dump, npz, os.path.join(tmp, "confirm_nvidia"), 0.05, lp_mode="fp16",
                                        lp_bias="separate", hits_json=hj, ps=[0.006, 0.003], no_zero_row=True)
        assert code in (confirm_hits.EXIT_CONFIRMED, confirm_hits.EXIT_OK), (code, CS["hard"], CS["errors"], CS["incomplete"])
        assert not CS["hard"] and not CS["errors"] and not CS["incomplete"] and CS["no_zero_row"]
        assert all(r.get("zero_syndrome_decisions_equal_to_1") is None for c in CS["cases"].values()
                   for name, r in c["runs"].items() if name in ("fp64", "asshipped", "asshipped_nocompile"))
        # review round 2, R2-R2-r1-m1: NVIDIA's passes counted from its records after it ran (here the fake dump's),
        # and confirm_hits.py's; a second count adds nothing
        code, plan = session4.nvidia_plan(tmp)
        assert code == 0 and plan["run"]
        before_nv = S4.PassCounter(os.path.join(sd, S4.PASSES_NAME)).counts()
        assert not any(k.startswith("nvidia_") for k in before_nv), before_nv
        code, res = session4.nvidia_passes(tmp)
        nb, nr = len(plan["bases"].split(",")), int(plan["n_rows"])
        got = res["counted_from_the_records"]
        assert code == 0 and got["nvidia_hooked_rows"] == 2 * nb * 3 * nr, (got, nb, nr)
        assert got["nvidia_unmodified_program_rows"] == 2 * 2 * nb * nr and got["nvidia_compile_warmup_rows"] == 2 * nb * 2
        assert got["nvidia_runs_not_finished"] == 0
        assert got["confirm_hits_my_copy_f64"] == plan["distinct_hits_sent"] == got["confirm_hits_emulation_fp16"]
        after_nv = S4.PassCounter(os.path.join(sd, S4.PASSES_NAME)).counts()
        assert all(after_nv.get(k, 0) - before_nv.get(k, 0) == v for k, v in got.items()), (after_nv, got)
        code, res2 = session4.nvidia_passes(tmp)
        assert code == 0 and res2["added_now"] == {} and S4.PassCounter(os.path.join(sd, S4.PASSES_NAME)).counts() == after_nv
        # without the switch the zero-syndrome row is still asked for (sessions 2 and 3 unchanged): a program error
        code, CS2 = confirm_hits.confirm(net, dump, npz, os.path.join(tmp, "confirm_old"), 0.05, lp_mode=None,
                                         hits_json=hj, ps=[0.006, 0.003])
        assert CS2["errors"] and not CS2["hard"], (CS2["errors"], CS2["hard"])
        # the switch on a dump that does not say it was made without the row: incomplete and flagged
        man = read_json(os.path.join(dump, "MANIFEST.json"))
        man.pop("no_zero_row")
        with open(os.path.join(dump, "MANIFEST.json"), "w", encoding="utf-8") as f:
            json.dump(man, f)
        code, CS3 = confirm_hits.confirm(net, dump, npz, os.path.join(tmp, "confirm_flag"), 0.05, lp_mode=None,
                                         hits_json=hj, ps=[0.006, 0.003], no_zero_row=True)
        assert any("no_zero_row" in t for t in CS3["flags"]) and CS3["incomplete"], CS3["flags"]
        # the summary
        code, S = SUM.summarize(tmp, _args())
        assert code in (20, 21) and os.path.isfile(os.path.join(tmp, SUM.SUMMARY_TXT))
        assert S["hits_total"] == n and (code == 21) == (S["rule5"]["a"] is True)
        for it in S["hits"]:
            e43 = next(e for e in r43["items"] if e["id"] == it["id"])
            for q, v in it["per_p"].items():
                hitq = e43["reevaluation"]["per_p"][q]["hit"]
                r42 = next((x["per_p"].get(q, {}).get("confirmed_as_shipped") for x in CS["hits"].get(it["basis"], [])
                            if int(x["record"]) == it["record"]), None)
                r44v = r44["items"][it["id"]][q]
                want = C.verdict([("a", hitq), ("b", r42), ("c", e43["r43"]["holds"]),
                                  ("d", r44v["holds"] if r44v["decided"] else None)])["verdict"]
                assert v["verdict"] == want, (it["id"], q, v, want)
        print("INFO end to end at d = 3: %d hits; demonstrated %d; summary exit code %d" % (n, S["demonstrated_cases"], code))
        with open(os.path.join(tmp, SUM.SUMMARY_TXT), "r", encoding="utf-8") as f:
            text = f.read()
        assert "RULE 5(a)" in text and "RULE 3" in text and "THE 32-BIT SCREEN" in text and "R4.4: max events" in text
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_family_d_injection_of_the_d_hits_in_r43():
    """Review round 2, R2-R2-r1-m4: the hits of family D that the search's own fault-injection check did not cover
    are checked in the R4.3 step before any certificate (search4.check_placement, with a location table built
    there); a placement that does not give the hit's members is a defect; without the cases it is 'unchecked'."""
    from test_search4 import _cases, _frame, _net, _state, _table
    cases = S4.normalise_cases(_cases(3))
    found = None
    for basis in XZ:
        placer = S4.Placer(_frame(3, basis), _frame(5, basis), _table(5, basis))
        for c in [c for c in cases if c["basis"] == basis]:
            faults = placer.faults(c["members"])
            for (a, b, dt) in placer.domain(faults, (0, 0)):
                p = placer.place(faults, a, b, dt)
                if p["possible"]:
                    found = (basis, c, a, b, dt, list(p["members"]))
                    break
            if found:
                break
        if found:
            break
    if found is None:
        print("INFO no placement is possible from d = 3 to d = 5: the check of family D's injection in R4.3 is skipped")
        return
    basis, case, a, b, dt, members = found
    st = _state(5, basis)
    dd, oo = S4.dets_obs4(st, [tuple(members)])
    hit = {"basis": basis, "record": 7, "family": "D", "n_faults": len(members), "members": members,
           "case": case["id"], "placement": {"a": a, "b": b, "dt": dt}, "symptom_weight": int(dd.sum()),
           "obs": int(oo[0]), "pre_L": 0, "residual_weight": 0, "margin_f64": 0.5,
           "per_p": {"0.006": {"HIT": True}, "0.003": {"HIT": True}}}
    hits = {basis: [hit]}
    other = [m for m in range(st.n_mech) if m not in members][:len(members)]
    wrong = dict(hit, members=other)
    assert R.d_hits_unchecked({"checks": "skipped (signal)"}, hits) == hits
    assert R.d_hits_unchecked({"checks": {basis: {"family_d_injection": {"passed": True, "hits_checked": 1}}}}, hits) == {}
    assert R.d_hits_unchecked({"checks": {basis: {"family_d_injection": {"passed": True, "hits_checked": 0}}}},
                              hits) == hits
    assert R.d_hits_unchecked({"checks": None}, {basis: [dict(hit, family="A")]}) == {}
    rep = R.check_d_hits({basis: st}, hits, cases=cases, check_pins=False, src_d=3, src_T=3)
    assert rep["passed"] is True and rep["hits_checked"] == 1, rep
    assert R.check_d_hits({basis: st}, hits)["passed"] is None                       # no cases: unchecked, said
    try:
        R.check_d_hits({basis: st}, {basis: [wrong]}, cases=cases, check_pins=False, src_d=3, src_T=3)
    except R.Rule4Defect as exc:
        assert "FAMILY D'S INJECTION CHECK FAILED" in str(exc), str(exc)
    else:
        raise AssertionError("a family-D hit whose placement does not give its members was accepted")
    # in the R4.3 step: made before any certificate (a time limit of a few milliseconds leaves the certificates
    # 'not reached'); not made again when the search's check covered the hit; a failure stops the step
    net = _net(seed=21)
    ci.register("s4dcheck", net)
    tmp = _tmp()
    try:
        pc = S4.PassCounter(os.path.join(tmp, S4.PASSES_NAME))
        code, res = R.run_r43(tmp, net, "s4dcheck", {basis: st}, hits, {"checks": "skipped (signal)"}, pc,
                              time_limit_min=1e-4, d_cases=cases, check_pins=False, src_d=3, src_T=3)
        assert code == R.EXIT_OK and res["family_d_injection"]["passed"] is True and res["not_reached"] == 1, res
        code, res = R.run_r43(os.path.join(tmp, "covered"), net, "s4dcheck", {basis: st}, hits,
                              {"checks": {basis: {"two_paths": {"passed": True, "hits_checked": 1},
                                                  "family_d_injection": {"passed": True, "hits_checked": 1}}}},
                              pc, time_limit_min=1e-4)
        assert code == R.EXIT_OK and res["family_d_injection"]["needed"] is False
        code, res = R.run_r43(os.path.join(tmp, "nocases"), net, "s4dcheck", {basis: st}, hits, {"checks": None}, pc,
                              time_limit_min=1e-4)
        assert code == R.EXIT_OK and "UNCHECKED" in str(res["family_d_injection"]["unchecked"])
        try:
            R.run_r43(os.path.join(tmp, "wrong"), net, "s4dcheck", {basis: st}, {basis: [wrong]}, {"checks": None}, pc,
                      time_limit_min=1e-4, d_cases=cases, check_pins=False, src_d=3, src_T=3)
        except R.Rule4Defect:
            pass
        else:
            raise AssertionError("R4.3 went on with a family-D hit whose placement fails the injection check")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_memory_guard_of_r43():
    """2026-11-20, after the first run (its R4.3 process was killed by the machine at 33 min, its memory having grown
    with every certificate): session4.MemoryGuardClock stops R4.3 cleanly (s3_common.Stop of kind 'memory'), between
    certificates or inside one; the checkpoint and r43_results.json are written and the cut starts with
    session4.R43_MEMORY_CUT_PREFIX (the run script starts the step again on it); a later start makes the certificate
    that the guard cut from its start, once, with the verdict of a run without the guard; a further start makes
    nothing again."""
    from test_search4 import _net, _state
    G = session4
    # the readers of /proc
    assert G.rss_bytes("Name:\tpython\nVmRSS:\t    2048 kB\n") == 2048 * 1024
    assert G.mem_available_bytes("MemTotal: 10 kB\nMemAvailable:   7 kB\n") == 7 * 1024
    assert G.rss_bytes("VmRSS: x kB\n") is None and G.mem_available_bytes("nothing here") is None
    # the limits
    total = 32000000 * 1024
    mi = "MemTotal:       32000000 kB\n"
    assert G.r43_memory_limits(meminfo_text=mi)["rss_limit_bytes"] == min(G.R43_RSS_LIMIT_BYTES_MAX,
                                                                         int(G.R43_RSS_LIMIT_FRACTION * total))
    assert G.r43_memory_limits(rss_at_start=13 * 2 ** 30, meminfo_text=mi)["rss_limit_bytes"] == (
        13 * 2 ** 30 + G.R43_RSS_HEADROOM_BYTES)
    assert G.r43_memory_limits(rss_at_start=30 * 2 ** 30, meminfo_text=mi)["rss_limit_bytes"] == int(
        G.R43_RSS_LIMIT_FRACTION_HARD * total)
    assert G.r43_memory_limits(meminfo_text="")["rss_limit_bytes"] == G.R43_RSS_LIMIT_BYTES_MAX
    assert G.R43_MEMORY_CUT_PREFIX == "stopped by a %s" % (G.R43_MEMORY_STOP_KIND,)

    # the guard alone: at most one reading a second; the limit and the floor; the clock's own limit comes first
    class _Inner(object):
        limit = 0.0

        def check(self):
            pass

        def check_signal(self):
            pass

        def minutes(self):
            return 0.0

        def remaining_min(self):
            return float("inf")

    v = {"rss": 1, "avail": 10 ** 12, "reads": 0}

    def _rss():
        v["reads"] += 1
        return v["rss"]
    t = [0.0]
    g = G.MemoryGuardClock(_Inner(), 100, 50, rss_reader=_rss, avail_reader=lambda: v["avail"], every_s=1.0,
                           now=lambda: t[0])
    g.check()
    g.check_signal()
    assert v["reads"] == 1 and g.limit == 0.0 and g.remaining_min() == float("inf")
    v["rss"] = 101
    g.check()                                         # not read again inside the same second
    for when, rss, avail, words in ((2.0, 101, 10 ** 12, "above its limit"),
                                    (4.0, 1, 49, "below the floor")):
        t[0], v["rss"], v["avail"] = when, rss, avail
        try:
            g.check()
        except C.Stop as exc:
            assert exc.kind == G.R43_MEMORY_STOP_KIND and words in exc.reason, exc.reason
        else:
            raise AssertionError("the memory guard did not stop (%s)" % (words,))
    assert g.peak_rss == 101 and g.info()["checks"] == 3
    late = C.Clock(1.0)
    late.t0 -= 120.0                                  # two minutes into a one-minute limit
    try:
        G.MemoryGuardClock(late, 10 ** 15, 0, rss_reader=lambda: 1, avail_reader=lambda: None).check()
    except C.Stop as exc:
        assert exc.kind == "time", exc.kind
    else:
        raise AssertionError("the clock's own time limit did not stop the guard's check")

    # in R4.3 (s4_rule4.run_r43, unchanged) on one hit at d = 3
    basis = "X"
    st = _state(3, basis)
    members = [0, 1]
    dd, oo = S4.dets_obs4(st, [tuple(members)])
    hit = {"basis": basis, "record": 3, "family": "A", "n_faults": 2, "members": members,
           "symptom_weight": int(dd.sum()), "obs": int(oo[0]), "pre_L": 0, "residual_weight": 0, "margin_f64": 0.5,
           "per_p": {"0.006": {"HIT": True}, "0.003": {"HIT": True}}}
    hits = {basis: [hit]}
    net = _net(seed=21)
    ci.register("s4mem", net)

    def guard(trip_at):
        n = {"k": 0}

        def reader():
            n["k"] += 1
            return 10 ** 15 if n["k"] >= trip_at else 1
        return G.MemoryGuardClock(C.Clock(0.0), 10 ** 12, 0, rss_reader=reader, avail_reader=lambda: None,
                                  every_s=0.0), n
    tmp = _tmp()
    try:
        pc = S4.PassCounter(os.path.join(tmp, S4.PASSES_NAME))
        code, ref = R.run_r43(os.path.join(tmp, "ref"), net, "s4mem", {basis: st}, hits, {"checks": None}, pc)
        assert code == R.EXIT_OK and ref["complete"] and ref["items"][0]["r43"]["holds"] in (True, False), ref["cut"]
        # 1) between certificates (the check before the re-evaluation)
        g1, _n1 = guard(1)
        code, r1 = R.run_r43(tmp, net, "s4mem", {basis: st}, hits, {"checks": None}, pc, clock=g1)
        assert code == R.EXIT_NOT_FINISHED and str(r1["cut"]).startswith(G.R43_MEMORY_CUT_PREFIX), r1["cut"]
        assert r1["not_reached"] == 1 and not r1["step_ended"]
        assert os.path.isfile(os.path.join(tmp, R.RULE4_DIR, R.R43_CKPT))
        assert read_json(os.path.join(tmp, R.RULE4_DIR, R.R43_FILE))["cut"] == r1["cut"]
        # 2) inside the certificate (the first reading is between certificates, the second inside the rigorous pass)
        g2, n2 = guard(2)
        code, r2 = R.run_r43(tmp, net, "s4mem", {basis: st}, hits, {"checks": None}, pc, clock=g2)
        assert code == R.EXIT_NOT_FINISHED and n2["k"] == 2 and r2["not_reached"] == 1, (r2["cut"], n2)
        assert str(r2["cut"]).startswith(G.R43_MEMORY_CUT_PREFIX), r2["cut"]
        # 3) a start the guard does not stop makes the certificate from its start, once, with the reference's verdict
        before = pc.counts().get("r43_passes", 0)
        code, r3 = R.run_r43(tmp, net, "s4mem", {basis: st}, hits, {"checks": None}, pc, clock=guard(10 ** 9)[0])
        assert code == R.EXIT_OK and r3["complete"] and pc.counts().get("r43_passes", 0) - before == 2, r3["cut"]
        e3, eref = r3["items"][0]["r43"], ref["items"][0]["r43"]
        assert e3["holds"] == eref["holds"] and e3["min_margin_over_radius"] == eref["min_margin_over_radius"]
        assert e3["n_uncertain"] == eref["n_uncertain"]
        # 4) a further start makes nothing again (no check of the guard is even reached)
        after = pc.counts().get("r43_passes", 0)
        code, r4 = R.run_r43(tmp, net, "s4mem", {basis: st}, hits, {"checks": None}, pc, clock=guard(1)[0])
        assert code == R.EXIT_OK and r4["complete"] and pc.counts().get("r43_passes", 0) == after
        # the record of the starts that the run script reads (session4.record_r43_start)
        assert G.R43_STARTS_FILE.endswith(".json") and R.RULE4_DIR == "rule4"
        rdir = os.path.join(tmp, R.RULE4_DIR)
        lim = G.r43_memory_limits(meminfo_text=mi)
        for c_, res_, made, stop in ((R.EXIT_NOT_FINISHED, r2, 1, True), (R.EXIT_OK, r3, 2, False)):
            rec = G.record_r43_start(rdir, c_, res_, made, g, lim, stop, "2026-11-20T00:00:00Z")
        d = read_json(os.path.join(rdir, G.R43_STARTS_FILE))
        assert [s["start"] for s in d["starts"]] == [1, 2] and d["last"] == rec == d["starts"][-1]
        assert d["starts"][0]["certificates_finished_in_this_start"] == 0 and d["starts"][0]["stopped_by_the_memory_guard"]
        assert d["last"]["certificates_finished_in_this_start"] == 1 and d["last"]["hits_decided_after_this_start"] == 1
        assert d["last"]["memory"]["peak_rss_bytes"] == 101
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_reference_dump_no_zero_row_switch_without_running_nvidia():
    import reference_dump as RD                 # our own script; it imports nothing from NVIDIA at import time
    base = ["--repo", "r", "--weights", "accurate=w", "--out", "o"]
    assert RD.parse_args(base).no_zero_row is False
    a = RD.parse_args(base + ["--no-zero-row", "--shots-file", "f.npz", "--calib-shots", "0"])
    assert a.no_zero_row is True and a.calib_shots == 0
    assert RD.auxiliary_rows(0, False) == (1, 1) and RD.auxiliary_rows(5, False) == (6, 1)
    assert RD.auxiliary_rows(0, True) == (0, 0)
    e = RD._empty_set_result(np, 24, 4 * 3 * 3 * 3, (4, 3, 3, 3), (4, 3, 3, 3), np.float16)
    assert e["n"] == 0 and e["residual"].shape == (0, 24) and e["dec_packed"].shape == (0, 14)
    assert e["logits"].shape == (0, 4, 3, 3, 3) and e["logits"].dtype == np.float16 and e["inputs"].shape == (0, 4, 3, 3, 3)
    with open(os.path.join(SRC, "reference_dump.py"), "r", encoding="utf-8") as f:
        text = f.read()
    assert "--no-zero-row needs --shots-file and --calib-shots 0" in text


def test_run_all_runs_every_self_check_with_session4():
    import run_all
    assert run_all.S4_MODULES == ["test_screen_torch", "test_search4", "test_session4"]
    allm = run_all.MODULES + run_all.S3_MODULES + run_all.S4_MODULES
    assert run_all.modules_for(["--session3", "--session4"], {}) == (allm, set())
    assert run_all.modules_for([], {}) == (run_all.MODULES, set())
    assert run_all.modules_for(["test_session4"], {}) == (allm, {"test_session4"})


def test_the_inputs_of_session_4_when_the_dataset_carries_them():
    s3 = os.path.join(ROOT, "session3_inputs")
    decl = os.path.join(ROOT, session4.DECLARATION_NAME)
    if not os.path.isdir(s3):
        print("INFO session3_inputs/ not next to src/: the inputs are checked in step 00 (session4.py check-inputs)")
        return
    shas = S4.check_session3_inputs(s3)
    assert len(shas) == 5
    cases = S4.load_cases(os.path.join(s3, "section1_results.json"))
    assert len(cases) == 490 and sum(1 for c in cases if c["basis"] == "X") == 283
    ref = S4.load_transfer_reference(os.path.join(s3, "transfer_results.json"), d=13)
    assert len(ref) == 48
    if os.path.isfile(decl):
        with open(decl, "r", encoding="utf-8") as f:
            n = session4.parse_declaration(f.read())
        print("INFO the code dataset declares %d earlier runs of session 4" % (n,))
