#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pairs_conductor.py -- PRIVATE helper (in no deposit): decides and starts the next session of the pair study at d = 9
(E3c) of each fine-tuned model, from the hours each Kaggle account has free.  It computes no result: it reads, of a
session, only its status, its exit code and how many blocks are recorded.

    python -B pairs_conductor.py plan     # what it would do now (reads quota and statuses; changes nothing)
    python -B pairs_conductor.py step     # one round
    python -B pairs_conductor.py loop     # a round every 5 minutes, until every model is complete or stopped

Rules it keeps (the checks of pairs_tool.py and of the builder stay in force as well)
  * nothing before orchestrator/UNBLINDED.txt and before `not_before_utc` of conductor.json;
  * a model starts only after its timing session ended normally; every later session continues the last one;
  * registration, Section 8.7: a session is pushed only if the reported remaining quota is at least 1.25 x its
    expected hours;
  * Kaggle takes a session's hours off the reported quota only when the session ends, so the hours of the sessions
    that still run under an account (pair sessions, A0 lists, evaluation sessions) are subtracted first, and the
    session's own cap must fit in what is left;
  * priority: the registered measurements first (under the second account no pair session starts before the first of
    the A0 sessions named in conductor.json is pushed, and the hours of the others stay reserved); then the models in
    the order of conductor.json (the hours the first model still needs under an account stay reserved for it);
  * a session that did not end normally stops its model (file ALARM_<label>.txt; remove it to go on);
  * from `not_before_utc` on it also starts orchestrator/work/account2_chain/account2_chain.sh for the A0 sessions of
    conductor.json that are not collected yet (that script keeps every check of the study tools and can be started
    again at any time); before that time the loop sleeps and calls nothing.
The loop is started by the study's watchdog (scheduled task) while CONDUCTOR_ON.txt exists in this folder, so it
comes back after a restart of the PC.
"""
import datetime as dt
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pairs_tool as T          # noqa: E402

PY = sys.executable
CFG = os.path.join(HERE, "conductor.json")
LOG = os.path.join(HERE, "conductor.log")
BUILDER = os.path.join(T.ROOT, "kaggle", "notebook_pairs_d9_model", "build_pairs_model.py")
TOOL = os.path.join(HERE, "pairs_tool.py")
N_BLOCKS = 568
SEC_PER_BLOCK = 255.0           # per card, the audit's measured rate on T4; replaced by the model's own when known
START_MIN = 17.0                # set-up and cross-check before the first block
END_MIN = 15.0                  # merge, summary and archive after the last block
SLACK = 1.06
MIN_D, MAX_D = 90, 630
FINISH_MIN = 8.0                # expected minutes after the driver's deadline
CAP_MIN = 20.0                  # the entry file's cap is the driver's deadline + 20 min
GOOD = "the driver ended normally"
A0_EXPECTED_H = {6: 9.0, 7: 9.3, 8: 3.0}        # push_e2_a0.py --plan (session-hours)
OPEN_FACTOR = 1.15              # hours counted for a session that still runs: expected x this


def now():
    return dt.datetime.now(dt.timezone.utc)


def say(text):
    line = "[%s] %s" % (now().strftime("%Y-%m-%dT%H:%MZ"), text)
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def need_minutes(blocks_left, sec_per_block=SEC_PER_BLOCK):
    """Driver minutes that finish `blocks_left` blocks with two cards."""
    return int(math.ceil(START_MIN + (blocks_left / 2.0) * sec_per_block / 60.0 * SLACK + END_MIN))


def blocks_in(driver_min, sec_per_block=SEC_PER_BLOCK):
    """Blocks a session of `driver_min` minutes records with two cards (lower estimate)."""
    return 2 * int(max(0.0, driver_min - START_MIN - END_MIN / 3.0) * 60.0 / (sec_per_block * SLACK))


def expected_h(driver_min):
    return (driver_min + FINISH_MIN) / 60.0


def cap_h(driver_min):
    return (driver_min + CAP_MIN) / 60.0


def fit(need_d, reported, committed, reserve):
    """The longest session (driver minutes) that needs no more than need_d and keeps both quota rules; 0 if none."""
    if reported is None:
        return 0
    free = reported - committed - reserve
    d = min(MAX_D, need_d, int(math.floor(free * 60.0 - CAP_MIN)), int(math.floor(reported / 1.25 * 60.0 - FINISH_MIN)))
    return d if d >= min(need_d, MIN_D) else 0


def choose(model, others_reserve, quota, committed, last_account):
    """(account, driver minutes) of the model's next session, or None.  Pure: no call, no file.
    model: {"accounts": [...], "left": blocks without record, "sec": seconds per block}
    others_reserve: {account: hours reserved for work of higher priority}; quota, committed: {account: hours}."""
    need_d = min(MAX_D, need_minutes(model["left"], model["sec"]))
    cands = []
    for n in model["accounts"]:
        d = fit(need_d, quota.get(n), committed.get(n, 0.0), others_reserve.get(n, 0.0))
        if d:
            cands.append((d + (45 if n == last_account else 0), d, n))     # a move costs about 20-45 minutes
    if not cands:
        return None
    _score, d, n = max(cands)
    return n, d


def model_state(cfg_model, rows):
    """What the rows say of a model: its sessions in order, the last result, the blocks recorded."""
    label = cfg_model["label"]
    pushes = [r for r in rows if r.get("event") == "pairs_push" and r.get("label") == label]
    results = {r["name"]: r for r in rows if r.get("event") == "pairs_result"}
    built = [r for r in rows if r.get("event") == "pairs_built" and r.get("label") == label]
    dropped = set(r["name"] for r in rows if r.get("event") == "pairs_build_dropped")
    done, sec, prev = 0, SEC_PER_BLOCK, 0
    for p in pushes:
        r = results.get(p["name"])
        if r and r.get("status") == GOOD and r.get("mode") != "timing" and r.get("blocks_recorded") is not None:
            got = int(r["blocks_recorded"]) - prev
            if got >= 20 and r.get("minutes"):          # the model's own rate, per card, from a real session
                s = (float(r["minutes"]) - START_MIN - END_MIN / 3.0) * 60.0 / (got / 2.0)
                sec = min(400.0, max(200.0, s))
            prev = int(r["blocks_recorded"])
            done = prev
    return {"label": label, "tag": cfg_model["tag"], "accounts": cfg_model["accounts"], "pushes": pushes,
            "results": results, "done": done, "left": N_BLOCKS - done, "sec": sec,
            "pending_build": next((b for b in reversed(built) if b["name"] not in dropped
                                   and not any(p["name"] == b["name"] for p in pushes)), None),
            "n_built": len(built),
            "complete": any(r.get("event") == "pairs_model_complete" and r.get("label") == label for r in rows)}


def eval_rows():
    try:
        with open(T.P.EVAL_LEDGER, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    except OSError:
        return []


def other_committed(n, cfg, accs):
    """Hours of sessions of the other tools that still run under account n (not yet off the reported quota), and
    whether the gate of the second account is open (the first A0 session of conductor.json is pushed or collected)."""
    rows, h, gate, busy = eval_rows(), 0.0, True, 0
    suffix = "_account2" if n == 2 else ""
    built, pushed, closed = {}, set(), set()
    for r in rows:
        e = r.get("event", "")
        if e == "kaggle_eval_built" + suffix and (n == 2 or r.get("mode") == "t4"):
            built[r.get("session")] = r
        elif e == "kaggle_eval_push" + suffix:
            pushed.add(r.get("session"))
        elif e in ("kaggle_eval_collected" + suffix, "kaggle_eval_abandoned" + suffix):
            closed.add(r.get("session"))
    for s, r in built.items():
        if s in pushed and s not in closed:
            h += OPEN_FACTOR * float(r.get("expected_h") or 9.0)
            busy += 1
    if n == 2:
        ks = [int(k) for k in cfg.get("a0_sessions_account2", [])]
        a0_pushed = set(int(r.get("session", -1)) for r in rows if r.get("event") == T.P.ACCOUNT2_EVENT)
        for i, k in enumerate(ks):
            collected = os.path.isdir(os.path.join(T.ROOT, "runs", "e2_a0", "session%d" % k, "attempt1"))
            if collected:
                continue
            if k in a0_pushed:
                st, _out = accs[2].status(k)
                if st not in T.ENDED:
                    h += OPEN_FACTOR * A0_EXPECTED_H.get(k, 10.0)
                    busy += 1
            else:
                h += OPEN_FACTOR * A0_EXPECTED_H.get(k, 10.0)      # reserved until it is pushed
                if i == 0:
                    gate = False
    return h, gate, busy


CHAIN_DIR = os.path.join(T.ROOT, "orchestrator", "work", "account2_chain")
BASH = os.path.join(T.ROOT, "orchestrator", "tools", "winbin", "bash.exe")
CHAIN_STARTS = os.path.join(HERE, "a0_chain_starts.txt")
MAX_CHAIN_STARTS = 12


def chain_running():
    """True when a chain script of the second account is alive (one at a time), or when that cannot be told."""
    try:
        p = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "Get-CimInstance Win32_Process | ForEach-Object { $_.CommandLine }"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    except Exception:                                          # noqa: BLE001
        return True
    if p.returncode != 0:
        return True
    return any(("account2_chain.sh" in l or "account2_e3a_chain.sh" in l) for l in (p.stdout or "").splitlines())


def start_a0_chain(cfg):
    """Starts the chain of the A0 sessions of the second account when some are not collected and no chain runs."""
    ks = [int(k) for k in cfg.get("a0_sessions_account2", [])
          if not os.path.isdir(os.path.join(T.ROOT, "runs", "e2_a0", "session%d" % int(k), "attempt1"))]
    if not ks or not cfg.get("start_a0_chain", False) or chain_running():
        return
    n = len(open(CHAIN_STARTS).read().split()) if os.path.isfile(CHAIN_STARTS) else 0
    if n >= MAX_CHAIN_STARTS:
        if n == MAX_CHAIN_STARTS:
            say("ALARMA A0: the chain of the second account was started %d times and sessions %s are still not "
                "collected; not started again" % (n, ks))
            open(CHAIN_STARTS, "a").write("x\n")
        return
    env = dict(os.environ)
    env["PATH"] = os.path.dirname(BASH) + os.pathsep + env.get("PATH", "")
    with open(os.path.join(CHAIN_DIR, "stdout.log"), "a") as fo:
        subprocess.Popen([BASH, os.path.join(CHAIN_DIR, "account2_chain.sh")] + [str(k) for k in ks], cwd=T.ROOT,
                         stdout=fo, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                         creationflags=0x00000200 | 0x08000000, close_fds=True)
    open(CHAIN_STARTS, "a").write("x\n")
    say("the chain of the second account was started for the A0 sessions %s" % ks)


def run_tool(*args):
    p = subprocess.run([PY, "-B", TOOL] + list(args), capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=7200)
    out = [l for l in (p.stdout or "").splitlines() if l.strip()]
    return p.returncode, (out[-1][:300] if out else (p.stderr or "")[-300:])


def alarm(label, text):
    with open(os.path.join(HERE, "ALARM_%s.txt" % label), "a", encoding="utf-8", newline="\n") as f:
        f.write("[%s] %s\n" % (now().strftime("%Y-%m-%dT%H:%MZ"), text))
    say("ALARMA %s: %s" % (label, text))


def step(act):
    cfg = json.load(open(CFG, encoding="utf-8"))
    if not os.path.isfile(T.UNBLINDED):
        say("nothing to do: orchestrator/UNBLINDED.txt does not exist")
        return False
    start = dt.datetime.strptime(cfg["not_before_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    if act and now() >= start:
        start_a0_chain(cfg)
    accs = {1: T.account(1), 2: T.account(2)}
    quota = {n: T.P.read_quota(accs[n].env) for n in accs}
    rows = T.rows()
    states = [model_state(m, rows) for m in cfg["models"]]
    committed, gates, others, running = {}, {}, {}, {1: [], 2: []}
    for n in accs:
        committed[n], gates[n], others[n] = other_committed(n, cfg, accs)
        committed[n] += float(cfg.get("extra_reserve_h", {}).get(str(n), 0.0))
    status = {}
    for s in states:                                          # the pair sessions that still run
        if s["pushes"]:
            p = s["pushes"][-1]
            n = 1 if p["account"] == T.LABELS[1] else 2
            st, _out = accs[n].kernel_status("%s/%s" % (accs[n].name, p["name"]))
            status[p["name"]] = st
            if st not in T.ENDED and st != "NOT_FOUND":
                committed[n] += float(p.get("cap_h") or 11.0)
                running[n].append(p["name"])
    say("quota reported: first %s h, second %s h; hours of sessions still running or reserved: first %.2f, second %.2f"
        % (quota[1], quota[2], committed[1], committed[2]))
    all_done = True
    reserve = {1: 0.0, 2: 0.0}                                # hours kept for the models of higher priority
    for s in states:
        label = s["label"]
        if s["complete"]:
            continue
        all_done = False
        if os.path.isfile(os.path.join(HERE, "ALARM_%s.txt" % label)):
            say("%s: stopped by an alarm (ALARM_%s.txt)" % (label, label))
            continue
        if not s["pushes"]:
            say("%s: waiting for its timing session" % label)
            continue
        last = s["pushes"][-1]
        n_last = 1 if last["account"] == T.LABELS[1] else 2
        st = status.get(last["name"])
        if st not in T.ENDED:
            left_after = max(0, s["left"] - blocks_in(last.get("driver_min") or 0, s["sec"]))
            if left_after and n_last in s["accounts"]:        # what this model will still need here, by the 1.25 rule
                reserve[n_last] += 1.25 * expected_h(min(MAX_D, need_minutes(left_after, s["sec"])))
            say("%s: %s is %s" % (label, last["name"], st or "unreadable"))
            continue
        res = s["results"].get(last["name"])
        if res is None:
            if not act:
                say("%s: would collect the small results of %s (%s)" % (label, last["name"], st))
                continue
            rc, line = run_tool("result", last["name"], "--account", str(n_last))
            say("%s: %s" % (label, accs[n_last].mask(line)))
            if rc != 0:
                alarm(label, "the small results of %s could not be collected (session %s)" % (last["name"], st))
                continue
            rows = T.rows()
            s = model_state(next(m for m in cfg["models"] if m["label"] == label), rows)
            res = s["results"][last["name"]]
        if st != "COMPLETE" or res.get("status") != GOOD or res.get("driver_exit_code") != 0:
            alarm(label, "%s ended as %s / %r / exit code %r" % (last["name"], st, res.get("status"),
                                                                 res.get("driver_exit_code")))
            continue
        if res.get("mode") != "timing" and s["left"] == 0 and res.get("blocks_without_record") == 0:
            if act:
                T.add_row({"event": "pairs_model_complete", "label": label, "last_notebook": last["name"]})
            say("MODELO COMPLETO %s: %d of %d blocks recorded, last notebook %s" % (label, s["done"], N_BLOCKS,
                                                                                    last["name"]))
            continue
        if now() < start:
            say("%s: %d blocks recorded; next session not before %s" % (label, s["done"], cfg["not_before_utc"]))
            continue
        usable = {n: quota[n] for n in s["accounts"] if n != 2 or gates[2]}
        pick = choose(s, reserve, usable, committed, n_last)
        if pick is None:
            say("%s: %d blocks left; no account has the hours for a session now" % (label, s["left"]))
            reserve[n_last] += 1.25 * expected_h(min(MAX_D, need_minutes(s["left"], s["sec"])))
            continue
        n, d = pick
        if len(running[n]) + others[n] >= 2:
            say("%s: both GPU slots of %s are in use; waiting" % (label, T.LABELS[n]))
            reserve[n] += 1.25 * expected_h(d)
            continue
        pb = s["pending_build"]
        if pb and (pb["account"] != T.LABELS[n] or pb["driver_min"] > d or pb["driver_min"] < d - 45):
            if act:
                T.add_row({"event": "pairs_build_dropped", "name": pb["name"], "why": "the hours changed"})
            pb = None
        name = pb["name"] if pb else "ideaa-pairs-d9-%s-run%d" % (s["tag"], s["n_built"] + 1)
        d = pb["driver_min"] if pb else d
        say("%s: next session %s under %s, %d driver minutes (%d blocks left, about %d fit)"
            % (label, name, T.LABELS[n], d, s["left"], min(s["left"], blocks_in(d, s["sec"]))))
        if not act:
            continue
        if not pb:
            prior = ["--prior", last["name"]]
            if n != n_last:                                   # the state goes to the other account first
                slug = "ideaa-pairs-d9-%s-st%d" % (s["tag"], s["n_built"] + 1)
                rc, line = run_tool("state-move", last["name"], "--from", str(n_last), "--to", str(n), "--slug", slug)
                say("%s: %s" % (label, accs[n].mask(accs[n_last].mask(line))))
                if rc == 1:
                    continue                                  # the dataset is not ready yet: next round
                if rc != 0:
                    alarm(label, "the state of %s could not be moved to %s" % (last["name"], T.LABELS[n]))
                    continue
                prior = ["--prior-dataset", slug]
            p = subprocess.run([PY, "-B", BUILDER, "--label", label, "--mode", "dual", "--name", name, "--account",
                                str(n), "--driver-min", str(d)] + prior, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=900)
            if p.returncode != 0:
                alarm(label, "the notebook %s could not be built: %s" % (name, (p.stdout + p.stderr)[-200:]))
                continue
            T.add_row({"event": "pairs_built", "name": name, "label": label, "account": T.LABELS[n], "driver_min": d,
                       "prior": prior})
        rc, line = run_tool("push", name, "--account", str(n), "--hours", "%.2f" % expected_h(d),
                            "--committed", "%.2f" % (committed[n] + reserve[n]))
        say("%s: %s" % (label, accs[n].mask(line)))
        if rc == 0:
            committed[n] += cap_h(d)
            running[n].append(name)
            left_after = max(0, s["left"] - blocks_in(d, s["sec"]))
            if left_after:                                    # what this model will still need, kept from the next ones
                reserve[n] += 1.25 * expected_h(min(MAX_D, need_minutes(left_after, s["sec"])))
        elif rc != 4:                                         # 4: both slots in use, tried again next round
            alarm(label, "the push of %s was refused or failed (rc=%d)" % (name, rc))
    return all_done


def main(argv=None):
    cmd = (argv or sys.argv[1:] or ["plan"])[0]
    if cmd == "plan":
        step(False)
        return 0
    if cmd == "step":
        step(True)
        return 0
    if cmd == "loop":
        pidf = os.path.join(HERE, "conductor.pid")
        open(pidf, "w").write(str(os.getpid()))
        say("conductor started (pid %d)" % os.getpid())
        while True:
            try:
                cfg = json.load(open(CFG, encoding="utf-8"))
                t0 = dt.datetime.strptime(cfg["not_before_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
                if now() < t0:                                 # before the start time: no call at all
                    time.sleep(min(300.0, max(5.0, (t0 - now()).total_seconds())))
                    continue
                if step(True):
                    say("every model is complete: the conductor ends")
                    return 0
            except Exception as exc:                          # noqa: BLE001  (a failed call must not end the loop)
                say("round failed (%s: %s); next round in 5 minutes" % (type(exc).__name__, str(exc)[:200]))
            time.sleep(300)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
