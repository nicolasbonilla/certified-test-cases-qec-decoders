# -*- coding: utf-8 -*-
"""
auto_dispatch.py -- an unattended loop (every few minutes) that performs the steps a human would otherwise trigger by
hand, using ONLY the reviewed tools (kaggle_eval.py, push_e2_a0.py, preemption_note.py) and the Kaggle CLI, and that
STOPS (writes orchestrator/AUTO_DISPATCH_STOP.txt and exits) on anything unexpected.  Each cycle:

  notes      the attempt-history note (preemption_note.py --write) of every verified training job that has none;
  collect    every pushed evaluation session that Kaggle reports COMPLETE: download into runs/kaggle_eval/<S>/
             attempt1.partial, rename to attempt1 only when SESSION_MANIFEST.json and FILES.sha256 are there, then
             kaggle_eval.py collect; a session that is not DONE or left tasks not done STOPS the loop (a human looks),
             except a FULL E1 stopped at the deadline for which collect recorded an e1_split_decided row: its parts
             (one CPU session each) are then built by `cpu` below; a PART not done always stops the loop;
  models     when an evaluable verified model (eval_queue.models: the same filter as the dataset builder) is not yet in
             the recorded weights dataset: kaggle_eval.py dataset --build, check that MODELS_MANIFEST.json packaged every
             expected label, `datasets version -q`, dataset-recorded; then
  cpu        when Kaggle reports the dataset exactly "ready": fill Kaggle CPU slots (at most 5 queued/running sessions,
             counting sessions known to run after an abandon) with kaggle_eval.py cpu --build (its own choice: one E1
             alone per session, A2/A3 first -- for a split label its next E1 part; then E3b; then E3c singles), push,
             recorded (merging the parts is left to a human: merge_e1_parts.py);
  a0         when the newest A0 E2 session is COMPLETE: download (manifest session == k, every FILES.sha256 hash, status
             DONE, every list ok), rename; then, if no other Kaggle GPU session may run (no unresolved Kaggle training
             push in ledger.jsonl, no open T4 evaluation session, the next kernel does not exist yet) build session k+1
             with push_e2_a0.py and push it ONLY if push_e2_a0 printed "quota remaining ... : ok"; record it.

It never opens SEALED_DO_NOT_OPEN, never prints results or file sizes, never pushes a kernel whose metadata is not
private, never writes orchestrator/ledger.jsonl itself (preemption_note.py appends its own note rows), and runs as a
single instance (orchestrator/AUTO_DISPATCH.lock).  Log: orchestrator/logs/auto_dispatch.log (and stdout).
    python -B orchestrator/tools/auto_dispatch.py [--interval-min 5] [--max-a0-session 5] [--once]
         [--assume-running c002@2026-12-08T01:00Z,c003@2026-12-08T01:00Z]
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

TOOLS = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
USER = "KAGGLE_ACCOUNT"
DATASET = USER + "/ideaa-p6-eval-models"
ARM_RE = re.compile(r"^train-(a[1-5]|a3l2sp|a3pct)-s(\d{4})(?:-f(\d+))?-(ws2s|rep)$")
MAX_CPU_SESSIONS = 5                  # Kaggle's concurrent CPU sessions (review M4)
UNREADABLE_STOP_S = 2 * 3600          # a kernel status unreadable this long stops the loop (review m6)
DATASET_UPLOAD_TIMEOUT_S = 7200       # review m7
DEFAULT_ASSUME_RUNNING = "c002@2026-12-08T01:00Z,c003@2026-12-08T01:00Z"   # abandoned but may still run (review M4)


class Cfg(object):
    def __init__(self, root):
        self.root = os.path.abspath(root)
        o = os.path.join(self.root, "orchestrator")
        self.ledger = os.path.join(o, "ledger.jsonl")
        self.eval_ledger = os.path.join(o, "eval_ledger.jsonl")
        self.stop = os.path.join(o, "AUTO_DISPATCH_STOP.txt")
        self.lock = os.path.join(o, "AUTO_DISPATCH.lock")
        self.logfile = os.path.join(o, "logs", "auto_dispatch.log")
        self.ke = os.path.join(TOOLS, "kaggle_eval.py")
        self.pa = os.path.join(TOOLS, "push_e2_a0.py")
        self.pn = os.path.join(TOOLS, "preemption_note.py")


CFG = Cfg(os.path.dirname(os.path.dirname(TOOLS)))
UNREADABLE = {}                       # kernel -> first time its status could not be read (this process)
ASSUME_RUNNING = {}                   # session -> datetime until which it is counted as running
STATUS_CACHE = {}                     # kernel -> status read in the current cycle (cleared at each cycle start)
RATE_PAUSE_MIN = (30, 60)             # pause after a Kaggle 429: first, maximum (doubles while it repeats)
RATE_LIMITED_THIS_CYCLE = [None]      # last 429 text seen in the current cycle
OUTPUT_PROBE = {}                     # kernel -> last time its output was probed while statuses were rate-limited
OUTPUT_PROBE_EVERY_S = 3600
OUTPUT_PROBE_AFTER_H = 3.0            # never probe a session pushed less than this long ago


class Stopped(SystemExit):
    pass


class RateLimited(Exception):
    """Kaggle answered 429 Too Many Requests to a status read during the cycle; the loop then pauses longer.
    In that cycle a rate-limited status is 'RATE_LIMITED': it never leads to an A0 push, it counts as a running CPU
    session, and a session's output may be probed instead (probe_due).
    (2026-12-08: status reads of ~10 kernels every 5 min, plus an outside watcher, hit Kaggle's limit for hours; the
    loop then stopped after 2 h of 'unreadable' status although nothing was wrong with the sessions.)"""


def now():
    return dt.datetime.now(dt.timezone.utc)


def utc():
    return now().strftime("%Y-%m-%d %H:%MZ")


def log(m):
    line = "[%s] %s" % (utc(), m)
    print(line, flush=True)
    try:
        os.makedirs(os.path.dirname(CFG.logfile), exist_ok=True)
        with open(CFG.logfile, "a", encoding="utf-8") as f:           # review m8
            f.write(line + "\n")
    except OSError:
        pass


def stop(why):
    with open(CFG.stop, "w", encoding="utf-8") as f:
        f.write("%s %s\n" % (utc(), why))
    log("STOP: " + why)
    raise Stopped(3)


def run(cmd, cwd=None, timeout=1800):
    """(rc, text); rc None = timed out (review M1/M8: utf-8, errors replaced, never raises on a timeout)."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        p = subprocess.run(cmd, cwd=cwd or CFG.root, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return None, "TIMEOUT after %d s: %s" % (timeout, " ".join(cmd[:6]))
    out = "\n".join(l for l in ((p.stdout or "") + (p.stderr or "")).splitlines() if "outdated" not in l)
    return p.returncode, out


def last_line(out):
    ls = [l for l in (out or "").splitlines() if l.strip()]
    return ls[-1][:240] if ls else ""


def rows(path):
    """append-only ledger rows; a broken line stops the loop (review m5)."""
    if not os.path.exists(path):
        return []
    out, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for l in f:
            l = l.strip()
            if not l:
                continue
            try:
                out.append(json.loads(l))
            except ValueError:
                bad += 1
    if bad:
        stop("%d unreadable line(s) in %s" % (bad, os.path.relpath(path, CFG.root)))
    return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def private(folder):
    try:
        return json.load(open(os.path.join(folder, "kernel-metadata.json"), encoding="utf-8")).get("is_private") is True
    except (OSError, ValueError):
        return False


def kernel_status(slug):
    """'COMPLETE', 'RUNNING', ... ; 'NOT_FOUND' if Kaggle says the kernel does not exist; None if unreadable.
    Read at most once per cycle (STATUS_CACHE); a 429 raises RateLimited (no push follows in that cycle)."""
    if slug in STATUS_CACHE:
        return STATUS_CACHE[slug]
    rc, out = run([PY, "-m", "kaggle", "kernels", "status", "%s/%s" % (USER, slug)], timeout=300)
    m = re.search(r"KernelWorkerStatus\.([A-Z_]+)", out or "")
    if m:
        UNREADABLE.pop(slug, None)
        STATUS_CACHE[slug] = m.group(1)
        return m.group(1)
    if re.search(r"\b429\b|Too Many Requests", out or "", re.I):
        RATE_LIMITED_THIS_CYCLE[0] = last_line(out)
        STATUS_CACHE[slug] = "RATE_LIMITED"
        return "RATE_LIMITED"
    if rc is not None and re.search(r"\b404\b|not found", out or "", re.I):
        UNREADABLE.pop(slug, None)
        STATUS_CACHE[slug] = "NOT_FOUND"
        return "NOT_FOUND"
    first = UNREADABLE.setdefault(slug, now())
    if (now() - first).total_seconds() > UNREADABLE_STOP_S:                # review m6
        stop("status of %s unreadable for more than 2 h (last: %s)" % (slug, last_line(out)))
    return None


OUTPUT_PROBE_AFTER_E1_H = 10.8        # sessions holding an E1 task are padded to ~10.9 h: no earlier probe


def has_e1_task(session):
    return any(str(t).startswith("e1__") for r in rows(CFG.eval_ledger)
               if r.get("event") == "kaggle_eval_built" and r.get("session") == session for t in r.get("task_ids") or [])


def probe_due(slug, pushed_utc, after_h=None):
    """while status reads are rate-limited (429), a session's output may be fetched instead, at most once an hour and
    never sooner than OUTPUT_PROBE_AFTER_H after its push.  What is fetched is accepted only through the same checks
    as a normal download (manifest + FILES.sha256 + collect / DONE), so a still-running session is simply retried."""
    try:
        t = dt.datetime.strptime(str(pushed_utc), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return False
    if (now() - t).total_seconds() < (OUTPUT_PROBE_AFTER_H if after_h is None else after_h) * 3600:
        return False
    last = OUTPUT_PROBE.get(slug)
    if last is not None and (now() - last).total_seconds() < OUTPUT_PROBE_EVERY_S:
        return False
    OUTPUT_PROBE[slug] = now()
    return True


def files_ok(folder):
    """every line of FILES.sha256 (paths relative to its folder) matches (review m10)."""
    sums = [os.path.join(d, f) for d, _, fs in os.walk(folder) for f in fs if f == "FILES.sha256"]
    if len(sums) != 1:
        return False
    base = os.path.dirname(sums[0])
    for line in open(sums[0], encoding="utf-8"):
        if not line.strip():
            continue
        h, rel = line.rstrip("\n").split("  ", 1)
        p = os.path.join(base, *rel.split("/"))
        if not os.path.isfile(p) or sha256(p) != h:
            return False
    return True


def manifest(folder):
    man = [os.path.join(d, f) for d, _, fs in os.walk(folder) for f in fs if f == "SESSION_MANIFEST.json"]
    return json.load(open(man[0], encoding="utf-8")) if len(man) == 1 else None


def pid_alive(pid):
    try:
        if os.name == "nt":
            p = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid, "/NH"], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=60)
            return str(pid) in (p.stdout or "")
        os.kill(pid, 0)
        return True
    except Exception:  # noqa: BLE001
        return False


def acquire_lock():
    """single instance (review M7): O_EXCL lock file with the PID; a lock whose PID is not alive is stale and replaced."""
    for _ in range(2):
        try:
            fd = os.open(CFG.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as f:
                f.write("%d %s\n" % (os.getpid(), utc()))
            return True
        except FileExistsError:
            try:
                pid = int(open(CFG.lock, encoding="utf-8").read().split()[0])
            except (OSError, ValueError, IndexError):
                pid = -1
            if pid > 0 and pid_alive(pid):
                return False
            log("stale lock (pid %s not running) replaced" % pid)
            os.remove(CFG.lock)
    return False


def release_lock():
    try:
        if open(CFG.lock, encoding="utf-8").read().split()[0] == str(os.getpid()):
            os.remove(CFG.lock)
    except (OSError, IndexError):
        pass


def tools():
    sys.path.insert(0, TOOLS)
    import eval_queue as Q
    import kaggle_eval as K
    return Q, K, Q.Ctx(CFG.root)


# ============================================================================================================ steps
def step_notes():
    have = {r.get("job") for r in rows(CFG.ledger) if r.get("event") == "note"
            and str(r.get("by", "")).startswith("orchestrator/tools/preemption_note.py")}
    for r in rows(CFG.ledger):
        j = r.get("job")
        if r.get("event") == "verified" and ARM_RE.match(str(j)) and j not in have:
            rc, out = run([PY, "-B", CFG.pn, j, "--write"])
            if rc != 0:                                                     # review m3
                stop("preemption_note.py failed for %s: %s" % (j, last_line(out)))
            have.add(j)
            log("attempt-history note written for %s" % j)


def killed_full_e1_split(session, M):
    """2026-12-08 (c006): the task ids of a collected session that is not DONE only because FULL E1 tasks were stopped
    at the deadline, each of whose labels now has an e1_split_decided row (kaggle_eval.py collect records one) -- the
    loop goes on and builds the parts.  Anything else (a part not done, another status, a task missing from the
    manifest, no split decision) returns None: the loop stops for a human, as before."""
    L = rows(CFG.eval_ledger)
    col = [r for r in L if r.get("event") == "kaggle_eval_collected" and r.get("session") == session]
    if not col or not col[-1].get("not_ok") or M.get("status") != "PARTIAL" or col[-1].get("status") != "PARTIAL":
        return None                                                         # review m3: the expected status only
    split = {r.get("label") for r in L if r.get("event") == "e1_split_decided"}
    tasks = M.get("tasks") or {}
    table = [t.get("id") for v in (M.get("task_table") or {}).values() for t in v]
    if any(t not in tasks for t in table):
        return None
    if sorted(t for t, rec in tasks.items() if (rec or {}).get("status") != "ok") != sorted(col[-1]["not_ok"]):
        return None                                                         # review m3: exactly those tasks not ok
    out = []
    for tid in col[-1]["not_ok"]:
        rec = tasks.get(tid) or {}
        lab = str(rec.get("label"))
        if not (rec.get("kind") == "e1" and tid == "e1__%s" % lab and rec.get("status") == "killed_at_deadline"
                and lab in split):
            return None
        out.append(tid)
    return out


NOTED = set()                         # e1 notes already logged by this process (review m2: each logged once)


def step_e1_notes():
    """review m2: what the loop cannot do about split E1s is logged (once per process): every part done -> the merge
    is pending (a human runs merge_e1_parts.py); a part not done and nothing left to build -> a human records a new
    split; a full E1 not ok without a split -> a human decides (e1-split or --rebuild-failed)."""
    _Q, K, ctx = tools()
    S = K.sessions(ctx)
    ds = K.dataset_state(ctx)
    if not ds:
        return
    notes = []
    for lab in sorted(ds.get("models") or {}):
        full = "e1__%s" % lab
        if full in S["done"]:
            continue
        if lab not in S["splits"]:
            if full in S["not_ok"] and full not in S["open_tasks"]:
                notes.append("E1 of %s ended %s and is not rebuilt automatically: a human records a split (kaggle_eval.py "
                             "e1-split --label %s --reason ...) or rebuilds it (cpu --tasks e1:%s --rebuild-failed)"
                             % (lab, S["not_ok"][full], lab, lab))
            continue
        parts = K.e1_parts_of(S, lab)
        covered = {c for t, cs in parts.items() if t in S["done"] for c in cs}
        if covered == set(K.e1_required(ds, lab)):
            notes.append("E1 of %s: all parts done, merge pending (python -B orchestrator/tools/merge_e1_parts.py "
                         "--label %s)" % (lab, lab))
            continue
        nxt = ["e1__%s__%s" % (lab, p["part"]) for p in S["splits"][lab].get("parts", [])]
        buildable = [t for t in nxt if t not in S["done"] and t not in S["open_tasks"] and t not in S["not_ok"]]
        running = [t for t in parts if t in S["open_tasks"]]
        failed = sorted(t for t in parts if t in S["not_ok"])
        if failed and not buildable and not running:
            notes.append("E1 of %s: part(s) %s not done; nothing more can be built: a human records a new split "
                         "(kaggle_eval.py e1-split --label %s --parts ... --reason ...)"
                         % (lab, ", ".join("%s (%s)" % (t, S["not_ok"][t]) for t in failed), lab))
    for n in notes:
        if n not in NOTED:
            NOTED.add(n)
            log(n)


def collect_counts(out):
    m = re.search(r"(\d+) task\(s\) recorded, (\d+) not done", out or "")
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def step_collect():
    L = rows(CFG.eval_ledger)
    closed = {r.get("session") for r in L if r.get("event") in ("kaggle_eval_collected", "kaggle_eval_abandoned")}
    for r in L:
        if r.get("event") != "kaggle_eval_push" or r.get("session") in closed:
            continue
        s, kern = r["session"], r["kernel"]
        slug = kern.split("/", 1)[1]
        st = kernel_status(slug)
        if st in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
            stop("evaluation session %s ended %s (look at its log, then abandon --force or rerun by hand)" % (s, st))
        probing = st == "RATE_LIMITED" and probe_due(slug, r.get("time_utc"),
                                                     OUTPUT_PROBE_AFTER_E1_H if has_e1_task(s) else None)
        if st != "COMPLETE" and not probing:
            continue
        base = os.path.join(CFG.root, "runs", "kaggle_eval", s)
        att = os.path.join(base, "attempt1")
        if not os.path.exists(att):
            part = att + ".partial"
            if os.path.exists(part):
                shutil.rmtree(part)                                         # an incomplete earlier download
            os.makedirs(part)
            rc, out = run([PY, "-m", "kaggle", "kernels", "output", kern, "-p", part], timeout=3600)
            have = [f for _d, _s, fs in os.walk(part) for f in fs]
            if rc != 0 or "SESSION_MANIFEST.json" not in have or "FILES.sha256" not in have:     # review M6
                if probing:
                    shutil.rmtree(part)
                    log("status of %s unreadable (429); its output is not available yet (rc=%s); probe again in "
                        "1 h" % (s, rc))
                else:
                    log("download of %s incomplete (rc=%s); kept as .partial, retry next cycle" % (s, rc))
                continue
            os.rename(part, att)
        rel = os.path.relpath(att, CFG.root)
        rc, out = run([PY, "-B", CFG.ke, "collect", "--session", s, "--path", rel])
        if rc != 0:
            stop("collect of %s refused (%s); if it asks for the kernel source: python -m kaggle kernels pull %s -p "
                 "runs/kaggle_eval/%s/pulled, check it, then collect --pulled-path by hand"
                 % (s, last_line(out), kern, s))                            # review m1: no automatic pull
        ok_n, not_done = collect_counts(out)
        M = manifest(att) or {}
        if ok_n is not None and not_done and M.get("status") != "DONE":
            split = killed_full_e1_split(s, M)
            if split:                                                       # rebuilt as parts, never retried whole
                log("session %s collected: E1 %s stopped at the deadline; recorded as split (e1_split_decided): its "
                    "parts are built as CPU slots free up%s" % (s, ", ".join(split), "; PAD EXCEEDED (possible timing "
                                                                "leak, report)" if M.get("pad_exceeded") else ""))
                continue
        if ok_n is None or M.get("status") != "DONE" or not_done:          # review B1: never rebuild blindly
            stop("session %s collected with status %r and %s task(s) not done: a human looks before anything is "
                 "rebuilt" % (s, M.get("status"), not_done))
        log("session %s collected: %d task(s) recorded%s" % (s, ok_n, "; PAD EXCEEDED (possible timing leak, report)"
                                                            if M.get("pad_exceeded") else ""))


def dataset_ready():
    """review m2/M3: rc 0 and the last line exactly 'ready'; a network error is simply 'not ready yet'."""
    rc, out = run([PY, "-m", "kaggle", "datasets", "status", DATASET], timeout=300)
    return rc == 0 and last_line(out).strip().lower() == "ready"


def step_models():
    Q, _K, ctx = tools()
    expected = set(Q.models(ctx))                                           # review B2: the dataset builder's filter
    ds_rows = [r for r in rows(CFG.eval_ledger) if r.get("event") == "kaggle_eval_dataset"]
    if not ds_rows:
        stop("no recorded dataset version: the first version is created by hand")
    missing = sorted(expected - set(ds_rows[-1].get("models") or {}))
    if missing:
        rc, out = run([PY, "-B", CFG.ke, "dataset", "--build"], timeout=3600)
        m = re.search(r"built (kaggle[\\/]dataset_eval_models[\\/]build[\\/]v\d+)", out or "")
        if rc != 0 or not m:
            stop("dataset build failed: %s" % last_line(out))
        folder = os.path.join(CFG.root, m.group(1))
        packaged = set((json.load(open(os.path.join(folder, "MODELS_MANIFEST.json"), encoding="utf-8")).get("models")
                        or {}))
        absent = [l for l in missing if l not in packaged]
        if absent:                                                          # review B2: never version in a loop
            stop("verified model(s) %s were not packaged (local weights or FINAL.json missing/mismatched); build "
                 "folder %s left unpushed" % (absent, m.group(1)))
        meta = open(os.path.join(folder, "dataset-metadata.json"), encoding="utf-8").read()
        if re.search(r'"isPrivate"\s*:\s*false|public', meta, re.I):
            stop("dataset metadata not private")
        rc, out = run([PY, "-m", "kaggle", "datasets", "version", "-p", ".", "-q", "-m", "auto: " + ",".join(missing)],
                      cwd=folder, timeout=DATASET_UPLOAD_TIMEOUT_S)
        if rc is None:
            stop("dataset version upload timed out: state unknown")       # review M1
        if rc != 0 or "Dataset version is being created" not in out:     # review M2
            stop("dataset version push failed: %s" % last_line(out))
        rc, out = run([PY, "-B", CFG.ke, "dataset-recorded", "--folder", m.group(1)])
        if rc != 0:
            stop("dataset-recorded failed: %s" % last_line(out))
        log("dataset version pushed for %s" % ",".join(missing))
    if not dataset_ready():
        log("dataset not reported ready yet; CPU sessions next cycle")
        return
    split_upfront()
    fill_cpu_slots()


SPLIT_UPFRONT_RE = re.compile(r"^(A3|A4)_\d{4}$")
SPLIT_REFUSED = set()


def split_upfront():
    """2026-12-08 (operational, recorded in the deviations log): the full E1 of A3_1101 and of A4_1101 each ran past
    the 10.75-h session deadline, so the E1 of every other main A3/A4 model is run as parts from the start (the
    default split) instead of losing a session to a full run first.  Only a label of the recorded dataset with no
    split row and no E1 task built yet; e1-split itself refuses anything else.  A refusal is logged, not a stop."""
    L = rows(CFG.eval_ledger)
    ds = [r for r in L if r.get("event") == "kaggle_eval_dataset"]
    labels = sorted(l for l in ((ds[-1].get("models") or {}) if ds else {}) if SPLIT_UPFRONT_RE.match(l))
    split = {r.get("label") for r in L if r.get("event") == "e1_split_decided"}
    built = set()
    for r in L:
        if r.get("event") == "kaggle_eval_built":
            for t in r.get("task_ids") or []:
                m = re.match(r"^e1__(.+?)(?:__p\d+)?$", str(t))
                if m:
                    built.add(m.group(1))
    for lab in labels:
        if lab in split or lab in built or lab in SPLIT_REFUSED:
            continue
        rc, out = run([PY, "-B", CFG.ke, "e1-split", "--label", lab, "--reason",
                       "split from the start: the full E1 of A3_1101 and A4_1101 ran past the 10.75-h deadline"])
        if rc != 0:
            SPLIT_REFUSED.add(lab)                                          # logged once per process
            log("e1-split of %s refused: %s" % (lab, last_line(out)))
        else:
            log("E1 of %s split into parts from the start" % lab)


def next_session_name():
    n = 0
    for r in rows(CFG.eval_ledger):
        for v in (str(r.get("session", "")), str(r.get("kernel", ""))):
            m = re.search(r"(?:^|ideaa-evalm-)c(\d+)$", v)                 # review M4: c(\d+)$, built ones included
            if m:
                n = max(n, int(m.group(1)))
    return "c%03d" % (n + 1)


def cpu_running():
    """queued/running CPU evaluation sessions (pushed, not closed) + sessions known to still run after an abandon;
    an unreadable status counts as running."""
    L = rows(CFG.eval_ledger)
    closed = {r.get("session") for r in L if r.get("event") in ("kaggle_eval_collected", "kaggle_eval_abandoned")}
    n = 0
    for r in L:
        if r.get("event") == "kaggle_eval_push" and r.get("mode") == "cpu" and r.get("session") not in closed:
            st = kernel_status(str(r["kernel"]).split("/", 1)[1])
            if st in ("QUEUED", "RUNNING", None, "RATE_LIMITED"):
                n += 1
    n += sum(1 for s, until in ASSUME_RUNNING.items() if now() < until)
    return n


def push_and_record(folder, push_cmd, record_cmd, what):
    """review M1/M5: a timeout or an unexpected answer between push and record stops the loop."""
    if not private(folder):
        stop("%s: kernel not private" % what)
    rc, out = run(push_cmd, cwd=folder, timeout=1800)
    if rc is None:
        stop("push of %s timed out: state unknown (check `kaggle kernels status` before recording by hand)" % what)
    if "successfully pushed" in (out or "").lower():
        rc2, out2 = run(record_cmd)
        if rc2 != 0:
            stop("%s pushed but recording failed: %s" % (what, last_line(out2)))
        if "not valid dataset sources" in out.lower():                    # review M5
            stop("%s pushed and recorded, but Kaggle reported dataset sources not valid: check the kernel" % what)
        return True, out
    return False, out


def fill_cpu_slots():
    _Q, _K, _ctx = tools()
    busy = cpu_running()
    while busy < MAX_CPU_SESSIONS:
        s = next_session_name()
        rc, out = run([PY, "-B", CFG.ke, "cpu", "--session", s, "--build"])
        low = (out or "").lower()
        if rc != 0:
            if "does not report the dataset" in low:                       # review M3: kaggle_eval's own refusal text
                log("dataset not ready for kaggle_eval; CPU sessions next cycle")
                return
            stop("cpu build failed: %s" % last_line(out))
        if "nothing to run" in low:
            return
        folder = os.path.join(CFG.root, "kaggle", "notebook_eval_models", "build", s)
        built = [r for r in rows(CFG.eval_ledger) if r.get("event") == "kaggle_eval_built" and r.get("session") == s]
        if "built " not in out or not built or not os.path.isfile(os.path.join(folder, "kernel-metadata.json")):
            stop("cpu build of %s gave no build record (review m9): %s" % (s, last_line(out)))
        tasks = ",".join(built[-1].get("task_ids") or [])
        ok, pout = push_and_record(folder, [PY, "-m", "kaggle", "kernels", "push", "-p", ".", "--timeout", "41400"],
                                   [PY, "-B", CFG.ke, "recorded", "--session", s], "CPU session %s" % s)
        if not ok:
            if "session count" in (pout or "").lower() or "maximum" in (pout or "").lower():
                rc, aout = run([PY, "-B", CFG.ke, "abandon", "--session", s, "--reason",
                                "push refused by Kaggle (CPU session limit); never pushed; rebuilt later"])
                if rc != 0:                                                 # review M4
                    stop("abandon of never-pushed %s failed: %s" % (s, last_line(aout)))
                log("Kaggle CPU session limit reached: %s not pushed (abandoned); next cycle" % s)
                return
            stop("push of %s failed: %s" % (s, last_line(pout)))
        busy += 1
        log("CPU session %s pushed: %s" % (s, tasks))


def gpu_busy():
    """review B4: anything that may occupy the Kaggle GPU besides the A0 session about to be pushed."""
    _Q, K, ctx = tools()
    probs = []
    pushed = {}
    for r in rows(CFG.ledger):
        if r.get("event") == "push":
            pushed[r.get("job")] = r
        elif r.get("event") in ("verified", "smoke_verified", "failed"):
            pushed.pop(r.get("job"), None)
    act = sorted(j for j, r in pushed.items() if r.get("venue") == "kaggle-t4x2")
    if act:
        probs.append("Kaggle training push(es) unresolved: %s" % act)
    S = K.sessions(ctx)
    t4 = sorted(s for s, r in S["built"].items() if r.get("mode") == "t4" and s not in S["closed"])
    if t4:
        probs.append("T4 evaluation session(s) open: %s" % t4)
    return probs


def step_a0(max_session):
    pushed = {}
    for r in rows(CFG.eval_ledger):
        if r.get("event") == "e2_a0_push":
            pushed[int(r["session"])] = r
    if not pushed:
        return
    k = max(pushed)
    base = os.path.join(CFG.root, "runs", "e2_a0", "session%d" % k)
    if not os.path.exists(os.path.join(base, "attempt1")):
        st = kernel_status("ideaa-e2-a0-s%d" % k)
        if st in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
            stop("A0 session %d ended %s" % (k, st))
        probing = st == "RATE_LIMITED" and probe_due("ideaa-e2-a0-s%d" % k, pushed[k].get("recorded_utc"))
        if st != "COMPLETE" and not probing:
            return
        part = os.path.join(base, "attempt1.partial")
        if os.path.exists(part):
            shutil.rmtree(part)
        os.makedirs(part)
        rc, out = run([PY, "-m", "kaggle", "kernels", "output", "%s/ideaa-e2-a0-s%d" % (USER, k), "-p", part],
                      timeout=3600)
        M = manifest(part)
        if rc != 0 or M is None or not files_ok(part):                     # review m10
            log("A0 session %d download incomplete or FILES.sha256 mismatch (rc=%s); retry next cycle" % (k, rc))
            return
        if int(M.get("session", -1)) != k:
            stop("A0 download of session %d holds the manifest of session %r" % (k, M.get("session")))
        if M.get("status") != "DONE" or M.get("lists_not_ok"):
            stop("A0 session %d status %r, lists not ok %r (re-schedule by hand)" % (k, M.get("status"),
                                                                                   M.get("lists_not_ok")))
        os.rename(part, os.path.join(base, "attempt1"))
        log("A0 session %d downloaded and checked" % k)
    nk = k + 1
    if nk > max_session:
        return
    probs = gpu_busy()
    if probs:
        log("A0 session %d not pushed now: %s" % (nk, "; ".join(probs)))
        return
    st_next = kernel_status("ideaa-e2-a0-s%d" % nk)
    if st_next is None and nk not in pushed:
        # Kaggle CLI 2.2.4 answers a private kernel that does not exist yet with "Cannot access kernel ...
        # (Permission 'kernels.get' was denied)" (checked 2026-12-07 on ideaa-e2-a0-s4), not with 404.  Only for a
        # session this study never pushed (no e2_a0_push row) is that read as "does not exist".
        rc_, out_ = run([PY, "-m", "kaggle", "kernels", "status", "%s/ideaa-e2-a0-s%d" % (USER, nk)], timeout=300)
        if rc_ is not None and "Cannot access kernel" in (out_ or "") and "kernels.get' was denied" in (out_ or ""):
            UNREADABLE.pop("ideaa-e2-a0-s%d" % nk, None)
            st_next = "NOT_FOUND"
    if st_next != "NOT_FOUND":                                              # review M1: never push a session twice
        log("A0 session %d: its kernel already exists or its status is unreadable; not pushed" % nk)
        return
    rc, out = run([PY, "-B", CFG.pa, str(nk)])
    folder = os.path.join(CFG.root, "kaggle", "notebook_e2_a0", "build", "session%d" % nk)
    if rc != 0 or not os.path.exists(os.path.join(folder, "kernel-metadata.json")):
        log("A0 session %d not built now (%s)" % (nk, last_line(out)))
        return
    if "PRECONDITION NOT CHECKED" in out or not re.search(r"^quota remaining [\d.]+ h >= required [\d.]+ h: ok$",
                                                           out, re.M):  # review B3
        log("A0 session %d built but the Kaggle quota was not confirmed; not pushed (retry next cycle)" % nk)
        return
    ok, pout = push_and_record(folder, [PY, "-m", "kaggle", "kernels", "push", "-p", ".", "--accelerator",
                                        "NvidiaTeslaT4", "--timeout", "41400"],
                               [PY, "-B", CFG.pa, str(nk), "--record-push"], "A0 session %d" % nk)
    if not ok:
        stop("push of A0 session %d failed: %s" % (nk, last_line(pout)))
    log("A0 session %d pushed and recorded" % nk)


def cycle(max_a0):
    if os.path.exists(CFG.stop):                                            # review M7: checked every cycle
        stop_text = open(CFG.stop, encoding="utf-8").read().strip()
        log("AUTO_DISPATCH_STOP.txt present (%s): exiting" % stop_text[:200])
        raise Stopped(3)
    STATUS_CACHE.clear()
    RATE_LIMITED_THIS_CYCLE[0] = None
    step_notes()
    step_collect()
    step_e1_notes()
    step_models()
    step_a0(max_a0)
    if RATE_LIMITED_THIS_CYCLE[0]:                                          # every step ran in its safe mode
        raise RateLimited(RATE_LIMITED_THIS_CYCLE[0])


def parse_assume(spec):
    out = {}
    for x in [s.strip() for s in (spec or "").split(",") if s.strip()]:
        s, _, until = x.partition("@")
        out[s] = dt.datetime.strptime(until, "%Y-%m-%dT%H:%MZ").replace(tzinfo=dt.timezone.utc)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval-min", type=float, default=10)   # 5 -> 10 on 2026-12-08 (Kaggle 429)
    ap.add_argument("--max-a0-session", type=int, default=5)    # 6-8 (d >= 17) are decided by a human after session 5
    ap.add_argument("--assume-running", default=DEFAULT_ASSUME_RUNNING)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--root", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    global CFG
    if a.root:
        CFG = Cfg(a.root)
    ASSUME_RUNNING.clear()
    ASSUME_RUNNING.update(parse_assume(a.assume_running))
    if os.path.exists(CFG.stop):
        print("AUTO_DISPATCH_STOP.txt present: %s" % open(CFG.stop, encoding="utf-8").read().strip())
        return 3
    if not acquire_lock():
        print("another auto_dispatch.py is running (orchestrator/AUTO_DISPATCH.lock)")
        return 4
    pause = 0
    try:
        while True:
            try:
                cycle(a.max_a0_session)
                pause = 0
            except Stopped:
                return 3
            except RateLimited as exc:
                pause = min(max(pause * 2, RATE_PAUSE_MIN[0]), RATE_PAUSE_MIN[1])
                UNREADABLE.clear()                                          # a known, harmless cause: no 2-h stop
                log("Kaggle rate limit on status reads (429: %s): cycle ran in safe mode; pausing %d min"
                    % (str(exc)[:120], pause))
                if a.once:
                    return 0
                time.sleep(pause * 60)
                continue
            except Exception as exc:  # noqa: BLE001                      # review M8
                try:
                    stop("unexpected %s: %s" % (type(exc).__name__, str(exc).splitlines()[-1][:240] if str(exc) else ""))
                except Stopped:
                    return 3
            if a.once:
                return 0
            time.sleep(a.interval_min * 60)
    finally:
        release_lock()


if __name__ == "__main__":
    sys.exit(main())
