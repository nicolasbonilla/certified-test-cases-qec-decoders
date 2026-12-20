#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s6_ledger.py -- the ledger of rule 3 of the Fast model in session 6 (PLAN_SESION_6.md section 2 and section 7 d,
third text of 2026-11-22, written before anything of it ran).  The standard library only, so that both guards, the
order of the reserves and every refusal can be checked anywhere in seconds (src/tests/test_session6.py --pure).

THE FILE.  The format of search_multi.Ledger (sessions 2 to 5), which it keeps key for key -- 'weights_sha256', 'cap',
'prior_evaluations', 'evaluations_started', 'writes': the count is written and flushed to disk BEFORE the passes are
made and is never reset -- plus, in the SAME file and the SAME write, as session 5's Ledger5: what each pass was for
('by_use'; 'by_use_in_prior' for the earlier runs of session 6), the number of runs counted in the prior, the
numbers of the plan's table ('table') and the records of R4.2 ('records').  search_multi.Ledger can open the file
(a self-check on Kaggle).  This class does not import search_multi.py (which needs stim and pymatching), so that it
can be checked where they are not installed; its write-ahead rule is that module's, line for line.

WHAT IS COUNTED: every forward pass of my copy of the Fast network (the port check, the screen, the double-precision
evaluations, the re-evaluation of a hit before rule 4, R4.3's two passes per hit) and NVIDIA's module on the hits (5
per row, basis and p, counted when they are reserved, before its code is launched).  Counted apart, elsewhere
(search4.PassCounter): the stop-rule-2 passes, confirm_hits.py's own pass, NVIDIA's warm-up rows.

THE GUARDS (count() refuses with AssertionError 'BUDGET GUARD'; nothing is counted then):
  * every use but the repeat of R4.2 (the guard of an ordinary run): the session's ordinary passes, over all its
    runs, never pass 50,916; and never pass the 54,208 that remain of the cap together with the repeat's rows;
  * inside the 50,916 the rows of the plan's table are kept apart, so that a pass no row foresees cannot starve a
    later row (plan section 7 d: such passes "come from what the rows of the search left unused, never from the
    reserves"):
        the rows of the port check and of the search, 400 + 39,128 + 5,500 = 45,028 in all, hold the port checks,
            the screened candidates, the double-precision evaluations of the search (never more than 5,500, over all
            runs) AND every pass that no row foresees (a second port check counts under the port check's own uses; a
            certificate repeated after R4.3's memory guard counts under 'rule4_reevaluation_again' and
            'r43_passes_again');
        'rule4_reevaluation' at most 256, 'r43_passes' at most 512, 'nvidia_rows' at most 5,120;
  * the repeat of R4.2 ('nvidia_rows_repeat_r42', a use of its own): its guard is 54,208 for the session; it is
    recorded once (there is no third run); what it takes above 50,916 is drawn from reserve 1 (2,692), then from
    reserve 2 (600); the file records that split as the session stands when the rows are reserved, and the split
    that COUNTS is the final one, of the session's final total (s6_core.reserve_split; the summary prints it);
  * a use the table does not name is refused: the passes outside the table have these two uses and no other.

THE RECORDS ('records', in the same file): what R4.2 reserved and how it ended ('r42_first', written in the SAME write
as its rows; 'r42_outcome_first'; 'repeat_r42'; 'r42_outcome_repeat') and 'further_run', written by a run in a mode
other than 'session' when it reserves NVIDIA's rows or starts R4.3 or R4.4: that run is the one further run of the
session, and a run whose earlier ledger holds the record is refused (plan section 4, third text: no third run).

ACROSS RUNS (plan section 7): read_prior() adds the ledger of the last earlier run of session 6 (folder
session6_prior/) to the prior 445,792, with session 5's refusals: an earlier run declared and its ledger absent; a
checkpoint without its ledger; a ledger of other weights, cap or base prior, or not consistent with itself; a
declaration that does not match the number of runs the ledger counts.
"""
from __future__ import annotations

import json
import os
import time

import s6_core as K

Refused = K.Refused


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _read(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _ints(d):
    return dict((str(k), int(v)) for k, v in (d or {}).items())


class _Sub(object):
    """A ledger-like object (start(k), allowance()) that counts under one use (for s3_common.r43 and
    s5b_rule4.reevaluate)."""

    def __init__(self, ledger, use):
        self.ledger, self.use = ledger, use

    def start(self, k):
        self.ledger.count(self.use, k)

    def allowance(self):
        return self.ledger.room_for(self.use)[0]


class Ledger6(object):
    def __init__(self, path, weights_sha256, prior, table=None, runs_in_prior=0, by_use_in_prior=None, records=None):
        self.path = path
        table = json.loads(json.dumps(table or K.LEDGER_TABLE))
        if os.path.isfile(path):
            old = _read(path)
            if str(old.get("weights_sha256")) != str(weights_sha256):
                raise RuntimeError("the ledger %s belongs to another weight file (%s); this run uses %s"
                                   % (path, old.get("weights_sha256"), weights_sha256))
            if int(old.get("cap", -1)) != int(table["cap"]) or int(old.get("prior_evaluations", -1)) != int(prior):
                raise RuntimeError("the ledger %s was written with cap %s and prior evaluations %s; this run asks for "
                                   "%d and %d" % (path, old.get("cap"), old.get("prior_evaluations"), int(table["cap"]),
                                                  int(prior)))
            if json.dumps(old.get("table"), sort_keys=True) != json.dumps(table, sort_keys=True):
                raise RuntimeError("the ledger %s was written with another table of rule 3 (%r); this run has %r"
                                   % (path, old.get("table"), table))
            self.d = old
        else:
            self.d = {"weights_sha256": str(weights_sha256), "cap": int(table["cap"]), "prior_evaluations": int(prior),
                      "evaluations_started": 0, "writes": 0, "created_utc": _now(), "updated_utc": _now(),
                      "meaning": "passes started in this output folder, counted before each pass; never reset; the "
                                 "program starts no pass that its guards refuse (PLAN_SESION_6.md section 2)",
                      "meaning_by_use": "every forward pass of my copy of the Fast network and every row of NVIDIA's "
                                        "module on the hits (5 per row, basis and p), by use; written with the count, "
                                        "before the pass",
                      K.LEDGER_RUNS_KEY: int(runs_in_prior or 0), "by_use": {},
                      "by_use_in_prior": _ints(by_use_in_prior), "table": table,
                      "records": json.loads(json.dumps(records or {}))}
            self._save()
        self.table = self.d["table"]
        for use in list(self.d["by_use"]) + list(self.d["by_use_in_prior"]):
            if use not in K.ALL_USES:
                raise RuntimeError("the ledger %s counts passes under %r, a use that the plan's table does not name"
                                   % (path, use))
        if sum(int(v) for v in self.d["by_use"].values()) != int(self.d["evaluations_started"]):
            raise RuntimeError("the ledger %s is not consistent with itself: its passes by use add up to %d, it counts "
                               "%d started" % (path, sum(int(v) for v in self.d["by_use"].values()),
                                               int(self.d["evaluations_started"])))
        if int(self.table["prior_base"]) + sum(int(v) for v in self.d["by_use_in_prior"].values()) \
                != int(self.d["prior_evaluations"]):
            raise RuntimeError("the ledger %s is not consistent with itself: its prior is %d, but the base %d and the "
                               "passes of the earlier runs by use (%d) do not add up to it"
                               % (path, int(self.d["prior_evaluations"]), int(self.table["prior_base"]),
                                  sum(int(v) for v in self.d["by_use_in_prior"].values())))
        if self.total() > int(self.table["cap"]):
            raise RuntimeError("the ledger %s counts %d passes, above the cap of rule 3" % (path, self.total()))

    # ---- what is counted ------------------------------------------------------------------------------
    @property
    def started(self):
        return int(self.d["evaluations_started"])

    def total(self):
        """Every pass of the Fast model under rule 3: the prior and what this run started (against the cap)."""
        return int(self.d["prior_evaluations"]) + self.started

    def session_total(self):
        """What session 6 counted in all its runs, the repeat of R4.2 included."""
        return self.total() - int(self.table["prior_base"])

    def used(self, use, with_prior=True):
        """Passes counted under `use`: this run's, plus (with_prior) those of the earlier runs of session 6."""
        n = int(self.d["by_use"].get(str(use), 0))
        if with_prior:
            n += int(self.d["by_use_in_prior"].get(str(use), 0))
        return n

    def ordinary_total(self):
        """The session's passes of every use but the repeat of R4.2."""
        return self.session_total() - self.used(K.U_NVIDIA_REPEAT)

    def search_side_used(self):
        return sum(self.used(u) for u in K.SEARCH_SIDE_USES)

    def search_side_room(self):
        """What is left of the rows of the port check and of the search (45,028 in the plan)."""
        return int(self.table["search_side"]) - self.search_side_used()

    # ---- the guards -----------------------------------------------------------------------------------
    def room_for(self, use):
        """(passes that may still be counted under `use`, the guard that binds).  KeyError for a use the table does
        not name."""
        t = self.table
        use = str(use)
        if use not in K.ALL_USES:
            raise KeyError("the plan's table names no use %r" % (use,))
        limits = [(int(t["cap"]) - self.total(), "the cap of rule 3"),
                  (int(t["guard_repeat_r42"]) - self.session_total(), "the %d that remain of the cap for session 6"
                   % (int(t["guard_repeat_r42"]),))]
        if use != K.U_NVIDIA_REPEAT:
            limits.append((int(t["guard_ordinary"]) - self.ordinary_total(),
                           "the %d planned for session 6 (every run but the repeat of R4.2)" % (int(t["guard_ordinary"]),)))
            if use in K.SEARCH_SIDE_USES:
                limits.append((self.search_side_room(), "the %d of the rows of the port check and of the search"
                               % (int(t["search_side"]),)))
                if use == K.U_F64:
                    limits.append((int(t["f64_allowance"]) - self.used(use),
                                   "the allowance of %d double-precision evaluations of the search"
                                   % (int(t["f64_allowance"]),)))
            else:
                cap = int(t["row_caps"][use])
                limits.append((cap - self.used(use), "the %d of the row of %s" % (cap, use)))
        room, why = min(limits, key=lambda x: x[0])
        return max(0, int(room)), why

    def allowance(self):
        """What the search may still count (a screened candidate): for search5.Search5's own code."""
        return self.room_for(K.U_SCREEN)[0]

    def count(self, use, k, records=None):
        """Counts k passes under `use`, on disk BEFORE they are made.  Raises AssertionError ('BUDGET GUARD') when a
        guard refuses; nothing is counted then.
        records: {key: value} kept in the ledger's records IN THE SAME WRITE as the count (reports/36, m6: the rows
        of R4.2 and the record that says they were reserved cannot be separated by a kill); when the guard refuses or
        the write fails, neither the count nor the records are kept."""
        k = int(k)
        room, why = self.room_for(use)
        if k < 0 or k > room:
            raise AssertionError("BUDGET GUARD: %d more passes asked for %s, %d allowed by %s (PLAN_SESION_6.md "
                                 "section 2)" % (k, use, room, why))
        if str(use) == K.U_NVIDIA_REPEAT and k > 0:
            raise AssertionError("BUDGET GUARD: the repeat of R4.2 is counted by reserve_repeat_r42 only")
        if k == 0:
            for key, value in (records or {}).items():
                self.record(key, value)
            return
        undo = self._set_records(records)
        try:
            self._add(str(use), k)
        except BaseException:
            undo()
            raise

    def _set_records(self, records):
        """Puts records into the ledger's data (not on disk: the caller's write does that) and returns a function
        that takes them out again, restoring what was there."""
        recs = self.d.setdefault("records", {})
        new = dict((str(key), json.loads(json.dumps(value))) for key, value in (records or {}).items())
        old = dict((key, recs[key]) for key in new if key in recs)
        recs.update(new)

        def undo():
            for key in new:
                if key in old:
                    recs[key] = old[key]
                else:
                    recs.pop(key, None)

        return undo

    def _add(self, use, k):
        bu = self.d["by_use"]
        bu[use] = int(bu.get(use, 0)) + int(k)
        self.d["evaluations_started"] = int(self.d["evaluations_started"]) + int(k)
        self.d["writes"] = int(self.d.get("writes", 0)) + 1
        self.d["updated_utc"] = _now()
        try:
            self._save()
        except BaseException:
            bu[use] = int(bu[use]) - int(k)
            self.d["evaluations_started"] = int(self.d["evaluations_started"]) - int(k)
            raise

    def sub(self, use):
        if str(use) not in K.ALL_USES:
            raise KeyError("the plan's table names no use %r" % (use,))
        return _Sub(self, str(use))

    # ---- rule 4: the passes a row foresees, and those it does not (plan section 7 d) -------------------
    def certificate_uses(self, n_list, repeat):
        """The uses under which ONE certificate of R4.3 counts its passes (one re-evaluation, two interval passes),
        or None when no pass is left for it (the hit is then 'not decided', counted).
          a first certificate of a hit of the list is what the rows foresee: 'rule4_reevaluation' (one per hit of the
            list) and 'r43_passes' (two per hit of the list);
          a certificate that is made AGAIN (it was started before and cut, e.g. by R4.3's memory guard) is foreseen by
            no row: its three passes come from what the rows of the search left unused; so does a pass for which
            its row is already full (each of the two rows on its own).
        Either all three passes can be counted, or None is returned and nothing is counted."""
        n_list = int(n_list)
        first = not repeat
        # each of the two rows is looked at on its own: when R4.4 made the re-evaluation of a hit that R4.3 had not
        # reached, R4.3's later re-evaluation of it is foreseen by no row, but its two interval passes still are
        use_a = K.U_REEVAL if (first and self.used(K.U_REEVAL) + 1 <= n_list) else K.U_REEVAL_AGAIN
        use_b = K.U_R43 if (first and self.used(K.U_R43) + 2 <= 2 * n_list) else K.U_R43_AGAIN
        if self.room_for(use_a)[0] < 1 or self.room_for(use_b)[0] < 2:
            return None
        from_the_search = (1 if use_a in K.SEARCH_SIDE_USES else 0) + (2 if use_b in K.SEARCH_SIDE_USES else 0)
        if self.search_side_room() < from_the_search:
            return None                      # the three passes are counted one after the other: all must fit together
        t = self.table
        if min(int(t["cap"]) - self.total(), int(t["guard_repeat_r42"]) - self.session_total(),
               int(t["guard_ordinary"]) - self.ordinary_total()) < 3:
            return None
        return use_a, use_b

    def reevaluation_use(self, n_list, repeat):
        """The use for ONE re-evaluation of a hit made outside a certificate (R4.4, for a hit R4.3 did not reach), or
        None when no pass is left for it."""
        if not repeat and self.used(K.U_REEVAL) + 1 <= int(n_list) and self.room_for(K.U_REEVAL)[0] >= 1:
            return K.U_REEVAL
        if self.room_for(K.U_REEVAL_AGAIN)[0] >= 1:
            return K.U_REEVAL_AGAIN
        return None

    # ---- the repeat of R4.2 ---------------------------------------------------------------------------
    def repeat_r42_check(self, rows):
        """(allowed, reason): the repeat of R4.2 is made only for the whole list, only once, and only if its rows fit
        in 54,208 minus what the session has counted."""
        if (self.d.get("records") or {}).get("repeat_r42"):
            return False, "a repeat of R4.2 is already recorded in the ledger: there is no third run (plan section 4)"
        rows = int(rows)
        if rows < 1:
            return False, "no row to reserve"
        room, why = self.room_for(K.U_NVIDIA_REPEAT)
        if rows > room:
            return False, ("its %d rows do not fit: the session has counted %d and %d are left under %s"
                           % (rows, self.session_total(), room, why))
        return True, None

    def reserve_repeat_r42(self, rows, info=None, records=None):
        """Counts the rows of the repeat of R4.2 under its own use, BEFORE NVIDIA's code is launched, and records in
        the same write what it takes: first what is unused of the 50,916, then reserve 1, then reserve 2 -- AS THE
        SESSION STANDS AT THIS MOMENT.  The passes that R4.3 and R4.4 still need in that run are counted after these
        rows, and the split of the reserves that counts is the FINAL one (plan section 4, third text), which the
        summary prints (s6_core.reserve_split of the session's final total).
        records: further records for the same write (count())."""
        ok, why = self.repeat_r42_check(rows)
        if not ok:
            raise AssertionError("BUDGET GUARD: the repeat of R4.2 is refused: %s" % (why,))
        rows = int(rows)
        t = self.table
        before = self.session_total()
        unused = max(0, int(t["guard_ordinary"]) - before)
        a = min(rows, unused)
        b = min(rows - a, int(t["reserve_1"]))
        c = rows - a - b
        rec = {"rows": rows, "session_total_before": before, "from_what_was_unused_of_the_planned_total": a,
               "from_reserve_1": b, "from_reserve_2": c, "reserve_2_touched": c > 0, "utc": _now(),
               "note": "the split when the rows were reserved; passes counted after it (R4.3, R4.4) can move it: the "
                       "split that counts is the final one, in the summary (PLAN_SESION_6.md section 4)"}
        rec.update(dict(info or {}))
        new = dict(records or {})
        new["repeat_r42"] = rec
        undo = self._set_records(new)
        try:
            self._add(K.U_NVIDIA_REPEAT, rows)
        except BaseException:
            undo()
            raise
        return rec

    # ---- the one further run (plan section 4, third text: there is no third run) ------------------------
    def further_run_records(self, mode, step):
        """{} in the mode 'session', or when this ledger already records the further run; otherwise {FURTHER_RUN_KEY:
        record}, to be written with a count (count(..., records=...)) or by mark_further_run()."""
        if str(mode) == "session" or (self.d.get("records") or {}).get(K.FURTHER_RUN_KEY):
            return {}
        return {K.FURTHER_RUN_KEY: {"mode": str(mode), "step": str(step), "utc": _now(),
                                    "meaning": "a run in a mode other than 'session' reserved NVIDIA's rows or started "
                                               "R4.3 or R4.4: it is THE one further run of the session; a run whose "
                                               "earlier ledger holds this record is refused (PLAN_SESION_6.md section "
                                               "4: there is no third run)"}}

    def mark_further_run(self, mode, step):
        """Records, in this run's ledger, that the one further run of the session has started a step of rule 4 (the
        record travels with the ledger; s6_core.third_run_refusal reads it in the next run's step 00).  Nothing is
        written in the mode 'session' or when the record is already there.  Returns the record, or None."""
        for key, value in self.further_run_records(mode, step).items():
            self.record(key, value)
        return (self.d.get("records") or {}).get(K.FURTHER_RUN_KEY)

    # ---- records, report ------------------------------------------------------------------------------
    def record(self, key, value):
        """Keeps a small record in the ledger file (what R4.2 reserved and how it ended): the ONE file that must
        travel to a later run carries it."""
        self.d.setdefault("records", {})[str(key)] = json.loads(json.dumps(value))
        self.d["updated_utc"] = _now()
        self._save()

    def records(self):
        return dict(self.d.get("records") or {})

    def reserves(self):
        return K.reserve_split(self.session_total(), self.table)

    def report(self):
        d = json.loads(json.dumps(self.d))
        d["total_counted"] = self.total()
        d["counted_by_session_6"] = self.session_total()
        d["ordinary_passes"] = self.ordinary_total()
        d["left_for_the_search"] = self.allowance()
        d["left_of_the_rows_of_the_search"] = self.search_side_room()
        d["rows"] = K.ledger_rows(d.get("by_use"), d.get("by_use_in_prior"), self.table)
        return d

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.d, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)


# ----------------------------------------------------------------------------
# the prior across runs (plan section 7)
# ----------------------------------------------------------------------------

def ledger_runs_counted(d):
    """The number of runs of session 6 THAT COUNTED ANY PASS whose passes a session-6 ledger counts: the runs counted
    in its prior plus its own run when it started any.  None when the ledger does not record it."""
    v = d.get(K.LEDGER_RUNS_KEY)
    if v is None:
        return None
    return int(v) + (1 if int(d.get("evaluations_started", 0)) > 0 else 0)


def read_prior(prior_dir, declared_runs, weights_sha256, table=None, ledger_name=K.LEDGER_NAME):
    """(prior, info): the base 445,792 plus the ledger of the last earlier run of session 6, when its file is in
    prior_dir (session6_prior/; plan section 7, as PLAN_SESION_4.md section 1 'Earlier runs').  Refusals
    (s6_core.Refused, before anything is evaluated):
      * the run script declares N >= 1 earlier runs and the ledger is absent;
      * prior_dir holds a checkpoint of an earlier run (the search's, R4.3's or R4.4's) but not the ledger;
      * the ledger is not one of these weights, cap, table and base prior, or is not consistent with itself;
      * N >= 1 is declared and the ledger does not count exactly N runs.
    A ledger present without a declaration is counted all the same (counting more can only stop sooner) and said.
    info: 'prior', 'earlier_runs', 'earlier_passes', 'by_use_in_prior', 'records' (what the earlier ledger recorded
    about R4.2), 'earlier_ledger', 'earlier_files', 'note'."""
    table = table or K.LEDGER_TABLE
    base = int(table["prior_base"])
    n_decl = None if declared_runs is None else int(declared_runs)
    if n_decl is not None and n_decl < 0:
        raise Refused("the declared number of earlier runs of session 6 is %d (it must be >= 0)" % (n_decl,))
    declared = bool(n_decl)
    info = {"prior_base": base, "earlier_runs_declared": n_decl, "earlier_ledger": None, "earlier_passes": 0,
            "earlier_runs": 0, "earlier_files": [], "by_use_in_prior": {}, "records": {}, "prior": base}
    path = os.path.join(prior_dir, ledger_name) if prior_dir else None
    present = bool(path) and os.path.isfile(path)
    cks = []
    if prior_dir and os.path.isdir(prior_dir):
        info["earlier_files"] = sorted(n for n in os.listdir(prior_dir) if os.path.isfile(os.path.join(prior_dir, n)))
        cks = [n for n in info["earlier_files"] if n.endswith("_checkpoint.npz") or n in ("r43_checkpoint.json",
                                                                                         "r44_checkpoint.json")]
    if cks and not present:
        raise Refused("%s/ holds checkpoints of an earlier run of session 6 (%s) but not its ledger (%s): that run's "
                      "passes would be counted nowhere; refused, rule 3 (PLAN_SESION_6.md section 7), whatever the "
                      "declaration says (kaggle/PASOS_KAGGLE_S6.md)" % (K.PRIOR_DIR_NAME, ", ".join(cks), ledger_name))
    if declared and not present:
        raise Refused("the run script declares %d earlier run(s) of session 6, but its ledger (%s) is absent: the "
                      "program refuses to start (PLAN_SESION_6.md section 7)"
                      % (n_decl, path or "no %s/ given" % (K.PRIOR_DIR_NAME,)))
    if not present:
        return base, info
    try:
        d = _read(path)
        p_old, started, cap = int(d["prior_evaluations"]), int(d["evaluations_started"]), int(d["cap"])
        w_old = str(d["weights_sha256"])
        runs = ledger_runs_counted(d)
        by_use = {}
        for key in ("by_use_in_prior", "by_use"):
            for k, v in (d.get(key) or {}).items():
                by_use[str(k)] = by_use.get(str(k), 0) + int(v)
    except Exception as exc:
        raise Refused("%s is not a readable ledger of rule 3 (%r)" % (path, exc))
    if w_old != str(weights_sha256) or cap != int(table["cap"]) or p_old < base or started < 0 or p_old + started > cap \
            or json.dumps(d.get("table"), sort_keys=True) != json.dumps(json.loads(json.dumps(table)), sort_keys=True):
        raise Refused("%s is not a session-6 ledger of these weights (weights %s, cap %d, prior %d >= %d, started %d, "
                      "the plan's table expected): it cannot be added to the prior of rule 3"
                      % (path, w_old, cap, p_old, base, started))
    if runs is None:
        raise Refused("%s does not record how many runs of session 6 it counts (%s): it was not written by session 6's "
                      "program; refused" % (path, K.LEDGER_RUNS_KEY))
    if (int(d[K.LEDGER_RUNS_KEY]) == 0) != (p_old == base):
        raise Refused("%s is not consistent with itself: it counts %s earlier runs in its prior, but its prior is %d "
                      "(the base is %d): refused" % (path, d[K.LEDGER_RUNS_KEY], p_old, base))
    if sum(by_use.values()) != p_old + started - base or any(u not in K.ALL_USES for u in by_use):
        raise Refused("%s is not consistent with itself: its passes by use add up to %d, its total above the base is %d "
                      "(or it names a use the plan's table does not have): refused"
                      % (path, sum(by_use.values()), p_old + started - base))
    if n_decl is not None and n_decl >= 1 and runs != n_decl:
        raise Refused("the ledger in %s/ (%s) counts %d run(s) of session 6, but %s declares %d: it must be the ledger "
                      "of the LAST run (which already counts the earlier ones), or the declaration is wrong "
                      "(kaggle/PASOS_KAGGLE_S6.md); refused, rule 3"
                      % (K.PRIOR_DIR_NAME, path, runs, K.DECLARATION_NAME, n_decl))
    prior = p_old + started
    info.update({"earlier_ledger": {"file": path, "prior_evaluations": p_old, "evaluations_started": started,
                                    "runs_counted": runs},
                 "earlier_passes": prior - base, "earlier_runs": runs, "by_use_in_prior": by_use,
                 "records": dict(d.get("records") or {}), "prior": prior})
    if not declared:
        info["note"] = ("an earlier run's ledger is present although the run script declared none: it is counted "
                        "(counting more can only stop sooner); it counts %d run(s) of session 6" % (runs,))
    return prior, info


def open_ledger(path, weights_sha256, prior_dir=None, declared_runs=None, table=None):
    """(Ledger6, prior info) for this run: the prior with every guard across runs (read_prior), then the ledger file
    (created, or the one this run already wrote: same weights, cap, table and prior)."""
    prior, info = read_prior(prior_dir, declared_runs, weights_sha256, table=table)
    led = Ledger6(path, weights_sha256, prior, table=table, runs_in_prior=info.get("earlier_runs", 0),
                  by_use_in_prior=info.get("by_use_in_prior"), records=info.get("records"))
    return led, info
