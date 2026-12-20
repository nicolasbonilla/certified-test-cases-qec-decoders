#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
s7_ledger.py -- the ledger of rule 3 of the Fast model in session 7 (PLAN_SESION_7.md section 3, sixth text of
2026-11-25, written before anything of it ran), on the principles of s6_ledger.py.  The standard library only, so
that the guard and every refusal can be checked anywhere in seconds (src/tests/test_session7.py --pure).

THE FILE.  The keys of search_multi.Ledger and of session 6's Ledger6 -- 'weights_sha256', 'cap',
'prior_evaluations', 'evaluations_started', 'writes', 'by_use', 'by_use_in_prior', 'table', 'records': the count is
written and flushed to disk BEFORE the passes are made (one write per count) and is never reset.

THE PRIOR.  493,165 = 445,792 + 47,373, READ from the pinned ledger of session 6 (session7_inputs/
s6_rule3_ledger_fast.json: prior_evaluations + evaluations_started, these weights, the cap) and compared with the
plan's number (base_prior_from_s6); part B adds the ledger of part A (session7_prior/).

WHAT IS COUNTED, BY USE -- EVERY forward pass of this session, before it is made (plan section 3, third text;
nothing is counted apart any more): the two zero-syndrome passes of stop rule 2, the 148 candidates (one
double-precision pass each), the re-evaluation of a hit in rule 4, R4.3's two interval passes per hit, and in part B
NVIDIA's rows (5 per row and basis at p = 0.006) and confirm_hits.py's own pass of my copy on each distinct hit sent
-- both reserved in ONE write before NVIDIA's code is launched (count_many).

THE GUARDS (count() and count_many() refuse with AssertionError 'BUDGET GUARD'; nothing is counted then):
  * no pass takes the ledger above 496,708 = 493,165 + 3,543 (and so never into the two reserves of the plan of
    session 6, 2,692 and 600, which are not touched), over BOTH parts of the session;
  * each row of the plan's table is kept apart: stop rule 2 2, candidates 148, re-evaluations 148, R4.3's passes 296,
    NVIDIA's rows 2,560, the comparison's own pass 148 (3,302 in all) -- so that no use can starve another (in
    particular part B's rows are always left);
  * a pass that no row plans is counted under a use of its own "within what the table leaves unused": the 241 =
    3,543 - 3,302.  These are a certificate made AGAIN after R4.3's memory guard cut it (one re-evaluation and two
    interval passes; when the 241 are used, the hit is 'not decided: no pass left', counted) and, in part B,
    NVIDIA's warm-up rows (reserved with its rows) and the rows of an attempt of NVIDIA's code made again (counted
    when its records show it);
  * a use the table does not name is refused.

FOURTH TEXT OF THE PLAN (2026-11-25, after the review reports/43), which supersedes the paragraph above where they
differ: (1) the 241 have exactly two uses, both counted before the pass: certificates made again in part A, and at
most 4 warm-up rows of NVIDIA's module in part B; part A never takes the last 4 (again_room, warmup_room).  (2) THE
ONE KIND OF PASS THAT CANNOT BE COUNTED BEFORE IT IS MADE: rows that the driver of NVIDIA's code passes again by
itself.  count_after_the_fact() writes them AFTER they were made under their own use, against reserve 1 of the plan
of session 6 (2,692; at most 2,048 rows, 2,050 passes), with a record in the same write; reserve 2 (600) is never touched; and _apply()
keeps a hard assertion that the cap of 500,000 is never passed.  The guard of 496,708 holds for every pass counted
BEFORE it is made (ordinary_total).

ACROSS THE TWO PARTS: read_prior() adds the ledger of part A, when its file is in session7_prior/, with session 6's
refusals (a run declared and its ledger absent; a ledger of other weights, cap, table or base; a ledger that is not
consistent with itself; a declaration that does not match).  Part B writes the record 'part_b' in the same write as
its rows: a run whose earlier ledger holds that record is refused (there is no third run).
"""
from __future__ import annotations

import json
import os
import time

import s7_core as K

Refused = K.Refused


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _read(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _ints(d):
    return dict((str(k), int(v)) for k, v in (d or {}).items())


def base_prior_from_s6(path):
    """The prior of rule 3 before session 7, READ from the pinned ledger of session 6: prior_evaluations +
    evaluations_started.  Refused when the file does not give the plan's 445,792 + 47,373 = 493,165 passes of the Fast
    weights under the cap 500,000."""
    try:
        d = _read(path)
        p_old, started, cap = int(d["prior_evaluations"]), int(d["evaluations_started"]), int(d["cap"])
        w = str(d["weights_sha256"])
        by_use = sum(int(v) for v in (d.get("by_use") or {}).values())
    except Exception as exc:
        raise Refused("%s is not a readable ledger of rule 3 (%r)" % (path, exc))
    if p_old != K.S6_PRIOR or started != K.S6_COUNTED or cap != K.RULE3_CAP or w != K.FAST_SHA256 or by_use != started \
            or p_old + started != K.PRIOR_S7:
        raise Refused("%s does not give the prior of rule 3 of the plan (445,792 + 47,373 = 493,165 passes of the Fast "
                      "weights under the cap 500,000): prior %r, started %r (by use %r), cap %r, weights %r"
                      % (path, p_old, started, by_use, cap, w))
    return p_old + started


class _Sub(object):
    """A ledger-like object (start(k), allowance()) that counts under one use (for s3_common.r43 and
    s5b_rule4.reevaluate, through s6_rule4.py)."""

    def __init__(self, ledger, use):
        self.ledger, self.use = ledger, use

    def start(self, k):
        self.ledger.count(self.use, k)

    def allowance(self):
        return self.ledger.room_for(self.use)[0]


class Ledger7(object):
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
                                 "program starts no pass that would take the ledger above %d (PLAN_SESION_7.md section "
                                 "3)" % (int(table["guard_total"]),),
                      "meaning_by_use": "every forward pass of my copy of the Fast network (candidates, re-evaluations, "
                                        "R4.3) and every row of NVIDIA's module on the hits (5 per row and basis, p = "
                                        "0.006), by use; written with the count, before the pass",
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
                               "passes of the earlier run by use (%d) do not add up to it"
                               % (path, int(self.d["prior_evaluations"]), int(self.table["prior_base"]),
                                  sum(int(v) for v in self.d["by_use_in_prior"].values())))
        if self.ordinary_total() > int(self.table["guard_total"]) or self.total() > int(self.table["cap"]) \
                or self.used(K.U_AFTER) > min(int(self.table["after_bound"]), int(self.table["reserve_1"])):
            raise RuntimeError("the ledger %s counts %d passes (%d of them after being made), above what session 7 may "
                               "reach (%d before a pass; at most %d after, against reserve 1; the cap %d)"
                               % (path, self.total(), self.used(K.U_AFTER), int(self.table["guard_total"]),
                                  int(self.table["after_bound"]), int(self.table["cap"])))

    # ---- what is counted ------------------------------------------------------------------------------
    @property
    def started(self):
        return int(self.d["evaluations_started"])

    def total(self):
        """Every pass of the Fast model under rule 3: the prior and what this run started."""
        return int(self.d["prior_evaluations"]) + self.started

    def session_total(self):
        """What session 7 counted in its runs (part A and part B)."""
        return self.total() - int(self.table["prior_base"])

    def used(self, use, with_prior=True):
        n = int(self.d["by_use"].get(str(use), 0))
        if with_prior:
            n += int(self.d["by_use_in_prior"].get(str(use), 0))
        return n

    def unplanned_room(self):
        """What is left of what the plan's table leaves unused (241 = 3,543 - 3,302): the passes no row plans."""
        return int(self.table["unplanned"]) - sum(self.used(u) for u in K.UNPLANNED_USES)

    def warmup_room(self):
        """What part B may still reserve for NVIDIA's warm-up rows: at most 4, out of the 241."""
        return max(0, min(self.unplanned_room(), int(self.table["warmup_kept"]) - self.used(K.U_WARMUP)))

    def again_room(self):
        """What part A may still take of the 241 for certificates made again: "part A never takes the last 4 of the
        241, so that part B can always reserve them" (plan section 3)."""
        return max(0, self.unplanned_room() - max(0, int(self.table["warmup_kept"]) - self.used(K.U_WARMUP)))

    search_side_room = again_room            # the name s6_rule4.py asks for (there: what the rows of the search left)

    def ordinary_total(self):
        """Every pass counted BEFORE it was made: the total without the rows counted after being made."""
        return self.total() - self.used(K.U_AFTER)

    # ---- the guards -----------------------------------------------------------------------------------
    def room_for(self, use):
        """(passes that may still be counted under `use`, the guard that binds).  KeyError for a use the table does
        not name."""
        t = self.table
        use = str(use)
        if use not in K.ALL_USES:
            raise KeyError("the plan's table names no use %r" % (use,))
        if use == K.U_AFTER:
            # rows counted AFTER they were made (count_after_the_fact only): against reserve 1 of session 6, at most
            # 2,048; reserve 2 is never touched and the cap is never passed
            used = self.used(use)
            limits = [(int(t["after_bound"]) - used, "the bound of %d passes that the driver can make again by itself "
                                                     "(2,048 rows and the warm-up rows of the compiled runs)"
                       % (int(t["after_bound"]),)),
                      (int(t["reserve_1"]) - used, "reserve 1 of the plan of session 6 (%d)" % (int(t["reserve_1"]),)),
                      (int(t["cap"]) - int(t["reserve_2"]) - self.total(), "reserve 2 of session 6 (%d), never touched"
                       % (int(t["reserve_2"]),))]
            room, why = min(limits, key=lambda x: x[0])
            return max(0, int(room)), why
        limits = [(int(t["guard_total"]) - self.ordinary_total(),
                   "the %d that the ledger may reach (the prior %d and the %d of session 7; PLAN_SESION_7.md section 3)"
                   % (int(t["guard_total"]), int(t["prior_base"]), int(t["session_max"]))),
                  (int(t["cap"]) - self.total(), "the cap of rule 3")]
        if use == K.U_WARMUP:
            limits.append((self.warmup_room(), "the %d warm-up rows of NVIDIA's module that the 241 hold for part B"
                           % (int(t["warmup_kept"]),)))
        elif use in K.UNPLANNED_USES:
            limits.append((self.again_room(), "the %d passes of session 7 that no row of the plan's table plans (less "
                                              "the last %d, kept for part B)" % (int(t["unplanned"]), int(t["warmup_kept"]))))
        else:
            cap = int(t["row_caps"][use])
            limits.append((cap - self.used(use), "the %d of the row of %s" % (cap, use)))
        room, why = min(limits, key=lambda x: x[0])
        return max(0, int(room)), why

    def allowance(self):
        return self.room_for(K.U_CAND)[0]

    def count(self, use, k, records=None):
        """Counts k passes under `use`, on disk BEFORE they are made.  AssertionError ('BUDGET GUARD') when a guard
        refuses; nothing is counted then.  records: {key: value} kept in the ledger's records IN THE SAME WRITE as
        the count; when the guard refuses or the write fails, neither the count nor the records are kept."""
        self.count_many([(use, k)], records=records)

    def count_many(self, pairs, records=None):
        """Counts several uses in ONE write, on disk BEFORE any of their passes is made: pairs [(use, k)].  Either
        every one of them fits -- its own row or the unused part of the table, and all of them together under
        496,708 -- or AssertionError ('BUDGET GUARD') is raised and nothing is counted.  records: as count()."""
        want = {}
        for use, k in pairs:
            if str(use) not in K.ALL_USES:
                raise KeyError("the plan's table names no use %r" % (use,))
            if int(k) < 0:
                raise AssertionError("BUDGET GUARD: %d passes asked for %s" % (int(k), use))
            want[str(use)] = want.get(str(use), 0) + int(k)
        if want.get(K.U_AFTER):
            raise AssertionError("BUDGET GUARD: rows counted after being made are counted by count_after_the_fact only")
        for use, k in want.items():
            room, why = self.room_for(use)
            if k > room:
                raise AssertionError("BUDGET GUARD: %d more passes asked for %s, %d allowed by %s" % (k, use, room, why))
        total = sum(want.values())
        t = self.table
        if total > int(t["guard_total"]) - self.ordinary_total():
            raise AssertionError("BUDGET GUARD: %d more passes asked in all (%r), %d allowed by the %d that the ledger may "
                                 "reach" % (total, want, int(t["guard_total"]) - self.ordinary_total(), int(t["guard_total"])))
        again = sum(k for use, k in want.items() if use in K.AGAIN_USES)
        if again > self.again_room():
            raise AssertionError("BUDGET GUARD: %d more passes asked that no row of the plan's table plans (%r), %d left of "
                                 "the %d (the last %d are kept for part B)"
                                 % (again, want, self.again_room(), int(t["unplanned"]), int(t["warmup_kept"])))
        if total == 0:
            for key, value in (records or {}).items():
                self.record(key, value)
            return
        self._apply(want, records)

    def _apply(self, want, records):
        """One write: the counts by use and the records; undone when the write fails.  THE HARD ASSERTION: the cap of
        rule 3 is never passed, whatever was asked."""
        total = sum(int(k) for k in want.values())
        assert self.total() + total <= int(self.table["cap"]), "BUDGET GUARD: the cap of rule 3 (%d) would be passed" % (
            int(self.table["cap"]),)
        recs = self.d.setdefault("records", {})
        new = dict((str(key), json.loads(json.dumps(value))) for key, value in (records or {}).items())
        old = dict((key, recs[key]) for key in new if key in recs)
        before = (dict(self.d["by_use"]), int(self.d["evaluations_started"]), int(self.d.get("writes", 0)))
        recs.update(new)
        bu = self.d["by_use"]
        for use, k in want.items():
            if k:
                bu[use] = int(bu.get(use, 0)) + k
        self.d["evaluations_started"] = before[1] + total
        self.d["writes"] = before[2] + 1
        self.d["updated_utc"] = _now()
        try:
            self._save()
        except BaseException:
            self.d["by_use"], self.d["evaluations_started"], self.d["writes"] = before
            for key in new:
                if key in old:
                    recs[key] = old[key]
                else:
                    recs.pop(key, None)
            raise

    def count_after_the_fact(self, rows, info=None):
        """Plan section 3, "the one kind of pass that cannot be counted before it is made": rows that the driver of
        NVIDIA's code passed again by itself are written to the ledger AFTER they were made, under their own use,
        against reserve 1 of the plan of session 6 (at most 2,050 passes: 2,048 rows and the warm-up rows of the
        compiled runs; reserve 2 is never touched; the cap is never passed), with a record in the same write that
        says so.  What does not fit (it cannot, by the plan's bound) is
        recorded as 'rows_that_could_not_be_counted'.  Returns (rows counted, rows that could not be counted)."""
        rows = max(0, int(rows))
        room, why = self.room_for(K.U_AFTER)
        k = min(rows, room)
        old = (self.d.get("records") or {}).get(K.AFTER_RECORD_KEY) or {}
        rec = {"rows_counted_after_being_made": int(old.get("rows_counted_after_being_made", 0)) + k,
               "rows_that_could_not_be_counted": int(old.get("rows_that_could_not_be_counted", 0)) + rows - k,
               "why_not_counted": None if rows == k else why, "bound": int(self.table["after_bound"]),
               "against": "reserve 1 of the plan of session 6 (%d); reserve 2 (%d) is not touched"
                          % (int(self.table["reserve_1"]), int(self.table["reserve_2"])), "utc": _now(),
               "meaning": "rows that the program which runs NVIDIA's code passed again by itself (an attempt repeated "
                          "after an out-of-memory error, or the double-precision tier moved to the processor): they "
                          "could not be reserved beforehand and are counted AFTER they were made (PLAN_SESION_7.md "
                          "section 3); the exit code of part B is 14, unless a hard check failed or a defect was "
                          "found (11, 13: section 6)"}
        rec.update(dict(info or {}))
        if k:
            self._apply({K.U_AFTER: k}, {K.AFTER_RECORD_KEY: rec})
        elif rows:
            self.record(K.AFTER_RECORD_KEY, rec)
        return k, rows - k

    def sub(self, use):
        if str(use) not in K.ALL_USES:
            raise KeyError("the plan's table names no use %r" % (use,))
        return _Sub(self, str(use))

    # ---- rule 4: the passes a row plans, and those it does not ----------------------------------------
    def certificate_uses(self, n_list, repeat):
        """The uses under which ONE certificate of R4.3 counts its passes (one re-evaluation, two interval passes),
        or None when no pass is left for it (the hit is then 'not decided', counted).  A first certificate of a hit
        is what the rows plan ('rule4_reevaluation', one per hit; 'r43_passes', two per hit); a certificate made
        AGAIN (it was started before and cut) is planned by no row: its passes are counted under
        'rule4_reevaluation_again' and 'r43_passes_again', from the passes of the session that no row plans.  Either
        all three passes can be counted, or None is returned and nothing is counted (the signature of
        s6_ledger.Ledger6.certificate_uses, which s6_rule4.run_r43 calls)."""
        n_list = int(n_list)
        first = not repeat
        use_a = K.U_REEVAL if (first and self.used(K.U_REEVAL) + 1 <= n_list) else K.U_REEVAL_AGAIN
        use_b = K.U_R43 if (first and self.used(K.U_R43) + 2 <= 2 * n_list) else K.U_R43_AGAIN
        if self.room_for(use_a)[0] < 1 or self.room_for(use_b)[0] < 2:
            return None
        again = (1 if use_a in K.AGAIN_USES else 0) + (2 if use_b in K.AGAIN_USES else 0)
        if self.again_room() < again:        # part A never takes the last 4 of the 241 (they are part B's warm-up rows)
            return None
        if int(self.table["guard_total"]) - self.ordinary_total() < 3:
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

    # ---- records, report ------------------------------------------------------------------------------
    def record(self, key, value):
        self.d.setdefault("records", {})[str(key)] = json.loads(json.dumps(value))
        self.d["updated_utc"] = _now()
        self._save()

    def records(self):
        return dict(self.d.get("records") or {})

    def report(self):
        d = json.loads(json.dumps(self.d))
        d["total_counted"] = self.total()
        d["counted_by_session_7"] = self.session_total()
        d["left_before_%d" % (int(self.table["guard_total"]),)] = int(self.table["guard_total"]) - self.ordinary_total()
        d["left_of_the_241_for_part_A"] = self.again_room()
        d["left_of_the_241_for_the_warm_up_rows_of_part_B"] = self.warmup_room()
        d["rows_counted_after_being_made"] = self.used(K.U_AFTER)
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
# the prior across the two parts
# ----------------------------------------------------------------------------

def read_prior(prior_dir, declared_runs, weights_sha256, table=None, ledger_name=K.LEDGER_NAME):
    """(prior, info): the base 493,165 plus the ledger of the earlier run of session 7 (part A), when its file is in
    prior_dir (session7_prior/).  Refusals (Refused, before anything is evaluated): N >= 1 earlier runs are declared
    and the ledger is absent; prior_dir holds files of part A but not its ledger; the ledger is not one of these
    weights, cap, table and base prior, or is not consistent with itself; the declaration does not match the number
    of runs the ledger counts.  A ledger present without a declaration is counted all the same and said.
    info: 'prior', 'earlier_runs', 'earlier_passes', 'by_use_in_prior', 'records', 'earlier_ledger', 'earlier_files'."""
    table = table or K.LEDGER_TABLE
    base = int(table["prior_base"])
    n_decl = None if declared_runs is None else int(declared_runs)
    if n_decl is not None and n_decl < 0:
        raise Refused("the declared number of earlier runs of session 7 is %d (it must be >= 0)" % (n_decl,))
    declared = bool(n_decl)
    info = {"prior_base": base, "earlier_runs_declared": n_decl, "earlier_ledger": None, "earlier_passes": 0,
            "earlier_runs": 0, "earlier_files": [], "by_use_in_prior": {}, "records": {}, "prior": base}
    path = os.path.join(prior_dir, ledger_name) if prior_dir else None
    present = bool(path) and os.path.isfile(path)
    if prior_dir and os.path.isdir(prior_dir):
        info["earlier_files"] = sorted(n for n in os.listdir(prior_dir) if os.path.isfile(os.path.join(prior_dir, n)))
    others = [n for n in info["earlier_files"] if n in K.PRIOR_FILES and n != ledger_name]
    if others and not present:
        raise Refused("%s/ holds files of an earlier run of session 7 (%s) but not its ledger (%s): that run's passes "
                      "would be counted nowhere; refused, rule 3" % (K.PRIOR_DIR_NAME, ", ".join(others), ledger_name))
    if declared and not present:
        raise Refused("the declaration says %d earlier run(s) of session 7, but its ledger (%s) is absent: the program "
                      "refuses to start" % (n_decl, path or "no %s/ given" % (K.PRIOR_DIR_NAME,)))
    if not present:
        return base, info
    try:
        d = _read(path)
        p_old, started, cap = int(d["prior_evaluations"]), int(d["evaluations_started"]), int(d["cap"])
        w_old = str(d["weights_sha256"])
        runs_before = int(d[K.LEDGER_RUNS_KEY])
        by_use = {}
        for key in ("by_use_in_prior", "by_use"):
            for k, v in (d.get(key) or {}).items():
                by_use[str(k)] = by_use.get(str(k), 0) + int(v)
    except Exception as exc:
        raise Refused("%s is not a readable ledger of session 7 (%r)" % (path, exc))
    runs = runs_before + (1 if started > 0 else 0)
    if w_old != str(weights_sha256) or cap != int(table["cap"]) or p_old < base or started < 0 \
            or p_old + started > int(table["guard_total"]) + int(table["after_bound"]) \
            or json.dumps(d.get("table"), sort_keys=True) != json.dumps(json.loads(json.dumps(table)), sort_keys=True):
        raise Refused("%s is not a session-7 ledger of these weights (weights %s, cap %d, prior %d >= %d, started %d, "
                      "the plan's table expected): it cannot be added to the prior of rule 3"
                      % (path, w_old, cap, p_old, base, started))
    if (runs_before == 0) != (p_old == base) or sum(by_use.values()) != p_old + started - base \
            or any(u not in K.ALL_USES for u in by_use):
        raise Refused("%s is not consistent with itself (runs in its prior %d, prior %d, base %d, passes by use %d, total "
                      "above the base %d, or a use the plan's table does not have): refused"
                      % (path, runs_before, p_old, base, sum(by_use.values()), p_old + started - base))
    if n_decl is not None and n_decl >= 1 and runs != n_decl:
        raise Refused("the ledger in %s/ counts %d run(s) of session 7, but %s declares %d: refused, rule 3"
                      % (K.PRIOR_DIR_NAME, runs, K.DECLARATION_NAME, n_decl))
    prior = p_old + started
    info.update({"earlier_ledger": {"file": path, "prior_evaluations": p_old, "evaluations_started": started,
                                    "runs_counted": runs},
                 "earlier_passes": prior - base, "earlier_runs": runs, "by_use_in_prior": by_use,
                 "records": dict(d.get("records") or {}), "prior": prior})
    if not declared:
        info["note"] = ("an earlier run's ledger is present although none was declared: it is counted (counting more "
                        "can only stop sooner); it counts %d run(s) of session 7" % (runs,))
    return prior, info


def part_refusal(part, info):
    """Why a run of this part may NOT start, or None (the stricter reading of plan sections 2, 4 and 5: every
    candidate is evaluated ONCE, and part B is the one further run):
      part 'a'  no earlier run of session 7 may exist (a ledger in session7_prior/, or a declaration above 0);
      part 'b'  the ledger of part A must travel and count the candidates; a part B that reserved its rows is recorded
                in its ledger, and a run whose earlier ledger holds that record would be a third run."""
    info = info or {}
    part = str(part)
    if part not in K.PARTS:
        return "the part must be 'a' or 'b', got %r" % (part,)
    if (info.get("records") or {}).get(K.PART_B_KEY):
        return ("the ledger of the earlier run records that part B already reserved NVIDIA's rows (%s): part B is the "
                "one further run of session 7 (S7.08) and the programs refuse another"
                % ((info["records"][K.PART_B_KEY] or {}).get("utc"),))
    if part == "a":
        if info.get("earlier_ledger") or int(info.get("earlier_runs_declared") or 0) > 0:
            return ("part A is the first run of session 7: it evaluates every candidate once, and an earlier run of "
                    "session 7 is declared or its ledger is present (%s): refused; what part A left is continued by "
                    "part B only" % (K.PRIOR_DIR_NAME,))
        return None
    if not info.get("earlier_ledger"):
        return ("part B needs the ledger of part A in %s/ and the declaration of that run (%s: 1)"
                % (K.PRIOR_DIR_NAME, K.DECLARATION_NAME))
    if int(info.get("earlier_runs_declared") or 0) < 1:
        return "part B is a later run: %s must declare the earlier run (part A)" % (K.DECLARATION_NAME,)
    if int((info.get("by_use_in_prior") or {}).get(K.U_CAND, 0)) != K.N_CANDIDATES:
        return ("the ledger of part A counts %s candidates, not the %d of the plan: part B evaluates no candidate and "
                "does not start on an incomplete part A" % ((info.get("by_use_in_prior") or {}).get(K.U_CAND, 0),
                                                            K.N_CANDIDATES))
    return None


def open_ledger(path, weights_sha256, s6_ledger_path, prior_dir=None, declared_runs=None, table=None):
    """(Ledger7, prior info) for this run: the base prior READ from the pinned ledger of session 6 and compared with
    the plan's 493,165, the earlier run of session 7 with every guard (read_prior), then the ledger file (created,
    or the one this run already wrote: same weights, cap, table and prior)."""
    table = table or K.LEDGER_TABLE
    base = base_prior_from_s6(s6_ledger_path)
    if base != int(table["prior_base"]):
        raise Refused("the pinned ledger of session 6 gives %d, the plan's table %d" % (base, int(table["prior_base"])))
    prior, info = read_prior(prior_dir, declared_runs, weights_sha256, table=table)
    led = Ledger7(path, weights_sha256, prior, table=table, runs_in_prior=info.get("earlier_runs", 0),
                  by_use_in_prior=info.get("by_use_in_prior"), records=info.get("records"))
    return led, info
