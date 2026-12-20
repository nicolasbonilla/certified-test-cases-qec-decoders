#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
g_ledger.py -- the ledgers of MEASUREMENT G (PLAN_MEDIDA_G.md section 3): "Three ledgers of their own, one per run,
not shared (g_ledger.json of each run): shots screened, double-precision passes, passes of NVIDIA's module (5 per row
and basis, as the audit counts them), per order and basis, written before each block or each dump. ...  A row that
NVIDIA's driver repeats by itself is counted after it was made, is reported, and does not stop the run or take a
sentence away. ...  The ledgers of rule 3 and of F are not read, written or changed."  The technical test G-T has a
ledger of its own too (plan section 5).

STANDARD LIBRARY ONLY.  This file knows ONE kind of file: g_ledger.json of a run of G (in the output folder, and, for
the one-run rule, the copies that the coordinator puts into g_prior/ of the code dataset).  It opens no ledger of
rule 3 and no ledger of measurement F (it only reuses the two exception classes of f_ledger.py, so that the
functions of f_measure.py that G reuses unchanged recognise a cap).

WHAT IS COUNTED (always BEFORE the work, except the last line)
  screened[k][basis]            the shots of order k sent to the screen, counted before their block is sampled.
                                Caps: the order's FIXED number per basis, and the run's total (the table).
  f64[k][basis][kind]           the double-precision passes of my copy on the shots of E: 'discordant' (D),
                                'both_wrong' (W), 'sample' (S); 'technical' only in the technical test (every other
                                shot).
  apart                         stop rule 2 and the port checks, through the screen ('*_screen': listed, NOT in the
                                cap of screened shots, which is exactly the table) and through my copy in double
                                precision ('*_f64': they count toward the cap of double-precision passes).
  nvidia[k][basis]              the rows handed to NVIDIA's code and their passes, 5 per row and basis, reserved in
                                ONE write before the order's dump; 'warmup_rows' apart (the warm-up row of each
                                compiled run, 2 per basis), counted toward the same cap.
  nvidia_counted_after          rows that NVIDIA's driver passed again by itself (an attempt repeated after an
                                out-of-memory error, the double-precision tier moved to the processor): written
                                AFTER they were made, reported, never refused (plan section 3).

ONE RUN (plan section 5).  A run is SPENT once a block of the table was reserved, a row was reserved for NVIDIA's
code, or it was stopped by stop rule 2 or by a check of rule 1.  start() refuses when a ledger of the same run that
is spent is found (in the output folder or among the prior ledgers of the code dataset).  A ledger of an earlier
start that is not spent (a refused start, a failed set-up) is carried: its passes stay counted and its start is
listed.  The technical test is not a run of the plan: its ledger is its own and nothing refuses it.
"""
from __future__ import annotations

import json
import os
import time

import g_core as G
from f_ledger import CapReached, LedgerRefused      # the classes only: f_measure.py's reused functions catch them

KINDS = ("discordant", "both_wrong", "sample", "technical")
APART = ("rule2_screen", "rule2_f64", "port_check_screen", "port_check_f64")
APART_F64 = ("rule2_f64", "port_check_f64")


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class GLedger(object):
    def __init__(self, path, run, orders, caps, bases=G.BASES, plan_sha256=G.PLAN_G_SHA256):
        self.path = path
        self.bases = tuple(bases)
        self.max_per_basis = dict((str(int(o["order"])), int(o["shots_per_basis"])) for o in orders)
        keys = list(self.max_per_basis)
        self.d = {
            "what": "the ledger of run %s of measurement G (PLAN_MEDIDA_G.md section 3); NOT the ledger of rule 3 and "
                    "NOT the ledger of measurement F, which no program of G reads or writes; the ledgers are given "
                    "side by side and never added" % (G.run_label(run),),
            "run": str(run), "technical_test": str(run) == G.TECHNICAL_RUN,
            "plan": G.PLAN_NAME, "plan_sha256": plan_sha256,
            "caps": {"screened_shots": int(caps["screened"]), "double_precision_passes": int(caps["f64"]),
                     "passes_of_nvidias_module": int(caps["nvidia"]),
                     "screen_passes_apart_foreseen": int(caps.get("screen_apart", 0)),
                     "screened_shots_per_order_and_basis": dict(self.max_per_basis)},
            "orders": dict((str(int(o["order"])), {"model": o["model"], "d": int(o["d"]), "p": float(o["p"])})
                           for o in orders),
            "screened": dict((k, dict((b, 0) for b in self.bases)) for k in keys),
            "f64": dict((k, dict((b, dict((kind, 0) for kind in KINDS)) for b in self.bases)) for k in keys),
            "apart": dict((name, 0) for name in APART),
            "nvidia": dict((k, dict((b, {"rows": 0, "passes": 0, "warmup_rows": 0}) for b in self.bases))
                           for k in keys),
            "nvidia_counted_after": [],
            "spent": False, "spent_why": [],
            "starts": [], "prior": {"f64": 0, "apart": dict((name, 0) for name in APART), "source": [],
                                    "carried_sha256": []},
            "totals": {}, "writes": 0, "created_utc": _now(), "updated_utc": None,
        }
        self._totals()

    # ---- totals -------------------------------------------------------------------------------------------
    def screened_total(self):
        return sum(sum(v.values()) for v in self.d["screened"].values())

    def f64_measurement(self):
        return sum(sum(sum(kinds.values()) for kinds in per.values()) for per in self.d["f64"].values())

    def f64_total(self):
        """Every double-precision pass counted toward the cap."""
        return (int(self.d["prior"]["f64"]) + self.f64_measurement()
                + sum(int(self.d["apart"][name]) for name in APART_F64))

    def nvidia_reserved(self):
        return sum(int(v["passes"]) + int(v["warmup_rows"]) for per in self.d["nvidia"].values() for v in per.values())

    def nvidia_after(self):
        return sum(int(item.get("passes", 0)) for item in self.d["nvidia_counted_after"])

    def nvidia_total(self):
        return self.nvidia_reserved() + self.nvidia_after()

    def _totals(self):
        caps = self.d["caps"]
        self.d["totals"] = {
            "screened_shots": self.screened_total(),
            "screened_shots_left": int(caps["screened_shots"]) - self.screened_total(),
            "double_precision_passes": self.f64_total(),
            "double_precision_passes_left": int(caps["double_precision_passes"]) - self.f64_total(),
            "double_precision_passes_of_the_measurement": self.f64_measurement(),
            "screen_passes_apart_not_in_the_cap": sum(int(self.d["apart"][n]) for n in APART if n not in APART_F64),
            "passes_of_nvidias_module": self.nvidia_total(),
            "passes_of_nvidias_module_reserved_before_the_dumps": self.nvidia_reserved(),
            "passes_of_nvidias_module_counted_after_they_were_made": self.nvidia_after(),
            "passes_of_nvidias_module_left": int(caps["passes_of_nvidias_module"]) - self.nvidia_total(),
        }
        return self.d["totals"]

    def save(self):
        self._totals()
        self.d["writes"] = int(self.d["writes"]) + 1
        self.d["updated_utc"] = _now()
        G.write_json_strict(self.path, self.d)

    # ---- counting (always BEFORE the work) ----------------------------------------------------------------
    def _key(self, k, basis):
        key, b = str(int(k)), str(basis).upper()
        if key not in self.max_per_basis or b not in self.bases:
            raise KeyError("the ledger has no row for order %r, basis %r" % (k, basis))
        return key, b

    def mark_spent(self, why, save=True):
        """The run is spent (plan section 5): a later start of the same run refuses."""
        self.d["spent"] = True
        if why not in self.d["spent_why"]:
            self.d["spent_why"].append(str(why))
        if save:
            self.save()

    def reserve_screened(self, k, basis, n):
        """Counts n shots of (k, basis) before their block is sampled, and writes the file.  Raises CapReached (and
        writes nothing) when the order's FIXED number per basis or the run's cap would be passed.  From this write on
        the run is spent."""
        key, b = self._key(k, basis)
        n = int(n)
        if n < 0:
            raise ValueError("a negative number of shots")
        have = int(self.d["screened"][key][b])
        if have + n > self.max_per_basis[key]:
            raise CapReached("order %s, basis %s: %d shots counted, %d more would pass its number of %d"
                             % (key, b, have, n, self.max_per_basis[key]))
        if self.screened_total() + n > int(self.d["caps"]["screened_shots"]):
            raise CapReached("%d screened shots counted, %d more would pass the cap of %d"
                             % (self.screened_total(), n, int(self.d["caps"]["screened_shots"])))
        self.d["screened"][key][b] = have + n
        if n > 0 and not self.d["technical_test"]:
            self.mark_spent("a block of the table was drawn", save=False)
        self.save()

    def reserve_f64(self, k, basis, kinds):
        """Counts double-precision passes of (k, basis) before they are made, and writes the file.  kinds:
        {'discordant': n, 'both_wrong': n, 'sample': n, 'technical': n} (any subset).  Raises CapReached (and writes
        nothing) when the cap would be passed."""
        key, b = self._key(k, basis)
        add = dict((kind, int(v)) for kind, v in kinds.items())
        if any(kind not in KINDS or v < 0 for kind, v in add.items()):
            raise ValueError("unknown kind of pass or negative number: %r" % (kinds,))
        n = sum(add.values())
        if self.f64_total() + n > int(self.d["caps"]["double_precision_passes"]):
            raise CapReached("%d double-precision passes counted, %d more would pass the cap of %d"
                             % (self.f64_total(), n, int(self.d["caps"]["double_precision_passes"])))
        for kind, v in add.items():
            self.d["f64"][key][b][kind] = int(self.d["f64"][key][b][kind]) + v
        self.save()

    def add_apart(self, name, n):
        """Counts passes that are not shots of the table (stop rule 2, the port checks) before they are made.  The
        double-precision ones count toward the cap of double-precision passes (CapReached when it would be passed)."""
        if name not in APART:
            raise KeyError("unknown use %r" % (name,))
        n = int(n)
        if n < 0:
            raise ValueError("a negative number of passes")
        if name in APART_F64 and self.f64_total() + n > int(self.d["caps"]["double_precision_passes"]):
            raise CapReached("%d double-precision passes counted, %d more (%s) would pass the cap of %d"
                             % (self.f64_total(), n, name, int(self.d["caps"]["double_precision_passes"])))
        self.d["apart"][name] = int(self.d["apart"][name]) + n
        self.save()

    def reserve_nvidia(self, k, n_rows, bases=None):
        """ONE write before the dump of order k: n_rows rows per basis, 5 passes per row and basis, and the warm-up
        rows (2 per basis) apart.  Raises CapReached (and writes nothing) when the cap of passes of NVIDIA's module
        would be passed.  From this write on the run is spent (rows are about to be handed to NVIDIA's code).
        Returns the number of passes reserved."""
        bases = tuple(self.bases if bases is None else bases)
        key = str(int(k))
        if key not in self.max_per_basis or any(b not in self.bases for b in bases):
            raise KeyError("the ledger has no row for order %r, bases %r" % (k, bases))
        n_rows = int(n_rows)
        if n_rows < 1:
            raise ValueError("at least one row is handed over")
        if any(int(self.d["nvidia"][key][b]["rows"]) > 0 for b in bases):
            raise LedgerRefused("the rows of order %s are already reserved: a dump is made once" % (key,))
        passes, warm = G.nvidia_passes(n_rows, len(bases))
        if self.nvidia_total() + passes + warm > int(self.d["caps"]["passes_of_nvidias_module"]):
            raise CapReached("%d passes of NVIDIA's module counted, %d more (order %s: %d rows per basis, %d bases, 5 "
                             "per row, %d warm-up rows) would pass the cap of %d"
                             % (self.nvidia_total(), passes + warm, key, n_rows, len(bases), warm,
                                int(self.d["caps"]["passes_of_nvidias_module"])))
        for b in bases:
            self.d["nvidia"][key][b] = {"rows": n_rows, "passes": G.NVIDIA_PASSES_PER_ROW * n_rows,
                                        "warmup_rows": G.NVIDIA_WARMUP_ROWS_PER_BASIS}
        if not self.d["technical_test"]:
            self.mark_spent("rows were handed to NVIDIA's code", save=False)
        self.save()
        return passes + warm

    def count_nvidia_after(self, k, passes, what):
        """Plan section 3: "A row that NVIDIA's driver repeats by itself is counted after it was made, is reported,
        and does not stop the run or take a sentence away."  Never refuses, whatever the cap."""
        passes = int(passes)
        if passes <= 0:
            return 0
        self.d["nvidia_counted_after"].append({"order": int(k), "passes": passes, "what": what, "utc": _now(),
                                               "beyond_the_cap": bool(self.nvidia_total() + passes
                                                                      > int(self.d["caps"]["passes_of_nvidias_module"]))})
        self.save()
        return passes

    def add_start(self, info):
        self.d["starts"].append(dict(info, utc=_now()))
        self.save()


def read_state(path):
    """What a ledger file of G says: {'run', 'spent', 'spent_why', 'screened', 'nvidia_rows', 'f64', 'apart',
    'starts', 'inside'}.  Raises LedgerRefused when it cannot be read as a ledger of G."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        prior = d.get("prior") or {}
        screened = sum(int(v) for per in d["screened"].values() for v in per.values())
        rows = sum(int(v.get("rows", 0)) for per in (d.get("nvidia") or {}).values() for v in per.values())
        own_apart = dict((name, int((d.get("apart") or {}).get(name, 0))) for name in APART)
        f64 = int(prior.get("f64", 0)) + sum(int(v) for per in d["f64"].values() for kinds in per.values()
                                             for v in kinds.values()) + sum(own_apart[n] for n in APART_F64)
        apart = dict((name, own_apart[name] + int((prior.get("apart") or {}).get(name, 0))) for name in APART)
        out = {"run": str(d["run"]), "spent": bool(d.get("spent")) or screened > 0 or rows > 0,
               "spent_why": list(d.get("spent_why") or []), "screened": screened, "nvidia_rows": rows, "f64": f64,
               "apart": apart, "starts": list(d.get("starts") or []),
               "inside": [str(s) for s in (prior.get("carried_sha256") or [])],
               "technical_test": bool(d.get("technical_test"))}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise LedgerRefused("the ledger %s cannot be read (%s: %s)" % (path, type(exc).__name__, exc))
    return out


def start(path, run, orders, caps, prior_paths=(), start_info=None, **kw):
    """The ledger of this start of run `run`, written at once (before any pass).  Refuses (LedgerRefused) when a
    ledger of the same run that is SPENT is found in the output folder or among prior_paths (plan section 5: "Once a
    block of the table was drawn the run's ledger is copied into the code dataset and a later start refuses"; "A stop
    by stop rule 2 or by a check of rule 1 is a run even if no shot of the table was drawn: it is not sent again").
    A ledger of the same run that is not spent (a start that drew no shot and handed no row to NVIDIA's code) is
    carried once: its double-precision passes and its passes apart stay counted, and its starts are listed.  A ledger
    of another run is not this run's and is ignored (it is named in 'prior').  For the technical test nothing is
    refused and nothing is carried."""
    run = str(run)
    technical = run == G.TECHNICAL_RUN
    found, seen, others = [], set(), []
    for src in [path] + [p for p in (prior_paths or ()) if p]:
        if not src or not os.path.isfile(src):
            continue
        st = read_state(src)
        if st["run"] != run:
            others.append({"file": src, "run": st["run"]})
            continue
        if technical:
            continue
        if st["spent"]:
            raise LedgerRefused("the ledger %s is that of a run %s that was already made (%s; %d screened shots, %d "
                                "rows handed to NVIDIA's code).  PLAN_MEDIDA_G.md section 2: 'One run of G-A, one of "
                                "G-B and one of G-C'; section 5: a later start refuses.  Nothing is run"
                                % (src, G.run_label(run), "; ".join(st["spent_why"]) or "spent", st["screened"],
                                   st["nvidia_rows"]))
        sha = G.sha256_file(src)
        if sha in seen:
            continue
        seen.add(sha)
        found.append((src, sha, st))
    held = set(s for item in found for s in item[2]["inside"])
    carried = [item for item in found if item[1] not in held]
    led = GLedger(path, run, orders, caps, **kw)
    for src, sha, st in carried:
        led.d["prior"]["f64"] = int(led.d["prior"]["f64"]) + int(st["f64"])
        for name in APART:
            led.d["prior"]["apart"][name] = int(led.d["prior"]["apart"][name]) + int(st["apart"][name])
        led.d["prior"]["source"].append({"file": src, "sha256": sha, "double_precision_passes": int(st["f64"]),
                                         "apart": st["apart"], "read_utc": _now()})
        led.d["starts"].extend(dict([(key, v) for key, v in s.items() if key != "this_start"],
                                    carried_from=os.path.basename(src)) for s in st["starts"])
    led.d["prior"]["carried_sha256"] = sorted(set(s for item in found for s in [item[1]] + list(item[2]["inside"])))
    led.d["prior"]["ledgers_of_other_runs_ignored"] = others
    if led.f64_total() > int(led.d["caps"]["double_precision_passes"]):
        raise LedgerRefused("earlier starts already count %d double-precision passes, more than the cap of %d"
                            % (led.f64_total(), int(led.d["caps"]["double_precision_passes"])))
    if os.path.isfile(path):
        os.replace(path, path + ".earlier.%d" % (int(time.time()),))
    led.d["starts"].append(dict(start_info or {}, utc=_now(), this_start=True))
    led.save()
    return led


def load(path, run, orders, caps, **kw):
    """The ledger of this run, read again from its file by a later step of the same run (the vendor step)."""
    led = GLedger(path, run, orders, caps, **kw)
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    if str(d.get("run")) != str(run):
        raise LedgerRefused("the ledger %s is that of run %r, not of run %r" % (path, d.get("run"), run))
    led.d = d
    led._totals()
    return led
