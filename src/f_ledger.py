#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
f_ledger.py -- the ledger of MEASUREMENT F (PLAN_MEDIDA_F.md section 3): "A ledger of its own (f_ledger.json): shots
screened, double-precision passes, per p and basis, written before each block.  Its caps are the numbers of section 2
(60,000,000 screened shots; at most 400,000 double-precision passes; if that second cap is reached the session stops
and says so).  The 800 inputs of the port check, through the screen and through my copy, and the passes of stop rule
2 are in this ledger too.  The ledger of rule 3 is not read, written or changed by any program of this measurement."

STANDARD LIBRARY ONLY.  This file knows ONE file, f_ledger.json in the output folder of the measurement (and, when
the author decides on a later run, the f_ledger.json of the earlier run, read once).  It never opens a ledger of
rule 3: no name of such a file appears in the programs of this measurement.

WHAT IS COUNTED
  screened[k][basis]       the shots of the measurement sent to the screen, counted BEFORE their block is sampled
                           (a block that is then interrupted stays counted: counting more can only stop sooner).
                           Caps: the table's maximum per (p, basis) and 60,000,000 in all.
  f64[k][basis][kind]      the double-precision passes of the measurement, counted BEFORE they are made; kind is
                           'discordant' (every shot on which the screen's pipeline and the matcher differ), 'sample'
                           (the sample fixed by a hash, 1 in 10) or 'rest' (the others inside the margin, made only
                           when they are fewer than 20,000 at that p).
  apart                    what is not a shot of the measurement, IN THIS LEDGER TOO (plan section 3): the two
                           zero-syndrome inputs of stop rule 2 and the 800 inputs of the port check, through the
                           screen ('*_screen') and through my copy in double precision ('*_f64'): 1,604 passes.
  THE CAP OF 400,000 counts EVERY double-precision pass of this file: f64[...] and the '*_f64' entries of 'apart'
  (the stricter reading; 802 passes with the plan's numbers).  THE CAP OF 60,000,000 counts the shots of the
  measurement; the 802 screen passes of 'apart' are listed, not counted in it (60,000,000 is exactly the sum of the
  table, so counting them would forbid the last block).

EARLIER RUNS
  The plan foresees ONE run ("No p is added, repeated or extended after results are seen").  start() refuses when a
  ledger already in the output folder, or the ledger of an earlier run given as prior, counts any screened shot of
  the measurement.  An earlier run that stopped before its first block (nothing screened) is carried: its passes
  stay counted, ONCE: a ledger found both in the output folder and as prior (the same file, or one that already
  carries the other) is not carried twice (reports/44, m8); the SHA-256 of every ledger carried is kept.
"""
from __future__ import annotations

import json
import os
import time

import f_core as C

KINDS = ("discordant", "sample", "rest")
APART = ("rule2_screen", "rule2_f64", "port_check_screen", "port_check_f64")
APART_F64 = ("rule2_f64", "port_check_f64")


class CapReached(Exception):
    """A cap of the ledger would be passed: nothing was written and nothing may be run."""


class LedgerRefused(Exception):
    """The ledger cannot be opened as the plan asks (an earlier run, an unreadable file, other numbers)."""


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class FLedger(object):
    def __init__(self, path, table=C.TABLE, bases=C.BASES, cap_screened=C.CAP_SCREENED, cap_f64=C.CAP_F64,
                 plan_sha256=C.PLAN_F_SHA256):
        self.path = path
        self.bases = tuple(bases)
        self.max_per_basis = dict((str(int(r[0])), int(r[2])) for r in table)
        self.d = {
            "what": "the ledger of measurement F (PLAN_MEDIDA_F.md section 3); NOT the ledger of rule 3, which no "
                    "program of this measurement reads or writes",
            "plan": C.PLAN_NAME, "plan_sha256": plan_sha256,
            "caps": {"screened_shots": int(cap_screened), "double_precision_passes": int(cap_f64),
                     "screened_shots_per_p_and_basis": dict(self.max_per_basis)},
            "p_of_order": dict((str(int(r[0])), float(r[1])) for r in table),
            "screened": dict((k, dict((b, 0) for b in self.bases)) for k in self.max_per_basis),
            "f64": dict((k, dict((b, dict((kind, 0) for kind in KINDS)) for b in self.bases))
                        for k in self.max_per_basis),
            "apart": dict((name, 0) for name in APART),
            "prior": {"screened": 0, "f64": 0, "apart": dict((name, 0) for name in APART), "source": None,
                      "carried_sha256": []},
            "totals": {}, "writes": 0, "created_utc": _now(), "updated_utc": None,
        }
        self._totals()

    # ---- totals -------------------------------------------------------------------------------------------
    def screened_total(self):
        return int(self.d["prior"]["screened"]) + sum(sum(v.values()) for v in self.d["screened"].values())

    def f64_measurement(self):
        return sum(sum(sum(kinds.values()) for kinds in per.values()) for per in self.d["f64"].values())

    def f64_total(self):
        """Every double-precision pass counted toward the cap of 400,000."""
        return (int(self.d["prior"]["f64"]) + self.f64_measurement()
                + sum(int(self.d["apart"][name]) for name in APART_F64))

    def f64_left(self):
        return int(self.d["caps"]["double_precision_passes"]) - self.f64_total()

    def screened_left(self):
        return int(self.d["caps"]["screened_shots"]) - self.screened_total()

    def _totals(self):
        self.d["totals"] = {
            "screened_shots": self.screened_total(), "screened_shots_left": self.screened_left(),
            "double_precision_passes": self.f64_total(), "double_precision_passes_left": self.f64_left(),
            "double_precision_passes_of_the_measurement": self.f64_measurement(),
            "screen_passes_apart_not_in_the_cap": sum(int(self.d["apart"][n]) for n in APART if n not in APART_F64),
        }
        return self.d["totals"]

    def save(self):
        self._totals()
        self.d["writes"] = int(self.d["writes"]) + 1
        self.d["updated_utc"] = _now()
        C.write_json_strict(self.path, self.d)

    # ---- counting (always BEFORE the work) ----------------------------------------------------------------
    def _key(self, k, basis):
        key, b = str(int(k)), str(basis).upper()
        if key not in self.max_per_basis or b not in self.bases:
            raise KeyError("the ledger has no row for the p of order %r, basis %r" % (k, basis))
        return key, b

    def reserve_screened(self, k, basis, n):
        """Counts n shots of (k, basis) before their block is sampled, and writes the file.  Raises CapReached (and
        writes nothing) when the maximum of that (p, basis) or the cap of 60,000,000 would be passed."""
        key, b = self._key(k, basis)
        n = int(n)
        if n < 0:
            raise ValueError("a negative number of shots")
        have = int(self.d["screened"][key][b])
        if have + n > self.max_per_basis[key]:
            raise CapReached("the p of order %s, basis %s: %d shots counted, %d more would pass its maximum of %d"
                             % (key, b, have, n, self.max_per_basis[key]))
        if self.screened_total() + n > int(self.d["caps"]["screened_shots"]):
            raise CapReached("%d screened shots counted, %d more would pass the cap of %d"
                             % (self.screened_total(), n, int(self.d["caps"]["screened_shots"])))
        self.d["screened"][key][b] = have + n
        self.save()

    def reserve_f64(self, k, basis, kinds):
        """Counts double-precision passes of (k, basis) before they are made, and writes the file.  kinds:
        {'discordant': n, 'sample': n, 'rest': n} (any subset).  Raises CapReached (and writes nothing) when the cap
        of 400,000 would be passed: the session then stops and says so."""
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
        """Counts passes that are not shots of the measurement (stop rule 2, the port check) before they are made.
        The double-precision ones count toward the cap of 400,000 (CapReached when it would be passed)."""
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


def read_counts(path):
    """(screened shots of the measurement, double-precision passes toward the cap, the 'apart' counts, the SHA-256
    of the ledgers already carried inside it) of a ledger file written by this module, earlier runs carried in it
    included.  Raises LedgerRefused when it cannot be read."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        prior = d.get("prior") or {}
        screened = int(prior.get("screened", 0)) + sum(int(v) for per in d["screened"].values() for v in per.values())
        f64 = int(prior.get("f64", 0)) + sum(int(v) for per in d["f64"].values() for kinds in per.values()
                                             for v in kinds.values())
        own = dict((name, int((d.get("apart") or {}).get(name, 0))) for name in APART)
        f64 += sum(own[name] for name in APART_F64)       # prior['f64'] already holds the earlier runs' '*_f64'
        apart = dict((name, own[name] + int((prior.get("apart") or {}).get(name, 0))) for name in APART)
        inside = [str(s) for s in (prior.get("carried_sha256") or [])]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise LedgerRefused("the ledger %s cannot be read (%s: %s)" % (path, type(exc).__name__, exc))
    return screened, f64, apart, inside


def start(path, prior_path=None, **kw):
    """The ledger of this run, written at once (before any pass).  Refuses (LedgerRefused) when f_ledger.json is
    already in the output folder with screened shots, or when the ledger of an earlier run (prior_path) counts
    screened shots: the plan foresees one run ("the measurement is not resumed and not repeated"), and the author
    decides.  A ledger without screened shots (a run that stopped before its first block) is carried: its passes
    stay counted, once (the same file found twice, or a file that another carried ledger already holds, is not
    added again)."""
    found, seen = [], set()
    for src in (path, prior_path):
        if not src or not os.path.isfile(src):
            continue
        screened, f64, apart, inside = read_counts(src)
        if screened > 0:
            raise LedgerRefused("the ledger %s counts %d screened shots of an earlier run of measurement F.  "
                                "PLAN_MEDIDA_F.md section 2: 'No p is added, repeated or extended after results are "
                                "seen. One run: the measurement is not resumed and not repeated': nothing is run; "
                                "the author decides with that ledger in front of him" % (src, screened))
        sha = C.sha256_file(src)
        if sha in seen:
            continue                                      # the same ledger in the output folder and as prior
        seen.add(sha)
        found.append((src, sha, f64, apart, inside))
    held = set(s for item in found for s in item[4])       # ledgers that a found ledger already carries
    carried = [item for item in found if item[1] not in held]
    led = FLedger(path, **kw)
    for src, sha, f64, apart, inside in carried:
        # f64 already holds the '*_f64' entries of apart: they are carried once, inside prior['f64']
        led.d["prior"]["f64"] = int(led.d["prior"]["f64"]) + int(f64)
        for name in APART:
            led.d["prior"]["apart"][name] = int(led.d["prior"]["apart"][name]) + int(apart[name])
        led.d["prior"]["source"] = (led.d["prior"]["source"] or []) + [
            {"file": src, "sha256": sha, "double_precision_passes": int(f64), "apart": apart, "read_utc": _now()}]
    led.d["prior"]["carried_sha256"] = sorted(set(s for item in found for s in [item[1]] + list(item[4])))
    if led.f64_total() > int(led.d["caps"]["double_precision_passes"]):
        raise LedgerRefused("earlier runs already count %d double-precision passes, more than the cap of %d"
                            % (led.f64_total(), int(led.d["caps"]["double_precision_passes"])))
    if os.path.isfile(path):
        os.replace(path, path + ".earlier.%d" % (int(time.time()),))
    led.save()
    return led
