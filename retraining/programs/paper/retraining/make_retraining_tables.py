#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_retraining_tables.py -- every table of the retraining study registered on 2026-12-05
(osf_registration/2026-12-05_preregistration/PREREGISTRATION.md, "the registration"; "L" = its line numbers) and
the numbers file paper/retraining/data/numbers.json (with the LaTeX macros data/numbers.tex), from the collected
outputs of the frozen evaluation programs.

All registered statistics are computed by the FROZEN files eval_programs/hypotheses.py and eval_programs/stats.py
(their SHA-256 is checked against Section 11 of the registration before they are imported).  This script only
counts, sums paired counts over seeds, calls those functions and formats.  The confirmatory part (H1, H2a, H2c, H2b,
guards, A0+W comparison, outcome) is hypotheses.main() itself, run on a config written here.  Arithmetic that the
registration fixes but the frozen files do not contain (cross-venue rule (a)-(b), L782-800; exposure E, L322) is
done here and labelled as such in numbers.json.

Modes
  python make_retraining_tables.py [--inputs FILE]
        REAL.  Refuses unless orchestrator/UNBLINDED.txt exists (created by the coordinator after every training
        run has ended).  FILE (default paper/retraining/inputs.json) maps every collected output; format below.
        Writes paper/retraining/tables/*.tex, data/numbers.json, data/numbers.tex, data/*.csv,
        data/hypotheses_out.json, and deviations.tex / deviations_table.tex.
  python make_retraining_tables.py --synthetic [--scenario effect|identity|collapse]
        Generates SYNTHETIC inputs (fabricated, in the frozen programs' output formats) and runs the same pipeline
        on them.  Everything is written under paper/retraining/synthetic/<scenario>/ only and is labelled SYNTHETIC.
  python make_retraining_tables.py --deviations-only
        Writes deviations.tex (one paragraph, main text) and deviations_table.tex (Supplemental Material) from
        osf_registration/DEVIATIONS_LOG.md and deviations_rows.json.  Reads no result;
        allowed at any time.
  python make_retraining_tables.py --check-inputs [--inputs FILE]
        Lists which files named in FILE exist.  Opens none of them (os.path.exists only); allowed at any time.

Inputs file (JSON; paths relative to the project folder):
  {"format": "p6-retraining-inputs/1",
   "e2_dir": DIR,            # lists.json, A0__<list>.npz and <label>__<list>.npz of every model (e2_ler / e2_ler_fast)
   "e1": {label: e1_certified.py output JSON},
   "e3a": {label: e3_search.py e3a JSON}, "e3b": {label: e3_search.py e3b JSON},
   "shift": {label: kaggle_shift_test.py JSON}, "e3c_singles": {label: e3_search.py singles JSON},
   "wiseft": {"WISE_<s>": wiseft.json}, "ledger": "orchestrator/ledger.jsonl", "f_chosen": "orchestrator/F_CHOSEN.json",
   "training_final": {label: FINAL.json}   # optional; otherwise found from the ledger's verified rows
   "prefix_share_pct": {"value": "0.x", "source": "..."}   # optional; the [x] of the registered prefix (L580-581)
  }
  Labels: "A0"; "<arm>_<seed>" with arm in A1..A5, A3L2SP, A3PCT, WISE; "<arm>_<seed>_rep" (cross-venue, Kaggle);
  "A3_<seed>_T4d" (check (d), L797-799); training records of the pilot: "A3_1100_f1", "A3_1100_f5", "A1_1100",
  "A2_1100" (pilot models are never evaluated here, L358).  List keys as e2_ler.py: s<seed>_d<d>_p<p>.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EVAL = os.path.join(ROOT, "eval_programs")
UNBLINDED = os.path.join(ROOT, "orchestrator", "UNBLINDED.txt")
DEV_LOG = os.path.join(ROOT, "osf_registration", "DEVIATIONS_LOG.md")
SYN_ROOT = os.path.join(HERE, "synthetic")

# Registration Section 11 (L998-999): the frozen analysis code.
FROZEN = {"hypotheses.py": "ee69dfd6f055b7216f8f16b7904b0756b2013c69a6bddc4833e8110796cca076",
          "stats.py": "b2a73745db2bfbc91afe756e212d0b9d8867fb036ca2a01e581e9b533513a4c1"}

SEEDS = (1101, 1102, 1103, 1104, 1105, 1106)
VSEEDS = (1101, 1102, 1103)                       # variants (L377), d >= 11 lists (L485-486)
XSEEDS = (1101, 1102)                             # cross-venue subset (L778)
MAIN_ARMS = ("A1", "A2", "A3", "A4", "A5")
VARIANTS = ("A3L2SP", "A3PCT", "WISE")
D9_PS = ("0.001", "0.0015", "0.003", "0.006")
DGE11 = (11, 13, 17, 21)
N_RUN = 19_996_672                                 # L44, L337-338
T_0975_3 = 3.182                                   # L785
CV_TOL = 1.0 / 12.0                                # L787-790

# E1 collections (L463-467) as e1_certified.py names them; "|0-1" is stratum 1 of the registration.
COLLECTIONS = [("h1", "H1 set (new families)", 600), ("h1|noov", "H1 set without the 30 overlap sets", 570),
               ("d9_train", "$d=9$ training split", 294),
               ("d9_test|0-1", "$d=9$ held-out test, stratum 1", 28), ("d9_test|2", "$d=9$ held-out test, stratum 2", 69),
               ("d9_val|0-1", "$d=9$ held-out validation, stratum 1", 18),
               ("d9_val|2", "$d=9$ held-out validation, stratum 2", 81),
               ("d13_c", "$d=13$, no $d=9$ image", 13), ("d11", "$d=11$", 11),
               ("d13_seen", "$d=13$, seen pattern", 146), ("d13_heldout", "$d=13$, image of a held-out case", 24),
               ("d17", "$d=17$", 256), ("d21", "$d=21$", 66)]
VARIANT_COLLECTIONS = [("h1", "H1 set"), ("d9_train", "training split"), ("d9_heldout", "held-out")]

SYN_MARK = r"\RTsynmark{}"


# =============================================================================================== frozen code loading
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_frozen():
    for name, want in FROZEN.items():
        got = sha256_file(os.path.join(EVAL, name))
        if got != want:
            raise SystemExit("REFUSED: eval_programs/%s has SHA-256 %s, registered %s" % (name, got, want))
    if EVAL not in sys.path:
        sys.path.insert(0, EVAL)
    import hypotheses as H  # noqa: E402
    import stats as ST  # noqa: E402
    return H, ST


# =============================================================================================== formatting
def tex_escape(s):
    rep = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in str(s))


def f_int(n):
    if n is None:
        return "--"
    n = int(n)
    s = "{:,}".format(abs(n)).replace(",", r"\,")
    return ("$-%s$" if n < 0 else "$%s$") % s if abs(n) >= 1000 else str(n)


def f_sci(x, sig=2):
    if x is None:
        return "--"
    if isinstance(x, float) and math.isinf(x):
        return r"$\infty$"
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    if -2 <= e <= 3:
        nd = max(0, sig - 1 - e)
        return "%.*f" % (nd, x)
    m = round(x / 10 ** e, sig - 1)
    if abs(m) >= 10:                               # 9.99... rounded up to 10.0
        m, e = m / 10, e + 1
    return r"$%.*f\times10^{%d}$" % (sig - 1, m, e)


def f_p(p):
    if p is None:
        return "--"
    return f_sci(p, 2) if p < 0.001 else "%.3f" % p


def _minus(s):
    return "$-$" + s[1:] if s.startswith("-") else s


def f_pct(x, nd=1):
    return "--" if x is None else _minus(r"%.*f\,\%%" % (nd, 100.0 * x))


def f_num(x, nd=3):
    if x is None:
        return "--"
    if isinstance(x, float) and math.isinf(x):
        return r"$\infty$"
    return _minus("%.*f" % (nd, x))


def f_ci(ci, fmt=f_num):
    if not ci:
        return "--"
    return "%s--%s" % (fmt(ci[0]), fmt(ci[1]))


def f_ler(x):
    return f_sci(x, 3)


def yesno(b):
    return "--" if b is None else ("yes" if b else "no")


# =============================================================================================== output writer
class Out:
    def __init__(self, outdir, synthetic, inputs_sha):
        self.outdir, self.synthetic, self.inputs_sha = outdir, synthetic, inputs_sha
        self.numbers = {}            # flat key -> TeX string (numbers.tex)
        self.raw = {}                # nested raw values (numbers.json)
        self.notes = []              # messages: missing inputs, checks
        os.makedirs(os.path.join(outdir, "tables"), exist_ok=True)
        os.makedirs(os.path.join(outdir, "data"), exist_ok=True)

    def num(self, key, tex):
        self.numbers[key] = (SYN_MARK + tex) if self.synthetic else tex

    def note(self, msg):
        self.notes.append(msg)

    def header(self, what):
        h = "%% %s -- written by paper/retraining/make_retraining_tables.py; do not edit by hand.\n" % what
        h += "%% inputs file SHA-256 %s; written %s\n" % (self.inputs_sha, time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
        if self.synthetic:
            h = "% SYNTHETIC DATA -- NOT RESULTS OF THE STUDY -- SYNTHETIC DATA -- NOT RESULTS OF THE STUDY\n" + h
        return h

    def table(self, name, caption, label, colspec, head, rows, wide=True, notes=None, size=r"\footnotesize"):
        env = "table*" if wide else "table"
        cap = (r"\textbf{[SYNTHETIC DATA, NOT RESULTS]} " if self.synthetic else "") + caption
        lines = [self.header("tables/%s.tex" % name), r"\begin{%s}[tbp]" % env, r"\caption{%s}" % cap,
                 r"\label{%s}" % label, size, r"\begin{ruledtabular}", r"\begin{tabular}{%s}" % colspec,
                 " & ".join(head) + r" \\", r"\hline"]
        for r in rows:
            if r == "MIDRULE":
                lines.append(r"\hline")
            else:
                lines.append(" & ".join(str(c) for c in r) + r" \\")
        lines += [r"\end{tabular}", r"\end{ruledtabular}"]
        if notes:
            lines.append(r"\par\smallskip\noindent{\scriptsize %s}" % notes)
        lines.append(r"\end{%s}" % env)
        with open(os.path.join(self.outdir, "tables", name + ".tex"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")

    def csv(self, name, header, rows):
        with open(os.path.join(self.outdir, "data", name), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if self.synthetic:
                w.writerow(["SYNTHETIC DATA - NOT RESULTS OF THE STUDY"])
            w.writerow(header)
            w.writerows(rows)

    def finish(self):
        self.raw["notes"] = self.notes
        self.raw["tex"] = self.numbers
        meta = {"generator": "paper/retraining/make_retraining_tables.py",
                "generator_sha256": sha256_file(os.path.abspath(__file__)),
                "frozen_sha256": FROZEN, "inputs_sha256": self.inputs_sha,
                "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        doc = {"meta": meta, "numbers": self.raw}
        if self.synthetic:
            doc = {"SYNTHETIC": True, "WARNING": "SYNTHETIC DATA - NOT RESULTS OF THE STUDY", **doc}
        with open(os.path.join(self.outdir, "data", "numbers.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, indent=1, sort_keys=True, default=_json_default)
        lines = [self.header("data/numbers.tex")]
        if self.synthetic:
            lines.append(r"\providecommand{\RTsynmark}{\textcolor{red}{\textsuperscript{SYNTH}}}")
        for k in sorted(self.numbers):
            lines.append(r"\expandafter\def\csname RT@%s\endcsname{%s}" % (k, self.numbers[k]))
        with open(os.path.join(self.outdir, "data", "numbers.tex"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")


def _json_default(o):
    if isinstance(o, float) and (math.isinf(o) or math.isnan(o)):
        return str(o)
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


# =============================================================================================== inputs
class Inputs:
    def __init__(self, path, synthetic):
        self.path = path
        self.d = json.load(open(path, encoding="utf-8"))
        if self.d.get("format") != "p6-retraining-inputs/1":
            raise SystemExit("REFUSED: %s is not a p6-retraining-inputs/1 file" % path)
        if bool(self.d.get("SYNTHETIC")) != bool(synthetic):
            raise SystemExit("REFUSED: inputs file SYNTHETIC flag %r does not match the mode" % self.d.get("SYNTHETIC"))
        for p in self.all_paths():
            ap = os.path.abspath(os.path.join(ROOT, p))
            under_syn = ap.startswith(os.path.abspath(SYN_ROOT) + os.sep)
            if synthetic and not under_syn:
                raise SystemExit("REFUSED: synthetic mode may read only synthetic inputs (%s)" % p)
            if not synthetic and under_syn:
                raise SystemExit("REFUSED: a real run may not read synthetic inputs (%s)" % p)
        self.sha = sha256_file(path)

    def all_paths(self):
        out = []
        for k in ("e2_dir", "ledger", "f_chosen"):
            if self.d.get(k):
                out.append(self.d[k])
        for k in ("e1", "e3a", "e3b", "shift", "e3c_singles", "wiseft", "training_final"):
            out += list((self.d.get(k) or {}).values())
        return out

    def p(self, rel):
        return os.path.join(ROOT, rel)

    @property
    def e2_dir(self):
        return self.p(self.d["e2_dir"])

    def json_of(self, kind, label):
        rel = (self.d.get(kind) or {}).get(label)
        if not rel or not os.path.exists(self.p(rel)):
            return None
        return json.load(open(self.p(rel), encoding="utf-8"))


# =============================================================================================== E1 helpers
def e1_index(e1):
    """{colkey: {"fixed": k, "n": n, "nc": not-concluded}} and {(collection, id): fixed} from an e1_certified output."""
    cnt, per = {}, {}
    for r in e1["results"]:
        col = r["collection"]
        keys = [col]
        if col in ("d9_test", "d9_val"):
            keys = [col + "|" + str(r.get("stratum")), "d9_heldout"]
        if col == "h1" and not r.get("overlap"):
            keys.append("h1|noov")
        for k in keys:
            c = cnt.setdefault(k, {"fixed": 0, "n": 0, "nc": 0})
            c["n"] += 1
            c["fixed"] += int(bool(r["fixed"]))
            c["nc"] += int(bool(r.get("candidate_fixed")) and not bool(r["fixed"]))
        per[(("d9_heldout" if col in ("d9_test", "d9_val") else col), r["id"])] = bool(r["fixed"])
    return cnt, per


E1_A0W_DEFAULT = "runs/e1_a0w/e1_a0w_A0.json"


def load_e1_a0w(inp, O):
    """{(collection, id): fixed by A0+W} from eval_programs_extra/e1_a0w.py (descriptive), or None when the file is
    absent or its self-check did not pass.  Path: the key "e1_a0w" of the inputs file, else (real runs only) the
    default E1_A0W_DEFAULT; a synthetic run without the key has none."""
    rel = inp.d.get("e1_a0w") or (None if inp.d.get("SYNTHETIC") else E1_A0W_DEFAULT)
    if not rel or not os.path.exists(inp.p(rel)):
        return None
    d = json.load(open(inp.p(rel), encoding="utf-8"))
    if (d.get("self_check") or {}).get("ok") is not True or (d.get("options") or {}).get("limit"):
        O.note("A0+W on E1 (%s): self-check not passed or a partial run; not used" % rel)
        return None
    per = {}
    for r in d["results"]:
        col = r["collection"]
        per[(("d9_heldout" if col in ("d9_test", "d9_val") else col), r["id"])] = bool(r["fixed"])
    O.raw["E1_A0W"] = {"file": rel, "file_sha256": sha256_file(inp.p(rel)), "program_sha256": d.get("program_sha256"),
                       "collections": {k: {"n": v["n"], "fixed": v["fixed"]} for k, v in d["collections"].items()}}
    return per


def paired_sets(per_a, per_b, col):
    """Paired 2x2 over the sets of one collection: (both fixed, only a fixed, only b fixed, neither)."""
    n11 = n10 = n01 = n00 = 0
    for key, fa in per_a.items():
        if key[0] != col or key not in per_b:
            continue
        fb = per_b[key]
        n11 += fa and fb
        n10 += fa and not fb
        n01 += fb and not fa
        n00 += (not fa) and (not fb)
    return n11, n10, n01, n00


# =============================================================================================== E2 helpers
class E2:
    def __init__(self, H, e2_dir):
        self.H, self.dir = H, e2_dir

    def has(self, label, key):
        return os.path.exists(os.path.join(self.dir, "%s__%s.npz" % (label, key)))

    def get(self, label, key):
        if not self.has(label, key):
            return None
        return self.H.load_e2(self.dir, label, key)


def ratio_ci(ST, nb, na, nr):
    """LER(A)/LER(B) on paired shots: point and two-sided 95 % exact conditional interval (registration Section
    5.3 method taken two-sided as in L795-796): upper = stats.ler_ratio_upper(nb, na, nr, 0.975); lower = 1 / the
    same function with the roles exchanged."""
    point = (nb + na) / (nb + nr) if (nb + nr) else None
    up = ST.ler_ratio_upper(nb, na, nr, 0.975)
    inv = ST.ler_ratio_upper(nb, nr, na, 0.975)
    lo = 0.0 if math.isinf(inv) else (1.0 / inv if inv else float("inf"))
    return point, (lo, up)


# =============================================================================================== sections
def confirmatory(H, ST, inp, O):
    """hypotheses.main() on the registered arms; refuses unless every input of the tests exists (L1059-1060)."""
    e1 = {}
    missing = []
    for arm in ("A2", "A3"):
        for s in SEEDS:
            lab = "%s_%d" % (arm, s)
            rel = (inp.d.get("e1") or {}).get(lab)
            if not rel or not os.path.exists(inp.p(rel)):
                missing.append("E1 " + lab)
            else:
                e1[lab] = inp.p(rel)
    E = E2(H, inp.e2_dir)
    for lab in ["A0"] + ["%s_%d" % (a, s) for a in ("A2", "A3") for s in SEEDS]:
        for s in SEEDS:
            if lab != "A0" and not lab.endswith(str(s)):
                continue
            for p in D9_PS:
                if not E.has(lab, "s%d_d9_p%s" % (s, p)):
                    missing.append("E2 %s s%d_d9_p%s" % (lab, s, p))
    if not os.path.exists(os.path.join(inp.e2_dir, "lists.json")):
        missing.append("E2 lists.json")
    if missing:
        raise SystemExit("REFUSED: the registered tests need every input; missing: %s" % ", ".join(missing[:20]))
    models = [lab for lab in ("%s_%d" % (a, s) for a in MAIN_ARMS for s in SEEDS)
              if any(E.has(lab, "s%s_d9_p%s" % (lab.split("_")[1], p)) for p in D9_PS)]
    cfg = {"e1": e1, "e2_dir": inp.e2_dir,
           "arms": {"A0": "A0", "A2": {str(s): "A2_%d" % s for s in SEEDS}, "A3": {str(s): "A3_%d" % s for s in SEEDS}},
           "descriptive_models": models, "out": os.path.join(O.outdir, "data", "hypotheses_out.json")}
    cfg_path = os.path.join(O.outdir, "data", "hypotheses_cfg.json")
    json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), indent=1)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        H.main(cfg_path)                                  # THE registered analysis (frozen)
    with open(os.path.join(O.outdir, "data", "hypotheses_stdout.txt"), "w", encoding="utf-8") as f:
        f.write(("SYNTHETIC DATA - NOT RESULTS OF THE STUDY\n" if O.synthetic else "") + buf.getvalue())
    res = json.load(open(cfg["out"], encoding="utf-8"))
    if O.synthetic:                                       # label the frozen program's own outputs too
        for p, obj in ((cfg["out"], res), (cfg_path, cfg)):
            json.dump({"SYNTHETIC": "SYNTHETIC DATA - NOT RESULTS OF THE STUDY", **obj},
                      open(p, "w", encoding="utf-8"), indent=1, default=_json_default)
    O.raw["hypotheses"] = {k: v for k, v in res.items() if k != "E2_E4"}
    return res, E


def report_h1(res, O):
    h1 = res["H1"]
    O.raw["H1"] = h1
    verdict = "not testable" if h1.get("verdict") == "not testable" else ("rejected" if h1["rejected"] else "not rejected")
    nt = h1["non_tied"]
    mean_nt = (h1["mean_delta"] * h1["groups"] / nt) if nt else None   # = the statistic of stats.sign_flip_test
    O.raw["H1_mean_delta_nontied_derived"] = mean_nt
    O.num("h1.verdict", verdict)
    O.num("h1.groups", f_int(h1["groups"]))
    O.num("h1.nontied", f_int(nt))
    O.num("h1.mean_delta_all", f_num(h1["mean_delta"], 4))
    O.num("h1.mean_delta_nontied", f_num(mean_nt, 4))
    O.num("h1.p", f_p(h1.get("p")))
    O.num("h1.ci", f_ci(h1.get("ci95"), lambda x: f_num(x, 4)))
    O.num("h1.fixed_A3_pct", f_pct(h1["fixed_rate_A3"]))
    O.num("h1.fixed_A2_pct", f_pct(h1["fixed_rate_A2"]))
    O.num("h1.noov_groups", f_int(h1["without_overlap"]["groups"]))
    O.num("h1.noov_mean_delta", f_num(h1["without_overlap"]["mean_delta"], 4))
    st = h1["seed_sign_test"]
    O.num("h1.seed_wins", str(st["wins"]))
    O.num("h1.seed_losses", str(st["losses"]))
    O.num("h1.seed_ties", str(st["ties"]))
    O.num("h1.seed_p", f_p(st["p_ties_against"]))
    rows = [["Groups (non-tied)", "%s (%s)" % (f_int(h1["groups"]), f_int(nt))],
            ["Testable ($\\geq10$ non-tied groups)", yesno(h1["testable"])],
            [r"Mean $\Delta_g$, all groups", f_num(h1["mean_delta"], 4)],
            [r"Mean $\Delta_g$, non-tied groups (statistic)", f_num(mean_nt, 4)],
            [r"Bootstrap $95\%$ interval (all groups)", f_ci(h1.get("ci95"), lambda x: f_num(x, 4))],
            [r"Sign-flip $p$, one-sided ($10^5$ perm.)", f_p(h1.get("p"))],
            [r"Verdict at $\alpha=0.025$", verdict],
            "MIDRULE",
            ["Fixed fraction, A3 (mean over seeds and groups)", f_pct(h1["fixed_rate_A3"])],
            ["Fixed fraction, A2 (mean over seeds and groups)", f_pct(h1["fixed_rate_A2"])],
            [r"Without 30 overlap sets: groups, mean $\Delta_g$",
             "%s, %s" % (f_int(h1["without_overlap"]["groups"]), f_num(h1["without_overlap"]["mean_delta"], 4))],
            ["Seed sign test (ties against): W/L/T, $p$",
             "%d/%d/%d, %s" % (st["wins"], st["losses"], st["ties"], f_p(st["p_ties_against"]))]]
    O.table("tab_rt_h1", r"\textbf{Primary test H1: fixes in new families} (failing sets that share at most one fault "
            r"with any training case). $\Delta_g$: mean over the six seeds of $\mathrm{fixed}(\mathrm{A3})-"
            r"\mathrm{fixed}(\mathrm{A2})$ for group $g$ (E1 definition). The robustness rows do not change the verdict.",
            "tab:rt_h1", "lr", ["Quantity", "Value"], rows, wide=False)
    return verdict


def report_h2(H, ST, res, E, O):
    seeds = list(SEEDS)
    a3 = {s: "A3_%d" % s for s in seeds}
    a2 = {s: "A2_%d" % s for s in seeds}
    out = {}
    rows = []
    for name, rec, ref in (("H2a", res["H2a"], "A0"), ("H2c", res["H2c"], "A2")):
        tested = not rec.get("not_tested")
        if tested:
            r = rec
            desc = False
        else:                                     # descriptive only: the sequence stopped before this test
            r = H.lowp_test(E.dir, a2, a3, seeds)
            desc = True
        verdict = ("rejected" if rec["rejected"] else "not rejected") if tested else "not tested"
        out[name] = {"verdict": verdict, "values": r, "values_are_descriptive": desc}
        k = name.lower()
        O.num(k + ".verdict", verdict)
        O.num(k + ".b", f_int(r["b"]))
        O.num(k + ".c", f_int(r["c"]))
        O.num(k + ".p", f_p(r["p_one_sided"]))
        rows.append([name, "A3 vs %s" % ref, r"$p\in\{0.001,0.0015\}$, $6\times2$ strata",
                     "%s / %s" % (f_int(r["b"]), f_int(r["c"])),
                     f_p(r["p_one_sided"]) + (r"$^{\dagger}$" if desc else ""), f_p(r["midp_one_sided"]), verdict])
    rec = res["H2b"]
    tested = not rec.get("not_tested")
    r = rec if tested else H.h2b_test(E.dir, "A0", a3, seeds)
    verdict = ("rejected" if rec["rejected"] else "not rejected") if tested else "not tested"
    out["H2b"] = {"verdict": verdict, "values": r, "values_are_descriptive": not tested}
    O.num("h2b.verdict", verdict)
    for p in ("0.003", "0.006"):
        pt = r["points"][p]
        O.num("h2b.ratio_" + p, f_num(pt["ratio_point"], 3))
        O.num("h2b.upper_" + p, f_num(pt["upper_97.5"], 3))
        rows.append(["H2b", "A3 vs A0", "$p=%s$, six lists pooled" % p,
                     "%s / %s / %s" % (f_int(pt["only_A3"]), f_int(pt["only_A0"]), f_int(pt["n_both"])),
                     "ratio %s, upper %s%s" % (f_num(pt["ratio_point"], 3), f_num(pt["upper_97.5"], 3),
                                               "" if tested else r"$^{\dagger}$"),
                     "below 1.05: %s" % yesno(pt["below_margin"]), verdict if p == "0.003" else ""])
    O.raw["H2"] = out
    O.table("tab_rt_h2", r"\textbf{Tests H2a, H2c and H2b} ($d=9$; one shot list per seed and point, shared by all "
            r"arms). H2a and H2c: Mantel--Haenszel test on discordant shots (for 1:1 matched shots, the exact "
            r"conditional binomial test on the summed discordant counts), one-sided; counts are shots on which only "
            r"A3 is wrong / only the comparator is wrong. H2b: upper one-sided $97.5\%$ limit of "
            r"$\mathrm{LER}(\mathrm{A3})/\mathrm{LER}(\mathrm{A0})$ by the exact conditional method, counts "
            r"only A3 / only A0 / both wrong; both points must pass. Fixed order H2a$\to$H2c$\to$H2b at "
            r"$\alpha=0.025$ each, each tested only if the previous one is rejected. $^{\dagger}$Not tested in the "
            r"sequence; value shown for description only.", "tab:rt_h2", "lllllll",
            ["Test", "Comparison", "Shots", "Counts", "Statistic / $p$", "mid-$p$ / margin", "Verdict"], rows)
    return out


def report_guards(res, O):
    g = res["guards"]
    O.raw["guards"] = g
    O.num("guards.verdict", "all hold" if g["all_ok"] else "at least one fails")
    rows = []
    for p in ("0.001", "0.003", "0.006"):
        x = g[p]
        rows.append(["$%s$" % p, f_num(x["sdr"]["A0"], 3), f_num(x["sdr"]["A3"], 3), yesno(x["sdr_ok"]),
                     f_pct(x["empty_fraction"]["A0"], 2), f_pct(x["empty_fraction"]["A3"], 2), yesno(x["empty_ok"]),
                     f_num(x["residual_load"]["A0"], 3), f_num(x["residual_load"]["A3"], 3), yesno(x["load_ok"]),
                     f_pct(x["corrects_less_index"], 2)])
        O.num("guards.ok_" + p, yesno(x["all_ok"]))
    O.table("tab_rt_guards", r"\textbf{Guards against ``fixing by correcting less''} (A3 against A0 at $d=9$, counts "
            r"summed over the six lists of each $p$). SDR: raw over residual detection events; must be "
            r"$\geq0.95\,\mathrm{SDR}(\mathrm{A0})$. Empty: fraction of shots with an empty pre-decoder output; must "
            r"be $\leq$ A0's $+1$ percentage point. Load: mean residual detection events; must be $\leq1.05\times$ "
            r"A0's. All must hold for H1, H2a and H2c to count. The ``corrects less'' index (among shots where A0 "
            r"outputs something, the fraction where A3 outputs nothing) is reported, not a guard.", "tab:rt_guards",
            "lcccccccccc", ["$p$", "SDR A0", "SDR A3", "ok", "Empty A0", "Empty A3", "ok", "Load A0", "Load A3", "ok",
                            "Corrects less"], rows)
    return g["all_ok"]


def report_a0w(res, O):
    a = res["A0W"]
    O.raw["A0W"] = a
    O.num("a0w.ler_A3", f_num(a["ler_A3"], 5))          # five decimals: the two rates differ in the fifth
    O.num("a0w.ler_A0W", f_num(a["ler_A0W"], 5))
    O.num("a0w.diff", f_sci(a["diff"], 2))
    O.num("a0w.diff_ci", f_ci(a["newcombe95"], lambda x: f_sci(x, 2)))
    O.num("a0w.below", yesno(a["A3_below_A0W"]))


# ------------------------------------------------------------------------------------------------ outcome sentence
PREFIX = (r"In a small fine-tuning of NVIDIA's released model with NVIDIA's training code (commit 2747f529, patched "
          r"as listed; $N=2\times10^{7}$ samples, about %s of NVIDIA's training),")


def outcome_sentences(res, O, inp, h2):
    code = res["outcome"]
    share = (inp.d.get("prefix_share_pct") or {}).get("value") if inp else None
    share_tex = (r"%s\,\%%" % tex_escape(share)) if share else r"\PENDING{share of NVIDIA's training (L581)}"
    prefix = PREFIX % share_tex
    x, y = O.numbers.get("h1.fixed_A3_pct", "--"), O.numbers.get("h1.fixed_A2_pct", "--")
    ok = lambda name: h2[name]["verdict"] == "rejected"  # noqa: E731
    shown_low = "shown" if (ok("H2a") and ok("H2c")) else "not shown"
    shown_high = "shown" if ok("H2b") else "not shown"
    u1, u2 = O.numbers.get("h2b.upper_0.003", "--"), O.numbers.get("h2b.upper_0.006", "--")
    s = {"R1": prefix + " certified failure cases removed %s (A2, noise change only: %s) of failures in new families "
               "(failing sets that share at most one fault with any training case) found by an independent search, "
               "and reduced the logical error rate at $p=0.001$ and $0.0015$ (one joint test), beyond what a change of "
               "training noise alone achieved, without increasing it at $p=0.003$ and $0.006$ by more than "
               "$5\\,\\%%$, in our implementation." % (x, y),
         "R1b": prefix + " certified failure cases removed %s of failures in new families (failing sets that share "
                "at most one fault with any training case) (A2, noise change only: %s); a reduction of the logical "
                "error rate beyond the noise change was %s at $p=0.001$--$0.0015$; an increase at $p=0.003$ and "
                "$0.006$ of at most $5\\,\\%%$ was %s (upper limits %s, %s)." % (x, y, shown_low, shown_high, u1, u2),
         "R1'": prefix + " \\ldots\\ removed %s of held-out variants of the trained failure motifs (stratum 2: the "
                "oracle shared-fault baseline also fixes all; stratum 1: %s); whether it fixes other failures is not "
                "testable." % (O.numbers.get("h1b.A3_heldout_pct", "--"), O.numbers.get("h1b.A3_s1_pct", "--")),
         "R2": prefix + " the reduction of the logical error rate was not shown to exceed that of the change of "
               "training noise alone (A2).",
         "R3": prefix + " the fine-tuned models fixed the cases they saw and near-copies of them; fixing failures in "
               "new families (failing sets that share at most one fault with any training case) was not shown "
               "(%s vs %s for A2)." % (x, y),
         "R5": prefix + " the fine-tuned model fixes partly by correcting less (guard numbers in "
               "Table~\\ref{tab:rt_guards})."}
    if code == "R2 (and R3)":
        sent = s["R2"] + " " + s["R3"]
    else:
        sent = s.get(code, r"\PENDING{outcome %s has no registered sentence}" % code)
    O.raw["outcome"] = {"code": code, "sentence_tex": sent, "all_registered_sentences_tex": s}
    O.num("outcome.code", tex_escape(code))
    O.num("outcome.prefix", prefix)
    O.num("outcome.share", share_tex)
    O.raw["prefix_share_source"] = (inp.d.get("prefix_share_pct") or {}).get("source") if inp else None
    O.num("outcome.sentence", sent)
    return code


# ------------------------------------------------------------------------------------------------ E1 descriptive
def report_e1(H, ST, inp, O):
    idx = {}
    for lab in ["A0"] + ["%s_%d" % (a, s) for a in MAIN_ARMS for s in SEEDS]:
        e1 = inp.json_of("e1", lab)
        if e1 is not None:
            idx[lab] = e1_index(e1)
    O.raw.setdefault("E1", {})
    per_seed_rows, rows = [], []
    for ck, name, nreg in COLLECTIONS:
        row = [name, str(nreg)]
        for arm in MAIN_ARMS:
            fr = []
            for s in SEEDS:
                lab = "%s_%d" % (arm, s)
                if lab not in idx or ck not in idx[lab][0]:
                    continue
                c = idx[lab][0][ck]
                if c["n"] != nreg:
                    O.note("E1 %s %s: n = %d, registered %d" % (lab, ck, c["n"], nreg))
                w = ST.wilson(c["fixed"], c["n"], 0.95)
                fr.append(c["fixed"] / c["n"])
                per_seed_rows.append([lab, ck, c["n"], c["fixed"], c["nc"], "%.6f" % (c["fixed"] / c["n"]),
                                      "%.6f" % w[0], "%.6f" % w[1]])
                O.raw["E1"].setdefault(lab, {})[ck] = {"fixed": c["fixed"], "n": c["n"], "proof_not_concluded": c["nc"],
                                                      "wilson95": w}
            if fr:
                bare = lambda t: t.replace(r"\,\%", "")        # the caption gives the unit; the table must fit the page
                cell = bare(f_pct(sum(fr) / len(fr))) + ("" if len(fr) == len(SEEDS) else r"$^{*}$")
                cell += " (%s--%s)" % (bare(f_pct(min(fr), 1)), bare(f_pct(max(fr), 1)))
            else:
                cell = "n.m."
            row.append(cell)
        rows.append(row)
    # H1b numbers for the R1' sentence and the text: A3, held-out strata
    def mean_frac(arm, ck):
        v = [idx[l][0][ck]["fixed"] / idx[l][0][ck]["n"] for l in ("%s_%d" % (arm, s) for s in SEEDS)
             if l in idx and ck in idx[l][0]]
        return sum(v) / len(v) if v else None
    hk = [("A3_heldout_pct", "d9_heldout"), ("A3_s1_pct", "d9_test|0-1"), ("A3_s2_pct", "d9_test|2"),
          ("A3_val_s1_pct", "d9_val|0-1"), ("A3_val_s2_pct", "d9_val|2"), ("A3_train_pct", "d9_train"),
          ("A3_d13c_pct", "d13_c")]
    for key, ck in hk:
        O.num("h1b." + key, f_pct(mean_frac("A3", ck)))
    O.table("tab_rt_e1", r"\textbf{E1: certified failing sets fixed, by collection and arm.} Per cent of the "
            r"collection's sets that are fixed (the pipeline is right at every $p$ at which the set is certified for "
            r"A0, and both proofs certify it; a proof that does not conclude counts as not fixed), mean over the six "
            r"seeds, with the smallest and largest seed in parentheses. A0 fixes none in any collection. New families: "
            r"failing sets that share at most one fault with any training case. Held-out "
            r"$d=9$ cases are held-out variants of the trained motifs; in stratum 2 the oracle shared-fault baseline "
            r"fixes every case (69/69 test, 81/81 validation). n.m.: not measured. $^{*}$Fewer than six seeds. "
            r"Per-seed values with Wilson $95\%$ intervals: data/e1\_per\_seed.csv.", "tab:rt_e1", "lrccccc",
            ["Collection", "Sets", "A1", "A2", "A3", "A4", "A5"], rows,
            size=r"\footnotesize\setlength{\tabcolsep}{1pt}")
    O.csv("e1_per_seed.csv", ["label", "collection", "n", "fixed", "proof_not_concluded", "fraction", "wilson95_lo",
                              "wilson95_hi"], per_seed_rows)
    return idx


def report_secondary(H, ST, inp, O, idx, E):
    """Descriptive secondary comparisons (L447-448): A4 vs A1, A3 vs A5, A3 vs A2 (E1 and E2) and A3 vs A0+W (E2)."""
    pairs = [("A4", "A1", "cases without the noise change"), ("A3", "A5", "failing motif sets vs matched non-failing sets"),
             ("A3", "A2", "certified rows vs noise change only")]
    rows, raw = [], {}
    partial = False  # an E2 row pooled over fewer than six seeds is marked, as in tab_rt_e2
    for a, b, what in pairs:
        for ck in ("h1", "d9_train", "d9_heldout", "d13_c"):
            t = [0, 0, 0, 0]
            for s in SEEDS:
                la, lb = "%s_%d" % (a, s), "%s_%d" % (b, s)
                if la in idx and lb in idx:
                    c = paired_sets(idx[la][1], idx[lb][1], ck)
                    t = [x + y for x, y in zip(t, c)]
            n = sum(t)
            if not n:
                continue
            diff = (t[1] - t[2]) / n
            ci = ST.newcombe_paired(t[0], t[1], t[2], t[3], 0.95)
            raw["%s_vs_%s|E1|%s" % (a, b, ck)] = {"n11_n10_n01_n00": t, "diff": diff, "newcombe95": ci}
            rows.append(["%s vs %s" % (a, b), "E1 " + dict((k, v) for k, v, _ in COLLECTIONS).get(ck, "held-out $d=9$"),
                         f_int(n), "%s / %s" % (f_int(t[1]), f_int(t[2])), "%s (%s--%s)" % (f_pct(diff, 2), f_pct(ci[0], 2), f_pct(ci[1], 2)), "--"])
        for p in D9_PS:
            n11 = n10 = n01 = n00 = 0
            sh = 0
            ns = 0
            for s in SEEDS:
                key = "s%d_d9_p%s" % (s, p)
                ma, mb = E.get("%s_%d" % (a, s), key), E.get("%s_%d" % (b, s), key)
                if ma is None or mb is None:
                    continue
                c = H.paired(ma["pipe"], mb["pipe"])
                n11, n10, n01, n00 = n11 + c[0], n10 + c[1], n01 + c[2], n00 + c[3]
                sh += ma["n"]
                ns += 1
            if not sh:
                rows.append(["%s vs %s" % (a, b), "E2 $p=%s$" % p, "n.m.", "", "", ""])
                continue
            ci = ST.newcombe_paired(n11, n10, n01, n00, 0.95)
            point, rci = ratio_ci(ST, n11, n10, n01)
            mc = ST.mcnemar_exact(n10, n01)
            raw["%s_vs_%s|E2|%s" % (a, b, p)] = {"n11_n10_n01_n00": [n11, n10, n01, n00], "ratio": point,
                                                 "ratio_ci95": rci, "newcombe95": ci, "mcnemar": mc}
            star = "" if ns == len(SEEDS) else r"$^{*}$"
            partial = partial or bool(star)
            rows.append(["%s vs %s" % (a, b), "E2 $p=%s$%s" % (p, star), f_int(sh), "%s / %s" % (f_int(n10), f_int(n01)),
                         "%s (%s)" % (f_sci((n10 - n01) / sh, 2), f_ci(ci, lambda x: f_sci(x, 2))),
                         "%s (%s)" % (f_num(point, 3), f_ci(rci))])
        rows.append("MIDRULE")
    # A3 vs A0+W on E2 at every d = 9 point (A0's 'w' bits); the registered R1 comparison is the p = 0.006 row.
    for p in D9_PS:
        n11 = n10 = n01 = n00 = sh = 0
        for s in SEEDS:
            key = "s%d_d9_p%s" % (s, p)
            m3, m0 = E.get("A3_%d" % s, key), E.get("A0", key)
            if m3 is None or m0 is None:
                continue
            c = H.paired(m3["pipe"], m0["w"])
            n11, n10, n01, n00 = n11 + c[0], n10 + c[1], n01 + c[2], n00 + c[3]
            sh += m3["n"]
        if not sh:
            continue
        ci = ST.newcombe_paired(n11, n10, n01, n00, 0.95)
        point, rci = ratio_ci(ST, n11, n10, n01)
        raw["A3_vs_A0W|E2|%s" % p] = {"n11_n10_n01_n00": [n11, n10, n01, n00], "newcombe95": ci, "ratio": point,
                                      "ratio_ci95": rci}
        rows.append(["A3 vs A0+W", "E2 $p=%s$" % p, f_int(sh), "%s / %s" % (f_int(n10), f_int(n01)),
                     "%s (%s)" % (f_sci((n10 - n01) / sh, 2), f_ci(ci, lambda x: f_sci(x, 2))), "%s (%s)" % (f_num(point, 3), f_ci(rci))])
    # A3 vs A0+W on E1 (added 2026-12-14, after unblinding; presentation of a measurement defined before it:
    # osf_registration/ANALYSIS_DECISIONS_BEFORE_UNBLINDING.md, Section 2, first bullet).  A0+W's fixed sets come from
    # eval_programs_extra/e1_a0w.py on the released model; the six A3 seeds are pooled against the same A0+W.
    a0w = load_e1_a0w(inp, O)
    if a0w is None:
        rows.append(["A3 vs A0+W", "E1", "n.m.", "", "", ""])
    else:
        for ck in ("h1", "d9_train", "d9_heldout", "d13_c"):
            t = [0, 0, 0, 0]
            for s in SEEDS:
                la = "A3_%d" % s
                if la in idx:
                    c = paired_sets(idx[la][1], a0w, ck)
                    t = [x + y for x, y in zip(t, c)]
            n = sum(t)
            if not n:
                continue
            diff = (t[1] - t[2]) / n
            ci = ST.newcombe_paired(t[0], t[1], t[2], t[3], 0.95)
            raw["A3_vs_A0W|E1|%s" % ck] = {"n11_n10_n01_n00": t, "diff": diff, "newcombe95": ci}
            rows.append(["A3 vs A0+W", "E1 " + dict((k, v) for k, v, _ in COLLECTIONS).get(ck, "held-out $d=9$"),
                         f_int(n), "%s / %s" % (f_int(t[1]), f_int(t[2])), "%s (%s--%s)" % (f_pct(diff, 2), f_pct(ci[0], 2), f_pct(ci[1], 2)), "--"])
    O.raw["secondary"] = raw
    while rows and rows[-1] == "MIDRULE":
        rows.pop()
    O.table("tab_rt_secondary", r"\textbf{Secondary comparisons (descriptive).} A4 vs A1: the certified rows without "
            r"the noise change; A3 vs A5: failing motif sets vs matched non-failing sets; A3 vs A2: the contrast of H1 "
            r"and H2c at every point; A3 vs A0+W: the fallback rule without training. E1: sets $\times$ seeds pooled, "
            r"counts fixed only by the first / only by the second, difference of fixed fractions with Newcombe's "
            r"paired $95\%$ interval. E2: shots of the six lists pooled, counts wrong only for the first / only for "
            r"the second, difference of logical error rates with Newcombe's paired $95\%$ interval, and the ratio of "
            r"logical error rates with its two-sided $95\%$ exact conditional interval. New families: failing sets that "
            r"share at most one fault with any training case. No test, no $\alpha$."
            + (r" $^{*}$Fewer than six seeds." if partial else ""),
            "tab:rt_secondary", "llllll",
            ["Comparison", "Measure", "Pairs", "Discordant", "Difference ($95\\%$ interval)", "Ratio (interval)"], rows,
            size=r"\scriptsize")


def report_e2(H, ST, res, inp, O, E):
    """Per arm and point at d = 9, pooled over the six lists (LER, ratio to A0, E4 negative flips, SDR, empty, load);
    every per-seed value from hypotheses.e2_descriptive (exact McNemar, mid-p, Newcombe) in data/e2_per_seed.csv."""
    rows = []
    raw = {}
    for p in D9_PS:
        keys = ["s%d_d9_p%s" % (s, p) for s in SEEDS]
        # references from A0's own files
        sh = e0 = epm = ew = 0
        for k in keys:
            a0 = E.get("A0", k)
            if a0 is None:
                continue
            sh += a0["n"]
            e0 += int(a0["pipe"].sum())
            epm += int(a0["pm"].sum())
            ew += int(a0["w"].sum())
        if not sh:
            continue
        rows.append(["$%s$" % p, "A0", f_int(sh), f_ler(e0 / sh), "--", "--", "--"])
        rows.append(["", "PyMatching alone", f_int(sh), f_ler(epm / sh), "--", "--", "--"])
        rows.append(["", "A0+W", f_int(sh), f_ler(ew / sh), "--", "--", "--"])
        raw["A0|" + p] = {"shots": sh, "errors": e0, "pm_alone_errors": epm, "a0w_errors": ew}
        for arm in MAIN_ARMS:
            nb = na = nr = shots = 0
            nseed = 0
            for s in SEEDS:
                k = "s%d_d9_p%s" % (s, p)
                m, a0 = E.get("%s_%d" % (arm, s), k), E.get("A0", k)
                if m is None or a0 is None:
                    continue
                c = H.paired(m["pipe"], a0["pipe"])
                nb, na, nr = nb + c[0], na + c[1], nr + c[2]
                shots += m["n"]
                nseed += 1
            if not shots:
                rows.append(["", arm, "n.m.", "", "", "", ""])
                continue
            point, ci = ratio_ci(ST, nb, na, nr)
            raw["%s|%s" % (arm, p)] = {"seeds": nseed, "shots": shots, "n_both": nb, "only_model_E4": na,
                                       "only_A0": nr, "ratio": point, "ratio_ci95": ci}
            rows.append(["", arm + ("" if nseed == 6 else r"$^{*}$"), f_int(shots), f_ler((nb + na) / shots),
                         "%s (%s)" % (f_num(point, 3), f_ci(ci)), f_int(na), f_int(nr)])
        rows.append("MIDRULE")
    if rows and rows[-1] == "MIDRULE":
        rows.pop()
    O.raw["E2_d9_pooled"] = raw
    O.table("tab_rt_e2", r"\textbf{E2 and E4 at $d=9$: logical error rates on the registered shot lists,} the six "
            r"seed lists of each $p$ pooled (every arm and A0 on the same shots). Ratio: LER(arm)/LER(A0) with its "
            r"two-sided $95\%$ exact conditional interval. E4: negative flips, shots on which A0 is right and the "
            r"model wrong; last column: the reverse. PyMatching alone and A0+W are read from A0's files. Every per-seed "
            r"value, with the exact McNemar test (mid-$p$ secondary) and Newcombe's paired $95\%$ interval, is in "
            r"data/e2\_per\_seed.csv. n.m.: not measured. $^{*}$Fewer than six seeds.", "tab:rt_e2", "llrllrr",
            ["$p$", "Model", "Shots", "LER", "Ratio to A0 (interval)", "E4: only model wrong", "Only A0 wrong"], rows)
    # per seed, from the frozen e2_descriptive
    per = res.get("E2_E4") or {}
    out = []
    for lab in sorted(per):
        for key, r in sorted(per[lab].items()):
            nc = r["newcombe95_diff_vs_A0"]
            out.append([lab, key, r["shots"], "%.6e" % r["ler"], "%.6e" % r["ler_A0"], "%.6e" % r["ler_pm_alone"],
                        r["negative_flips_E4"], r["positive_flips"], "%.4g" % r["mcnemar_p"], "%.4g" % r["mcnemar_midp"],
                        "%.6e" % nc[0], "%.6e" % nc[1], r.get("holm_rejected_descriptive")])
    O.csv("e2_per_seed.csv", ["label", "list", "shots", "ler", "ler_A0", "ler_pm_alone", "negative_flips_E4",
                              "positive_flips", "mcnemar_p_two_sided", "mcnemar_midp_two_sided", "newcombe95_lo",
                              "newcombe95_hi", "holm_rejected_descriptive_not_registered"], out)
    O.raw["E2_per_seed_rows"] = len(out)


def report_dge11(H, ST, inp, O, E):
    """E2 at d = 11-21, p = 0.003 (A0, A0+W, A2, A3 of seeds 1101-1103; L485-486) and the factor from d to d + 2
    (alignment item, L567-574)."""
    rows, raw = [], {}
    ler = {}
    for d in (9,) + DGE11:
        keys = ["s%d_d%d_p0.003" % (s, d) for s in VSEEDS]
        for lab_arm in ("A0", "A0+W", "A2", "A3"):
            e = sh = 0
            for s, k in zip(VSEEDS, keys):
                if lab_arm in ("A0", "A0+W"):
                    m = E.get("A0", k)
                    if m is None:
                        continue
                    e += int((m["w"] if lab_arm == "A0+W" else m["pipe"]).sum())
                else:
                    m = E.get("%s_%d" % (lab_arm, s), k)
                    if m is None:
                        continue
                    e += int(m["pipe"].sum())
                sh += m["n"]
            if sh:
                ler[(lab_arm, d)] = (e, sh)
    for lab_arm in ("A0", "A0+W", "A2", "A3"):
        row = [lab_arm]
        for d in (9,) + DGE11:
            v = ler.get((lab_arm, d))
            row.append(f_ler(v[0] / v[1]) if v else "n.m.")
        lam = []
        for d1, d2 in ((9, 11), (11, 13)):
            a, b = ler.get((lab_arm, d1)), ler.get((lab_arm, d2))
            if a and b and b[0]:
                val = (a[0] / a[1]) / (b[0] / b[1])
                raw["Lambda|%s|%d/%d" % (lab_arm, d1, d2)] = val
                lam.append(f_num(val, 2))
            else:
                lam.append("--")
        rows.append(row + lam)
    O.raw["E2_dge11"] = {"ler_counts": {"%s|d%d" % k: v for k, v in ler.items()}, **raw}
    O.table("tab_rt_dge11", r"\textbf{E2 at $p=0.003$ across distances} (descriptive; seeds 1101--1103, one list of "
            r"$10^{6}$ shots per seed at $d\geq11$; at $d=9$ the registered lists of the same seeds). $\Lambda_{d/d+2}$: "
            r"LER at $d$ over LER at $d+2$ (alignment item; no fit, no extrapolation). n.m.: not measured.",
            "tab:rt_dge11", "lccccccc", ["Model", "$d=9$", "$d=11$", "$d=13$", "$d=17$", "$d=21$",
                                          r"$\Lambda_{9/11}$", r"$\Lambda_{11/13}$"], rows)


def report_e3(H, ST, inp, O):
    """E3a/E5 failure spectrum (Clopper-Pearson from the frozen e3_search output), new failures and fixes relative to
    A0 on the same list, E3b, E3c singles."""
    a0 = inp.json_of("e3a", "A0")
    rows, raw = [], {}
    labs = ["A0"] + ["%s_%d" % (a, s) for a in MAIN_ARMS for s in SEEDS]
    per_rows = []
    agg = {}
    for lab in labs:
        r = inp.json_of("e3a", lab)
        if r is None:
            continue
        arm = lab.split("_")[0]
        for b in ("X", "Z"):
            x = r["bases"][b]
            new = fixed = None
            if a0 is not None:
                f0 = set(a0["bases"][b]["failing_indices"])
                fm = set(x["failing_indices"])
                new, fixed = len(fm - f0), len(f0 - fm)
            cp = x.get("cp95") or [None, None]
            per_rows.append([lab, b, x["n"], x["failing"], "%.4e" % x["fraction"],
                             "" if cp[0] is None else "%.4e" % cp[0], "" if cp[1] is None else "%.4e" % cp[1],
                             x["by_weight"]["3"]["failing"], x["by_weight"]["4"]["failing"], new, fixed])
            g = agg.setdefault((arm, b), {"n": 0, "failing": 0, "w3": 0, "w4": 0, "new": 0, "fixed": 0, "models": 0,
                                          "fractions": []})
            g["fractions"].append(x["fraction"])
            g["n"] += x["n"]
            g["failing"] += x["failing"]
            g["w3"] += x["by_weight"]["3"]["failing"]
            g["w4"] += x["by_weight"]["4"]["failing"]
            g["new"] += new or 0
            g["fixed"] += fixed or 0
            g["models"] += 1
    order = ("A0",) + MAIN_ARMS
    for (arm, b), g in sorted(agg.items(), key=lambda kv: (order.index(kv[0][0]), kv[0][1])):
        raw["%s|%s" % (arm, b)] = dict(g)
        rng_txt = ("" if g["models"] == 1 else
                   " (%s--%s)" % (f_sci(min(g["fractions"]), 2), f_sci(max(g["fractions"]), 2)))
        rows.append([arm, b, str(g["models"]), f_int(g["n"]), f_int(g["failing"]),
                     f_sci(g["failing"] / g["n"], 2) + rng_txt,
                     "%s / %s" % (f_int(g["w3"]), f_int(g["w4"])),
                     "--" if arm == "A0" else f_int(g["new"]), "--" if arm == "A0" else f_int(g["fixed"])])
    O.raw["E3a_E5"] = raw
    O.csv("e3a_per_model.csv", ["label", "basis", "n", "failing", "fraction", "cp95_lo", "cp95_hi", "failing_w3",
                                "failing_w4", "new_vs_A0", "fixed_vs_A0"], per_rows)
    O.num("e3.new_total_A3", f_int(sum(g["new"] for (a, b), g in agg.items() if a == "A3")) if agg else "--")
    O.table("tab_rt_e3", r"\textbf{E3a and E5: failing local sets on the registered list} ($10^{6}$ local sets of "
            r"weight 3 or 4 per basis, the same list for every model; a set fails when the pipeline is wrong and "
            r"PyMatching alone right at $p=0.003$ or $0.006$, f64-exact decisions). Counts summed over the models of "
            r"an arm (one per seed); fraction of the sum, with the smallest and largest model in parentheses. E5: "
            r"each model's failing fraction per basis and weight with its Clopper--Pearson $95\%$ interval, as "
            r"computed by the frozen program, is in data/e3a\_per\_model.csv. New: sets failing for the model but "
            r"not for A0; fixed: the reverse. The counts are of f64 decisions; the certificates of the new failures are reported in the text. Descriptive.",
            "tab:rt_e3", "llrrrlrrr",
            ["Model", "Basis", "Models", "Sets", "Failing", "Fraction (range)", "Weight 3 / 4", "New", "Fixed"], rows)
    # E3b and E3c singles
    rows = []
    for lab in labs:
        r = inp.json_of("e3b", lab)
        sh = inp.json_of("shift", lab)
        sg = inp.json_of("e3c_singles", lab)
        if r is None and sh is None and sg is None:
            continue
        cells = [lab.replace("_", ", ")]
        cells.append("%s / %s" % (f_int(r["bases"]["X"]["still_failing"]), f_int(r["bases"]["Z"]["still_failing"]))
                     if r else "n.m.")
        if sh:
            a = sh["by_kind"]
            cells += ["%s/%s" % (f_int(a[k]["all"]["fail_either"]), f_int(a[k]["all"]["n"]))
                      for k in ("a_time_only", "b_space_only", "c_time_and_space")]
        else:
            cells += ["n.m."] * 3
        cells.append("%s / %s" % (f_int(sg["bases"]["X"]["failing"]), f_int(sg["bases"]["Z"]["failing"])) if sg else "--")
        rows.append(cells)
        raw_e3b = O.raw.setdefault("E3b_E3c", {})
        raw_e3b[lab] = {"e3b": r["bases"] if r else None, "shift": (sh or {}).get("by_kind"),
                        "singles": (sg or {}).get("bases")}
    O.table("tab_rt_e3b", r"\textbf{E3b and E3c (descriptive; targeted at the certified sets of A0).} Of the 490 certified "
            r"$d=9$ sets (283 $X$, 207 $Z$), those on which the model's pipeline still fails; the shifted images of "
            r"these sets (registered shift program) that fail, moved in time only, in space only, and in both; "
            r"single faults that fail at $d=9$ (E3c, seed 1101 of A3 and A2; A0 for reference). The pairs of E3c are "
            r"not in this table.", "tab:rt_e3b", "lccccc",
            ["Model", "Certified still failing ($X$/$Z$)", "Shift: time", "Shift: space", "Shift: both",
             "Single faults failing ($X$/$Z$)"], rows)


def report_variants(H, ST, inp, O, E):
    """The separate table of Section 4.6 (L379-382): per seed 1101-1103, E1 (H1 set, training split, held-out) with
    Wilson intervals, and E2 at p = 0.003 and 0.006, LER(variant)/LER(A3) with the two-sided exact conditional
    interval (also pooled over the three seeds).  Descriptive only."""
    rows, raw = [], {}
    for v in ("A3",) + VARIANTS:
        for s in VSEEDS:
            lab = "%s_%d" % (v, s)
            e1 = inp.json_of("e1", lab)
            cells = [v.replace("A3L2SP", "A3-L2SP").replace("A3PCT", "A3-PCT").replace("WISE", "WiSE-FT"), str(s)]
            if e1 is not None:
                c = e1_index(e1)[0]
                for ck, _ in VARIANT_COLLECTIONS:
                    if ck in c:
                        w = ST.wilson(c[ck]["fixed"], c[ck]["n"], 0.95)
                        cells.append("%s (%s)" % (f_pct(c[ck]["fixed"] / c[ck]["n"], 0), f_ci(w, lambda x: f_pct(x, 0))))
                        raw.setdefault(lab, {})["E1|" + ck] = {"fixed": c[ck]["fixed"], "n": c[ck]["n"], "wilson95": w}
                    else:
                        cells.append("n.m.")
            else:
                cells += ["n.m."] * 3
            for p in ("0.003", "0.006"):
                k = "s%d_d9_p%s" % (s, p)
                m, a3 = E.get(lab, k), E.get("A3_%d" % s, k)
                if m is None or a3 is None:
                    cells.append("n.m.")
                    continue
                if v == "A3":
                    cells.append(f_ler(m["pipe"].mean()))
                    continue
                c = H.paired(m["pipe"], a3["pipe"])
                point, ci = ratio_ci(ST, c[0], c[1], c[2])
                raw.setdefault(lab, {})["E2|" + p] = {"paired": c, "ratio": point, "ratio_ci95": ci}
                cells.append("%s (%s)" % (f_num(point, 2), f_ci(ci, lambda x: f_num(x, 2))))
            if v == "WISE":
                wj = inp.json_of("wiseft", lab)
                cells.append(f_num(wj.get("chosen_alpha"), 2) if wj and wj.get("chosen_alpha") is not None else "--")
            else:
                cells.append("--")
            rows.append(cells)
        if v != "A3":
            pooled = ["", "pooled", "", "", ""]
            for p in ("0.003", "0.006"):
                t = [0, 0, 0, 0]
                for s in VSEEDS:
                    k = "s%d_d9_p%s" % (s, p)
                    m, a3 = E.get("%s_%d" % (v, s), k), E.get("A3_%d" % s, k)
                    if m is not None and a3 is not None:
                        t = [x + y for x, y in zip(t, H.paired(m["pipe"], a3["pipe"]))]
                if sum(t):
                    point, ci = ratio_ci(ST, t[0], t[1], t[2])
                    raw["%s|pooled|E2|%s" % (v, p)] = {"paired": t, "ratio": point, "ratio_ci95": ci}
                    pooled.append("%s (%s)" % (f_num(point, 2), f_ci(ci, lambda x: f_num(x, 2))))
                else:
                    pooled.append("n.m.")
            rows.append(pooled + [""])
        rows.append("MIDRULE")
    if rows and rows[-1] == "MIDRULE":
        rows.pop()
    O.raw["variants"] = raw
    O.table("tab_rt_variants", r"\textbf{Anti-forgetting variants (secondary, descriptive; separate table).} Each "
            r"variant uses A3's data stream and settings at the same seed. E1: fraction fixed with its Wilson $95\%$ "
            r"interval (held-out: the 196 held-out $d=9$ cases). E2: for A3 its LER; for a variant "
            r"$\mathrm{LER}(\mathrm{variant})/\mathrm{LER}(\mathrm{A3})$ on the same shots with the two-sided $95\%$ "
            r"exact conditional interval. $w$: the WiSE-FT mixing weight chosen by validation loss. No test, no "
            r"$\alpha$; nothing in the hypotheses or outcome sentences depends on this table.", "tab:rt_variants",
            "llllllll", ["Model", "Seed", "E1 H1 set", "E1 training", "E1 held-out", "E2 $p=0.003$", "E2 $p=0.006$",
                         "$w$"], rows)


def report_crossvenue(H, ST, inp, O, E):
    """Section 8.8 (L776-801).  (a) and (b) are the registered arithmetic, done here (not in the frozen files):
    D_s = mean over the 600 H1 groups of fixed_s(A3) - fixed_s(A2); m_D, sd_D (sample standard deviation, n - 1)
    over seeds 1103-1106 of the main venue; h = 3.182 sd_D sqrt(1/4 + 1/2)."""
    def D(a3, a2):
        if a3 is None or a2 is None:
            return None
        f3 = {r["group"]: bool(r["fixed"]) for r in a3["results"] if r["collection"] == "h1"}
        f2 = {r["group"]: bool(r["fixed"]) for r in a2["results"] if r["collection"] == "h1"}
        g = sorted(set(f3) & set(f2))
        return sum(int(f3[x]) - int(f2[x]) for x in g) / len(g) if g else None
    main = {s: D(inp.json_of("e1", "A3_%d" % s), inp.json_of("e1", "A2_%d" % s)) for s in SEEDS}
    other = {s: D(inp.json_of("e1", "A3_%d_rep" % s), inp.json_of("e1", "A2_%d_rep" % s)) for s in XSEEDS}
    raw = {"D_main": main, "D_other": other}
    ref = [main[s] for s in (1103, 1104, 1105, 1106) if main[s] is not None]
    verdict = "not done"
    rows = []
    if len(ref) == 4 and all(other[s] is not None for s in XSEEDS):
        m, sd = statistics.mean(ref), statistics.stdev(ref)
        h = T_0975_3 * sd * math.sqrt(0.25 + 0.5)
        mo = statistics.mean([other[s] for s in XSEEDS])
        if sd == 0:
            a_ok = abs(mo - m) <= CV_TOL
        else:
            a_ok = (m - h <= mo <= m + h) and (abs(m) <= h or (mo > 0) == (m > 0))
        deltas = {s: other[s] - main[s] for s in XSEEDS}
        b_ok = all(abs(d) <= CV_TOL for d in deltas.values())
        verdict = "consistent" if (a_ok and b_ok) else "not consistent"
        raw.update({"m_D": m, "sd_D": sd, "h": h, "mean_other": mo, "a_holds": a_ok, "deltas": deltas, "b_holds": b_ok})
        rows += [[r"(a) $m_D\pm h$ (seeds 1103--1106, main venue)", r"%s $\pm$ %s" % (f_num(m, 4), f_num(h, 4))],
                 ["(a) mean of $D_s$, other venue, seeds 1101--1102", f_num(mo, 4)], ["(a) holds", yesno(a_ok)]]
        for s in XSEEDS:
            rows.append([r"(b) $\delta_{%d}$ ($|\delta|\leq1/12$)" % s, "%s (%s)" % (f_num(deltas[s], 4),
                                                                                    yesno(abs(deltas[s]) <= CV_TOL))])
        rows.append(["Combined rule", verdict])
    else:
        rows.append(["Check", r"not done (inputs missing)"])
    # (c) descriptive: E1 per arm, seed and collection; E2 at p = 0.003 and 0.006
    for arm in ("A2", "A3"):
        for s in XSEEDS:
            em, eo = inp.json_of("e1", "%s_%d" % (arm, s)), inp.json_of("e1", "%s_%d_rep" % (arm, s))
            if em is None or eo is None:
                continue
            im, io_ = e1_index(em), e1_index(eo)
            for ck, nm in VARIANT_COLLECTIONS:
                if ck not in im[0] or ck not in io_[0]:
                    continue
                t = paired_sets(io_[1], im[1], ck)
                n = sum(t)
                wm = ST.wilson(im[0][ck]["fixed"], im[0][ck]["n"], 0.95)
                wo = ST.wilson(io_[0][ck]["fixed"], io_[0][ck]["n"], 0.95)
                ci = ST.newcombe_paired(t[0], t[1], t[2], t[3], 0.95)
                raw["(c)|E1|%s_%d|%s" % (arm, s, ck)] = {"main": im[0][ck], "other": io_[0][ck], "wilson_main": wm,
                                                         "wilson_other": wo, "paired": t, "newcombe95_other_minus_main": ci}
                rows.append(["(c) E1 %s, %s, seed %d: other / main" % (nm, arm, s),
                             "%s / %s; diff %s (%s)" % (f_pct(io_[0][ck]["fixed"] / io_[0][ck]["n"]),
                                                        f_pct(im[0][ck]["fixed"] / im[0][ck]["n"]),
                                                        f_pct((t[1] - t[2]) / n, 1),
                                                        f_ci(ci, lambda x: f_pct(x, 1)))])
            for p in ("0.003", "0.006"):
                k = "s%d_d9_p%s" % (s, p)
                mo_, mm = E.get("%s_%d_rep" % (arm, s), k), E.get("%s_%d" % (arm, s), k)
                if mo_ is None or mm is None:
                    continue
                c = H.paired(mo_["pipe"], mm["pipe"])
                point, ci = ratio_ci(ST, c[0], c[1], c[2])
                raw["(c)|E2|%s_%d|%s" % (arm, s, p)] = {"paired": c, "ratio_other_over_main": point, "ratio_ci95": ci}
                rows.append(["(c) E2 $p=%s$, %s, seed %d: LER other / main" % (p, arm, s),
                             "%s (%s)" % (f_num(point, 3), f_ci(ci))])
    # (d) evaluation-platform check: identical per-set and per-shot outcomes
    for s in XSEEDS:
        lab, labd = "A3_%d" % s, "A3_%d_T4d" % s
        e_m, e_d = inp.json_of("e1", lab), inp.json_of("e1", labd)
        if e_m is not None and e_d is not None:
            fm = {r["id"]: bool(r["fixed"]) for r in e_m["results"] if r["collection"] == "h1"}
            fd = {r["id"]: bool(r["fixed"]) for r in e_d["results"] if r["collection"] == "h1"}
            diff = sum(1 for k in fm if fd.get(k) != fm[k]) + len(set(fd) - set(fm))
            raw["(d)|E1|%d" % s] = {"sets": len(fm), "differing": diff}
            rows.append(["(d) E1 H1 set, A3 seed %d: sets differing" % s, "%d of %d" % (diff, len(fm))])
        k = "s%d_d9_p0.003" % s
        a, b = E.get(lab, k), E.get(labd, k)
        if a is not None and b is not None:
            same = all((a[f] == b[f]).all() for f in ("pipe", "pm", "w", "empty")) and a["raw"] == b["raw"] \
                and a["res"] == b["res"] and a["n"] == b["n"]
            nd = int((a["pipe"] != b["pipe"]).sum()) if a["n"] == b["n"] else None
            raw["(d)|E2|%d" % s] = {"identical": same, "pipeline_bits_differing": nd}
            rows.append(["(d) E2 $p=0.003$, A3 seed %d: identical per shot" % s, yesno(same)])
    O.raw["crossvenue"] = {**raw, "verdict": verdict}
    O.num("cv.verdict", verdict)
    O.num("cv.sentence", "the H1 effect of seeds 1101--1102 retrained on Kaggle (two T4 GPUs) %s consistent with the "
          "main venue by the pre-declared criteria (a) and (b)" % ("was" if verdict == "consistent" else
                                                                     ("was not" if verdict == "not consistent" else
                                                                      r"\PENDING{was / was not}")))
    O.table("tab_rt_crossvenue", r"\textbf{Pre-declared cross-venue check} (A2 and A3, seeds 1101--1102 retrained on "
            r"Kaggle, two T4 GPUs; never part of the registered analyses). $D_s$: mean over the 600 H1 groups of "
            r"$\mathrm{fixed}_s(\mathrm{A3})-\mathrm{fixed}_s(\mathrm{A2})$. (a) and (b) decide; (c) and (d) are "
            r"reported. (c): Newcombe's paired $95\%$ interval for E1, the two-sided $95\%$ exact conditional "
            r"interval for the E2 ratio. (d): the main-venue A3 models re-evaluated on the other GPU type.",
            "tab:rt_crossvenue", "ll", ["Item", "Value"], rows, wide=True)


def report_training(inp, O):
    """Every training attempt from the ledger (L1056-1058) and, per verified run, the final record: validation BCE
    (logged, not used to select), exposure E per basis (L322), noise-member counts, non-determinism flags."""
    led_p = inp.p(inp.d["ledger"]) if inp.d.get("ledger") else None
    rows_l = [json.loads(l) for l in open(led_p, encoding="utf-8") if l.strip()] if led_p and os.path.exists(led_p) else []
    rx = re.compile(r"^train-a([0-9a-z]+)-s(\d+)(?:-f(\d+))?(-ws2s)?(-rep)?$")
    jobs = {}
    for r in rows_l:
        j = r.get("job") or ""
        m = rx.match(j)
        if not m:
            continue
        x = jobs.setdefault(j, {"attempts": set(), "failed": 0, "resets": 0, "verified": None, "causes": []})
        if r["event"] == "push" and r.get("attempt") is not None:
            x["attempts"].add(int(r["attempt"]))
        elif r["event"] == "failed":
            x["failed"] += 1
            x["causes"].append({"failed": r.get("reasons"), "attempt": r.get("attempt")})
        elif r["event"] == "failures_reset":
            x["resets"] += 1
            x["causes"].append({"failures_reset": r.get("cause"), "reason": r.get("reason")})
        elif r["event"] == "verified":
            x["verified"] = r
    armname = {"1": "A1", "2": "A2", "3": "A3", "4": "A4", "5": "A5", "3l2sp": "A3L2SP", "3pct": "A3PCT"}
    rows, raw = [], {}
    f_chosen = None
    fc = inp.p(inp.d["f_chosen"]) if inp.d.get("f_chosen") else None
    if fc and os.path.exists(fc):
        f_chosen = json.load(open(fc, encoding="utf-8"))
        O.raw["F_CHOSEN"] = f_chosen
        O.num("design.f", f_pct(float(f_chosen["f"]), 0))
    tot_att = tot_fail = tot_ver = tot_pre = 0
    expo = {}
    for j in sorted(jobs, key=lambda k: (rx.match(k).group(2), rx.match(k).group(1))):
        m = rx.match(j)
        arm, seed, fpc, rep = armname.get(m.group(1), m.group(1)), int(m.group(2)), m.group(3), bool(m.group(5))
        x = jobs[j]
        lab = "%s_%d%s%s" % (arm, seed, ("_f%s" % fpc) if (seed == 1100 and fpc) else "", "_rep" if rep else "")
        fin = None
        rel = (inp.d.get("training_final") or {}).get(lab)
        cands = [inp.p(rel)] if rel else []
        if x["verified"] and x["verified"].get("path"):
            base = inp.p(x["verified"]["path"])
            cands += [os.path.join(base, "final", "FINAL.json"), os.path.join(base, "p6run", "ckpt", "final", "FINAL.json")]
        for c in cands:
            if c and os.path.exists(c):
                fin = json.load(open(c, encoding="utf-8"))
                break
        v = x["verified"] or {}
        info = v.get("info") or {}
        bce = info.get("last_validation_bce")
        if fin and fin.get("last_validation_bce_hex"):
            bce = float.fromhex(fin["last_validation_bce_hex"])
        e_meas = {}
        if fin:
            tot = {}
            for rk in fin.get("ranks", []):
                uc = ((rk.get("counts") or {}).get("use_count_recomputed")) or {}
                for b, arr in uc.items():
                    t = tot.setdefault(b, [0] * len(arr))
                    for i, c in enumerate(arr):
                        t[i] += int(c)
            e_meas = {b: sum(t) / len(t) for b, t in tot.items() if t}
            if e_meas and fpc:
                f = int(fpc) / 100.0
                e_formula = {b: f * N_RUN / (2 * len(tot[b])) for b in tot}
                expo[lab] = {"measured_mean_uses": e_meas, "formula_E": e_formula,
                             "min_max_uses": {b: (min(t), max(t)) for b, t in tot.items()}}
        pre = v.get("preemptions") or 0
        tot_att += len(x["attempts"])
        tot_fail += x["failed"]
        tot_ver += int(bool(x["verified"]))
        tot_pre += int(pre)
        raw[lab] = {"job": j, "attempts": sorted(x["attempts"]), "failed": x["failed"], "failures_reset": x["resets"], "causes": x["causes"],
                    "verified": bool(x["verified"]), "provisioning": v.get("provisioning"), "preemptions": pre,
                    "validation_bce": bce, "nondeterminism_flagged": info.get("nondeterminism_flagged")}
        rows.append([tex_escape(arm.replace("A3L2SP", "A3-L2SP").replace("A3PCT", "A3-PCT")),
                     str(seed) + (" (pilot)" if seed == 1100 else "") + (" rep" if rep else ""),
                     (fpc + r"\,\%") if fpc else "--", str(len(x["attempts"])), str(x["failed"]), str(pre),
                     "yes" if x["verified"] else "no", f_num(bce, 5) if bce is not None else "--",
                     " / ".join(f_num(e_meas[b], 1) for b in ("X", "Z") if b in e_meas) or "--"])
    O.raw["training"] = {"runs": raw, "exposure": expo, "totals": {"attempts": tot_att, "failed": tot_fail,
                                                                    "verified": tot_ver, "preemptions": tot_pre}}
    O.num("runs.attempts", f_int(tot_att))
    O.num("runs.failed", f_int(tot_fail))
    O.num("runs.verified", f_int(tot_ver))
    O.num("runs.preemptions", f_int(tot_pre))
    for arm in ("A3", "A4", "A5"):
        for b in ("X", "Z"):
            v = [e["measured_mean_uses"][b] for l, e in expo.items() if l.startswith(arm + "_") and "_rep" not in l
                 and b in e["measured_mean_uses"] and "_1100" not in l]
            O.num("design.E_%s_%s" % (arm, b), f_num(sum(v) / len(v), 1) if v else "--")
    O.table("tab_rt_runs", r"\textbf{Training runs.} Every training job of the study (pilot, main, variants, "
            r"cross-venue), with its attempts (every push), failed attempts, Spot preemptions resumed, whether its "
            r"final record verified (only verified runs are evaluated), NVIDIA's final validation BCE at $p=0.003$ "
            r"(logged, never used to select), and the mean number of times each fixed row was shown ($X$ / $Z$), "
            r"recomputed from the run's sampling functions.", "tab:rt_runs", "llrrrrlll",
            ["Arm", "Seed", "$f$", "Attempts", "Failed", "Preempted", "Verified", "Val.\\ BCE", "Uses per row"], rows)


# =============================================================================================== deviations
DEV_FIELDS_EFFECT = "Effect on tests, data or analysis"


def parse_deviations(path):
    txt = open(path, encoding="utf-8").read()
    entries = []
    cur = None
    for line in txt.splitlines():
        m = re.match(r"^## (\d{4}-\d{2}-\d{2}) [—-]+ (.*)$", line)
        if m:
            cur = {"date": m.group(1), "title": m.group(2).strip(), "fields": []}
            entries.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"^- \*\*(.+?):?\*\*:?\s*(.*)$", line)
        if m:
            cur["fields"].append([m.group(1).rstrip(":"), m.group(2)])
        elif line.strip() and cur["fields"]:
            cur["fields"][-1][1] += " " + line.strip()
    return entries, sha256_file(path)


UNI = {"—": "---", "–": "--", "≈": r"$\approx$", "≥": r"$\geq$", "≤": r"$\leq$", "→": r"$\rightarrow$",
       "↔": r"$\leftrightarrow$", "×": r"$\times$", "−": "$-$", "µ": r"$\mu$", "“": "``", "”": "''", "’": "'",
       "‘": "`", " ": "~"}


def md2tex(s):
    parts = s.split("`")
    out = []
    for i, p in enumerate(parts):
        if i % 2 == 1:
            if re.search(r"[%#{}\\^~$]", p):
                out.append(r"\texttt{%s}" % tex_escape(p))
            else:
                out.append(r"\nolinkurl{%s}" % p)
        else:
            p = p.replace("**", "")
            t = tex_escape(p)
            for k, v in UNI.items():
                t = t.replace(k, v)
            t = re.sub(r'"([^"]*)"', r"``\1''", t)
            t = re.sub(r"\b(Sections?) (\d+(?:\.\d+)?)", r"registration \1 \2", t)
            # a SHA-256 digest may break in the middle (it cannot be hyphenated and is wider than half a column)
            t = re.sub(r"\b([0-9a-f]{32})([0-9a-f]{32})\b", r"\1\\allowbreak{}\2", t)
            out.append(t)
    return "".join(out)


def first_sentence(s):
    m = re.match(r"^(.*?[.)])\.?\s+(?=[A-Z])", s)
    if m:
        t = m.group(1)
        return t if t.endswith(".") else t + "."
    return s


DEV_ROWS = os.path.join(HERE, "deviations_rows.json")
DEV_LINES_PER_PAGE = 68        # rows of the table of changes that fit on one page with its caption, in lines of text
NUMBER_WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def load_deviation_rows(entries, path=None):
    """The rows of the table of the Supplemental Material (deviations_rows.json, written by hand, LaTeX): one per
    entry of the log and in its order.  Stops if a row and an entry do not match, if a row is incomplete or holds a
    character LaTeX would misread, or if an entry of the log does not give 'none' as its effect (the sentence of the
    main text would then be false)."""
    rows = json.load(open(path or DEV_ROWS, encoding="utf-8"))["rows"]
    bad = []
    if len(rows) != len(entries):
        bad.append("%d rows for %d entries of the log" % (len(rows), len(entries)))
    for i, (e, r) in enumerate(zip(entries, rows), 1):
        if r.get("date") != e["date"] or not r.get("title_has") or r["title_has"] not in e["title"]:
            bad.append("row %d (%s, %r) is not entry %d of the log (%s: %s)"
                       % (i, r.get("date"), r.get("title_has"), i, e["date"], e["title"]))
        for k in ("plan", "done", "effect"):
            if not isinstance(r.get(k), str) or not r[k].strip():
                bad.append("row %d has no '%s'" % (i, k))
            elif re.search(r"(?<!\\)[&%#_]", r[k]) or r[k].count("$") % 2:
                bad.append("row %d, '%s': a character LaTeX would misread" % (i, k))
        if not isinstance(r.get("table"), bool):
            bad.append("row %d does not say whether the table prints it ('table': true or false)" % i)
    for i, e in enumerate(entries, 1):
        eff = next((v for k, v in e["fields"] if k.startswith("Effect")), "")
        if not eff.strip().lower().startswith("none"):
            bad.append("entry %d of the log (%s) does not give 'none' as its effect" % (i, e["date"]))
    if bad:
        sys.exit("STOPPED (deviations): " + "; ".join(bad))
    return rows


def write_deviations(outdir, rows_path=None):
    """deviations.tex: the one paragraph of the main text.  deviations_table.tex: the section of the Supplemental
    Material, one table row per entry of the log that deviations_rows.json marks 'table': true (the others are
    counted in one sentence).  deviations_full.tex: the typeset log, read by no document (the
    log itself is registered and deposited; author's instruction of 2026-12-12: the paper states what was done, it
    does not print the log)."""
    entries, sha = parse_deviations(DEV_LOG)
    rows = load_deviation_rows(entries, rows_path)
    n = len(entries)
    # author's instruction of 2026-12-12: the table prints the notes that concern how a quantity was computed, what
    # was run again, what was known before unblinding or when the notes were registered ('table': true in
    # deviations_rows.json); the notes on logistics stay in the registered log and are only counted here.
    kept = [(e, r) for e, r in zip(entries, rows) if r["table"]]
    k, rest = len(kept), n - len(kept)

    def word(m, cap=False):
        w = NUMBER_WORDS[m] if m < len(NUMBER_WORDS) else str(m)
        return w.capitalize() if cap else w

    logistics = "the hosting of the jobs, communication, comment lines of one file"
    para = r"\paragraph{Deviations from the registration.} "
    if k == 0:
        para += "The study followed the registration without a change of procedure."
    else:
        para += (r"The study followed the registration except for %s change%s of procedure, listed in "
                 r"\RTinSM{app:rt_deviations}. None changes a test, its order, $\alpha$, a test set, a shot list or an "
                 r"outcome sentence." % (word(k), "" if k == 1 else "s"))
    if rest:
        para += " %s further note%s logistics only (%s)." % (word(rest, True), " concerns" if rest == 1 else "s concern",
                                                             logistics)
    # the bibliography keys of the OSF registrations of the notes: one line of osf_notes_cite.txt next to this file,
    # e.g. "p6notes" or "p6notes,p6notesfinal" (entries of refs_retraining.bib); without the file nothing is cited
    cite_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "osf_notes_cite.txt")
    cite = ""
    if os.path.exists(cite_path):
        with open(cite_path, encoding="utf-8") as f:
            keys = [x.strip() for x in f.read().strip().split(",") if x.strip()]
        # on the day of posting publication.json (one folder up) names the registration of the complete log
        pub = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "publication.json")
        if os.path.exists(pub) and "p6notesfinal" not in keys:
            with open(pub, encoding="utf-8") as f:
                if json.load(f).get("osf_notes_final"):
                    keys.append("p6notesfinal")
        if keys:
            cite = r"~\cite{%s}" % ",".join(keys)
    if n:
        para += " The dated notes are registered on OSF%s and are part of the deposit." % cite
    lines = ["% deviations.tex -- written by make_retraining_tables.py from osf_registration/DEVIATIONS_LOG.md",
             "%% (SHA-256 %s, %d entries); do not edit by hand: edit the log and rerun --deviations-only." % (sha, n)]
    if not cite:
        lines.append("%% DECIDE: cite the OSF registration of the notes (https://osf.io/jubtw/) the same way as "
                     "p6registration (osf_notes_cite.txt).")
    lines.append(para)
    with open(os.path.join(outdir, "deviations.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    tab = ["% deviations_table.tex -- written by make_retraining_tables.py from osf_registration/DEVIATIONS_LOG.md",
           "%% (SHA-256 %s, %d entries) and deviations_rows.json; do not edit by hand. For the Supplemental Material." % (sha, n),
           r"\section{Changes from the registration of the fine-tuning study}",
           r"\label{app:rt_deviations}",
           r"Table~\ref{tab:rt_deviations} lists the changes from the registration of the fine-tuning study that concern "
           r"how a quantity was computed, what was run again, what was known before unblinding, or when these notes "
           r"were registered, one row per dated note and in the order of the notes."
           + (" %s further note%s logistics only (%s)." % (word(rest, True), " concerns" if rest == 1 else "s concern",
                                                           logistics) if rest else "")
           + " All notes are registered on OSF%s and are part of the deposit." % cite]
    # a float cannot be broken over pages: the rows go into as many parts as they need, by their estimated height
    # (lines of the longest cell; about 24 and 37 letters to a line of the narrow and of the wide columns)
    height = [max(len(r["plan"]) / 24.0, len(r["done"]) / 37.0, len(r["effect"]) / 24.0) + 1 for _e, r in kept]
    parts = max(1, int(-(-sum(height) // DEV_LINES_PER_PAGE)))
    share, at, seen = sum(height) / parts, [], 0.0
    for h in height:
        at.append(min(parts - 1, int((seen + h / 2) / share)))
        seen += h
    for k in range(parts):
        if k == 0:
            caption = (r"\caption{\textbf{Changes from the registration of the fine-tuning study.} The last column gives the "
                       r"effect on the tests, the data and the analysis.}" + "\n" + r"\label{tab:rt_deviations}")
        else:
            caption = r"\addtocounter{table}{-1}" + "\n" + r"\caption{\textbf{Changes from the registration} (continued).}"
        tab += [r"\begin{table*}[t]", caption,
                r"\begin{ruledtabular}",
                r"\begin{tabular}{llp{3.9cm}p{6.0cm}p{3.9cm}}",
                r"No. & Date & Registered plan & What was done & Effect \\",
                r"\hline"]
        for i, (e, r) in enumerate(kept, 1):
            if at[i - 1] == k:
                tab.append(r"%d & %s & %s & %s & %s \\" % (i, e["date"], r["plan"].strip(), r["done"].strip(),
                                                            r["effect"].strip()))
        tab += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}"]
    with open(os.path.join(outdir, "deviations_table.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(tab) + "\n")
    full = ["% deviations_full.tex -- the deviations log typeset, written by make_retraining_tables.py from",
            "%% osf_registration/DEVIATIONS_LOG.md (SHA-256 %s). NOT part of the paper or of its Supplemental" % sha,
            "%% Material: no document reads it (the table deviations_table.tex is what the Supplemental Material prints).",
            r"\section{Deviations from the registration of the fine-tuning study (full log)}",
            r"\label{app:rt_deviations_log}"]
    for e in entries:
        full.append(r"\paragraph{%s --- %s.}" % (e["date"], md2tex(e["title"])))
        full.append(r"\begin{itemize}")
        for k, v in e["fields"]:
            full.append(r"\item \emph{%s:} %s" % (md2tex(k), md2tex(v)))
        full.append(r"\end{itemize}")
    with open(os.path.join(outdir, "deviations_full.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(full) + "\n")
    return entries, sha


# =============================================================================================== synthetic inputs
def make_synthetic(H, ST, scenario, base):
    """Fabricated outputs in the formats of e1_certified.py, e2_ler.py, e3_search.py, kaggle_shift_test.py,
    p6_resume.py (FINAL.json), p6_queue.py (ledger, F_CHOSEN) and p6_wiseft.py.  SYNTHETIC: never results."""
    import numpy as np
    rng = np.random.default_rng(20261207)
    inp_dir = os.path.join(base, "inputs")
    e2d = os.path.join(inp_dir, "e2")
    for d in ("e2", "e1", "e3", "train"):
        os.makedirs(os.path.join(inp_dir, d), exist_ok=True)
    rel = lambda p: os.path.relpath(p, ROOT).replace("\\", "/")  # noqa: E731
    eff = scenario != "identity"
    full = scenario == "effect"            # identity / collapse: only A0, A2, A3 at d = 9 (also tests missing inputs)

    def wjson(p, obj):
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(obj))

    def write_e2(label, key, pipe, pm, w, empty, raw, res):
        n = len(pipe)
        np.savez(os.path.join(e2d, "%s__%s.npz" % (label, key)), pipe=np.packbits(pipe), pm=np.packbits(pm),
                 w=np.packbits(w), empty=np.packbits(empty), corr=np.zeros(0, np.uint8), shots=n, raw_events=raw,
                 res_events=res)

    rate = {"0.006": 0.03, "0.003": 0.015, "0.0015": 0.008, "0.001": 0.005}
    lists = {"chunk": 65536, "lists": {}, "SYNTHETIC": True}
    pts = [(9, p, SEEDS) for p in D9_PS] + ([(d, "0.003", VSEEDS) for d in DGE11] if full else [])
    for d, p, seeds in pts:
        for s in seeds:
            key = "s%d_d%d_p%s" % (s, d, p)
            n = 2048 if d == 9 else 1024
            lists["lists"][key] = {"seed": s, "d": d, "p": p, "shots": n, "SYNTHETIC": True}
            r = rate[p] * (1.0 if d == 9 else 0.5 ** ((d - 9) / 2))
            base_err = rng.random(n) < r
            pm = (rng.random(n) < r * 0.8) | (base_err & (rng.random(n) < 0.5))
            w0 = base_err | (rng.random(n) < 0.004) if (eff and p == "0.006") else base_err.copy()
            emp0 = rng.random(n) < 0.3
            write_e2("A0", key, base_err, pm, w0, emp0, n * 10, n * 2)
            models = {}
            if d == 9:
                for arm in MAIN_ARMS:
                    models["%s_%d" % (arm, s)] = arm
                if s in VSEEDS:
                    for v in VARIANTS:
                        if p in ("0.003", "0.006"):
                            models["%s_%d" % (v, s)] = v
                if s in XSEEDS and p in ("0.003", "0.006"):
                    models["A2_%d_rep" % s] = "A2"
                    models["A3_%d_rep" % s] = "A3"
                if s in XSEEDS and p == "0.003":
                    models["A3_%d_T4d" % s] = "T4d"
            elif s in VSEEDS:
                models["A2_%d" % s] = "A2"
                models["A3_%d" % s] = "A3"
            if not full:
                models = {k: v for k, v in models.items() if k in ("A2_%d" % s, "A3_%d" % s)}
            a3_pipe = base_err.copy()
            if eff and d == 9 and p in ("0.001", "0.0015"):
                idx = np.flatnonzero(base_err)
                a3_pipe[idx[: len(idx) // 2]] = False
            for lab, kind in models.items():
                if kind == "identity" or not eff:
                    pipe = base_err.copy()
                elif kind in ("A3", "T4d"):
                    pipe = a3_pipe.copy()
                    if lab.endswith("_rep"):
                        flip = rng.random(n) < 0.001
                        pipe = pipe ^ flip
                elif kind in ("A3L2SP", "A3PCT", "WISE"):
                    pipe = a3_pipe ^ (rng.random(n) < 0.002)
                else:
                    pipe = base_err ^ (rng.random(n) < 0.002)
                emp = emp0.copy()
                res = n * 2
                if scenario == "collapse" and kind in ("A3", "T4d"):
                    emp = emp0 | (rng.random(n) < 0.2)
                    res = n * 4
                if kind == "T4d":
                    pipe = a3_pipe.copy() if eff else base_err.copy()
                write_e2(lab, key, pipe, pm, w0, emp, n * 10, res)
    wjson(os.path.join(e2d, "lists.json"), lists)

    # E1
    groups = ["X:%d" % i for i in range(300)] + ["Z:%d" % i for i in range(300)]
    other = [("d9_train", None, 294), ("d9_test", "0-1", 28), ("d9_test", "2", 69), ("d9_val", "0-1", 18),
             ("d9_val", "2", 81), ("d13_c", None, 13), ("d11", None, 11), ("d13_seen", None, 146),
             ("d13_heldout", None, 24), ("d17", None, 256), ("d21", None, 66)]
    prob = {"A3": {"h1": 0.5, "d9_train": 0.95, "2": 0.8, "0-1": 0.4, "x": 0.1},
            "A4": {"h1": 0.45, "d9_train": 0.95, "2": 0.8, "0-1": 0.35, "x": 0.1},
            "A5": {"h1": 0.08, "d9_train": 0.1, "2": 0.1, "0-1": 0.08, "x": 0.05},
            "A1": {"h1": 0.03, "d9_train": 0.05, "2": 0.05, "0-1": 0.03, "x": 0.02},
            "A2": {"h1": 0.04, "d9_train": 0.05, "2": 0.05, "0-1": 0.03, "x": 0.02}}
    for k in VARIANTS:
        prob[k] = prob["A3"]
    e1_paths = {}

    def e1_file(lab, arm, seedrng, base_from=None):
        res = []
        pr = prob.get(arm, prob["A2"]) if eff else {k: 0.0 for k in prob["A2"]}
        if base_from is not None:
            res = base_from
        else:
            for i, g in enumerate(groups):     # 30 overlap sets (i % 20 == 0), as in Section 3.5
                fx = (i % 2 == 0) if (eff and arm in ("A3",) + VARIANTS) else bool(seedrng.random() < pr["h1"])
                res.append({"id": "H1:" + g, "collection": "h1", "group": g, "overlap": i % 20 == 0, "fixed": fx,
                            "candidate_fixed": fx})
            for col, strat, n in other:
                for j in range(n):
                    pk = col if col == "d9_train" else (strat if strat else "x")
                    fx = bool(seedrng.random() < pr[pk])
                    r = {"id": "%s:%s:%d" % (col, strat, j), "collection": col, "fixed": fx, "candidate_fixed": fx}
                    if strat:
                        r["stratum"] = strat
                    res.append(r)
        p = os.path.join(inp_dir, "e1", "e1_%s.json" % lab)
        wjson(p, {"program": "e1_certified.py", "model": lab, "SYNTHETIC": True, "results": res})
        e1_paths[lab] = rel(p)
        return res

    for arm in (MAIN_ARMS if full else ("A2", "A3")):
        for s in SEEDS:
            r = e1_file("%s_%d" % (arm, s), arm, np.random.default_rng(s * 10 + MAIN_ARMS.index(arm)))
            if arm == "A3" and s in XSEEDS and full:
                e1_file("A3_%d_T4d" % s, "A3", None, base_from=r)
    if not full:
        ip = os.path.join(base, "inputs.json")
        wjson(ip, {"format": "p6-retraining-inputs/1", "SYNTHETIC": True, "e2_dir": rel(e2d), "e1": e1_paths})
        return ip
    for v in VARIANTS:
        for s in VSEEDS:
            e1_file("%s_%d" % (v, s), v, np.random.default_rng(s * 100 + len(v)))
    for arm in ("A2", "A3"):
        for s in XSEEDS:
            e1_file("%s_%d_rep" % (arm, s), arm, np.random.default_rng(s * 1000 + len(arm)))

    # E3a, E3b, shift, singles
    e3a, e3b, shift, singles = {}, {}, {}, {}
    f0 = {b: sorted(rng.choice(1_000_000, size=240, replace=False).tolist()) for b in ("X", "Z")}
    for lab in ["A0"] + ["%s_%d" % (a, s) for a in MAIN_ARMS for s in SEEDS]:
        bases = {}
        for b in ("X", "Z"):
            if lab == "A0" or not eff:
                fl = list(f0[b])
            else:
                keep = [i for i in f0[b] if rng.random() < (0.5 if lab.startswith(("A3", "A4")) else 0.9)]
                fl = sorted(set(keep) | set(rng.choice(1_000_000, size=15, replace=False).tolist()))
            bw = {}
            for wgt in (3, 4):
                m = sum(1 for i in fl if i % 2 == wgt - 3)
                # cp95 is computed by the frozen e3_search.py in real outputs; stats.clopper_pearson's lower limit
                # sums n - k binomial terms (slow at n = 10^6), so the synthetic files carry None.
                bw[str(wgt)] = {"n": 500_000, "failing": m, "fraction": m / 500_000, "cp95": None}
            bases[b] = {"n": 1_000_000, "failing": len(fl), "fraction": len(fl) / 1e6,
                        "cp95": None, "by_weight": bw, "failing_indices": fl}
        p = os.path.join(inp_dir, "e3", "e3a_%s.json" % lab)
        wjson(p, {"program": "e3_search.py e3a", "model": lab, "SYNTHETIC": True, "bases": bases})
        e3a[lab] = rel(p)
        p = os.path.join(inp_dir, "e3", "e3b_%s.json" % lab)
        sf = 1.0 if (lab == "A0" or not eff) else (0.1 if lab.startswith(("A3", "A4")) else 0.9)
        wjson(p, {"program": "e3_search.py e3b", "SYNTHETIC": True, "bases": {
            "X": {"certified_pool": 283, "still_failing": int(283 * sf)},
            "Z": {"certified_pool": 207, "still_failing": int(207 * sf)}}})
        e3b[lab] = rel(p)
        p = os.path.join(inp_dir, "e3", "shift_%s.json" % lab)
        bk = {k: {"all": {"n": n, "fail_either": int(n * sf * fr)}} for k, n, fr in
              (("a_time_only", 1546, 0.84), ("b_space_only", 3886, 0.59), ("c_time_and_space", 11167, 0.63))}
        wjson(p, {"SYNTHETIC": True, "by_kind": bk})
        shift[lab] = rel(p)
    for lab in ("A0", "A3_1101", "A2_1101"):
        p = os.path.join(inp_dir, "e3", "singles_%s.json" % lab)
        wjson(p, {"program": "e3_search.py singles", "SYNTHETIC": True,
                   "bases": {"X": {"n": 11899, "failing": 0}, "Z": {"n": 11898, "failing": 0}}})
        singles[lab] = rel(p)

    # training records, ledger, F_CHOSEN, WiSE-FT
    ledger, finals, wise = [], {}, {}
    fsyn = 0.05
    runs = [("A1", 1100, None), ("A2", 1100, None), ("A3", 1100, 0.01), ("A3", 1100, 0.05)]
    runs += [(a, s, fsyn if a in ("A3", "A4", "A5") else None) for s in SEEDS for a in MAIN_ARMS]
    runs += [(v, s, fsyn) for v in ("A3L2SP", "A3PCT") for s in VSEEDS]
    runs += [(a, s, fsyn if a == "A3" else None, True) for a in ("A2", "A3") for s in XSEEDS]
    for r in runs:
        arm, s, f = r[0], r[1], r[2]
        rep = len(r) > 3
        job = "train-a%s-s%d%s%s" % (arm[1:].lower(), s, "-f%d" % round(f * 100) if f else "",
                                     "-rep" if rep else "-ws2s")
        lab = "%s_%d%s%s" % (arm, s, ("_f%d" % round(f * 100)) if (s == 1100 and f) else "", "_rep" if rep else "")
        ledger.append({"time_utc": "SYNTHETIC", "event": "push", "job": job, "attempt": 1})
        if s == 1102 and arm == "A1":
            ledger.append({"time_utc": "SYNTHETIC", "event": "failed", "job": job, "reasons": ["SYNTHETIC"]})
            ledger.append({"time_utc": "SYNTHETIC", "event": "push", "job": job, "attempt": 2})
        bce = 0.05 + 0.001 * rng.random()
        ranks = []
        for rk in (0, 1):
            counts = {}
            if f:
                pool = {"X": 170, "Z": 124} if arm != "A5" else {"X": 110, "Z": 97}
                tot = f * N_RUN / 2
                counts["use_count_recomputed"] = {b: [int(tot / 2 / n) for _ in range(n)] for b, n in pool.items()}
            ranks.append({"rank": rk, "counts": counts, "nondeterminism": {}})
        fin = {"format": "p6-final/1", "SYNTHETIC": True, "g": 4882, "last_validation_bce_hex": float(bce).hex(),
               "fingerprint": {"strict": {"run": {"arm": arm, "seed": s, "frac": f}}}, "ranks": ranks}
        p = os.path.join(inp_dir, "train", "FINAL_%s.json" % lab)
        wjson(p, fin)
        finals[lab] = rel(p)
        ledger.append({"time_utc": "SYNTHETIC", "event": "verified", "job": job, "attempt": 1,
                       "info": {"last_validation_bce": bce, "nondeterminism_flagged": []},
                       "provisioning": "standard", "preemptions": int(s == 1101)})
    lp = os.path.join(inp_dir, "ledger_SYNTHETIC.jsonl")
    with open(lp, "w") as fh:
        for r in ledger:
            fh.write(json.dumps(r) + "\n")
    fp = os.path.join(inp_dir, "F_CHOSEN_SYNTHETIC.json")
    wjson(fp, {"f": fsyn, "detail": "SYNTHETIC", "time_utc": "SYNTHETIC"})
    for s in VSEEDS:
        p = os.path.join(inp_dir, "train", "wiseft_%d.json" % s)
        wjson(p, {"SYNTHETIC": True, "seed": s, "chosen_alpha": 0.75})
        wise["WISE_%d" % s] = rel(p)
    inputs = {"format": "p6-retraining-inputs/1", "SYNTHETIC": True, "e2_dir": rel(e2d), "e1": e1_paths,
              "e3a": e3a, "e3b": e3b, "shift": shift, "e3c_singles": singles, "wiseft": wise,
              "ledger": rel(lp), "f_chosen": rel(fp), "training_final": finals,
              "prefix_share_pct": {"value": "0.5", "source": "SYNTHETIC placeholder"}}
    ip = os.path.join(base, "inputs.json")
    wjson(ip, inputs)
    return ip


# =============================================================================================== main
def run_all(inp, outdir, synthetic):
    H, ST = load_frozen()
    O = Out(outdir, synthetic, inp.sha)
    res, E = confirmatory(H, ST, inp, O)
    report_h1(res, O)
    h2 = report_h2(H, ST, res, E, O)
    report_guards(res, O)
    report_a0w(res, O)
    idx = report_e1(H, ST, inp, O)
    code = outcome_sentences(res, O, inp, h2)
    report_e2(H, ST, res, inp, O, E)
    report_secondary(H, ST, inp, O, idx, E)
    report_dge11(H, ST, inp, O, E)
    report_e3(H, ST, inp, O)
    report_variants(H, ST, inp, O, E)
    report_crossvenue(H, ST, inp, O, E)
    report_training(inp, O)
    O.finish()
    return code, O


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", default=os.path.join(HERE, "inputs.json"))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--scenario", default="effect", choices=("effect", "identity", "collapse"))
    ap.add_argument("--deviations-only", action="store_true")
    ap.add_argument("--check-inputs", action="store_true")
    a = ap.parse_args(argv)
    if a.deviations_only:
        entries, sha = write_deviations(HERE)
        print("deviations.tex and deviations_table.tex written (%d entries; log SHA-256 %s)" % (len(entries), sha))
        return 0
    if a.check_inputs:
        d = json.load(open(a.inputs, encoding="utf-8"))
        miss = 0
        for kind in ("e1", "e3a", "e3b", "shift", "e3c_singles", "wiseft", "training_final"):
            for lab, p in sorted((d.get(kind) or {}).items()):
                ok = os.path.exists(os.path.join(ROOT, p))
                miss += not ok
                print("%-12s %-16s %s" % (kind, lab, "present" if ok else "MISSING"))
        for k in ("e2_dir", "ledger", "f_chosen"):
            ok = bool(d.get(k)) and os.path.exists(os.path.join(ROOT, d[k]))
            miss += not ok
            print("%-12s %-16s %s" % (k, "", "present" if ok else "MISSING"))
        print("missing: %d (file contents were not opened)" % miss)
        if d.get("complete") is False:
            print("INCOMPLETE ASSEMBLY: the inputs file lists %d gap(s):" % len(d.get("gaps") or []))
            for g in d.get("gaps") or []:
                print("  GAP: %s" % g)
        return 0
    if a.synthetic:
        base = os.path.join(SYN_ROOT, a.scenario)
        if os.path.isdir(base):                    # always rebuilt from scratch; only under synthetic/
            import shutil
            assert os.path.abspath(base).startswith(os.path.abspath(SYN_ROOT) + os.sep)
            shutil.rmtree(base)
        H, ST = load_frozen()
        ip = make_synthetic(H, ST, a.scenario, base)
        inp = Inputs(ip, True)
        code, O = run_all(inp, base, True)
        print("SYNTHETIC scenario %s: outcome %s; outputs under %s" % (a.scenario, code, os.path.relpath(base, ROOT)))
        return 0
    if not os.path.exists(UNBLINDED):
        raise SystemExit("REFUSED: %s does not exist. The coordinator creates it after every training run has "
                         "ended (registration Section 8.11). Use --synthetic for a test." % os.path.relpath(UNBLINDED, ROOT))
    inp = Inputs(a.inputs, False)
    write_deviations(HERE)
    code, O = run_all(inp, HERE, False)
    print("outcome %s; tables in paper/retraining/tables, numbers in paper/retraining/data/numbers.json" % code)
    if inp.d.get("complete") is False:
        print("WARNING: the inputs file is an INCOMPLETE assembly (%d gap(s) listed in it; "
              "confirmatory inputs all present: %s). These tables are not final."
              % (len(inp.d.get("gaps") or []), inp.d.get("confirmatory_ready")))
    if O.notes:
        print("notes:\n  " + "\n  ".join(O.notes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
