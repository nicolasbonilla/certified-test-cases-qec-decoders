# -*- coding: utf-8 -*-
"""Synthetic tests of orchestrator/tools/assemble_inputs.py.  Every file is invented (random bytes, invented hashes);
nothing of the study is read except what test_eval_queue.Synthetic copies (frozen e2_ler.py constants, settings) and
the table program paper/retraining/make_retraining_tables.py, which is imported to read one invented inputs.json.
    python -B -u test_assemble_inputs.py <tools dir>
"""
import builtins
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys

TOOLS = os.path.abspath(sys.argv[1])
sys.path.insert(0, TOOLS)
import eval_queue as Q  # noqa: E402
import test_eval_queue as T  # noqa: E402
import assemble_inputs as A  # noqa: E402

SEALED = Q.SEALED
sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
FAILS = []
K6, K3 = "s1101_d9_p0.006", "s1101_d9_p0.003"
SOURCE = 'NVIDIA\'s model card: "Training Data Size: 6.3x10^9 synthetic examples" (`README.md`, line 186); $HOME stays'


def check(name, cond, extra=""):
    print("%s %s %s" % ("ok  " if cond else "FAIL", name, extra if not cond else ""))
    if not cond:
        FAILS.append(name)


class World(object):
    def __init__(self):
        self.S = T.Synthetic(a0_keys=[])
        self.root = self.S.root
        self.ctx = Q.Ctx(self.root)
        self.reg = self.S.reg
        os.remove(self.ctx.eval_ledger)
        shutil.rmtree(os.path.join(self.root, "runs", "e2_a0"), ignore_errors=True)
        T.write(os.path.join(self.root, "orchestrator", "F_CHOSEN.json"), json.dumps({"f": 0.05}))
        self.a0_bytes = {k: os.urandom(200) for k in self.reg}
        self.blobs = {}
        self.sessions = {}
        self.models = None
        self.t = 0

    def M(self):
        if self.models is None:
            self.models = Q.models(self.ctx)
        return self.models

    def p(self, relp):
        return os.path.join(self.root, *relp.split("/"))

    def row(self, **kw):
        self.t += 1
        kw.setdefault("time_utc", "2026-12-20T%02d:%02d:%02dZ" % (self.t // 3600, self.t // 60 % 60, self.t % 60))
        with open(self.ctx.eval_ledger, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(kw, sort_keys=True) + "\n")
        return kw

    def rec(self, k, salt=""):
        s, d, p = self.reg[k]
        return {"seed": s, "d": d, "p": p, "n_chunks": 2, "chunk_sha256": [T.H64(k + str(i) + salt) for i in range(4)]}

    def merge(self, name, keys, require_all=False, salt=None, a0_other=None):
        out = os.path.join(self.root, "runs", "e2_a0", name)
        sealed = os.path.join(out, SEALED)
        os.makedirs(sealed)
        files, lists = {}, {"chunk": 65536, "lists": {}}
        for k in keys:
            lists["lists"][k] = self.rec(k, (salt or {}).get(k, ""))
            b = (a0_other or {}).get(k, self.a0_bytes[k])
            T.write(os.path.join(sealed, "A0__%s.npz" % k), b, "wb")
            files["%s/A0__%s.npz" % (SEALED, k)] = sha(b)
        T.write(os.path.join(sealed, "lists.json"), json.dumps(lists, indent=1))
        lsha = Q.sha256_file(os.path.join(sealed, "lists.json"))
        files["%s/lists.json" % SEALED] = lsha
        T.write(os.path.join(out, "PROVENANCE.json"), json.dumps({"output_files_sha256": files}))
        self.row(event="e2_a0_merged", out=out, lists_merged=sorted(keys), lists_json_sha256=lsha,
                 require_all=require_all, provenance_sha256=Q.sha256_file(os.path.join(out, "PROVENANCE.json")))
        return lsha, {k: Q.record_sha(v) for k, v in lists["lists"].items()}

    def wise(self):
        for s in Q.VAR_SEEDS:
            lab = "WISE_%d" % s
            d = os.path.join(self.root, "runs", "wiseft", "s%d" % s)
            w, j = os.urandom(40), os.urandom(60)
            T.write(os.path.join(d, "%s__ema_fp16.safetensors" % lab), w, "wb")
            T.write(os.path.join(d, SEALED, "wiseft.json"), j, "wb")
            T.write(os.path.join(d, "WISEFT_DONE.json"), json.dumps({"files_sha256": {"%s/wiseft.json" % SEALED: sha(j)}}))
            self.row(event="wiseft_model", label=lab, seed=s, uri="gs://bk-test/wiseft/%s.safetensors" % lab, sha256=sha(w),
                     source_job="wiseft-b001", local_path="runs/wiseft/s%d/%s__ema_fp16.safetensors" % (s, lab),
                     marker_sha256=Q.sha256_file(os.path.join(d, "WISEFT_DONE.json")))
        self.models = None

    def gcp_pair(self, lab, key, lists_sha, recs, a0_sha=None, local=True, weights=None, record=None):
        M = self.M()
        b = os.urandom(120)
        self.blobs[(lab, key)] = b
        fh = {"%s/%s__%s.npz" % (SEALED, lab, key): sha(b), "%s/e2_stdout.txt" % SEALED: sha(b"x")}
        if local:
            rd = os.path.join(self.ctx.runs, "results", "%s__%s" % (lab, key), SEALED)
            T.write(os.path.join(rd, "%s__%s.npz" % (lab, key)), b, "wb")
            T.write(os.path.join(rd, "e2_stdout.txt"), b"x", "wb")
        w = weights or (M[lab]["weights_sha256"] if lab in M else sha(b"smoke"))
        r = record or recs[key]
        mk = {"label": lab, "key": key, "files_sha256": fh, "weights_sha256": w, "list_record_sha256": r,
              "a0_npz_sha256": a0_sha or sha(self.a0_bytes[key]), "a0_lists_json_sha256": lists_sha}
        mp = os.path.join(self.ctx.runs, "markers", "%s__%s" % (lab, key), "PAIR_DONE.json")
        T.write(mp, json.dumps(mk))
        self.row(event="e2_model_pair_done", label=lab, key=key, job="e2m-b001", attempt=1, venue="gcp-l4x1",
                 files_sha256=fh, weights_sha256=w, list_record_sha256=r, a0_lists_json_sha256=lists_sha,
                 marker_sha256=Q.sha256_file(mp))
        return b

    def sess(self, session, lab, lists_sha=None):
        """The models (and lists) table of a Kaggle session; its kaggle_eval_built row is written by build_rows()."""
        s = self.sessions.setdefault(session, {"models": {}, "lists": None, "written": None})
        base = lab.replace("_T4d", "")
        w = Q.A0_WEIGHTS_SHA if base == "A0" else self.M()[base]["weights_sha256"]
        s["models"][lab] = {"file": "x", "sha256": w, "kind": "released" if base == "A0" else "finetuned"}
        if lists_sha:
            s["lists"] = {"file": "e2_lists__%s.dat" % lists_sha[:16], "sha256": lists_sha}

    def build_rows(self):
        for name, s in sorted(self.sessions.items()):
            sig = json.dumps([s["models"], s["lists"]], sort_keys=True)
            if s["written"] != sig:
                second = name.startswith("s2t")                # a session of the second Kaggle account
                self.row(event="kaggle_eval_built" + ("_account2" if second else ""), session=name,
                         models_table=json.loads(json.dumps(s["models"])), lists_table=s["lists"],
                         **({"account": "second"} if second else {}))
                s["written"] = sig

    def kaggle_pair(self, session, lab, key, lists_sha, recs):
        self.sess(session, lab, lists_sha)
        b = os.urandom(90)
        relf = "%s/e2__%s__%s/%s__%s.npz" % (SEALED, lab, key, lab, key)
        path = "runs/kaggle_eval/%s/attempt1/evalm_%s" % (session, session)
        T.write(self.p(path + "/" + relf), b, "wb")
        if lab.endswith("_T4d"):
            self.row(event="kaggle_eval_task_done", task="e2__%s__%s" % (lab, key), kind="e2", label=lab, key=key,
                     session=session, files_sha256={relf: sha(b)}, path=path)
        else:
            self.row(event="e2_model_pair_done", label=lab, key=key, job="kaggle:" + session, attempt=None,
                     files_sha256={relf: sha(b)}, weights_sha256=self.M()[lab]["weights_sha256"], venue="kaggle-t4x2",
                     a0_lists_json_sha256=lists_sha, list_record_sha256=recs[key], path=path)

    def task(self, session, kind, lab, part=None, names=None):
        self.sess(session, lab)
        tid = "%s__%s" % (kind, lab) + ("__%s" % part if part else "")
        path = "runs/kaggle_eval/%s/attempt1/evalm_%s" % (session, session)
        fh = {}
        for n in names or {"e1": ["e1_%s.json"], "e3a": ["e3a_%s.json"], "e3b": ["e3b_%s.json", "shift_%s.json"],
                           "singles": ["singles_%s.json"]}[kind]:
            b = os.urandom(50)
            relf = "%s/%s/%s" % (SEALED, tid, n % lab)
            T.write(self.p(path + "/" + relf), b, "wb")
            fh[relf] = sha(b)
        extra = {"part": part, "collections": ["h1"]} if part else {}
        self.row(event="kaggle_eval_task_done", task=tid, kind=kind, label=lab, key=None, session=session,
                 files_sha256=fh, path=path, **extra)

    def e1_merged(self, lab, parts=("p1", "p2", "p3")):
        b = os.urandom(50)
        relf = "%s/e1__%s/e1_%s.json" % (SEALED, lab, lab)
        path = "runs/kaggle_eval/e1_merged/%s" % lab
        T.write(self.p(path + "/" + relf), b, "wb")
        w = self.M()[lab]["weights_sha256"]
        T.write(self.p(path + "/MERGE_PROVENANCE.json"), json.dumps({"output_sha256": sha(b), "weights_sha256": w,
                                                                    "checks": {"weights_hash": "PASS"}}))
        self.row(event="e1_parts_merged", label=lab, kind="e1", task="e1__%s" % lab, path=path, files_sha256={relf: sha(b)},
                 sessions=["c9%s" % x for x in parts], parts=["e1__%s__%s" % (lab, x) for x in parts], weights_sha256=w,
                 provenance_sha256=Q.sha256_file(self.p(path + "/MERGE_PROVENANCE.json")))

    def run(self, *argv):
        self.build_rows()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = A.main(list(argv) + ["--root", self.root])
        return rc, buf.getvalue()

    def close(self):
        self.S.close()


def ledger(W):
    W.build_rows()
    return Q.read_jsonl(W.ctx.eval_ledger)


def rewrite(W, rows):
    T.write(W.ctx.eval_ledger, "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def pick(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def change(W, fn, **kw):
    """fn(row) on every row of the evaluation ledger that has these values; fn returns False to drop the row."""
    rows, out = ledger(W), []
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()) and fn(r) is False:
            continue
        out.append(r)
    rewrite(W, out)


def full_world(skip_pairs=(), early_pairs=(), kaggle_pairs=(), local=True):
    """The complete design.  Pairs in early_pairs are tied to an earlier merge (m1), the others to the final one."""
    W = World()
    keys = sorted(W.reg)
    half = [k for k in keys if W.reg[k][0] in (1101, 1102)]
    l1, r1 = W.merge("m1", half)
    l2, r2 = W.merge("m2", keys, require_all=True)
    W.wise()
    E = A.expected(W.reg)
    for p in E["pairs"]:
        if p in skip_pairs:
            continue
        lab, key = p.split(":")
        if p in kaggle_pairs:
            W.kaggle_pair("t001", lab, key, l2, r2)
        elif p in early_pairs:
            W.gcp_pair(lab, key, l1, r1, local=local)
        else:
            W.gcp_pair(lab, key, l2, r2, local=local)
    for p in E["t4d"]:
        lab, key = p.split(":")
        W.kaggle_pair("t001", lab, key, l2, r2)
    for i, lab in enumerate(E["e1"]):
        if lab == "A3_1101":                               # E1 run as parts and merged
            for part in ("p1", "p2", "p3"):
                W.task("c9%s" % part, "e1", lab, part=part)
            W.e1_merged(lab)
        else:
            W.task("c%03d" % i, "e1", lab)
    for lab in E["e3a"]:
        W.task("t100", "e3a", lab)
    for lab in E["e3b"]:
        W.task("c200", "e3b", lab)
    for lab in E["e3c_singles"]:
        W.task("c200", "singles", lab)
    W.lists = (l1, r1, l2, r2)
    W.E = E
    return W


def small_world(kaggle_early=False, m1_salt=None):
    """A few rows of every kind: two merges (m1: the lists of seed 1101; m2: all, final), the WiSE-FT records, one
    Google Cloud pair on each merge, one Kaggle pair and one *_T4d pair (on m2, or on m1 with kaggle_early), one E1
    run in full, one E1 merged from two parts, E3a and E3b of A0, one singles task."""
    W = World()
    keys = sorted(W.reg)
    l1, r1 = W.merge("m1", [k for k in keys if W.reg[k][0] == 1101], salt=m1_salt)
    l2, r2 = W.merge("m2", keys, require_all=True)
    W.wise()
    W.lists = (l1, r1, l2, r2)
    W.gcp_pair("A3_1101", K6, l2, r2)
    W.gcp_pair("A2_1101", K6, l1, r1)
    lk = l1 if kaggle_early else l2
    W.kaggle_pair("t001", "A1_1101", K3, lk, r2)
    W.kaggle_pair("t001", "A3_1101_T4d", K3, lk, r2)
    W.task("c001", "e1", "A2_1101")
    for part in ("p1", "p2"):
        W.task("c9%s" % part, "e1", "A3_1101", part=part)
    W.e1_merged("A3_1101", ("p1", "p2"))
    W.task("t100", "e3a", "A0")
    W.task("c200", "e3b", "A0")
    W.task("c200", "singles", "A3_1101")
    return W


def out_of(W, name="asm1"):
    return os.path.join(W.root, "runs", "e2_final", name)


def nothing_written(W, name="asm1"):
    return not os.path.exists(out_of(W, name)) and not os.path.exists(out_of(W, name) + ".partial") and \
        not pick(Q.read_jsonl(W.ctx.eval_ledger), event="inputs_assembled")


def share_file(W, text=SOURCE):
    T.write(W.p("paper/retraining/prefix_share_source.txt"), text + "\n")
    return ["--prefix-share", "0.3", "--prefix-share-source-file", "paper/retraining/prefix_share_source.txt"]


class Spy(object):
    """Every file opened through open() while it is active, with its mode."""

    def __enter__(self):
        self.seen, self.real = [], builtins.open

        def spy(file, mode="r", *a, **kw):
            self.seen.append((str(file), mode))
            return self.real(file, mode, *a, **kw)
        builtins.open = spy
        return self

    def __exit__(self, *a):
        builtins.open = self.real

    def sealed(self):
        return [(p, m) for p, m in self.seen if SEALED in p]


# ------------------------------------------------------------------ A: complete design
W = full_world(early_pairs=("A3_1101:s1101_d9_p0.006", "A2_1102:s1102_d9_p0.001"),
               kaggle_pairs=("A1_1106:s1106_d9_p0.001",))
E = W.E
rc, o = W.run("plan")
check("A1 plan of the complete design: rc 0, no gaps", rc == 0 and "gaps: 0" in o and "PROBLEM" not in o, o[-600:])
check("A2 plan says the confirmatory inputs are present", "confirmatory inputs all present: True" in o)
rc, o = W.run("build", "--out", out_of(W), "--install")
check("A2b without --prefix-share the complete design has one gap, and nothing is written",
      rc == 2 and "gaps: 1" in o and "GAP: the share of NVIDIA's training" in o and nothing_written(W), o[-500:])
ledger_before = A.read_bytes(W.ctx.eval_ledger)
rc, o = W.run("build", "--out", "runs/e2_final/asm1", "--install", *share_file(W))
check("A3 build of the complete design (a relative --out is taken from the project folder): rc 0", rc == 0, o[-800:])
sealed = os.path.join(out_of(W), SEALED)
n_exp = 1 + len(W.reg) + len(E["pairs"]) + len(E["t4d"])
check("A4 e2_dir holds lists.json + every A0 list + every pair + the T4d pairs",
      os.path.isdir(sealed) and len(os.listdir(sealed)) == n_exp and not os.path.exists(out_of(W) + ".partial"))
I = json.load(open(os.path.join(out_of(W), "inputs.json"), encoding="utf-8"))
allp = [I["e2_dir"], I["ledger"], I["f_chosen"]] + [p for k in ("e1", "e3a", "e3b", "shift", "e3c_singles", "wiseft")
                                                   for p in I[k].values()]
check("A5 inputs.json: format, every path relative and present, complete, no gaps",
      I["format"] == "p6-retraining-inputs/1" and "SYNTHETIC" not in I and I["complete"] is True and I["gaps"] == [] and
      I["confirmatory_ready"] is True and
      all(not os.path.isabs(p) and os.path.exists(os.path.join(W.root, *p.split("/"))) for p in allp))
check("A6 inputs.json: counts per kind", (len(I["e1"]), len(I["e3a"]), len(I["e3b"]), len(I["shift"]),
                                         len(I["e3c_singles"]), len(I["wiseft"])) == (43, 31, 31, 31, 2, 3),
      str([len(I[k]) for k in ("e1", "e3a", "e3b", "shift", "e3c_singles", "wiseft")]))
check("A7 the merged E1 file stands for the label run as parts", "e1_merged/A3_1101" in I["e1"]["A3_1101"])
check("A8 prefix share: the value, and the source exactly as the file holds it (quotes, backticks, $ untouched)",
      I.get("prefix_share_pct") == {"value": "0.3", "source": SOURCE} and "prefix share: 0.3 % -- source: " + SOURCE in o)
PV = json.load(open(os.path.join(out_of(W), "PROVENANCE.json"), encoding="utf-8"))
check("A9 PROVENANCE: complete, confirmatory ready, every e2 file with source and hash",
      PV["complete"] is True and PV["confirmatory_ready"] is True and len(PV["e2_dir_files"]) == n_exp and
      all(Q.sha256_file(os.path.join(sealed, n)) == v["sha256"] for n, v in PV["e2_dir_files"].items()))
inst = os.path.join(W.root, "paper", "retraining", "inputs.json")
check("A10 --install copied inputs.json and left no .partial", os.path.isfile(inst) and not os.path.exists(inst + ".partial")
      and Q.sha256_file(inst) == PV["inputs_json_sha256"])
rows = Q.read_jsonl(W.ctx.eval_ledger)
arow = [r for r in rows if r["event"] == "inputs_assembled"]
check("A11 one inputs_assembled row, complete", [r["complete"] for r in arow] == [True])
check("A11b the recorded ledger hash is that of the ledger up to the inputs_assembled row",
      PV["eval_ledger_sha256_at_assembly"] == sha(ledger_before) == arow[0]["eval_ledger_sha256_before_this_row"] and
      A.read_bytes(W.ctx.eval_ledger).startswith(ledger_before) and
      len(A.rows_of(A.read_bytes(W.ctx.eval_ledger)[len(ledger_before):])) == 1)
check("A12 the T4d pair is in the e2_dir under its own label",
      os.path.isfile(os.path.join(sealed, "A3_1101_T4d__s1101_d9_p0.003.npz")))
check("A13 the Kaggle pair was copied", os.path.isfile(os.path.join(sealed, "A1_1106__s1106_d9_p0.001.npz")))
# the table program reads this inputs.json (its own loader and its --check-inputs; no content is opened)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(TOOLS)), "paper", "retraining"))
import make_retraining_tables as MT  # noqa: E402
real_roots = (MT.ROOT, MT.SYN_ROOT)
MT.ROOT, MT.SYN_ROOT = W.root, os.path.join(W.root, "paper", "retraining", "synthetic")
try:
    inp = MT.Inputs(inst, False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        MT.main(["--check-inputs", "--inputs", inst])
    check("A13b the table program loads the installed inputs.json and finds every file it names",
          os.path.isdir(inp.e2_dir) and os.path.normcase(inp.e2_dir) == os.path.normcase(sealed) and
          len(inp.all_paths()) == len(allp) and "missing: 0 " in buf.getvalue() and "MISSING" not in buf.getvalue() and
          (inp.d.get("prefix_share_pct") or {}).get("value") == "0.3", buf.getvalue()[-300:])
finally:
    MT.ROOT, MT.SYN_ROOT = real_roots
rc, o = W.run("build", "--out", out_of(W), *share_file(W))
check("A14 a second build into the same folder is refused", rc == 2 and "not empty" in o)
rc, o = W.run("build", "--out", out_of(W, "asm2"), "--install", *share_file(W))
check("A15 --install never replaces an inputs file", rc == 2 and "move it away" in o and not os.path.exists(out_of(W, "asm2")))
rc, o = W.run("build", "--out", os.path.join(os.path.dirname(W.root), "outside_asm"), *share_file(W))
check("A16 --out outside the project is refused", rc == 2 and "inside the project" in o)
rc, o = W.run("fetch")
check("A17 fetch with every sealed copy on disk: nothing to do",
      rc == 0 and "sealed copies verified on this disk: %d; failed: 0" % (len(E["pairs"]) - 1) in o and "gcloud" not in o, o[-300:])
W.close()

# ------------------------------------------------------------------ B: gaps
W = full_world(skip_pairs=("A4_1105:s1105_d9_p0.0015",))
rc, o = W.run("plan")
check("B1 a missing pair is a gap, not a problem", rc == 0 and "gaps: 1" in o and "GAP: pair A4_1105:s1105_d9_p0.0015" in o)
check("B2 confirmatory inputs still present", "confirmatory inputs all present: True" in o)
rc, o = W.run("build", "--out", out_of(W), *share_file(W))
check("B3 build refuses on a gap and writes nothing", rc == 2 and "gap" in o and nothing_written(W))
rc, o = W.run("build", "--out", out_of(W), "--allow-partial", "--install", *share_file(W))
PV = json.load(open(os.path.join(out_of(W), "PROVENANCE.json"), encoding="utf-8"))
I = json.load(open(os.path.join(W.root, "paper", "retraining", "inputs.json"), encoding="utf-8"))
check("B4 --allow-partial writes an assembly marked incomplete, in PROVENANCE.json and in inputs.json itself",
      rc == 0 and PV["complete"] is False and len(PV["gaps"]) == 1 and I["complete"] is False and
      I["gaps"] == PV["gaps"] and I["confirmatory_ready"] is True and "INCOMPLETE: 1 gap" in o, o[-400:])
os.remove(os.path.join(W.root, "runs", "e2_a0", "m2", SEALED, "A0__s1103_d9_p0.001.npz"))
rc, o = W.run("plan")
check("B4b plan: an A0 file of the final merge that is not on this disk is a gap, and the confirmatory inputs are "
      "not all present", rc == 0 and "GAP: A0 file of list s1103_d9_p0.001 (not on this disk)" in o and
      "confirmatory inputs all present: False" in o and "A0 files on this disk: %d of %d" % (len(W.reg) - 1, len(W.reg)) in o,
      o[-500:])
W.close()

W = full_world(skip_pairs=("A3_1104:s1104_d9_p0.003",))
rc, o = W.run("plan")
check("B5 a missing confirmatory pair: confirmatory inputs not present", "confirmatory inputs all present: False" in o)
rc, o = W.run("build", "--out", out_of(W), "--allow-partial", "--install", *share_file(W))
check("B6 --install is refused when the inputs of the registered tests are not all present; nothing written",
      rc == 2 and "--install needs every input of the registered tests" in o and nothing_written(W) and
      not os.path.exists(os.path.join(W.root, "paper", "retraining", "inputs.json")), o[-400:])
W.close()

W = full_world()
W.gcp_pair("A5_1101", K6, W.lists[2], W.lists[3])                 # a second result for one pair: a PROBLEM
rc, o = W.run("plan")
check("B7 plan: with a PROBLEM the confirmatory inputs are never reported as present",
      rc == 1 and "confirmatory inputs all present: False (there are problems)" in o, o[-400:])
W.close()

# ------------------------------------------------------------------ C: sealed copies not on disk, fetch
W = full_world(local=False)
rc, o = W.run("plan")
n_g = len(W.E["pairs"])
check("C1 pairs recorded but sealed copies not on this disk are gaps that name fetch",
      rc == 0 and "gaps: %d" % n_g in o and "run fetch" in o, o[-300:])
rc, o = W.run("fetch")
check("C2 fetch dry run prints one rsync per pair and runs nothing",
      rc == 0 and o.count("eval_results/e2_model/") == n_g and "rsync" in o and "not by pasting" in o)
check("C2b a printed command quotes every argument that is not a plain word",
      A.shown(["gcloud", "a b", "C:\\x\\y", "gs://b/c__d", "--x=1"]) == 'gcloud "a b" "C:\\x\\y" gs://b/c__d --x=1')
calls = []


def fake_run(argv, cwd=None, timeout=None, env=None):
    calls.append(argv)
    src, dst = argv[-2], argv[-1]
    pair = src.rsplit("/", 1)[1]
    lab, key = pair.split("__")
    blob = W.blobs[(lab, key)] if (lab, key) != ("A5_1103", "s1103_d9_p0.006") else b"junk"   # one arrives damaged
    T.write(os.path.join(dst, SEALED, "%s__%s.npz" % (lab, key)), blob, "wb")
    T.write(os.path.join(dst, SEALED, "e2_stdout.txt"), b"x", "wb")
    return 0, ""


real_run, Q.run = Q.run, fake_run
rc, o = W.run("fetch", "--execute")
Q.run = real_run
check("C3 fetch --execute verifies each file against the ledger row; the damaged copy is NOT verified",
      rc == 1 and len(calls) == n_g and o.count("NOT verified") == 1 and "A5_1103:s1103_d9_p0.006: NOT verified" in o
      and "verified on this disk: %d; failed: 1" % (n_g - 1) in o, o[-300:])
rc, o = W.run("build", "--out", out_of(W), "--allow-partial")
check("C4 the damaged copy left by the fetch stops the build (hashes are checked again there)",
      rc == 2 and "PROBLEM: pair A5_1103:s1103_d9_p0.006: the sealed file differs" in o and nothing_written(W))


def broken_run(argv, cwd=None, timeout=None, env=None):
    raise FileNotFoundError(2, "The system cannot find the file specified")


real_run, Q.run = Q.run, broken_run
try:
    rc, o = W.run("fetch", "--execute")
except OSError as e:                                     # the old program: the error escaped as a traceback
    rc, o = -1, "escaped: %r" % (e,)
Q.run = real_run
check("C5 fetch --execute says that gcloud could not be started and stops (rehearsal of 2026-12-13)",
      rc == 3 and "gcloud could not be started" in o and "A5_1103:s1103_d9_p0.006" in o, o[-300:])
wb = os.path.join(os.path.dirname(os.path.abspath(A.__file__)), "winbin")
check("C6 on Windows fetch --execute puts the study's winbin folder (gcloud.exe) on PATH, as the loops do",
      os.name != "nt" or not os.path.isfile(os.path.join(wb, "gcloud.exe"))
      or wb in os.environ.get("PATH", "").split(os.pathsep))
W.close()


# ------------------------------------------------------------------ small worlds: one change, one answer
def case(name, mutate, needle, cmd="plan", rc_want=1, absent=None, count=None, **kw):
    """plan: rc_want and the needle.  build: refused (rc 2) with the needle, and nothing written."""
    W = small_world(**kw)
    mutate(W)
    if cmd == "plan":
        rc, o = W.run("plan")
        ok = rc == rc_want and needle in o
    else:
        rc, o = W.run("build", "--out", out_of(W), "--allow-partial")
        ok = rc == 2 and needle in o and nothing_written(W)
    ok = ok and (absent is None or absent not in o) and (count is None or o.count(count[0]) == count[1])
    check(name, ok, "rc=%s " % rc + o[-900:])
    W.close()


W = small_world()
with Spy() as spy:
    rc, o = W.run("plan")
check("S1 the small world as built: no problem, gaps only", rc == 0 and "PROBLEM" not in o and "gaps: " in o, o[-600:])
check("S2 plan opens no sealed file except the merged lists.json (to hash each record)",
      spy.sealed() and all(os.path.basename(p) == "lists.json" for p, _m in spy.sealed()),
      str([x for x in spy.sealed() if os.path.basename(x[0]) != "lists.json"][:3]))
check("S3 gaps of the small world name what the design still expects",
      "GAP: e3a of A1_1101 (no done task)" in o and "GAP: check (d) pair A3_1102_T4d:s1102_d9_p0.003 (no done row)" in o
      and "GAP: pair A3_1101:s1101_d9_p0.003 (no done row)" in o)
with Spy() as spy:
    rc, o = W.run("build", "--out", out_of(W), "--allow-partial")
txt = [(p, m) for p, m in spy.sealed() if "b" not in m and os.path.basename(p) != "lists.json"]
check("S4 build: every sealed file is only copied and hashed (binary); only lists.json is read as text",
      rc == 0 and not txt and any(os.path.basename(p).startswith("A3_1101__") and m == "rb" for p, m in spy.sealed()),
      "rc=%s %s %s" % (rc, txt[:3], o[-300:]))
W.close()


# ---- D: the files and rows of a pair
def tamper_npz(W):
    T.write(os.path.join(W.ctx.runs, "results", "A3_1101__" + K6, SEALED, "A3_1101__%s.npz" % K6), b"changed", "wb")


case("D1 a sealed file that differs from its row is a problem (even with --allow-partial)", tamper_npz,
     "PROBLEM: pair A3_1101:%s: the sealed file differs" % K6, cmd="build")
case("D2 two done rows for one pair", lambda W: W.gcp_pair("A3_1101", K6, W.lists[2], W.lists[3]),
     "2 e2_model_pair_done rows")
case("D3 a pair evaluated against a lists file that is no recorded merge",
     lambda W: change(W, lambda r: r.update(a0_lists_json_sha256="f" * 64), event="e2_model_pair_done", label="A3_1101"),
     "no recorded A0 merge")
case("D4 weights hash differs from the verified model",
     lambda W: change(W, lambda r: r.update(weights_sha256="0" * 64), event="e2_model_pair_done", label="A3_1101"),
     "pair A3_1101:%s: weights hash differs" % K6)


def marker_path(W, lab="A3_1101", key=K6):
    return os.path.join(W.ctx.runs, "markers", "%s__%s" % (lab, key), "PAIR_DONE.json")


def marker_changed(W):
    M = json.load(open(marker_path(W), encoding="utf-8"))
    M["extra"] = 1
    T.write(marker_path(W), json.dumps(M))


case("D5 PAIR_DONE.json is not the recorded marker", marker_changed, "is not the recorded marker")
case("D5b PAIR_DONE.json is not on disk", lambda W: os.remove(marker_path(W)), "PAIR_DONE.json is not on disk")


def marker_other_weights(W):
    M = json.load(open(marker_path(W), encoding="utf-8"))
    M["weights_sha256"] = "0" * 64
    T.write(marker_path(W), json.dumps(M))
    change(W, lambda r: r.update(marker_sha256=Q.sha256_file(marker_path(W))), event="e2_model_pair_done", label="A3_1101")


case("D5c PAIR_DONE.json and its ledger row differ", marker_other_weights, "PAIR_DONE.json and its ledger row differ")
case("D5d PAIR_DONE.json names another A0 file than the final merge",
     lambda W: W.gcp_pair("A4_1101", K6, W.lists[2], W.lists[3], a0_sha="1" * 64),
     "pair A4_1101:%s: PAIR_DONE.json names another list record or A0 file" % K6)
case("D5e a pair row that names no file of the pair",
     lambda W: change(W, lambda r: r.update(files_sha256={"%s/e2_stdout.txt" % SEALED: "0" * 64}),
                      event="e2_model_pair_done", label="A3_1101"),
     "pair A3_1101:%s: its row names 0 file(s) called" % K6)


def kaggle_other_weights(W):
    W.sessions["t001"]["models"]["A1_1101"]["sha256"] = "0" * 64


case("D5f a Kaggle pair whose session was built with other weights", kaggle_other_weights,
     "pair A1_1101:%s: the Kaggle session's built row does not carry the verified weights" % K3)


def account2_pair(W):
    """A pair evaluated in a session of the second Kaggle account (its built row has its own event name)."""
    W.kaggle_pair("s2t001", "A2_1102", K3, W.lists[2], W.lists[3])
    W.build_rows()


def account2_pair_without_built_row(W):
    account2_pair(W)
    change(W, lambda r: False, event="kaggle_eval_built_account2", session="s2t001")


def account2_pair_other_weights(W):
    W.kaggle_pair("s2t001", "A2_1102", K3, W.lists[2], W.lists[3])
    W.sessions["s2t001"]["models"]["A2_1102"]["sha256"] = "0" * 64


case("D5f2 a pair of a session of the second Kaggle account is tied to that session's built row: no problem",
     account2_pair, "gaps: ", rc_want=0, absent="PROBLEM")
case("D5f3 a pair of a session of the second account whose built row is missing", account2_pair_without_built_row,
     "pair A2_1102:%s: the Kaggle session's built row does not carry the verified weights" % K3)
case("D5f4 a pair of a session of the second account built with other weights", account2_pair_other_weights,
     "pair A2_1102:%s: the Kaggle session's built row does not carry the verified weights" % K3)


def account2_e3a(W):
    """E3a of a fine-tuned model evaluated in a session of the second Kaggle account (allowed from 2026-12-13)."""
    W.task("s2t002", "e3a", "A1_1101")
    W.build_rows()


def account2_e3a_without_built_row(W):
    account2_e3a(W)
    change(W, lambda r: False, event="kaggle_eval_built_account2", session="s2t002")


def account2_e3a_other_weights(W):
    W.task("s2t002", "e3a", "A1_1101")
    W.sessions["s2t002"]["models"]["A1_1101"]["sha256"] = "0" * 64


case("D5f5 an E3a of a session of the second account is tied to that session's built row: no problem",
     account2_e3a, "gaps: ", rc_want=0, absent="PROBLEM")
case("D5f6 an E3a of a session of the second account fills the gap of its label",
     account2_e3a, "gaps: ", rc_want=0, absent="GAP: e3a of A1_1101 (no done task)")
case("D5f7 an E3a of a session of the second account whose built row is missing", account2_e3a_without_built_row,
     "task e3a__A1_1101: the session's built row does not carry the verified weights of A1_1101")
case("D5f8 an E3a of a session of the second account built with other weights", account2_e3a_other_weights,
     "task e3a__A1_1101: the session's built row does not carry the verified weights of A1_1101")
case("D5g a Kaggle pair whose row names another lists file than its session",
     lambda W: change(W, lambda r: r.update(a0_lists_json_sha256=W.lists[0]), event="e2_model_pair_done", label="A1_1101"),
     "pair A1_1101:%s: the Kaggle session's built row names another lists file" % K3)

# ---- T: the *_T4d pairs
T4D = "pair A3_1101_T4d:%s" % K3
case("T1 a *_T4d task whose session has no built row",
     lambda W: change(W, lambda r: False, event="kaggle_eval_built", session="t001"),
     "%s (task e2__A3_1101_T4d__%s): not a recorded *_T4d pair" % (T4D, K3))


def t4d_other_weights(W):
    W.sessions["t001"]["models"]["A3_1101_T4d"]["sha256"] = "0" * 64


case("T2 a *_T4d pair whose session was built with other weights", t4d_other_weights,
     "%s: the session's built row does not carry the verified weights of A3_1101" % T4D)


def t4d_tamper(W):
    r = pick(ledger(W), event="kaggle_eval_task_done", kind="e2")[0]
    T.write(W.p(r["path"] + "/" + list(r["files_sha256"])[0]), b"changed", "wb")


case("T3 a *_T4d sealed file that differs from its row", t4d_tamper, "%s: the sealed file differs" % T4D, cmd="build")


# ---- I: an earlier merge that is no longer on disk (Kaggle rows carry no record written by the machine)
def m1_gone(W):
    shutil.rmtree(os.path.join(W.root, "runs", "e2_a0", "m1"))


def m1_gone_copy_kept(W, data=None):
    src = os.path.join(W.root, "runs", "e2_a0", "m1", SEALED, "lists.json")
    dst = W.p("kaggle/dataset_eval_models/build/v3/e2_lists__%s.dat" % W.lists[0][:16])
    T.write(dst, data if data is not None else A.read_bytes(src), "wb")
    m1_gone(W)


case("I1 Kaggle and *_T4d pairs of an earlier merge that is gone, with no copy of its lists file: a PROBLEM each; "
     "the Google Cloud pair is tied by its own marker (a note)", m1_gone, "NOTE: pair A2_1101:%s: its (earlier)" % K6,
     count=("cannot be compared with the final merge", 2), kaggle_early=True)
case("I2 with the copy of the lists file kept in the Kaggle dataset build, the record is compared from it",
     m1_gone_copy_kept, "was compared with the final merge from the copy of the lists file", rc_want=0,
     absent="PROBLEM", kaggle_early=True)
case("I3 a copy with the right name and other bytes is not accepted",
     lambda W: m1_gone_copy_kept(W, b'{"chunk": 65536, "lists": {}}'), "%s: its (earlier) A0 merge" % T4D,
     count=("cannot be compared with the final merge", 2), kaggle_early=True)
case("I4 an earlier merge whose record of the list differs from the final one, read from the kept copy",
     m1_gone_copy_kept, "%s: the list record of %s in the merge it used differs from the final merge" % (T4D, K3),
     kaggle_early=True, m1_salt={K3: "DIFFERENT"})
case("I5 the same difference, read from the merge folder", lambda W: None,
     "%s: the list record of %s in the merge it used differs from the final merge" % (T4D, K3),
     kaggle_early=True, m1_salt={K3: "DIFFERENT"})


# ---- J: the JSON outputs are tied to the verified weights
def session_weights(session, lab, value="0" * 64):
    def m(W):
        W.sessions[session]["models"][lab]["sha256"] = value
    return m


case("J1 an E1 whose session was built with other weights", session_weights("c001", "A2_1101"),
     "PROBLEM: task e1__A2_1101: the session's built row does not carry the verified weights of A2_1101")
case("J2 an E3a of A0 whose session did not carry the released weights", session_weights("t100", "A0", "1" * 64),
     "PROBLEM: task e3a__A0: the session's built row does not carry the verified weights of A0")
case("J3 a task whose session has no built row",
     lambda W: change(W, lambda r: False, event="kaggle_eval_built", session="c200"),
     "PROBLEM: task e3b__A0: the session's built row does not carry the verified weights of A0")
case("J4 an E1 part whose session was built with other weights", session_weights("c9p2", "A3_1101"),
     "PROBLEM: task e1__A3_1101__p2: the session's built row does not carry the verified weights of A3_1101")
case("J5 a merged E1 whose row carries other weights",
     lambda W: change(W, lambda r: r.update(weights_sha256="0" * 64), event="e1_parts_merged"),
     "PROBLEM: E1 of A3_1101: its e1_parts_merged row does not carry the verified weights")
case("J6 a merged E1 that names a part with no done task",
     lambda W: change(W, lambda r: r.update(parts=r["parts"] + ["e1__A3_1101__p7"]), event="e1_parts_merged"),
     "PROBLEM: E1 of A3_1101: part e1__A3_1101__p7 of its merge is not a done part task of this label")
case("J7 a merged E1 that names no part", lambda W: change(W, lambda r: r.update(parts=[]), event="e1_parts_merged"),
     "PROBLEM: E1 of A3_1101: its e1_parts_merged row names no part")


def merge_prov(W):
    return W.p("runs/kaggle_eval/e1_merged/A3_1101/MERGE_PROVENANCE.json")


case("J8 MERGE_PROVENANCE.json is not the recorded one", lambda W: T.write(merge_prov(W), json.dumps({"x": 1})),
     "E1 of A3_1101: MERGE_PROVENANCE.json is not the recorded one")
case("J9 MERGE_PROVENANCE.json is not on disk", lambda W: os.remove(merge_prov(W)),
     "E1 of A3_1101: MERGE_PROVENANCE.json is not on disk")


def merge_prov_other_output(W):
    T.write(merge_prov(W), json.dumps({"output_sha256": "0" * 64, "weights_sha256": W.M()["A3_1101"]["weights_sha256"]}))
    change(W, lambda r: r.update(provenance_sha256=Q.sha256_file(merge_prov(W))), event="e1_parts_merged")


case("J10 MERGE_PROVENANCE.json names another output than the row", merge_prov_other_output,
     "E1 of A3_1101: MERGE_PROVENANCE.json and its ledger row differ")
case("J11 two merges of one label with different files", lambda W: W.e1_merged("A3_1101", ("p1", "p2")),
     "E1 of A3_1101: 2 e1_parts_merged rows that differ")
case("J12 a merge row that names no output file",
     lambda W: change(W, lambda r: r.update(files_sha256={}), event="e1_parts_merged"),
     "E1 of A3_1101: its e1_parts_merged row names 0 file(s) or another task")
case("J13 a merged file that differs from its row",
     lambda W: T.write(W.p("runs/kaggle_eval/e1_merged/A3_1101/%s/e1__A3_1101/e1_A3_1101.json" % SEALED), b"other", "wb"),
     "PROBLEM: E1 of A3_1101: the merged file differs from its ledger row", cmd="build")
case("J14 a full E1 and a merge of parts for the same label", lambda W: W.task("c777", "e1", "A3_1101"),
     "a full run and a merge of parts")


def json_changed(W):
    r = pick(ledger(W), task="e3b__A0")[0]
    relf = [k for k in r["files_sha256"] if k.endswith("shift_A0.json")][0]
    T.write(W.p(r["path"] + "/" + relf), b"other", "wb")


case("J15 a result JSON that differs from its row", json_changed, "shift of A0: the file differs", cmd="build")
case("J16 two done rows of one task with different files", lambda W: W.task("c002", "e1", "A2_1101"),
     "task e1__A2_1101: 2 done rows that differ")


def same_row_twice(W):
    rows = ledger(W)
    rewrite(W, rows + pick(rows, task="e1__A2_1101"))


case("J17 the same done row written twice is one result", same_row_twice, "e1: 2 of 43 expected labels", rc_want=0,
     absent="PROBLEM")
case("J18 a task row that names no output file", lambda W: W.task("c300", "e3a", "A1_1101", names=["other_%s.json"]),
     "task e3a__A1_1101: its row names 0 file(s) called e3a_A1_1101.json")


# ---- K: what a task's name says
def part_without_field(W):
    change(W, lambda r: False, event="e1_parts_merged")
    change(W, lambda r: [r.pop("part"), r.pop("collections")] and None, task="e1__A3_1101__p1")


case("K1 a task named as a part is a part even without the row's `part` field: it never stands for the full E1",
     part_without_field, "NOTE: E1 of A3_1101: parts p1,p2 are done but not merged", rc_want=0, absent="PROBLEM",
     count=("GAP: e1 of A3_1101 (no done task)", 1))
case("K2 a task whose name is not <kind>__<label>",
     lambda W: change(W, lambda r: r.update(task="e1__A2_1101__x"), task="e1__A2_1101"),
     "PROBLEM: task e1__A2_1101__x: its name is not e1__A2_1101")
case("K3 a task with the full name that is marked as a part",
     lambda W: change(W, lambda r: r.update(part="p1"), task="e1__A2_1101"),
     "PROBLEM: task e1__A2_1101: its name is not e1__A2_1101, the kind and label of its row (or it is marked as a part)")


# ---- L: results of labels that are no verified model
def unverified_model(W):
    W.gcp_pair("A5_1106", "s1106_d9_p0.006", W.lists[2], W.lists[3])
    W.task("c400", "e1", "A5_1106")
    rows = [r for r in Q.read_jsonl(W.ctx.train_ledger) if r.get("job") != "train-a5-s1106-f5-ws2s"]
    T.write(W.ctx.train_ledger, "".join(json.dumps(r) + "\n" for r in rows))
    W.models = None


case("L1 a pair of a model of the design that is not a verified model is a PROBLEM, never dropped", unverified_model,
     "PROBLEM: pair A5_1106:s1106_d9_p0.006 (e2m-b001): a result is recorded for A5_1106, a model of the design that "
     "is not a verified model", count=("GAP: model A5_1106 (no verified training run", 1))
case("L2 and so is a task of that model", unverified_model,
     "PROBLEM: task e1__A5_1106: a result is recorded for A5_1106, a model of the design that is not a verified model")


def pilot_rows(W):
    W.sessions["c500"] = {"models": {"A3_1100": {"file": "x", "sha256": "5" * 64}}, "lists": None, "written": None}
    W.row(event="kaggle_eval_task_done", task="e1__A3_1100", kind="e1", label="A3_1100", key=None, session="c500",
          files_sha256={"%s/e1__A3_1100/e1_A3_1100.json" % SEALED: "6" * 64}, path="runs/kaggle_eval/c500")


case("L3 a task of a label outside the design is ignored and named", pilot_rows,
     "IGNORED: task e1__A3_1100: not a model of the study", rc_want=0, absent="PROBLEM")


# ---- M: recorded outputs beyond the design's list
def extra_pair_not_here(W):
    W.gcp_pair("A1_1101", "s1101_d11_p0.003", W.lists[2], W.lists[3], local=False)


case("M1 a recorded pair beyond the design's list whose file is not on this disk is a gap (not dropped in silence)",
     extra_pair_not_here, "GAP: pair A1_1101:s1101_d11_p0.003, recorded beyond the design's list (sealed file missing "
     "on this disk: run fetch)", rc_want=0, absent="PROBLEM")


def extra_json_not_here(W):
    W.task("t100", "e3a", "A3L2SP_1101")
    r = pick(ledger(W), task="e3a__A3L2SP_1101")[0]
    os.remove(W.p(r["path"] + "/" + list(r["files_sha256"])[0]))


case("M2 a recorded JSON output beyond the design's list whose file is not on this disk is a gap",
     extra_json_not_here, "GAP: e3a of A3L2SP_1101, recorded beyond the design's list (file missing on this disk)",
     rc_want=0, absent="PROBLEM")


def e1_file_gone(W):
    r = pick(ledger(W), task="e1__A2_1101")[0]
    os.remove(W.p(r["path"] + "/" + list(r["files_sha256"])[0]))


case("M3 an expected JSON output whose file is not on this disk is a gap", e1_file_gone,
     "GAP: e1 of A2_1101 (file missing on this disk)", rc_want=0, absent="PROBLEM")
case("M4 a wiseft.json that is not on this disk is a gap",
     lambda W: os.remove(W.p("runs/wiseft/s1103/%s/wiseft.json" % SEALED)), "GAP: wiseft.json of WISE_1103", rc_want=0,
     absent="PROBLEM")


# ---- W: the WiSE-FT records
def wise_marker(W, s=1102):
    return W.p("runs/wiseft/s%d/WISEFT_DONE.json" % s)


def wise_other_row(W):
    r = dict(pick(ledger(W), event="wiseft_model", label="WISE_1101")[0], sha256="7" * 64)
    W.row(**r)


def wise_marker_empty(W):
    T.write(wise_marker(W), json.dumps({"files_sha256": {}}))
    change(W, lambda r: r.update(marker_sha256=Q.sha256_file(wise_marker(W))), event="wiseft_model", label="WISE_1102")


case("W1 wiseft.json differs from WISEFT_DONE.json",
     lambda W: T.write(W.p("runs/wiseft/s1102/%s/wiseft.json" % SEALED), b"other", "wb"),
     "WISE_1102: wiseft.json differs", cmd="build")
case("W2 two wiseft_model rows with different weights", wise_other_row, "WISE_1101: 2 wiseft_model rows with different weights")
case("W3 WISEFT_DONE.json is not on disk", lambda W: os.remove(wise_marker(W)), "WISE_1102: WISEFT_DONE.json is not on disk")
case("W4 WISEFT_DONE.json is not the recorded marker", lambda W: T.write(wise_marker(W), json.dumps({"x": 1})),
     "WISE_1102: WISEFT_DONE.json is not the recorded marker")
case("W5 WISEFT_DONE.json does not name wiseft.json", wise_marker_empty, "WISE_1102: WISEFT_DONE.json does not name wiseft.json")

# ---- the A0 merge
case("X1 an A0 file of the final merge that differs from PROVENANCE.json",
     lambda W: T.write(os.path.join(W.root, "runs", "e2_a0", "m2", SEALED, "A0__%s.npz" % K6), b"other", "wb"),
     "PROBLEM: A0 merge", cmd="build")

W = World()
W.gcp_pair("A3_1101", K6, "a" * 64, {K6: "b" * 64})
rc, o = W.run("plan")
check("X2 a pair and no A0 merge at all", rc == 1 and "pair A3_1101:%s: no A0 merge to compare with" % K6 in o, o[-400:])
W.close()

W = World()
keys = sorted(W.reg)
l1, r1 = W.merge("m1", keys)
l2, r2 = W.merge("m2", [k for k in keys if k != K6], require_all=True)     # the final merge lacks one list
W.gcp_pair("A3_1101", K6, l1, r1)
rc, o = W.run("plan")
check("X3 a pair on a list that the final merge does not hold",
      rc == 1 and "pair A3_1101:%s: list %s is not in the final A0 merge" % (K6, K6) in o and
      "GAP: A0 list %s (not in the final merge)" % K6 in o, o[-500:])
W.close()

# ------------------------------------------------------------------ E: earlier merges
W = World()
keys = sorted(W.reg)
half = [k for k in keys if W.reg[k][0] == 1101]
k0 = K6
l1, r1 = W.merge("m1", half, salt={k0: "DIFFERENT"})          # the earlier merge had ANOTHER record for k0
l2, r2 = W.merge("m2", keys, require_all=True)
W.gcp_pair("A3_1101", k0, l1, r2)                             # row and marker claim the final record
rc, o = W.run("plan")
check("E1 an earlier merge whose record differs from the final one is caught from the files themselves",
      rc == 1 and "the list record of %s in the merge it used differs" % k0 in o, o[-500:])
W.close()

W = World()
keys = sorted(W.reg)
half = [k for k in keys if W.reg[k][0] == 1101]
l1, r1 = W.merge("m1", half, a0_other={k0: b"another A0 file"})
l2, r2 = W.merge("m2", keys, require_all=True)
W.gcp_pair("A3_1101", k0, l1, r2)
rc, o = W.run("plan")
check("E2 an earlier merge whose A0 file differs from the final one is caught",
      rc == 1 and "the A0 file of %s in the merge it used differs" % k0 in o, o[-500:])
W.close()

W = World()
keys = sorted(W.reg)
half = [k for k in keys if W.reg[k][0] == 1101]
l1, r1 = W.merge("m1", half)
l2, r2 = W.merge("m2", keys, require_all=True)
W.gcp_pair("A3_1101", k0, l1, r1)
shutil.rmtree(os.path.join(W.root, "runs", "e2_a0", "m1"))
rc, o = W.run("plan")
check("E3 a Google Cloud pair of an earlier merge no longer on disk: a note, tied by the marker the machine wrote",
      rc == 0 and "no longer on disk" in o and "PAIR_DONE.json" in o and "PROBLEM" not in o, o[-500:])
W.gcp_pair("A2_1101", k0, l1, r1, record="1" * 64)
rc, o = W.run("plan")
check("E4 a recorded list_record_sha256 that differs from the final merge", rc == 1 and
      "pair A2_1101:%s: list_record_sha256 differs" % k0 in o)
W.close()

# ------------------------------------------------------------------ F: other rows
W = World()
keys = sorted(W.reg)
l2, r2 = W.merge("m2", keys)                                  # no --require-all
W.gcp_pair("A0SMOKE", k0, l2, r2)
W.task("c001", "e1", "A2_1101", part="p1")
rc, o = W.run("plan")
check("F1 the smoke pair is ignored, never copied", rc == 0 and "IGNORED: pair A0SMOKE" in o)
check("F2 E1 parts without a merge: a note and a gap", "parts p1 are done but not merged" in o and "GAP: e1 of A2_1101" in o)
check("F3 a final merge made without --require-all is a gap", "not made with --require-all" in o)
W.close()

W = World()
rc, o = W.run("plan")
check("G1 no A0 merge yet: plan still answers", rc == 0 and "A0 merge: none" in o)
rc, o = W.run("build", "--out", out_of(W), "--allow-partial")
check("G2 no A0 merge: build refuses", rc == 2 and "no A0 merge" in o and nothing_written(W))
W.close()

# ------------------------------------------------------------------ H: the options and the order of writing of build
W = small_world()
LONG = "a source text that is long enough to be a citation"
for name, argv, needle in (
        ("H1 --prefix-share without its source", ["--prefix-share", "0.3"], "go together"),
        ("H2 a source without --prefix-share", ["--prefix-share-source", LONG], "go together"),
        ("H3 --prefix-share that is not a number", ["--prefix-share", "abc", "--prefix-share-source", LONG], "not a plain number"),
        ("H4 --prefix-share above the registered range", ["--prefix-share", "5", "--prefix-share-source", LONG], "not a plain number"),
        ("H5 --prefix-share below the registered range", ["--prefix-share", "0.05", "--prefix-share-source", LONG], "not a plain number"),
        ("H6 --prefix-share written with an exponent", ["--prefix-share", "3e-1", "--prefix-share-source", LONG], "not a plain number"),
        ("H7 the source given twice", ["--prefix-share", "0.3", "--prefix-share-source", LONG,
                                       "--prefix-share-source-file", "x.txt"], "only one of the two"),
        ("H8 a source file that is not on disk", ["--prefix-share", "0.3", "--prefix-share-source-file", "no_such.txt"],
         "is not on disk"),
        ("H9 a source too short to be a citation", ["--prefix-share", "0.3", "--prefix-share-source", "test"], "too short")):
    rc, o = W.run("build", "--out", out_of(W), "--allow-partial", *argv)
    check(name + ": refused before anything is read or written", rc == 2 and needle in o and "A0 merge:" not in o
          and nothing_written(W), o[-300:])
os.makedirs(out_of(W) + ".partial")
rc, o = W.run("build", "--out", out_of(W), "--allow-partial")
check("H10 a folder left by an assembly that was stopped half-way is never reused or removed",
      rc == 2 and "stopped half-way" in o and os.path.isdir(out_of(W) + ".partial") and not os.path.exists(out_of(W)))
os.rmdir(out_of(W) + ".partial")
os.rename(W.p("orchestrator/F_CHOSEN.json"), W.p("orchestrator/F_CHOSEN.json.away"))
rc, o = W.run("build", "--out", out_of(W), "--allow-partial")
check("H11 F_CHOSEN.json missing: refused before anything is written", rc == 2 and "orchestrator/F_CHOSEN.json is not on disk" in o
      and nothing_written(W))
os.rename(W.p("orchestrator/F_CHOSEN.json.away"), W.p("orchestrator/F_CHOSEN.json"))
real_copy = shutil.copyfile


def damaged_copy(src, dst, *a, **kw):
    real_copy(src, dst, *a, **kw)
    if os.path.basename(dst).startswith("A3_1101__"):
        T.write(dst, b"damaged on the way", "wb")


A.shutil.copyfile = damaged_copy
rc, o = W.run("build", "--out", out_of(W), "--allow-partial", "--prefix-share", "0.3", "--prefix-share-source", LONG)
A.shutil.copyfile = real_copy
check("H12 a copy that does not have the recorded hash: refused, and nothing is left behind",
      rc == 2 and "the copy of A3_1101__%s.npz does not have the recorded hash" % K6 in o and nothing_written(W), o[-300:])


def copy_while_ledger_grows(src, dst, *a, **kw):
    real_copy(src, dst, *a, **kw)
    if os.path.basename(dst) == "lists.json":
        W.row(event="kaggle_eval_collected", session="c999", ok=[], not_ok=[])


A.shutil.copyfile = copy_while_ledger_grows
rc, o = W.run("build", "--out", out_of(W), "--allow-partial")
A.shutil.copyfile = real_copy
check("H13 a ledger that changes while the files are copied: refused, and nothing is left behind",
      rc == 2 and "a ledger changed while the files were being copied" in o and nothing_written(W), o[-300:])
rc, o = W.run("build", "--out", out_of(W), "--allow-partial", "--install")
check("H14 a partial assembly without the registered tests' inputs cannot be installed",
      rc == 2 and "--install needs every input" in o and nothing_written(W))
rc, o = W.run("build", "--out", out_of(W), "--allow-partial")
I = json.load(open(os.path.join(out_of(W), "inputs.json"), encoding="utf-8"))
check("H15 after the refusals the same world still assembles (partial): gaps listed in inputs.json, share among them",
      rc == 0 and I["complete"] is False and A.SHARE_GAP in I["gaps"] and "prefix_share_pct" not in I and
      I["confirmatory_ready"] is False and not os.path.exists(out_of(W) + ".partial"), o[-300:])
W.close()

W = small_world()
real_models = Q.models


def models_while_ledger_grows(ctx):
    W.row(event="kaggle_eval_collected", session="c998", ok=[], not_ok=[])       # another program writes meanwhile
    return real_models(ctx)


Q.models = models_while_ledger_grows
rc, o = W.run("plan")
Q.models = real_models
check("H16 a ledger that changes while it is being read is a PROBLEM (run again), never a silent mix of two states",
      rc == 1 and "PROBLEM: a ledger changed while it was being read" in o, o[-300:])
rc, o = W.run("plan")
check("H17 and the next plan, with nothing writing, has no problem", rc == 0 and "PROBLEM" not in o, o[-300:])
W.close()

if FAILS:
    print("FAILED (%d): %s" % (len(FAILS), FAILS))
    sys.exit(1)
print("ALL OK")
