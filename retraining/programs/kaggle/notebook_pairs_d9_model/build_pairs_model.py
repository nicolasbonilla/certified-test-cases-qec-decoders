# -*- coding: utf-8 -*-
"""
build_pairs_model.py -- builds a PRIVATE Kaggle notebook that runs the audit's exhaustive pair program at d = 9
(release/src_pairs_d9, registration Section 6.3, E3c) on ONE fine-tuned model.  It never pushes.

The entry file is the audit's own entry file (kaggle/notebook_pairs_d9_timing or .../notebook_pairs_d9_run4), changed
by the exact-text replacements listed in REPLACEMENTS below and by nothing else:
  * the notebook's name and mode;
  * the weight file: the model's file from the models dataset, accepted only with the SHA-256 recorded when the
    model was verified;
  * in the session's own copy of the code, the one constant pq_core.WEIGHTS_SHA256 (A0's file hash) is replaced by
    the model's file hash -- the registered change ("unchanged except that the weight hash it pins is the evaluated
    model's file hash"); the SHA-256 of pq_core.py before and after is written to STATUS.json;
  * the eval shim (eval_shim/sitecustomize.py, deviation note of 2026-12-06) is put on PYTHONPATH of the driver and
    of every process it starts, because the study's weight files carry no model_id;
  * (dual mode) the session's time limits: 630 min for the driver and 650 min for the entry file, instead of 505 and
    525, so that the 568 blocks fit in two sessions (--driver-min N: a shorter session, entry file N + 20 min);
  * a marker file with the model's label and file hash is written into the output folder, and the session does not
    start if a state of an earlier notebook found under /kaggle/input does not carry the marker of the same model
    (the audit's state files do not say which weight file they belong to); a notebook built with an earlier
    notebook or state does not start when it finds none;
  * at the end the output folder is also written as one file, pairs_state.tar.gz, so that the state can be moved to
    the other account in one piece; a state that arrives as that file is unpacked outside the output folder.

--account 2 builds the notebook for the second Kaggle account (deviation note of 2026-12-12): its own private copies
of the models dataset and of the code dataset, same names.  --prior-dataset NAME attaches a private dataset of the
same account that holds the output folder of an earlier notebook (a state moved from the other account).

  python -B build_pairs_model.py --label A3_1101 --mode timing --name ideaa-pairs-d9-a3s1101-timing
  python -B build_pairs_model.py --label A3_1101 --mode dual --name ideaa-pairs-d9-a3s1101-run1 \
         --prior ideaa-pairs-d9-a3s1101-timing
  python -B build_pairs_model.py --label A2_1101 --mode dual --name ideaa-pairs-d9-a2s1101-run2 --account 1 \
         --prior-dataset ideaa-pairs-d9-a2s1101-state1 --driver-min 430
Output: build/<name>/{ideaA_pairs_d9.py, kernel-metadata.json, BUILD.json}.
"""
from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TEMPLATES = {"timing": os.path.join(ROOT, "kaggle", "notebook_pairs_d9_timing"),
             "dual": os.path.join(ROOT, "kaggle", "notebook_pairs_d9_run4")}
TEMPLATE_NAMES = {"timing": "ideaa-pairs-d9-timing", "dual": "ideaa-pairs-d9-run4"}
SHIM = os.path.join(ROOT, "eval_shim", "sitecustomize.py")
PQ_CORE = os.path.join(ROOT, "release", "src_pairs_d9", "pq_core.py")
A0_NAME = "ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors"
LEDGER = os.path.join(ROOT, "orchestrator", "ledger.jsonl")

HELPERS = r'''

# ---- added for a fine-tuned model (build_pairs_model.py); nothing below this line is in the audit's entry file ----
import base64 as _b64
import hashlib as _hl

MODEL_LABEL = __LABEL__
MODEL_SHA256 = __MODEL_SHA__
A0_PIN_LINE = 'WEIGHTS_SHA256 = "__A0_SHA__"'
MODEL_PIN_LINE = 'WEIGHTS_SHA256 = "%s"' % MODEL_SHA256
SHIM_SHA256 = __SHIM_SHA__
SHIM_B64 = __SHIM_B64__
SHIM_DIR = os.path.join(KAGGLE_WORKING, "ideaA_shim")
MARKER_NAME = "MODEL_OF_THIS_RUN.json"
EXPECT_PRIOR = __EXPECT_PRIOR__               # True: built with an earlier notebook or state, which must be found
STATE_ARCHIVE = "pairs_state.tar.gz"
UNPACK_DIR = "/tmp/ideaA_prior_states"


def _sha256_file(path):
    h = _hl.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def prepare_model(weights_path, state):
    """The weight file must be the verified one; the pin of the session's copy of pq_core.py is replaced by its
    hash (the registered change); the eval shim is written.  Returns None, or the reason for not starting."""
    got = _sha256_file(weights_path)
    state["model"] = {"label": MODEL_LABEL, "weights_sha256_expected": MODEL_SHA256, "weights_sha256_found": got}
    if got != MODEL_SHA256:
        return "the weight file of %s does not have the SHA-256 recorded when the model was verified" % MODEL_LABEL
    core = os.path.join(CODE_DIR, "src", "pq_core.py")
    with open(core, "r", encoding="utf-8", newline="") as f:
        text = f.read()
    before = _sha256_file(core)
    if text.count(A0_PIN_LINE) != 1:
        return "pq_core.py does not hold the pin of the released model exactly once"
    with open(core, "w", encoding="utf-8", newline="") as f:
        f.write(text.replace(A0_PIN_LINE, MODEL_PIN_LINE))
    state["model"].update({"pq_core_sha256_before": before, "pq_core_sha256_after": _sha256_file(core),
                           "pin_line_before": A0_PIN_LINE, "pin_line_after": MODEL_PIN_LINE})
    shim = _b64.b64decode(SHIM_B64)
    if _hl.sha256(shim).hexdigest() != SHIM_SHA256:
        return "the embedded eval shim differs from its recorded SHA-256"
    os.makedirs(SHIM_DIR, exist_ok=True)
    with open(os.path.join(SHIM_DIR, "sitecustomize.py"), "wb") as f:
        f.write(shim)
    state["model"]["eval_shim_sha256"] = SHIM_SHA256
    os.makedirs(OUT_DIR, exist_ok=True)
    write_text(os.path.join(OUT_DIR, MARKER_NAME), json.dumps(
        {"label": MODEL_LABEL, "weights_sha256": MODEL_SHA256, "notebook": NOTEBOOK}, sort_keys=True) + "\n")
    say("model %s: weight file as verified; pin of pq_core.py replaced (%s -> %s); eval shim written"
        % (MODEL_LABEL, before[:12], state["model"]["pq_core_sha256_after"][:12]))
    return None


def _is_state(folder):
    return (os.path.isfile(os.path.join(folder, "pq_state.json")) and os.path.isfile(os.path.join(folder, "pq_ledger.json"))
            and os.path.isdir(os.path.join(folder, "blocks")))


def unpacked_priors():
    """States that arrive packed (a state moved from the other account, when Kaggle keeps the file as it is): every
    pairs_state.tar.gz under /kaggle/input is unpacked outside the output folder.  Used only when no state was found
    as folders."""
    out, n = [], 0
    for folder, _d, files in walk(KAGGLE_INPUT, max_depth=7):
        if STATE_ARCHIVE not in files:
            continue
        target = os.path.join(UNPACK_DIR, "%d" % n)
        n += 1
        os.makedirs(target, exist_ok=True)
        with tarfile.open(os.path.join(folder, STATE_ARCHIVE), "r:gz") as tar:
            for m in tar.getmembers():
                parts = m.name.split("/")
                if not (m.isdir() or m.isfile()) or m.name.startswith("/") or ".." in parts or "" in parts:
                    raise RuntimeError("unexpected member in %s: %r" % (STATE_ARCHIVE, m.name))
            tar.extractall(target)
        for sub, _d2, _f2 in walk(target, max_depth=4):
            if _is_state(sub):
                out.append(sub)
    return out


def pack_state():
    """The output folder as one file, so that the state can be moved to the other account in one piece."""
    if os.path.isdir(OUT_DIR):
        tmp = os.path.join(KAGGLE_WORKING, STATE_ARCHIVE + ".tmp")
        with tarfile.open(tmp, "w:gz") as tar:
            tar.add(OUT_DIR, arcname="pairs_out")
        os.replace(tmp, os.path.join(KAGGLE_WORKING, STATE_ARCHIVE))


def check_priors(priors, state):
    """Every state of an earlier notebook must carry the marker of this model, in its folder or in the one above
    (the driver's own sub-folders).  Returns None, or the reason for not starting."""
    seen = []
    state["priors_checked"] = seen
    if EXPECT_PRIOR and not priors:
        return "this notebook continues an earlier one, and no state was found under /kaggle/input"
    for p in priors:
        found = None
        for d in (p, os.path.dirname(p)):
            m = os.path.join(d, MARKER_NAME)
            if os.path.isfile(m):
                try:
                    with open(m, "r", encoding="utf-8") as f:
                        found = json.load(f)
                except Exception:
                    found = {"unreadable": True}
                break
        seen.append({"prior": p, "marker": found})
        if not isinstance(found, dict) or found.get("weights_sha256") != MODEL_SHA256:
            return "a state of an earlier notebook does not carry the marker of model %s: %s" % (MODEL_LABEL, p)
    say("earlier states: %d, each with the marker of model %s" % (len(seen), MODEL_LABEL))
    return None
'''


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def replace_once(text, old, new, what):
    if text.count(old) != 1:
        sys.exit("STOPPED: the template does not hold exactly once: %s" % what)
    return text.replace(old, new)


def model_file(label):
    """the newest local copy of the model's weight file whose SHA-256 stands in a 'verified' row of the ledger."""
    rows = [ln for ln in io.open(LEDGER, encoding="utf-8") if '"verified"' in ln]
    for p in sorted(glob.glob(os.path.join(ROOT, "kaggle", "dataset_eval_models", "build", "v*",
                                           "%s__ema_fp16.safetensors" % label)),
                    key=lambda q: int(re.search(r"v(\d+)", q.replace("\\", "/").split("/")[-2]).group(1)),
                    reverse=True):
        h = sha(p)
        if any(h in ln for ln in rows):
            return p, h
    sys.exit("STOPPED: no local weight file of %s with a SHA-256 that a verified row of the ledger holds" % label)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--mode", choices=("timing", "dual"), required=True)
    ap.add_argument("--name", required=True, help="the notebook's name (lower case, digits, hyphens)")
    ap.add_argument("--prior", action="append", default=[], help="name of an earlier notebook of this model")
    ap.add_argument("--prior-dataset", action="append", default=[],
                    help="name of a private dataset of the same account with the output folder of an earlier notebook")
    ap.add_argument("--account", type=int, choices=(1, 2), default=1)
    ap.add_argument("--driver-min", type=int, default=630, help="dual: minutes of the driver (entry file: 20 more)")
    a = ap.parse_args(argv)
    if a.mode != "dual" and a.driver_min != 630:
        sys.exit("STOPPED: --driver-min is for --mode dual")
    if not 60 <= a.driver_min <= 630:
        sys.exit("STOPPED: --driver-min must be 60..630")
    for n in a.prior + a.prior_dataset:
        if not re.fullmatch(r"[a-z0-9-]{8,50}", n):
            sys.exit("STOPPED: names of earlier notebooks and datasets are 8-50 characters of a-z, 0-9 and '-'")
    if not re.fullmatch(r"[a-z0-9-]{8,50}", a.name):
        sys.exit("STOPPED: --name must be 8-50 characters of a-z, 0-9 and '-'")
    tdir = TEMPLATES[a.mode]
    text = io.open(os.path.join(tdir, "ideaA_pairs_d9.py"), encoding="utf-8", newline="").read()
    template_sha = sha(os.path.join(tdir, "ideaA_pairs_d9.py"))
    wpath, wsha = model_file(a.label)
    a0_pin = re.search(r'^WEIGHTS_SHA256 = "([0-9a-f]{64})"', io.open(PQ_CORE, encoding="utf-8").read(), re.M).group(1)
    shim = open(SHIM, "rb").read()
    helpers = (HELPERS.replace("__LABEL__", json.dumps(a.label)).replace("__MODEL_SHA__", json.dumps(wsha))
               .replace("__A0_SHA__", a0_pin)
               .replace("__EXPECT_PRIOR__", repr(bool(a.prior or a.prior_dataset))).replace("__SHIM_SHA__", json.dumps(hashlib.sha256(shim).hexdigest()))
               .replace("__SHIM_B64__", json.dumps(base64.b64encode(shim).decode("ascii"))))
    weights_name = os.path.basename(wpath)
    REPLACEMENTS = [
        ('NOTEBOOK = "%s"' % TEMPLATE_NAMES[a.mode], 'NOTEBOOK = "%s"' % a.name, "the notebook's name"),
        ('FAST_NAME = "%s"' % A0_NAME, 'FAST_NAME = "%s"' % weights_name, "the weight file's name"),
        ("LOG = []\n", "LOG = []\n" + helpers.replace("\n", "\n"), "the place of the added helpers"),
        ('        say("weight file (read in place, never copied): %s" % (weights[0],))\n',
         '        say("weight file (read in place, never copied): %s" % (weights[0],))\n'
         '        why = prepare_model(weights[0], state)\n'
         '        if why:\n'
         '            state.update(status="NOT STARTED: " + why)\n'
         '            return state\n', "the call of prepare_model"),
        ('        env.pop("IDEA_A_SETUP_PART", None)\n',
         '        env.pop("IDEA_A_SETUP_PART", None)\n'
         '        env["PYTHONPATH"] = SHIM_DIR                    # the eval shim, for the driver and all it starts\n',
         "the shim on PYTHONPATH"),
        ('        say("states of earlier notebooks found: %s" % (priors or "none",))\n',
         '        say("states of earlier notebooks found: %s" % (priors or "none",))\n'
         '        if not priors:\n'
         '            priors = unpacked_priors()\n'
         '            say("states unpacked from %s: %s" % (STATE_ARCHIVE, priors or "none"))\n'
         '        why = check_priors(priors, state)\n'
         '        if why:\n'
         '            state.update(status="NOT STARTED: " + why)\n'
         '            return state\n', "the check of the earlier states"),
        ('            tar.add(SMALL_DIR, arcname="pairs_small")\n',
         '            tar.add(SMALL_DIR, arcname="pairs_small")\n'
         '        pack_state()\n', "the state as one file"),
    ]
    if a.mode == "dual":
        REPLACEMENTS += [
            ('SESSION_CAP_MIN = 19.0 if MODE == "timing" else 525.0',
             'SESSION_CAP_MIN = 19.0 if MODE == "timing" else %.1f' % (a.driver_min + 20.0,),
             "the cap of the entry file"),
            ('DRIVER_DEADLINE_MIN = 16.5 if MODE == "timing" else 505.0',
             'DRIVER_DEADLINE_MIN = 16.5 if MODE == "timing" else %.1f' % (float(a.driver_min),),
             "the deadline of the driver"),
        ]
    nl = "\r\n" if "\r\n" in text else "\n"
    for old, new, what in REPLACEMENTS:
        text = replace_once(text, old.replace("\n", nl), new.replace("\n", nl), what)
    compile(text, "ideaA_pairs_d9.py", "exec")
    meta = json.load(io.open(os.path.join(tdir, "kernel-metadata.json"), encoding="utf-8"))
    owner = meta["id"].split("/")[0]
    code_ds = next(d for d in meta["dataset_sources"] if d.endswith("/ideaa-pairs-d9-code"))
    models_meta = json.load(io.open(os.path.join(os.path.dirname(wpath), "dataset-metadata.json"), encoding="utf-8"))
    models_ds = models_meta["id"]
    if a.account == 2:
        # the second account: its name is asked from the Kaggle CLI, is never printed, and is written only to the
        # kernel-metadata.json of this private build folder; its copies of the two datasets have the same names
        sys.path.insert(0, os.path.join(ROOT, "orchestrator", "tools"))
        import account2 as A2                                                            # noqa: E402
        acc = A2.Account(A2.default_token_file())
        _ver, files = A2.models_copy(A2.P.EVAL_LEDGER, A2.WORK)
        if (files or {}).get(weights_name) != wsha:
            sys.exit("STOPPED: the second account's verified copy of the models dataset does not hold %s with the "
                     "SHA-256 recorded when the model was verified" % weights_name)
        owner = acc.name
        models_ds = "%s/%s" % (owner, models_ds.split("/", 1)[1])
        code_ds = "%s/%s" % (owner, code_ds.split("/", 1)[1])
    meta.update({"id": "%s/%s" % (owner, a.name), "title": a.name.replace("-", " "),
                 "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
                 "dataset_sources": [models_ds, code_ds] + ["%s/%s" % (owner, d) for d in a.prior_dataset],
                 "kernel_sources": ["%s/%s" % (owner, p) for p in a.prior]})
    out = os.path.join(HERE, "build", a.name)
    if os.path.exists(out):
        sys.exit("STOPPED: %s exists (a new folder for every notebook)" % os.path.relpath(out, ROOT))
    os.makedirs(out)
    io.open(os.path.join(out, "ideaA_pairs_d9.py"), "w", encoding="utf-8", newline="").write(text)
    io.open(os.path.join(out, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n").write(
        json.dumps(meta, indent=2) + "\n")
    build = {"label": a.label, "mode": a.mode, "name": a.name, "prior": a.prior, "weights_file": weights_name,
             "account": {1: "first", 2: "second"}[a.account], "prior_dataset": a.prior_dataset,
             "driver_min": a.driver_min if a.mode == "dual" else None,
             "weights_sha256": wsha, "models_dataset_folder": os.path.relpath(os.path.dirname(wpath), ROOT).replace("\\", "/"),
             "template": os.path.relpath(tdir, ROOT).replace("\\", "/") + "/ideaA_pairs_d9.py",
             "template_sha256": template_sha, "entry_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
             "a0_pin_replaced": a0_pin, "eval_shim_sha256": hashlib.sha256(shim).hexdigest(),
             "pq_core_sha256_registered_copy": sha(PQ_CORE),
             "replacements": [w for _o, _n, w in REPLACEMENTS], "builder_sha256": sha(os.path.abspath(__file__))}
    io.open(os.path.join(out, "BUILD.json"), "w", encoding="utf-8", newline="\n").write(
        json.dumps(build, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: build[k] for k in ("label", "mode", "name", "account", "prior", "prior_dataset", "driver_min",
                                            "weights_file", "entry_sha256")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
