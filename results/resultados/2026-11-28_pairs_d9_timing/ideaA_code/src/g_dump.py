#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
g_dump.py -- how MEASUREMENT G runs NVIDIA's code (PLAN_MEDIDA_G.md section 2, "The configuration"), WITHOUT changing
reference_dump.py and without changing any file of NVIDIA's code.  CLOUD MACHINE ONLY.

    python src/g_dump.py add-configs --run A --repo CLONE --out DIR
        NVIDIA's set-up of plan section 2, made BEFORE any block is drawn.  For each order of the run it adds ONE
        configuration file to the clone, conf/<g_core.config_name(order)>.yaml: the TEXT of the shipped configuration
        of p = 0.003 (conf/config_public.yaml) in which only the 25 lines of the noise parameters and the line of
        model_id are changed.  The 25 values are those that NVIDIA's own rule gives at the order's p:
        NoiseModel.from_single_p of NVIDIA's code, CALLED HERE.  Before writing the file it checks that
          (i)  that rule reproduces, to within 1e-12 (the tolerance of reference_dump.pick_config), the 25 values of
               each of the two configurations that NVIDIA ships (config_public: p = 0.003;
               config_qec_decoder_r9_fp8: p = 0.006);
          (ii) at the order's p the rule agrees, to the precision with which the circuits are written (10 decimals),
               with the rule of my own circuit (circuit.noise_from_single_p);
        after writing it checks that
          (iii) NVIDIA's own loader reads back exactly the same 25 numbers from the file, that nothing else of the
               configuration differs from config_public (model_id apart), and that the driver's configuration choice
               takes this file for this p (so that the launcher is used);
          (iv) the circuit that NVIDIA's code builds from the file, in both bases, is my circuit at that p.
        It stops otherwise (exit 4): a set-up that fails is a start that drew no shot.  It records the commit, the
        output of `git status` and the SHA-256 of each file added (g_config_k<order>.json in DIR).

    python src/g_dump.py dump --config-name NAME -- <the arguments of reference_dump.py>
        imports reference_dump as a module, makes the added configuration the one its configuration choice knows
        (reference_dump.CANDIDATE_CONFIGS and a guard around reference_dump.pick_config: any other choice ends the
        program before a row is passed), and runs reference_dump.main() with the given arguments.  Everything else
        is reference_dump.py's own, unchanged: its sys.path handling, the environment it mirrors from NVIDIA's
        launcher before numpy and PyTorch are imported, the five runs.

THE sys.path DISCIPLINE of add-configs is that of reference_dump.py: my own modules that are needed (g_core, circuit)
are imported FIRST, while this folder is on sys.path; then reference_dump.import_everything(code_dir) removes this
folder from sys.path, puts NVIDIA's code folder there, imports NVIDIA's packages and checks that 'model',
'evaluation', 'workflows', 'qec' and 'export' come from NVIDIA's folder.  My package called 'model' is never
imported by this program.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import traceback
from decimal import Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import g_core as G  # noqa: E402  (standard library only)

SHIPPED = (("config_public", 0.003), ("config_qec_decoder_r9_fp8", 0.006))
BASE_CONFIG = "config_public"
TOLERANCE = 1e-12                    # the tolerance of reference_dump.pick_config
CIRCUIT_DECIMALS = 10                # NVIDIA's circuit builder, and mine, write every probability with 10 decimals
EXIT_OK, EXIT_CRASH, EXIT_CHOICE, EXIT_CHECK = 0, 1, 3, 4
NOISE_KEYS = (
    "p_prep_X", "p_prep_Z", "p_meas_X", "p_meas_Z",
    "p_idle_cnot_X", "p_idle_cnot_Y", "p_idle_cnot_Z",
    "p_idle_spam_X", "p_idle_spam_Y", "p_idle_spam_Z",
) + tuple("p_cnot_" + k for k in ("IX", "IY", "IZ", "XI", "XX", "XY", "XZ", "YI", "YX", "YY", "YZ", "ZI", "ZX",
                                  "ZY", "ZZ"))


class ConfigCheckFailed(Exception):
    """A check of plan section 2 on the added configuration failed: nothing is written, or the file is not used."""


def log(*parts):
    sys.stdout.write("[g_dump %s] %s\n" % (G.now_utc(), " ".join(str(p) for p in parts)))
    sys.stdout.flush()


# ----------------------------------------------------------------------------
# pure parts (tested without NVIDIA's code)
# ----------------------------------------------------------------------------

def decimal_literal(value):
    """The shortest decimal text, in plain (not exponent) notation, that reads back as exactly the same double: what
    is written into the configuration file, so that NVIDIA's loader reads back the same number."""
    v = float(value)
    if not (0.0 <= v <= 1.0):
        raise ConfigCheckFailed("%r is not a probability" % (value,))
    text = repr(v)
    if "e" in text or "E" in text:
        text = format(Decimal(text), "f")
    if "." not in text:
        text += ".0"
    if float(text) != v:
        raise ConfigCheckFailed("the text %r does not read back as %r" % (text, v))
    return text


def check_25(values, what):
    keys = set(values)
    if keys != set(NOISE_KEYS):
        raise ConfigCheckFailed("%s: not exactly the 25 noise parameters (missing %r, unexpected %r)"
                                % (what, sorted(set(NOISE_KEYS) - keys), sorted(keys - set(NOISE_KEYS))))
    return dict((k, float(values[k])) for k in NOISE_KEYS)


def check_rule_reproduces(rule_values, shipped_values, name, p0, tolerance=TOLERANCE):
    """Check (i): NVIDIA's rule at p0 against the 25 values of the shipped configuration `name`, to within 1e-12."""
    rule, shipped = check_25(rule_values, "NVIDIA's rule at p = %g" % (p0,)), check_25(shipped_values, name)
    bad = [(k, shipped[k], rule[k]) for k in NOISE_KEYS if not (abs(shipped[k] - rule[k]) <= float(tolerance))]
    if bad:
        raise ConfigCheckFailed("NVIDIA's rule for a single noise strength does not reproduce the shipped "
                                "configuration %s (p = %g) to within %g: %s"
                                % (name, p0, tolerance, "; ".join("%s: shipped %.17g, rule %.17g" % t for t in bad)))
    return max(abs(shipped[k] - rule[k]) for k in NOISE_KEYS)


def check_rule_agrees_with_mine(rule_values, my_values, p, decimals=CIRCUIT_DECIMALS):
    """Check (ii): NVIDIA's rule at p against circuit.noise_from_single_p(p), to the precision with which the
    circuits are written."""
    rule, mine = check_25(rule_values, "NVIDIA's rule at p = %g" % (p,)), check_25(my_values, "my circuit's rule")
    fmt = "%%.%df" % (int(decimals),)
    bad = [(k, fmt % rule[k], fmt % mine[k]) for k in NOISE_KEYS if (fmt % rule[k]) != (fmt % mine[k])]
    if bad:
        raise ConfigCheckFailed("at p = %g NVIDIA's rule and the rule of my circuit differ in what the circuits "
                                "write: %s" % (p, "; ".join("%s: NVIDIA %s, mine %s" % t for t in bad)))
    return True


def rewrite_config_text(text, values, model_id):
    """The text of the shipped configuration with ONLY the 25 lines of the noise parameters and the line of model_id
    changed.  Each of the 25 keys must be the key of exactly one line (indented, not a comment); model_id must be the
    key of exactly one line at the left margin.  The indentation, the spaces around the colon, any trailing comment
    and every other line are kept byte for byte.  Returns (new text, {key: [line number, old line, new line]})."""
    values = check_25(values, "the values to write")
    lines = text.split("\n")
    changed = {}
    targets = dict((k, decimal_literal(values[k])) for k in NOISE_KEYS)
    targets["model_id"] = str(int(model_id))
    for key, literal in targets.items():
        indent = r"[ \t]+" if key != "model_id" else r""
        pat = re.compile(r"^(?P<head>%s%s[ \t]*:[ \t]*)(?P<value>[^#\r\n]*?)(?P<tail>[ \t]*(?:#[^\r\n]*)?\r?)$"
                         % (indent, re.escape(key)))
        hits = [i for i, ln in enumerate(lines) if pat.match(ln)]
        if len(hits) != 1:
            raise ConfigCheckFailed("the shipped configuration has %d lines for %r, not exactly one: its form is not "
                                    "the one this program knows" % (len(hits), key))
        i = hits[0]
        m = pat.match(lines[i])
        if not m.group("value").strip():
            raise ConfigCheckFailed("the line of %r holds no value: its form is not the one this program knows" % (key,))
        new = m.group("head") + literal + m.group("tail")
        changed[key] = [i + 1, lines[i], new]
        lines[i] = new
    new_text = "\n".join(lines)
    old_lines = text.split("\n")
    touched = set(v[0] - 1 for v in changed.values())
    if len(touched) != len(targets) or len(lines) != len(old_lines) or any(
            lines[i] != old_lines[i] for i in range(len(lines)) if i not in touched):
        raise ConfigCheckFailed("the rewriting touched a line that is not one of the 25 noise parameters or model_id")
    return new_text, changed


def differing_keys(a, b, prefix=""):
    """The dotted keys at which two nested dict / list structures differ."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append("%s%s" % (prefix, k))
            else:
                out.extend(differing_keys(a[k], b[k], "%s%s." % (prefix, k)))
    elif a != b:
        out.append(prefix.rstrip("."))
    return out


def patch_choice(rd, name):
    """Makes the added configuration the ONE that reference_dump's configuration choice knows, and guards the choice:
    if the driver would run NVIDIA's code with anything else (another file, or a noise override, with which the
    launcher is not used), the program ends before a row is passed."""
    original = rd.pick_config
    rd.CANDIDATE_CONFIGS = (str(name),)

    def pick_config(N, conf_dir, p):
        got, override = original(N, conf_dir, p)
        if got != name or override is not None:
            rd.die("the added configuration %s is not what the driver would run NVIDIA's code with at p = %g (it "
                   "chose %r with a noise override %r): nothing is run" % (name, p, got, override), EXIT_CHOICE)
        return got, override

    rd.pick_config = pick_config
    return original


# ----------------------------------------------------------------------------
# add-configs (needs NVIDIA's code; the set-up of plan section 2)
# ----------------------------------------------------------------------------

def _git(repo, *args):
    try:
        out = subprocess.run(["git", "-C", repo] + list(args), capture_output=True, text=True, timeout=120)
        return out.stdout if out.returncode == 0 else "git failed (%d): %s" % (out.returncode, out.stderr.strip()[-300:])
    except Exception as exc:
        return "git could not be run: %r" % (exc,)


def judge_git_status(status, added_names):
    """Plan section 2, "no file of NVIDIA's code is changed", on `git status --porcelain --ignored
    --untracked-files=all` after the configurations were added (pure; reports/52, M5).  REFUSED: git could not be
    run; any line that is not an untracked (??) or ignored (!!) file, i.e. a TRACKED file changed, added, deleted or
    renamed; an added file that git does not show (untracked or ignored); any other untracked or ignored file under
    conf/ (a configuration that a run could pick); any other untracked .py file (a module that could be imported).
    Tolerated and listed: everything else untracked or ignored (__pycache__, build and work files)."""
    if not isinstance(status, str) or status.startswith(("git failed", "git could not be run")):
        return {"refused": ["git status could not be read: %r" % (status,)], "added_files_seen": [],
                "other_untracked_or_ignored": []}
    want = set("conf/%s.yaml" % (name,) for name in added_names)
    refused, seen, other = [], set(), []
    for ln in status.splitlines():
        if not ln.strip():
            continue
        code, path = ln[:2], ln[3:].strip().strip('"')
        if code not in ("??", "!!"):
            refused.append("a tracked file of NVIDIA's clone is changed: %r" % (ln,))
            continue
        if path in want:
            seen.add(path)
        elif path.startswith("conf/"):
            refused.append("another file is in conf/ of NVIDIA's clone: %r" % (ln,))
        elif code == "??" and path.endswith(".py"):
            refused.append("an untracked Python file is in NVIDIA's clone: %r" % (ln,))
        else:
            other.append(ln)
    for path in sorted(want - seen):
        refused.append("git status does not show the added file %s" % (path,))
    return {"refused": refused, "added_files_seen": sorted(seen), "other_untracked_or_ignored": other}


def _noise_dict(N, path):
    nm = N.OmegaConf.select(N.OmegaConf.load(path), "data.noise_model")
    if nm is None:
        raise ConfigCheckFailed("%s has no data.noise_model" % (path,))
    return N.OmegaConf.to_container(nm, resolve=True)


def _rule(N, p):
    return dict((k, float(v)) for k, v in N.NoiseModel.from_single_p(float(p)).canonical_parameters().items())


def add_one(N, rd, circuit, repo, out, order, technical):
    """One order: the checks, the file, the checks again, the circuits.  Returns the record written to DIR."""
    k, p, d = int(order["order"]), float(order["p"]), int(order["d"])
    model = order["model"]
    model_id = int(G.MODELS[model]["model_id"])
    name = G.config_name(k, technical)
    conf_dir = os.path.join(repo, "conf")
    rec = {"order": k, "model": model, "model_id": model_id, "d": d, "p": p, "config_name": name,
           "file": "conf/%s.yaml" % (name,), "checks": {}, "nvidia_commit": rd.git_head(repo),
           "what": "the ONE configuration file added to the clone of NVIDIA's repository for this order "
                   "(PLAN_MEDIDA_G.md section 2): the text of conf/config_public.yaml with only the 25 lines of the "
                   "noise parameters and the line of model_id changed; no file of NVIDIA's code is changed"}
    if rec["nvidia_commit"] != G.NVIDIA_COMMIT:
        raise ConfigCheckFailed("the clone is at commit %s, not at the pinned %s" % (rec["nvidia_commit"], G.NVIDIA_COMMIT))
    # (i) NVIDIA's rule reproduces both shipped configurations
    rec["shipped"] = {}
    for cname, p0 in SHIPPED:
        path = os.path.join(conf_dir, cname + ".yaml")
        if not os.path.isfile(path):
            raise ConfigCheckFailed("the shipped configuration %s is missing in the clone" % (cname,))
        worst = check_rule_reproduces(_rule(N, p0), _noise_dict(N, path), cname, p0)
        rec["shipped"][cname] = {"p": p0, "sha256": G.sha256_file(path), "largest_difference_from_the_rule": worst}
    rec["checks"]["(i) the rule reproduces both shipped configurations to within 1e-12"] = True
    # (ii) at the order's p it agrees with the rule of my own circuit
    values = check_25(_rule(N, p), "NVIDIA's rule at p = %g" % (p,))
    check_rule_agrees_with_mine(values, circuit.noise_from_single_p(p), p)
    rec["checks"]["(ii) at the order's p the rule agrees with circuit.noise_from_single_p to 10 decimals"] = True
    rec["values"] = values
    rec["values_as_written"] = dict((key, decimal_literal(values[key])) for key in NOISE_KEYS)
    # the file: the shipped text with 26 lines changed
    base_path = os.path.join(conf_dir, BASE_CONFIG + ".yaml")
    with open(base_path, "rb") as f:
        base_text = f.read().decode("utf-8")
    new_text, changed = rewrite_config_text(base_text, values, model_id)
    rec["lines_changed"] = dict((key, v[0]) for key, v in changed.items())
    rec["lines_that_differ_from_the_shipped_text"] = sum(1 for v in changed.values() if v[1] != v[2])
    path = os.path.join(conf_dir, name + ".yaml")
    data = new_text.encode("utf-8")
    if os.path.isfile(path):
        with open(path, "rb") as f:
            if f.read() != data:
                raise ConfigCheckFailed("%s already exists in the clone with another content" % (rec["file"],))
    else:
        with open(path, "wb") as f:
            f.write(data)
    rec["sha256"] = G.sha256_file(path)
    # (iii) NVIDIA's own loader reads back the same numbers; nothing else differs; the driver's choice takes it
    merged = rd.build_cfg(N, conf_dir, name, model_id, d, d, None)
    noise_model, _mode = N.resolve_test_noise_model(merged)
    if noise_model is None:
        raise ConfigCheckFailed("NVIDIA's code resolves the added configuration to no noise model")
    back = check_25(dict((key, float(v)) for key, v in noise_model.canonical_parameters().items()),
                    "what NVIDIA's loader reads back")
    bad = [(key, values[key], back[key]) for key in NOISE_KEYS if back[key] != values[key]]
    if bad:
        raise ConfigCheckFailed("NVIDIA's loader does not read back the numbers that its rule gave: %s"
                                % ("; ".join("%s: rule %.17g, read back %.17g" % t for t in bad),))
    rec["checks"]["(iii) NVIDIA's loader reads back exactly the 25 numbers"] = True
    rec["noise_model_sha256_as_nvidia_computes_it"] = noise_model.sha256()
    a = N.OmegaConf.to_container(N.OmegaConf.load(base_path), resolve=False)
    b = N.OmegaConf.to_container(N.OmegaConf.load(path), resolve=False)
    diff = differing_keys(a, b)
    allowed = set(["model_id"] + ["data.noise_model.%s" % (key,) for key in NOISE_KEYS])
    if any(x not in allowed for x in diff):
        raise ConfigCheckFailed("the added configuration differs from the shipped one in something that is not a "
                                "noise parameter or model_id: %r" % (sorted(x for x in diff if x not in allowed),))
    rec["keys_that_differ_from_config_public"] = diff
    saved = rd.CANDIDATE_CONFIGS
    try:
        rd.CANDIDATE_CONFIGS = (name,)
        got, override = rd.pick_config(N, conf_dir, p)
    finally:
        rd.CANDIDATE_CONFIGS = saved
    if got != name or override is not None:
        raise ConfigCheckFailed("the driver's configuration choice does not take the added file at p = %g (it gives "
                                "%r with a noise override %r): the launcher would not be used" % (p, got, override))
    rec["checks"]["(iii) the driver's configuration choice takes the added file (the launcher is used)"] = True
    # (iv) the circuit that NVIDIA's code builds from the file is mine at that p, in both bases
    rec["circuit_sha256"] = {}
    for basis in G.BASES:
        circ, _nm, _nm_mode = rd.build_memory_circuit(N, merged, basis)
        mine = circuit.build_circuit(d, d, basis, p=p)
        if not (circ.stim_circuit == mine and N.stim.Circuit(circ.circuit) == mine):
            raise ConfigCheckFailed("order %d basis %s: the circuit that NVIDIA's code builds from the added "
                                    "configuration is not my circuit at p = %g" % (k, basis, p))
        rec["circuit_sha256"][basis] = rd.sha256_text(str(circ.stim_circuit) + "\n")
    rec["checks"]["(iv) NVIDIA's circuit built from the file is my circuit at that p, both bases"] = True
    rec["written_utc"] = G.now_utc()
    G.write_json_strict(os.path.join(out, "g_config_k%d.json" % (k,)), G.json_safe(rec))
    log("order %d (%s, d = %d, p = %g): %s added; SHA-256 %s; every check passed" % (k, model, d, p, rec["file"], rec["sha256"]))
    return rec


def add_configs(run, repo, out, only=None):
    """The set-up of plan section 2 for every order of the run.  Returns the exit code."""
    repo = os.path.abspath(repo)
    code_dir = os.path.join(repo, "code")
    technical = str(run).upper() == G.TECHNICAL_RUN
    orders = G.plan_numbers(run)["orders"]
    if only:
        orders = [o for o in orders if int(o["order"]) in set(int(x) for x in only)]
    os.makedirs(out, exist_ok=True)
    summary = {"run": run, "repo": repo, "orders": {}, "passed": False, "git_status_before": _git(repo, "status", "--porcelain"),
               "started_utc": G.now_utc()}
    spath = os.path.join(out, "g_config_setup.json")
    try:
        import circuit                              # MINE, imported while this folder is on sys.path
        import reference_dump as rd                 # standard library only at import
        N = rd.import_everything(code_dir)          # from here on: NVIDIA's packages, this folder off sys.path
        for o in orders:
            rec = add_one(N, rd, circuit, repo, out, o, technical)
            summary["orders"][str(int(o["order"]))] = {"file": rec["file"], "sha256": rec["sha256"]}
        status = _git(repo, "status", "--porcelain", "--ignored", "--untracked-files=all")
        summary["git_status_after"] = status
        verdict = judge_git_status(status, [G.config_name(int(o["order"]), technical) for o in orders])
        summary.update(verdict)
        if verdict["refused"]:
            raise ConfigCheckFailed("plan section 2, 'no file of NVIDIA's code is changed': %s"
                                    % ("; ".join(verdict["refused"]),))
        if verdict["other_untracked_or_ignored"]:
            log("NOTE: git status shows untracked or ignored files outside conf/ that are not modules (listed in "
                "g_config_setup.json): %d" % (len(verdict["other_untracked_or_ignored"]),))
        summary["nvidia_commit"] = rd.git_head(repo)
        summary["passed"] = True
        code = EXIT_OK
    except ConfigCheckFailed as exc:
        summary["failed"] = str(exc)
        log("THE SET-UP OF NVIDIA'S CODE FAILED A CHECK OF PLAN SECTION 2: %s" % (exc,))
        code = EXIT_CHECK
    except SystemExit as exc:
        summary["failed"] = "the driver ended the program (exit %r)" % (exc.code,)
        code = EXIT_CRASH
    except Exception:
        summary["failed"] = traceback.format_exc()
        log("THE SET-UP OF NVIDIA'S CODE FAILED:\n" + summary["failed"])
        code = EXIT_CRASH
    summary["finished_utc"] = G.now_utc()
    G.write_json_strict(spath, G.json_safe(summary))
    return code


# ----------------------------------------------------------------------------
# dump
# ----------------------------------------------------------------------------

def dump(config_name, rd_argv):
    import reference_dump as rd                     # standard library only at import; its main() does the rest
    patch_choice(rd, config_name)
    log("reference_dump.py is run unchanged; its configuration choice knows only %s" % (config_name,))
    return rd.main(list(rd_argv))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "dump":
        ap = argparse.ArgumentParser(description="reference_dump.py with the added configuration of measurement G.")
        ap.add_argument("--config-name", required=True)
        rest = argv[1:]
        if "--" in rest:
            cut = rest.index("--")
            own, rd_argv = rest[:cut], rest[cut + 1:]
        else:
            own, rd_argv = rest[:2], rest[2:]
        args = ap.parse_args(own)
        return dump(args.config_name, rd_argv)
    ap = argparse.ArgumentParser(description="NVIDIA's set-up of measurement G (PLAN_MEDIDA_G.md section 2).")
    sub = ap.add_subparsers(dest="cmd")
    a = sub.add_parser("add-configs")
    a.add_argument("--run", required=True, choices=list(G.RUNS) + [G.TECHNICAL_RUN])
    a.add_argument("--repo", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--orders", default=None, help="comma list of orders (default: every order of the run)")
    args = ap.parse_args(argv)
    if args.cmd == "add-configs":
        only = [int(t) for t in args.orders.split(",") if t.strip()] if args.orders else None
        return add_configs(args.run, args.repo, args.out, only)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
