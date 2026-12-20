#!/usr/bin/env python3
"""mechanism_c7.py -- analysis C applied to the stored outputs of session 7, part A (PLAN_ANALISIS_C.md, note of
2026-11-26).  Decided AFTER the result of part A was seen.

It reads the accepted proposals that part A stored for its 148 candidates at d = T = 21 (`dec_packed_hex` in
s7_candidates_results.json) and says, for each candidate, which edges of path 1 the Fast pre-decoder corrected,
which string it left, and whether that string is heavier than half the path.

NO NETWORK IS EVALUATED: no weight file is read, no forward pass is made, nothing is counted in rule 3.
The circuits, the fault mechanisms and the matching graphs are built with the project's own code (stim,
PyMatching), as in mechanism_c.py.
"""
import collections
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

INPUT = "/kaggle/input"
OUT = "/kaggle/working"
RES = os.path.join(OUT, "mechanism_c7")
T0 = time.time()
LINES = []
SUMMARY = {"families": {}, "bases": {}, "notes": []}
PS = (0.006, 0.003)
D = 21
RESULTS_NAME = "s7_candidates_results.json"
FAMS = ("P21-CTRL", "P21-E1", "P21-E2", "P21-T")
KIND = ("Z data correction", "X data correction", "X measurement flip", "Z measurement flip")


def say(text=""):
    print("[mechanism_c7 +%7.1fs] %s" % (time.time() - T0, text), flush=True)


def out(text=""):
    LINES.append(text)
    say(text)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_code():
    for folder, dirs, files in os.walk(INPUT):
        if folder[len(INPUT):].count(os.sep) > 6:
            dirs[:] = []
            continue
        if ("REGLAS_DE_PARADA.md" in files and os.path.isfile(os.path.join(folder, "vm", "setup.sh"))
                and os.path.isfile(os.path.join(folder, "src", "search4.py"))):
            return folder
    return None


def find_results(work, code_src):
    """The stored results of part A: the file itself, or inside one of the tars of the notebook's output."""
    tars = []
    for folder, dirs, files in os.walk(INPUT):
        if code_src and os.path.abspath(folder).startswith(os.path.abspath(code_src)):
            continue
        if RESULTS_NAME in files:
            return os.path.join(folder, RESULTS_NAME), "file " + os.path.join(folder, RESULTS_NAME)
        for nm in files:
            if nm.endswith(".tar.gz") or nm.endswith(".tar") or nm.endswith(".tgz"):
                tars.append(os.path.join(folder, nm))
    tars.sort(key=lambda p: (0 if "small" in os.path.basename(p) else 1, os.path.getsize(p)))
    for tp in tars:
        try:
            with tarfile.open(tp, "r:*") as tf:
                for m in tf:
                    if m.isfile() and os.path.basename(m.name) == RESULTS_NAME:
                        dest = os.path.join(work, RESULTS_NAME)
                        with open(dest, "wb") as f:
                            shutil.copyfileobj(tf.extractfile(m), f)
                        return dest, "member %s of %s" % (m.name, tp)
        except Exception as exc:
            say("tar %s could not be read: %r" % (tp, exc))
    return None, "not found (tars seen: %s)" % ([os.path.basename(t) for t in tars],)


def ends_of(bits):
    n = len(bits)
    return tuple(k for k in range(1, n) if bits[k - 1] != bits[k])


def runs_of(bits):
    runs, i, n = [], 0, len(bits)
    while i < n:
        if bits[i]:
            j = i
            while j + 1 < n and bits[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def analyse(code, results_path):
    import numpy as np
    import encode
    import pipeline
    import search4 as S4
    from _util import unpack_bits

    T = D
    res = json.load(open(results_path, "r", encoding="utf-8"))
    rows = res["results"]
    out("stored results: %d candidates; complete %s; precision %s; plan SHA-256 %s; candidates file SHA-256 %s; SHA-256 of the results file %s"
        % (len(rows), res.get("complete"), res.get("precision"), res.get("plan_sha256"), res.get("candidates_file_sha256"),
           sha256_file(results_path)))
    SUMMARY["results_file_sha256"] = sha256_file(results_path)
    SUMMARY["plan_sha256"] = res.get("plan_sha256")
    SUMMARY["n_candidates"] = len(rows)
    table = []
    tot = collections.Counter()
    fam_tab = dict((f, collections.Counter()) for f in FAMS)
    for basis in ("X", "Z"):
        bi = {}
        SUMMARY["bases"][basis] = bi
        pf = os.path.join(code, "session7_inputs", "s5b_fast_d21_%s_paths.json" % (basis,))
        pj = json.load(open(pf, "r", encoding="utf-8"))
        path = [int(m) for m in pj["kept"][0]["mechanisms"]]
        n_edges = len(path)
        t1 = time.time()
        st = S4.build_state(D, T, basis)
        say("built the state of d = %d, basis %s in %.0f s" % (D, basis, time.time() - t1))
        if [float(p) for p in st.ps] != [float(p) for p in PS]:
            raise RuntimeError("the state's values of p are %r, this script assumes %r" % (st.ps, PS))
        edge_dets = [tuple(int(x) for x in st.ref.dets[m]) for m in path]
        edge_obs = [int(st.obsv[m]) for m in path]
        nodes = []
        for i, ds in enumerate(edge_dets):
            if i == 0:
                if len(ds) != 1:
                    raise RuntimeError("path 1 (%s) does not start at a boundary" % basis)
                nodes.append(ds[0])
            elif len(ds) == 2:
                if nodes[-1] not in ds:
                    raise RuntimeError("path 1 (%s) is not a chain at edge %d" % (basis, i))
                nodes.append(ds[0] if ds[1] == nodes[-1] else ds[1])
            elif len(ds) == 1 and i == n_edges - 1 and ds[0] == nodes[-1]:
                pass
            else:
                raise RuntimeError("path 1 (%s) is not a chain at edge %d" % (basis, i))
        if len(nodes) != n_edges - 1:
            raise RuntimeError("path 1 (%s): %d detectors for %d edges" % (basis, len(nodes), n_edges))
        node_of = dict((det, k + 1) for k, det in enumerate(nodes))
        edge_key = dict(((frozenset(ds), ob), i) for i, (ds, ob) in enumerate(zip(edge_dets, edge_obs)))
        pset = dict((m, i) for i, m in enumerate(path))
        W = {}
        for p in PS:
            wmap = {}
            for a, b, attr in st.matchers[p].edges():
                k2 = frozenset([int(a)]) if b is None else frozenset([int(a), int(b)])
                wv = float(attr["weight"])
                if k2 not in wmap or wv < wmap[k2]:
                    wmap[k2] = wv
            W[p] = [wmap[frozenset(ds)] for ds in edge_dets]
        bi["path"] = path
        bi["edge_weights"] = dict(("%g" % p, W[p]) for p in PS)
        bi["path_weight"] = dict(("%g" % p, sum(W[p])) for p in PS)
        bi["edge_flips_observable"] = edge_obs
        out("")
        out("BASIS %s: path 1 has %d edges; observable on edge(s) %s; weight %.6f (p=0.006), %.6f (p=0.003)"
            % (basis, n_edges, [i for i, o in enumerate(edge_obs) if o], sum(W[0.006]), sum(W[0.003])))
        out("   edge weights at p=0.006: %s" % (" ".join("%.3f" % x for x in W[0.006]),))
        mask = encode.decision_voxel_mask(D, T, basis)
        ndet = st.ndet
        vox_eff = {}

        def effects(vlist):
            new = [v for v in vlist if v not in vox_eff]
            for lo in range(0, len(new), 256):
                part = new[lo:lo + 256]
                dec1 = np.zeros((len(part), 4, T, D, D), dtype=np.uint8)
                for k, (c, t, i, j) in enumerate(part):
                    dec1[k, c, t, i, j] = 1
                pl, rs = pipeline.postprocess(np.zeros((len(part), ndet), dtype=np.uint8), dec1, D, T, basis)
                for k, v in enumerate(part):
                    vox_eff[v] = (frozenset(int(x) for x in np.flatnonzero(rs[k])), int(pl[k]))

        mine = [r for r in rows if r["basis"] == basis]
        for r in mine:
            fam = r["family"]
            ft = fam_tab[fam]
            tot["candidates"] += 1
            ft["candidates"] += 1
            ms = [int(m) for m in r["members"]]
            if not all(m in pset for m in ms):
                raise RuntimeError("%s: a member is not an edge of path 1" % (r["id"],))
            F = [0] * n_edges
            for m in ms:
                F[pset[m]] = 1
            if sorted(i for i in range(n_edges) if F[i]) != sorted(int(x) for x in r["positions"]):
                tot["positions stored differ from the members' places on the path"] += 1
            raw = np.frombuffer(bytes.fromhex(r["dec_packed_hex"]), dtype=np.uint8)
            if int(r["dec_packed_voxels"]) != int(st.nvox):
                raise RuntimeError("%s: %s voxels stored, the state has %s" % (r["id"], r["dec_packed_voxels"], st.nvox))
            dec = unpack_bits(raw[None, :], st.nvox).reshape(1, 4, T, D, D)
            dets = np.zeros((1, ndet), dtype=np.uint8)
            for m in ms:
                dets[0] ^= st.sym[m]
            ev_s = [int(x) for x in np.flatnonzero(dets[0])]
            pl, rs = pipeline.postprocess(dets, dec, D, T, basis)
            ev_sp = [int(x) for x in np.flatnonzero(rs[0])]
            same = (ev_s == [int(x) for x in r["events_s"]] and ev_sp == [int(x) for x in r["events_sp"]]
                    and int(pl[0]) == int(r["pre_L"]))
            tot["stored events and frame equal to those computed again from the stored bits"] += int(same)
            ft["stored record reproduced"] += int(same)
            decm = dec[0] & mask.astype(np.uint8)
            on = [tuple(int(x) for x in v) for v in np.argwhere(decm)]
            n_all = int(dec[0].sum())
            effects(sorted(set(on)))
            C = [0] * n_edges
            other = []
            for v in on:
                e = edge_key.get(vox_eff[v])
                if e is None:
                    other.append(v)
                else:
                    C[e] ^= 1
            R = tuple(a ^ b for a, b in zip(F, C))
            pred_nodes = set(nodes[kk - 1] for kk in ends_of(R))
            consistent = (not other) and (pred_nodes == set(ev_sp))
            wrong = [not bool(r["per_p"]["%g" % p]["pipeline_f64_correct"]) for p in PS]
            pm_wrong = [not bool(r["per_p"]["%g" % p]["pymatching_alone_correct"]) for p in PS]
            nR = sum(R)
            rr = runs_of(R)
            single_from_boundary = len(rr) == 1 and (rr[0][0] == 0 or rr[0][1] == n_edges - 1)
            wR = [sum(W[p][i] for i in range(n_edges) if R[i]) for p in PS]
            half = [0.5 * sum(W[p]) for p in PS]
            heavy = [wR[j] > half[j] for j in range(len(PS))]
            fills = [i for i in range(n_edges) if C[i] and not F[i]]
            undone = [i for i in range(n_edges) if C[i] and F[i]]
            tot["only corrections of path edges, residual = ends of F xor C"] += int(consistent)
            ft["only corrections of path edges"] += int(consistent)
            ft["with another accepted proposal"] += int(bool(other))
            for v in other:
                ft["other: %s @round %d" % (KIND[v[0]], v[1])] += 1
            if consistent:
                for j, p in enumerate(PS):
                    key = "p=%g: string %s than half, pipeline %s" % (p, "heavier" if heavy[j] else "lighter",
                                                                     "wrong" if wrong[j] else "right")
                    ft[key] += 1
                    tot["lemma holds (p=%g)" % p] += int(heavy[j] == wrong[j])
                    tot["lemma fails (p=%g)" % p] += int(heavy[j] != wrong[j])
                ft["string left: %2d edges%s" % (nR, ", one run from a boundary" if single_from_boundary else ", NOT one run from a boundary")] += 1
                ft["corrections: %d filling, %d undoing a fault" % (len(fills), len(undone))] += 1
            ft["PyMatching alone wrong at some p"] += int(any(pm_wrong))
            ft["decisions accepted outside the mask"] += int(n_all != len(on))
            table.append({
                "id": r["id"], "family": fam, "basis": basis, "n_faults": int(r["n_faults"]),
                "faults": " ".join(str(i) for i in range(n_edges) if F[i]),
                "corrections_filling": " ".join(str(i) for i in fills),
                "corrections_undoing_a_fault": " ".join(str(i) for i in undone),
                "other_accepted_proposals": "; ".join("%s @round %d (%d,%d)" % (KIND[v[0]], v[1], v[2], v[3]) for v in other),
                "string_left": " ".join(str(i) for i in range(n_edges) if R[i]),
                "string_edges": nR, "one_run_from_a_boundary": int(single_from_boundary),
                "events_left": len(ev_sp), "frame_bit": int(pl[0]),
                "w_string_p0.006": "%.6f" % wR[0], "half_path_p0.006": "%.6f" % half[0],
                "w_string_p0.003": "%.6f" % wR[1], "half_path_p0.003": "%.6f" % half[1],
                "pipeline_wrong_p0.006": int(wrong[0]), "pipeline_wrong_p0.003": int(wrong[1]),
                "consistent": int(consistent), "stored_record_reproduced": int(same)})
    out("")
    out("TOTALS over the 148 candidates (bookkeeping):")
    for k, v in sorted(tot.items()):
        out("   %5d  %s" % (v, k))
    SUMMARY["totals"] = dict(tot)
    for fam in FAMS:
        out("")
        out("FAMILY %s" % fam)
        for k, v in sorted(fam_tab[fam].items()):
            out("   %5d  %s" % (v, k))
        SUMMARY["families"][fam] = dict(fam_tab[fam])
    # margins of the lemma: how far the string is from half the path
    out("")
    out("WEIGHT OF THE STRING LEFT over the weight of the path (candidates with corrections of path edges only):")
    for fam in FAMS:
        for j, p in enumerate(PS):
            vals = [float(t["w_string_p%g" % p]) / (2.0 * float(t["half_path_p%g" % p])) for t in table
                    if t["family"] == fam and t["consistent"]]
            if vals:
                out("   %-9s p=%g: %.4f to %.4f (%d candidates)" % (fam, p, min(vals), max(vals), len(vals)))
                SUMMARY["families"][fam]["string over path, p=%g" % p] = [min(vals), max(vals), len(vals)]
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "mechanism_c7_candidates.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        for t in table:
            w.writerow(t)
    out("")
    out("EXAMPLES (first candidate of each family and basis): faults | filling | undoing | string left")
    seen = set()
    for t in table:
        k = (t["family"], t["basis"])
        if k not in seen:
            seen.add(k)
            out("   %-22s F: %-26s fill: %-12s undo: %-6s left: %s (%d edges)%s"
                % (t["id"], t["faults"], t["corrections_filling"], t["corrections_undoing_a_fault"], t["string_left"],
                   t["string_edges"], "" if not t["other_accepted_proposals"] else "  OTHER: " + t["other_accepted_proposals"]))


def main():
    status = {"result": "NOT RUN", "reason": ""}
    try:
        code_src = find_code()
        if code_src is None:
            status["reason"] = "the code dataset was not found under %s" % (INPUT,)
            return status
        work_root = "/tmp"
        try:
            os.makedirs("/kaggle/temp", exist_ok=True)
            work_root = "/kaggle/temp"
        except OSError:
            pass
        code = os.path.join(work_root, "ideaA_code")
        work = os.path.join(work_root, "ideaA_mechanism7_work")
        os.makedirs(work, exist_ok=True)
        if os.path.isdir(code):
            shutil.rmtree(code)
        os.makedirs(code)
        for nm in sorted(os.listdir(code_src)):
            full = os.path.join(code_src, nm)
            if os.path.isfile(full):
                shutil.copyfile(full, os.path.join(code, nm))
        for nm in ("src", "vm", "session7_inputs"):
            shutil.copytree(os.path.join(code_src, nm), os.path.join(code, nm), dirs_exist_ok=True,
                            copy_function=shutil.copyfile, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for pth, dirnames, filenames in os.walk(code):
            for dd in dirnames:
                os.chmod(os.path.join(pth, dd), 0o755)
            for ff in filenames:
                os.chmod(os.path.join(pth, ff), 0o644)
        say("code: %s -> %s" % (code_src, code))
        env = dict(os.environ)
        env.update({"IDEA_A_SETUP_MODE": "hosted", "IDEA_A_SETUP_PART": "base", "IDEA_A_WORK": work,
                    "IDEA_A_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
                    "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_ROOT_USER_ACTION": "ignore"})
        with open(os.path.join(OUT, "mechanism7_setup.log"), "w", encoding="utf-8", errors="replace") as log:
            rc = subprocess.run(["bash", os.path.join(code, "vm", "setup.sh")], env=env, cwd=code, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, timeout=900).returncode
        say("vm/setup.sh (part base): exit code %s" % (rc,))
        if rc != 0:
            status["reason"] = "vm/setup.sh ended with %s (see mechanism7_setup.log)" % (rc,)
            return status
        try:                                   # some modules of src/ import gmpy2 when it is there; not needed here
            cmd = [sys.executable, "-m", "pip", "install"]
            constraints = os.path.join(work, "logs", "constraints_hosted.txt")
            if os.path.isfile(constraints):
                cmd += ["--constraint", constraints]
            g = subprocess.run(cmd + ["gmpy2==2.2.1"], env=env, cwd=code, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=600)
            say("gmpy2 install: exit code %s" % (g.returncode,))
        except Exception as exc:
            say("gmpy2 install skipped: %r" % (exc,))
        sys.path.insert(0, os.path.join(code, "src"))
        sys.dont_write_bytecode = True
        import numpy
        import stim
        import pymatching
        out("ANALYSIS C ON SESSION 7, PART A: what the Fast pre-decoder did on the 148 sets evaluated at d = T = 21")
        out("Decided after the result of part A was seen.  No network is evaluated: no weight file read, no forward pass, nothing counted in rule 3.")
        out("versions: python %s; numpy %s; stim %s; pymatching %s"
            % (sys.version.split()[0], numpy.__version__, stim.__version__, pymatching.__version__))
        SUMMARY["versions"] = {"python": sys.version.split()[0], "numpy": numpy.__version__, "stim": stim.__version__,
                               "pymatching": pymatching.__version__}
        results_path, how = find_results(work, code_src)
        out("stored results of part A: %s" % (how,))
        if results_path is None:
            status["reason"] = "the stored results of part A were not found under %s" % (INPUT,)
            return status
        analyse(code, results_path)
        status["result"] = "FINISHED"
        status["reason"] = "148 candidates read"
        return status
    except BaseException as exc:
        traceback.print_exc()
        LINES.append("FAILED:\n" + traceback.format_exc())
        status["result"] = "THE ANALYSIS ITSELF FAILED"
        status["reason"] = "%s: %s" % (type(exc).__name__, exc)
        return status


def write_results():
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "MECHANISM_C7_SUMMARY.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    with open(os.path.join(RES, "mechanism_c7_summary.json"), "w", encoding="utf-8") as f:
        json.dump(SUMMARY, f, sort_keys=True, indent=1, default=str)
    with tarfile.open(os.path.join(OUT, "ideaA_mechanism_c7_small.tar.gz"), "w:gz") as tf:
        tf.add(RES, arcname="mechanism_c7")


if __name__ == "__main__":
    st = main()
    try:
        write_results()
    except Exception as exc:
        say("the results could not be written: %r" % (exc,))
    text = ["ANALYSIS C ON SESSION 7, PART A (no network evaluated; nothing counted in rule 3)",
            "result : %s" % (st["result"],), "reason : %s" % (st["reason"],), "minutes: %.1f" % ((time.time() - T0) / 60.0,)]
    with open(os.path.join(OUT, "MECHANISM_C7_STATUS.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")
    say("\n".join(text))
