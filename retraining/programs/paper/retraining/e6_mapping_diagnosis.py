# -*- coding: utf-8 -*-
"""
e6_mapping_diagnosis.py -- descriptive: WHERE the detector graph of a hardware folder differs from the reference,
for the coordinate mapping with the fewest differing edges.  It does not change the verdict of the registered
mapping check (e6_mapping_check.py); it only describes the reason.  No model is involved.
usage: python -I -B e6_mapping_diagnosis.py ARCHIVE FOLDER [FOLDER ...]      (FOLDER: its full path in the archive)
"""
import collections
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "eval_programs"), HERE]
import stim                      # noqa: E402
import circuit as C              # noqa: E402
import e6_hardware as E          # noqa: E402
import e6_mapping_check as D     # noqa: E402


def describe(z, folder):
    _name, basis, d, r, _row, _col = D.parse_folder(folder + "/")
    names = set(z.namelist())
    cpath = next(folder + "/" + c for c in D.CIRCUIT_NAMES if folder + "/" + c in names)
    circ = D.turned(stim.Circuit(z.read(cpath).decode("utf-8")))
    T, _ = D.choose_T(E, d, r, basis, circ.num_detectors)
    lay = E.reference_layout(d, T, basis)
    ref = E.detector_graph(C.dem_for_matching(C.build_circuit(d, T, basis, p=0.003)))
    g = E.detector_graph(circ.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True))
    best = None
    for perm, why in E.candidate_mappings(circ, d, T, basis):
        hwg = {frozenset(perm[u] for u in e) for e in g}
        if best is None or len(hwg ^ ref) < len(best[0] ^ ref):
            best = (hwg, why)
    hwg, why = best
    rounds = sorted({p[3] for p in lay})

    def tag(e):
        e = sorted(e)
        ks = "".join("XZ"[lay[u][0]] if lay[u][0] in (0, 1) else str(lay[u][0]) for u in e)
        rs = [lay[u][3] for u in e]
        where = "first" if min(rs) == rounds[0] else ("last" if max(rs) == rounds[-1] else
                                                      ("last but one" if max(rs) == rounds[-2] else "bulk"))
        return "%s | %d-body | kinds %s | round span %d" % (where, len(e), ks, max(rs) - min(rs))
    out = {"folder": folder, "T": T, "mapping": why, "reference_edges": len(ref), "hardware_edges": len(hwg),
           "only_in_hardware": dict(collections.Counter(tag(e) for e in hwg - ref)),
           "only_in_reference": dict(collections.Counter(tag(e) for e in ref - hwg)),
           "rounds_in_reference_layout": [rounds[0], rounds[-1]],
           "kinds_in_reference_layout": sorted({p[0] for p in lay})}
    return out


if __name__ == "__main__":
    z, _remote = D.open_archive(sys.argv[1])
    todo = sys.argv[2:]
    if todo == ["ALL"]:                                  # every surface-code folder with at least two rounds
        todo = [h.rstrip("/") for h, i in sorted(D.folders(z).items()) if i[3] >= 2]
    res = [describe(z, f) for f in todo]
    print(json.dumps(res, indent=1, sort_keys=True))
