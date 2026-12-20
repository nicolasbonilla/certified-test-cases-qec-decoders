# -*- coding: utf-8 -*-
"""
e6_coordinates_2025.py -- descriptive: why the registered mapping check finds no coordinate mapping for the 2025
dataset.  For every folder of the registered subset it counts the distinct detector positions (x, y) in the final
round and in the other rounds, and compares with the reference layout.  No model is involved.
usage: python -I -B e6_coordinates_2025.py ARCHIVE REGEX OUT.json
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "eval_programs"), HERE]
import stim                      # noqa: E402
import e6_hardware as E          # noqa: E402
import e6_mapping_check as D     # noqa: E402

z, remote = D.open_archive(sys.argv[1])
names = set(z.namelist())
out = []
for head, info in sorted(D.folders(z).items()):
    if not re.search(sys.argv[2], info[0]):
        continue
    name, basis, d, r = info[0], info[1], info[2], info[3]
    cpath = next(head + c for c in D.CIRCUIT_NAMES if head + c in names)
    co = stim.Circuit(z.read(cpath).decode("utf-8")).get_detector_coordinates()
    pts = [(v[0], v[1], v[2]) for _k, v in sorted(co.items())]
    tmax = max(p[2] for p in pts)
    last = {(p[0], p[1]) for p in pts if p[2] == tmax}
    other = {(p[0], p[1]) for p in pts if p[2] != tmax}
    ref = E.reference_layout(d, r, basis)
    rmax = max(q[3] for q in ref)
    out.append({"folder": name, "detectors": len(pts), "reference_detectors": len(ref),
                "positions_other_rounds": len(other), "positions_final_round": len(last),
                "final_round_positions_also_used_in_other_rounds": len(last & other),
                "positions_all": len(last | other),
                "reference_positions_all": len({(q[1], q[2]) for q in ref}),
                "reference_final_round_positions_also_used_in_other_rounds":
                    len({(q[1], q[2]) for q in ref if q[3] == rmax} & {(q[1], q[2]) for q in ref if q[3] != rmax}),
                "reference_positions_final_round": len({(q[1], q[2]) for q in ref if q[3] == rmax})})
    print(len(out), name, flush=True)
json.dump(out, open(sys.argv[3], "w"), indent=1, sort_keys=True)
