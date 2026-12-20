"""The candidates of session 7, fixed before it runs: written from stored results only (lists and positions; no
network, no decoder).  Run from the L_decoder_audit folder:  python -I -B <this file> <output json>

Source: analysis C (kaggle/resultados/2026-11-25_195109_analisis_c_v2/mechanism_c/mechanism_c_s6_d17_candidates.csv):
the six-fault candidates of session 6 on which the pipeline is wrong, whose accepted proposals are all corrections
of path edges ("consistent") and on which the string left by the pre-decoder is ONE run that starts at a boundary.
For such a set, m is the number of edges of that run.

Edges are numbered 0..n-1 in the order in which path 1 of that basis and distance is stored.
"""
import csv
import hashlib
import json
import sys

C_CSV = "kaggle/resultados/2026-11-25_195109_analisis_c_v2/mechanism_c/mechanism_c_s6_d17_candidates.csv"
N17, N21 = 17, 21
SHIFT_ROUNDS = 8

rows = list(csv.DictReader(open(C_CSV, encoding="utf-8", newline="")))
src = []
skipped = {"not consistent": 0, "string left is not one run from a boundary": 0,
           "a fault lies outside the string left": 0}
n_six_wrong = 0
for r in rows:
    if r["size"] != "6" or r["wrong_p0.006"] != "1":
        continue
    n_six_wrong += 1
    if r["consistent"] != "1":
        skipped["not consistent"] += 1
        continue
    F = [int(x) for x in r["F_edges"].split()]
    R = [int(x) for x in r["R_edges"].split()]
    if R != list(range(R[0], R[-1] + 1)) or not (R[0] == 0 or R[-1] == N17 - 1):
        skipped["string left is not one run from a boundary"] += 1
        continue
    if not set(F) <= set(R):
        skipped["a fault lies outside the string left"] += 1
        continue
    side = "start" if R[0] == 0 else "end"
    src.append({"source": "d17:%s:%s" % (r["basis"], r["record"]), "basis": r["basis"], "F17": F, "R17": [R[0], R[-1]],
                "side": side, "m": len(R)})

cands = []


def add(family, basis, distance, pos, source, prediction, note):
    pos = sorted(set(pos))
    n = N21 if distance == 21 else N17
    assert all(0 <= p < n for p in pos), (family, pos)
    cands.append({"id": "s7:%s:%s:%s" % (family, basis, source.split(":")[2]), "family": family, "basis": basis,
                  "distance": distance, "positions_on_path_1": pos, "n_faults": len(pos), "source": source,
                  "prediction": prediction, "note": note})


for s in src:
    F, m, b = s["F17"], s["m"], s["basis"]
    if s["side"] == "start":
        base = list(F)                                   # same edges, counted from the same boundary
        e1 = base + [m + 1]                              # a run of one edge after a gap of one edge
        e2 = base + list(range(m, 11))                   # the last run lengthened up to edge 10
        left1, left2 = [0, m + 1], [0, 10]
    else:
        base = [p + (N21 - N17) for p in F]              # same edges, counted from the other boundary
        first = N21 - m                                  # first edge of the string left, at d = 21
        e1 = base + [first - 2]
        e2 = base + list(range(10, first))
        left1, left2 = [first - 2, N21 - 1], [10, N21 - 1]
    add("P21-CTRL", b, 21, base, s["source"], "does not fail",
        "the six faults alone: the string left is expected to have %d edges, lighter than half the path of 21" % (m,))
    add("P21-E1", b, 21, e1, s["source"], "fails",
        "one more fault after a gap of one edge: the string left is expected to be edges %d to %d (%d edges)"
        % (left1[0], left1[1], left1[1] - left1[0] + 1))
    if sorted(set(e2)) != sorted(set(e1)):
        add("P21-E2", b, 21, e2, s["source"], "fails",
            "the last run lengthened: the string left is expected to be edges %d to %d (%d edges)"
            % (left2[0], left2[1], left2[1] - left2[0] + 1))
    add("T17-SHIFT", b, 17, F, s["source"], "fails",
        "the same six faults %d rounds later (every mechanism replaced by the one with the same detectors %d rounds later)"
        % (SHIFT_ROUNDS, SHIFT_ROUNDS))

# family P21-T: the failing sets of seven and eight faults of session 6 (d = 17) on which the string left by the
# pre-decoder is ONE run of eleven edges or more that starts at a boundary, placed at d = 21 at the same distance
# from that boundary.  Eleven edges from a boundary weigh more than half the path of 21: predicted to fail, if the
# pre-decoder acts near that boundary as it did at d = 17.
src_t = []
for r in rows:
    if r["size"] not in ("7", "8") or r["wrong_p0.006"] != "1" or r["consistent"] != "1":
        continue
    F = [int(x) for x in r["F_edges"].split()]
    R = [int(x) for x in r["R_edges"].split()]
    if R != list(range(R[0], R[-1] + 1)) or not (R[0] == 0 or R[-1] == N17 - 1) or len(R) < 11:
        continue
    side = "start" if R[0] == 0 else "end"
    src_t.append({"source": "d17:%s:%s" % (r["basis"], r["record"]), "basis": r["basis"], "F17": F,
                  "R17": [R[0], R[-1]], "side": side, "m": len(R)})
    pos = list(F) if side == "start" else [p + (N21 - N17) for p in F]
    add("P21-T", r["basis"], 21, pos, "d17:%s:%s" % (r["basis"], r["record"]), "fails",
        "a failing set of d = 17 whose string left has %d edges from a boundary, at the same distance from that boundary"
        % (len(R),))

# no candidate twice
seen = {}
for c in cands:
    k = (c["family"] if c["distance"] == 17 else "d21", c["basis"], tuple(c["positions_on_path_1"]))
    seen.setdefault(k, []).append(c["id"])
dups = dict((str(k), v) for k, v in seen.items() if len(v) > 1)

out = {
    "what": "the candidates of session 7 with the prediction made for each BEFORE the session ran",
    "made_from": C_CSV,
    "made_from_sha256": hashlib.sha256(open(C_CSV, "rb").read()).hexdigest(),
    "six_fault_candidates_of_session_6_on_which_the_pipeline_is_wrong": n_six_wrong,
    "used_as_sources": len(src),
    "not_used": skipped,
    "shift_rounds_of_family_T17": SHIFT_ROUNDS,
    "counts": {},
    "same_positions_listed_twice": dups,
    "sources": src,
    "sources_of_family_P21_T": src_t,
    "candidates": cands,
}
for c in cands:
    k = "%s %s, %d faults" % (c["family"], c["basis"], c["n_faults"])
    out["counts"][k] = out["counts"].get(k, 0) + 1
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
    json.dump(out, f, sort_keys=True, indent=1)
print("six-fault wrong:", n_six_wrong, "| sources:", len(src), "| not used:", skipped)
print("by side and m:", sorted((s["basis"], s["side"], s["m"]) for s in src)[:0], {(b, sd, m): sum(1 for s in src if (s["basis"], s["side"], s["m"]) == (b, sd, m)) for b in "XZ" for sd in ("start", "end") for m in range(8, 13) if any((s["basis"], s["side"], s["m"]) == (b, sd, m) for s in src)})
print("candidates:", len(cands))
for k in sorted(out["counts"]):
    print("   ", k, out["counts"][k])
print("same positions twice:", len(dups))
for c in cands[:8]:
    print("   ", c["id"], c["positions_on_path_1"], "->", c["prediction"])
