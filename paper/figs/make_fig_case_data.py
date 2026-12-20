#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_fig_case_data.py -- data of the figure "one concrete failing fault set" (fig_case.tex).

READ-ONLY, standard library only (json, csv, re, os, sys, hashlib).  It does NOT import stim, pymatching,
numpy or torch, runs no circuit simulation, no network and no decoder.  Everything drawn comes from numbers
ALREADY STORED by sessions 2 and 3 of the audit; the few closed-form formulas re-implemented here (lattice
geometry, detector numbering, the linear post-processing used as a consistency check) are quoted with
file:line of kaggle/dataset_code/src.  The program stops without writing anything if a stored number
disagrees with these formulas (see "consistency_checks" in fig_case_source.json).

Usage:   python -I -B make_fig_case_data.py <kaggle_dir> <out_dir> [CASE]
         <kaggle_dir> = .../L_decoder_audit/kaggle      CASE = e.g. Z:11602 (default: the 3-fault case
         of the Fast model at d = 9 with the largest decision margin)

Inputs (stored results, read only):
  S2 = resultados/2026-11-18_144215_sesion2/ideaA_results_small/work/session2
  S3 = resultados/2026-11-19_211645_sesion3/ideaA_results_small/work/session3
  S2/search_fast_d9/fast_d9_T9_multi_hits.json     details_of_the_first_200_per_basis[*]
  S2/confirm_hits/confirm_hits.csv                 NVIDIA's own module on the hit (all variants)
  S3/section1_results.json                         hits[*]: r42, r43, r44 (exact matching weights and pairings)

Outputs in <out_dir>:
  fig_case_data.csv     one row per drawn element (read by fig_case.tex)
  fig_case_params.tex   d, basis, panels (rounds), case id (read by fig_case.tex)
  fig_case_source.json  the stored record of the case, what was derived, and the consistency checks
"""
import csv
import hashlib
import json
import os
import re
import sys

D, T = 9, 9                      # the Fast model's audited memory experiment: d = 9, T = d rounds
S2_REL = os.path.join("resultados", "2026-11-18_144215_sesion2", "ideaA_results_small", "work", "session2")
S3_REL = os.path.join("resultados", "2026-11-19_211645_sesion3", "ideaA_results_small", "work", "session3")


# ---------------------------------------------------------------------------------------------------------
# closed-form geometry (no simulation)
# ---------------------------------------------------------------------------------------------------------

def geometry(d):
    """circuit.py:112-130 (class Geometry): ancilla coordinates of the X and Z stabilisers, in the order of
    their indices; circuit.py:16: data qubit q = i*d + j sits at (x, y) = (2i+1, 2j+1)."""
    xc, zc = [], []
    for i in range(d - 1):                       # bulk, circuit.py:113-118
        for j in range(d - 1):
            if (i + j) % 2 == 0:
                xc.append((2 * i + 2, 2 * j + 2))
            else:
                zc.append((2 * i + 2, 2 * j + 2))
    for c in range(d - 1):                       # top and bottom edges: Z, circuit.py:119-123
        zc.append((0, 2 * c + 2) if c % 2 == 0 else (2 * d, 2 * c + 2))
    for r in range(d - 1):                       # right and left edges: X, circuit.py:124-128
        xc.append((2 * r + 2, 2 * d) if r % 2 == 0 else (2 * r + 2, 0))
    xc.sort()                                    # by (x, y), circuit.py:129
    zc.sort(key=lambda c: (c[1], c[0]))          # by (y, x), circuit.py:130
    h = (d * d - 1) // 2
    assert len(xc) == h and len(zc) == h

    def data_id(a, b):                           # circuit.py:136-139
        if 1 <= a <= 2 * d - 1 and 1 <= b <= 2 * d - 1 and a % 2 == 1 and b % 2 == 1:
            return ((a - 1) // 2) * d + (b - 1) // 2
        return -1

    def support(c):                              # circuit.py:141-152 (the four diagonal neighbours)
        return sorted(q for q in (data_id(c[0] + dx, c[1] + dy) for dx in (-1, 1) for dy in (-1, 1)) if q >= 0)

    return {"d": d, "h": h, "x_coords": xc, "z_coords": zc,
            "x_supp": [support(c) for c in xc], "z_supp": [support(c) for c in zc]}


def stab_cells(g):
    """encode.py:120-138 (_geometry_maps): the grid cell of a stabiliser = smallest data qubit of its support
    for X; for Z the data qubit of the top row with the largest column."""
    d = g["d"]
    sx = [min(s) for s in g["x_supp"]]
    sz = []
    for s in g["z_supp"]:
        top = min(q // d for q in s)
        sz.append(max(q for q in s if q // d == top))
    return sx, sz


def detector_info(k, g, T, basis):
    """circuit.py:379-409 (detector_layout): detector index -> kind, round, stabiliser, coordinates."""
    h = g["h"]
    gi, s = divmod(int(k), h)
    bk = "X" if basis == "X" else "Z"
    if gi == 0:
        kind, rnd, readout = bk, 0, False
    elif gi == 2 * T - 1:
        kind, rnd, readout = bk, T, True
    elif gi % 2 == 1:
        kind, rnd, readout = "X", (gi + 1) // 2, False
    else:
        kind, rnd, readout = "Z", gi // 2, False
    x, y = (g["x_coords"] if kind == "X" else g["z_coords"])[s]
    return {"det": int(k), "kind": kind, "round": rnd, "stab": s, "x": x, "y": y, "readout": readout}


def data_xy(q, d):
    return 2 * (q // d) + 1, 2 * (q % d) + 1     # circuit.py:16


def flattened_instructions(d, T, basis):
    """Names of the instructions of the flattened memory circuit with every noise channel present, in
    order, with (round, stage): the structure of circuit.py:223-337 (circuit_text).  Used only to say in
    which round and after which CNOT layer a stored 'flattened instruction <k>' lies."""
    h = (d * d - 1) // 2
    out = []
    out += [("R" + basis, None, "data preparation"), (("Z" if basis == "X" else "X") + "_ERROR", None,
                                                       "data preparation error")]

    def rnd(kind, t):
        L = []
        noisy = kind != "final"
        if kind == "first":
            L += [("RX", t, "ancilla preparation"), ("Z_ERROR", t, "X-ancilla preparation error"),
                  ("RZ", t, "ancilla preparation"), ("X_ERROR", t, "Z-ancilla preparation error")]
        elif kind == "bulk":
            L += [("Z_ERROR", t, "X-ancilla preparation error"), ("X_ERROR", t, "Z-ancilla preparation error")]
        else:
            L += [(("Z" if basis == "X" else "X") + "_ERROR", t, "data error before the final round")]
        L.append(("TICK", t, ""))
        for li in range(4):
            L.append(("CX", t, "CNOT layer %d" % (li + 1,)))
            if noisy:
                L.append(("PAULI_CHANNEL_2", t, "two-qubit Pauli channel after CNOT layer %d of 4" % (li + 1,)))
                L.append(("PAULI_CHANNEL_1", t, "idle Pauli channel during CNOT layer %d of 4" % (li + 1,)))
            L.append(("TICK", t, ""))
        L.append(("TICK", t, ""))
        if noisy:
            L.append(("Z_ERROR", t, "X-ancilla measurement error"))
        L.append(("MRX", t, "X-ancilla measurement"))
        if noisy:
            L.append(("X_ERROR", t, "Z-ancilla measurement error"))
        L.append(("MRZ", t, "Z-ancilla measurement"))
        if noisy:
            L.append(("PAULI_CHANNEL_1", t, "data idle channel after the ancilla measurement"))
        return L

    out += rnd("first", 0)
    out += [("DETECTOR", 0, "")] * h
    for t in range(1, T - 1):
        out += rnd("bulk", t)
        out += [("DETECTOR", t, "")] * (2 * h)
    out += rnd("final", T - 1)
    out += [("DETECTOR", T - 1, "")] * (2 * h)
    out += [("M" + basis, None, "final data measurement")]
    out += [("DETECTOR", T, "")] * h
    out += [("OBSERVABLE_INCLUDE", None, "")]
    return out


# ---------------------------------------------------------------------------------------------------------
# parsing of the stored text fields
# ---------------------------------------------------------------------------------------------------------

RE_DET = re.compile(r"^D(\d+)\((X|Z)-stab (\d+) @\((\d+),(\d+)\), round (\d+)\)$")
RE_DET_RO = re.compile(r"^D(\d+)\(readout (X|Z)-stab (\d+)\)$")
RE_DCORR = re.compile(r"^(X|Z) correction on data qubit (\d+) \(row (\d+), col (\d+)\), round (\d+)"
                      r"( \[read by the runner without effect: not a decision\])?$")
RE_MFLIP = re.compile(r"^measurement flip of (X|Z) stabiliser (\d+) \(cell row (\d+), col (\d+)\), round (\d+)$")
RE_FAULT = re.compile(r"^((?:[XYZ]\d+ ?)+) at flattened instruction (\d+) \((\w+)\)$")


def parse_det(text, g, basis):
    """'D85(Z-stab 5 @(2,4), round 1)' (scan_weight1.py:56-61) -> dict; checked against the closed form."""
    m = RE_DET.match(text)
    if m:
        k, kind, s, x, y, rnd = m.group(1, 2, 3, 4, 5, 6)
        info = detector_info(int(k), g, T, basis)
        stored = {"det": int(k), "kind": kind, "round": int(rnd), "stab": int(s), "x": int(x), "y": int(y),
                  "readout": False}
        if stored != info:
            raise AssertionError("stored detector text %r disagrees with circuit.py's layout %r" % (text, info))
        return info
    m = RE_DET_RO.match(text)
    if m:
        info = detector_info(int(m.group(1)), g, T, basis)
        if not info["readout"] or info["kind"] != m.group(2) or info["stab"] != int(m.group(3)):
            raise AssertionError("stored readout detector text %r disagrees with the layout %r" % (text, info))
        return info
    raise ValueError("cannot parse detector text %r" % (text,))


def parse_decision(text, g, cells):
    m = RE_DCORR.match(text)
    if m:
        pauli, q, i, j, rnd, ro = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)), m.group(6)
        if q != i * g["d"] + j:
            raise AssertionError("decision %r: q != row*d + col" % (text,))
        x, y = data_xy(q, g["d"])
        return {"type": "data", "pauli": pauli, "q": q, "row": i, "col": j, "round": rnd, "x": x, "y": y,
                "read_only": bool(ro), "text": text}
    m = RE_MFLIP.match(text)
    if m:
        kind, s, i, j, rnd = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
        cell = (cells[0] if kind == "X" else cells[1])[s]
        if cell != i * g["d"] + j:
            raise AssertionError("decision %r: the stored cell is not encode.py's cell of that stabiliser" % (text,))
        x, y = (g["x_coords"] if kind == "X" else g["z_coords"])[s]
        return {"type": "mflip", "kind": kind, "stab": s, "row": i, "col": j, "round": rnd, "x": x, "y": y,
                "read_only": False, "text": text}
    raise ValueError("cannot parse decision text %r" % (text,))


def parse_fault(text, g, basis, flat):
    m = RE_FAULT.match(text)
    if not m:
        raise ValueError("cannot parse representative fault %r" % (text,))
    n, h = g["d"] * g["d"], g["h"]
    paulis = []
    for tok in m.group(1).split():
        letter, q = tok[0], int(tok[1:])
        if q < n:
            x, y = data_xy(q, g["d"])
            paulis.append({"pauli": letter, "qubit": q, "role": "data", "x": x, "y": y})
        elif q < n + h:                              # circuit.py:17, 159
            x, y = g["x_coords"][q - n]
            paulis.append({"pauli": letter, "qubit": q, "role": "X ancilla", "stab": q - n, "x": x, "y": y})
        else:                                        # circuit.py:18, 160
            x, y = g["z_coords"][q - n - h]
            paulis.append({"pauli": letter, "qubit": q, "role": "Z ancilla", "stab": q - n - h, "x": x, "y": y})
    off, gate = int(m.group(2)), m.group(3)
    name, rnd, stage = flat[off]
    if name != gate:
        raise AssertionError("flattened instruction %d is %s in my reconstruction of circuit.py:223-337, the "
                             "stored text says %s" % (off, name, gate))
    return {"text": text, "paulis": paulis, "instruction_offset": off, "gate": gate,
            "round_of_the_fault (derived)": rnd, "stage (derived)": stage}


# ---------------------------------------------------------------------------------------------------------
# consistency check: the runner's linear post-processing on the STORED symptom and STORED decisions
# ---------------------------------------------------------------------------------------------------------

def residual_from_stored(symptom_dets, decisions, g, basis):
    """pipeline.py:46-86 (postprocess) with encode.py:172-195 (masked syndromes), on stored 0/1 values only.
    Returns (pre_L, sorted residual detector indices)."""
    d, h = g["d"], g["h"]
    n = d * d
    ndet = 2 * T * h
    dets = [0] * ndet
    for k in symptom_dets:
        dets[k] ^= 1
    grp = [dets[i * h:(i + 1) * h] for i in range(2 * T)]
    x_syn = [[0] * h for _ in range(T)]
    z_syn = [[0] * h for _ in range(T)]
    if basis == "X":                                  # encode.py:181-186
        x_syn[0] = list(grp[0])
        for t in range(1, T):
            x_syn[t] = list(grp[2 * t - 1])
        for t in range(1, T - 1):
            z_syn[t] = list(grp[2 * t])
    else:                                             # encode.py:187-192
        z_syn[0] = list(grp[0])
        for t in range(1, T):
            z_syn[t] = list(grp[2 * t])
        for t in range(1, T - 1):
            x_syn[t] = list(grp[2 * t - 1])
    zc = [[0] * n for _ in range(T)]
    xc = [[0] * n for _ in range(T)]
    sx = [[0] * h for _ in range(T)]
    sz = [[0] * h for _ in range(T)]
    for dec in decisions:                             # encode.py:347-364
        t = dec["round"]
        if dec["type"] == "data":
            (zc if dec["pauli"] == "Z" else xc)[t][dec["q"]] ^= 1
        else:
            (sx if dec["kind"] == "X" else sz)[t][dec["stab"]] ^= 1
    R_X = [[0] * h for _ in range(T)]
    R_Z = [[0] * h for _ in range(T)]
    for t in range(T):
        for s in range(h):
            S_X = sum(zc[t][q] for q in g["x_supp"][s]) & 1          # pipeline.py:67
            S_Z = sum(xc[t][q] for q in g["z_supp"][s]) & 1          # pipeline.py:68
            R_X[t][s] = x_syn[t][s] ^ sx[t][s] ^ S_X ^ (sx[t - 1][s] if t >= 1 else 0)   # pipeline.py:71, 73
            R_Z[t][s] = z_syn[t][s] ^ sz[t][s] ^ S_Z ^ (sz[t - 1][s] if t >= 1 else 0)   # pipeline.py:72, 74
    res = [None] * (2 * T)
    res[0] = R_X[0] if basis == "X" else R_Z[0]                       # pipeline.py:77
    for t in range(1, T):
        res[2 * t - 1] = R_X[t]                                        # pipeline.py:79
        res[2 * t] = R_Z[t]                                            # pipeline.py:80
    res[2 * T - 1] = grp[2 * T - 1]                                    # pipeline.py:81
    flat = [b for grp_ in res for b in grp_]
    if basis == "X":                                                   # pipeline.py:83 (X_L = row 0)
        pre_L = sum(zc[t][q] for t in range(T) for q in range(d)) & 1
    else:                                                              # pipeline.py:85 (Z_L = column 0)
        pre_L = sum(xc[t][q] for t in range(T) for q in range(0, n, d)) & 1
    return pre_L, [k for k, b in enumerate(flat) if b]


# ---------------------------------------------------------------------------------------------------------
# drawing helpers
# ---------------------------------------------------------------------------------------------------------

def plaquette_type(a, b):
    """Type of the stabiliser position (a, b), both even: circuit.py:113-128 give X exactly where
    (a + b) % 4 == 0, also on the edges."""
    return "X" if (a + b) % 4 == 0 else "Z"


def correction_link(pauli, x, y, g):
    """The two stabiliser positions a single-qubit correction toggles (pipeline.py:67-68: a Z correction
    toggles the X stabilisers containing the qubit, an X correction the Z ones).  A position that carries
    no stabiliser is the code boundary."""
    want = "X" if pauli == "Z" else "Z"
    have = set(g["x_coords"] if want == "X" else g["z_coords"])
    ends = []
    for dx in (-1, 1):
        for dy in (-1, 1):
            a, b = x + dx, y + dy
            if plaquette_type(a, b) == want:
                ends.append((a, b, (a, b) in have))
    assert len(ends) == 2
    return ends


# ---------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    kaggle, out_dir = argv[1], argv[2]
    want = argv[3] if len(argv) > 3 else None
    s2 = os.path.join(kaggle, S2_REL)
    s3 = os.path.join(kaggle, S3_REL)
    f_hits = os.path.join(s2, "search_fast_d9", "fast_d9_T9_multi_hits.json")
    f_conf = os.path.join(s2, "confirm_hits", "confirm_hits.csv")
    f_sec1 = os.path.join(s3, "section1_results.json")
    with open(f_hits, encoding="utf-8") as f:
        hits = json.load(f)
    with open(f_sec1, encoding="utf-8") as f:
        sec1 = json.load(f)
    details = hits["details_of_the_first_200_per_basis"]
    three = [r for r in details if len(r["members"]) == 3]
    table = sorted(((r["margin_f64"], "%s:%d" % (r["basis"], r["record"])) for r in three), reverse=True)
    print("3-fault cases with stored details, by decision margin:")
    for mg, cid in table:
        print("   %-9s margin_f64 = %.6f" % (cid, mg))
    if want is None:
        want = table[0][1]
    basis, record = want.split(":")[0], int(want.split(":")[1])
    rec = [r for r in details if r["basis"] == basis and r["record"] == record]
    if len(rec) != 1:
        raise SystemExit("case %s has no stored details in %s" % (want, f_hits))
    rec = rec[0]
    s3rec = [h for h in sec1["hits"] if h["id"] == want]
    if len(s3rec) != 1:
        raise SystemExit("case %s is not in %s" % (want, f_sec1))
    s3rec = s3rec[0]
    conf = []
    with open(f_conf, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["basis"] == basis and int(row["record"]) == record:
                conf.append(row)

    g = geometry(D)
    cells = stab_cells(g)
    flat = flattened_instructions(D, T, basis)
    checks = {}

    # ---- members, symptom, decisions, residual: parsed from the stored text ----
    members = []
    for k, m in enumerate(rec["members"]):
        dets = [parse_det(t, g, basis) for t in m["detectors"]]
        members.append({"number": k + 1, "index": m["index"], "probability": m["probability"],
                        "flips_observable": m["flips_observable"], "detectors": dets,
                        "fault": parse_fault(m["representative_circuit_fault"], g, basis, flat)})
    symptom = [parse_det(t, g, basis) for t in rec["symptom"]]
    residual = [parse_det(t, g, basis) for t in rec["residual_f64"]]
    decisions = [parse_decision(t, g, cells) for t in rec["decisions_f64"] if t != "..."]
    if "..." in rec["decisions_f64"]:
        raise SystemExit("the stored list of decisions of %s is truncated; this case cannot be drawn" % (want,))

    # ---- consistency checks on stored numbers ----
    count = {}
    for m in members:
        for dd in m["detectors"]:
            count[dd["det"]] = count.get(dd["det"], 0) + 1
    xor = sorted(k for k, c in count.items() if c % 2)
    checks["symptom == XOR of the members' detectors"] = xor == sorted(s["det"] for s in symptom)
    checks["symptom_weight"] = rec["symptom_weight"] == len(symptom)
    checks["residual_weight"] = rec["residual_weight"] == len(residual)
    n_dec = sum(1 for dd in decisions if not dd["read_only"])
    checks["n_decisions_on == listed decisions"] = rec["n_decisions_on"] == n_dec
    pre_L, res_calc = residual_from_stored([s["det"] for s in symptom], decisions, g, basis)
    checks["residual recomputed from stored symptom + decisions (pipeline.py:46-86) == stored residual"] = \
        res_calc == sorted(r["det"] for r in residual)
    checks["pre_L recomputed (pipeline.py:82-85) == stored pre_L_f64"] = pre_L == rec["pre_L_f64"]
    obs = int(bool(rec["flips_observable"]))
    xor_obs = sum(1 for m in members if m["flips_observable"]) & 1
    checks["flips_observable == XOR of the members'"] = xor_obs == obs
    checks["session 3 members == session 2 members"] = s3rec["members"] == [m["index"] for m in members]
    checks["session 3 decision_margin_f64 == session 2 margin_f64"] = \
        abs(s3rec["decision_margin_f64"] - rec["margin_f64"]) <= 1e-12 * abs(rec["margin_f64"])
    for p, v in s3rec["r44"].items():
        checks["session 3 r44[%s].events_s == symptom" % p] = v["events_s"] == sorted(s["det"] for s in symptom)
        checks["session 3 r44[%s].events_sp == residual" % p] = v["events_sp"] == sorted(r["det"] for r in residual)
        checks["session 3 r44[%s]: obs, pre_L as session 2" % p] = (v["obs"] == obs and v["pre_L"] == rec["pre_L_f64"])
    bad = [k for k, ok in checks.items() if not ok]
    for k, ok in checks.items():
        print("   check %-95s %s" % (k, "ok" if ok else "FAILED"))
    if bad:
        raise SystemExit("consistency checks failed: %r" % (bad,))

    # ---- rows of the figure ----
    sym_set = set(s["det"] for s in symptom)
    rounds = set(s["round"] for s in symptom) | set(r["round"] for r in residual) | set(dd["round"] for dd in decisions)
    for m in members:
        rounds |= set(dd["round"] for dd in m["detectors"])
    rows = []                                           # (code, layer, t, p, x, y, x2, y2, n)

    def hub_of(m):
        data = [p for p in m["fault"]["paulis"] if p["role"] == "data"]
        p = data[0] if data else m["fault"]["paulis"][0]
        return p["x"], p["y"], p["pauli"]

    for m in members:
        hx, hy, letter = hub_of(m)
        for dd in m["detectors"]:
            rows.append((1, "fault_link", dd["round"], dd["kind"], hx, hy, dd["x"], dd["y"], m["number"]))
        for t in sorted(set(dd["round"] for dd in m["detectors"])):
            rows.append((4, "fault", t, letter, hx, hy, 0, 0, m["number"]))
    seen = set()
    for m in members:
        for dd in m["detectors"]:
            if dd["det"] in sym_set or dd["det"] in seen:
                continue
            seen.add(dd["det"])
            rows.append((2, "flipped_twice", dd["round"], dd["kind"], dd["x"], dd["y"], 0, 0, dd["det"]))
    for s in symptom:
        rows.append((3, "detection_event", s["round"], s["kind"], s["x"], s["y"], 0, 0, s["det"]))
    for dec in decisions:
        if dec["type"] == "data":
            if not dec["read_only"]:
                for (a, b, is_stab) in correction_link(dec["pauli"], dec["x"], dec["y"], g):
                    rows.append((5, "correction_link", dec["round"], dec["pauli"], dec["x"], dec["y"], a, b,
                                 0 if is_stab else 1))
            rows.append((9 if dec["read_only"] else 6,
                         "output_without_effect" if dec["read_only"] else "data_correction",
                         dec["round"], dec["pauli"], dec["x"], dec["y"], 0, 0, dec["q"]))
        else:
            rows.append((7, "measurement_flip", dec["round"], dec["kind"], dec["x"], dec["y"], 0, 0, dec["stab"]))
            if dec["round"] + 1 <= T - 1:
                # pipeline.py:73-74: the flip predicted at round t also enters the residual of round t + 1
                rows.append((10, "measurement_flip_next_round", dec["round"] + 1, dec["kind"], dec["x"], dec["y"],
                             0, 0, dec["stab"]))
                rounds.add(dec["round"] + 1)
    for r in residual:
        rows.append((8, "residual_event", r["round"], r["kind"], r["x"], r["y"], 0, 0, r["det"]))
    rounds = sorted(rounds)
    order = {1: 0, 5: 1, 2: 2, 3: 3, 7: 4, 10: 5, 4: 6, 9: 7, 6: 8, 8: 9}       # drawing order, bottom to top
    rows.sort(key=lambda r: (order[r[0]], r[2], r[8], r[4], r[5], r[6], r[7]))

    os.makedirs(out_dir, exist_ok=True)
    # columns: code (what to draw, see fig_case.tex), layer (the same in words), t (round of the panel),
    # p (Pauli letter or check type), x, y (circuit.py coordinates), x2, y2 (second end of a link, else 0),
    # n (fault number, detector index, qubit index, check index, or the boundary flag of a link)
    f_csv = os.path.join(out_dir, "fig_case_data.csv")
    with open(f_csv, "w", encoding="ascii", newline="\n") as f:
        f.write("code,layer,t,p,x,y,x2,y2,n\n")
        for r in rows:
            f.write(",".join(("%g" % v) if isinstance(v, float) else str(v) for v in r) + "\n")
    f_par = os.path.join(out_dir, "fig_case_params.tex")
    with open(f_par, "w", encoding="ascii", newline="\n") as f:
        # (the file carries no comment: the memory basis fixes the observable, Z_L on column 0 or X_L on row 0
        # (circuit.py:21, 155-156), and there is one panel per round with an event, a decision or a residual event)
        f.write("\\def\\FCcase{%s}%%\n" % (want,))
        f.write("\\def\\FCd{%d}%%\n" % (D,))
        f.write("\\def\\FCbasis{%s}%%\n" % (basis,))
        f.write("\\def\\FCrounds{%s}%%\n" % (",".join(str(t) for t in rounds),))
        f.write("\\def\\FCnpanels{%d}%%\n" % (len(rounds),))

    src = {
        "case": want, "model": "Fast (NVIDIA Ising-Decoding pre-decoder, open weights)", "d": D, "T": T, "basis": basis,
        "selection": "largest margin_f64 among the 3-fault cases with stored details" if len(argv) <= 3 else "asked",
        "three_fault_cases_by_margin": [{"case": c, "margin_f64": mg} for mg, c in table],
        "files_read (relative to L_decoder_audit/kaggle)": dict(
            (name, {"path": os.path.relpath(path, kaggle).replace(os.sep, "/"), "sha256": sha256_file(path)})
            for name, path in (("session2_hits", f_hits), ("session2_confirm", f_conf), ("session3_section1", f_sec1))),
        "stored_session2_record": rec,
        "stored_session3": {k: s3rec[k] for k in ("id", "members", "decision_margin_f64", "pre_L", "demonstrated_at",
                                                 "r42", "r44", "reevaluation") if k in s3rec},
        "stored_session3_r43_summary": {k: s3rec["r43"][k] for k in ("holds", "min_abs_centre", "min_gap", "max_radius",
                                                                    "n_certified_positive", "n_certified_negative",
                                                                    "n_decision_voxels", "n_uncertain") if k in s3rec["r43"]},
        "stored_session2_nvidia_module": conf,
        "parsed": {"members": members, "symptom": symptom, "decisions": decisions, "residual": residual,
                   "panels_rounds": rounds},
        "derived_not_stored": {
            "fault round and stage": "from the flattened instruction offset and the structure of circuit.py:223-337",
            "coordinates of data qubits": "q = i*d + j at (2i+1, 2j+1), circuit.py:16",
            "correction links": "the stabiliser positions a data correction toggles, pipeline.py:67-68 with circuit.py:141-152",
            "measurement_flip_next_round": "a measurement flip predicted at round t enters the residual of rounds t and t+1, pipeline.py:71-74",
        },
        "consistency_checks": checks,
        "pre_L_recomputed": pre_L, "residual_recomputed": res_calc,
    }
    f_src = os.path.join(out_dir, "fig_case_source.json")
    with open(f_src, "w", encoding="utf-8", newline="\n") as f:
        json.dump(src, f, indent=1, sort_keys=True)
        f.write("\n")
    print("case %s: panels (rounds) %s; %d rows -> %s" % (want, rounds, len(rows), f_csv))
    for m in members:
        fa = m["fault"]
        print("   fault %d = mechanism %d: %s | round %s, %s | detectors %s"
              % (m["number"], m["index"], fa["text"], fa["round_of_the_fault (derived)"], fa["stage (derived)"],
                 ["%s(%d,%d)@t=%d" % (dd["kind"], dd["x"], dd["y"], dd["round"]) for dd in m["detectors"]]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
