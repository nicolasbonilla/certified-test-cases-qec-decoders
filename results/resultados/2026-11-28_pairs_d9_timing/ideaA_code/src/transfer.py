#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
transfer.py -- the image of a case (a set of mechanisms of the undecomposed detector error model) in
another circuit, at the level of CIRCUIT FAULTS, as PLAN_SESION_3.md fixes it:

  section 2 (transfer to d' = 11, 13, T = d'):
    "Each fault of the case is a circuit-level fault (a Pauli on given qubits at a given instruction of a
    given round).  Its image in the code of distance d' is the same Pauli at the qubits with the same
    coordinates relative to the corner of the patch nearest to the centre of the case's bounding box (the
    corner is the same for all faults of the case), at the same round and the same position of the
    instruction inside the round.  If an image falls outside the patch or onto a different gate, the
    transfer is "not possible" (counted).  The image of the case is the set of mechanisms of the d'
    circuit that contain those faults; if a fault maps to no unique mechanism, the transfer is "not
    possible"."
  section 4 (translations in time at d = 9): "the same faults one round earlier or later, every shift
    that keeps all faults inside rounds 1..T-1".  This is the same map with d' = d and a round shift.
  section 6, precision of 2026-11-19 (the author's decision): "a fault in the final round of the d = 9
    circuit maps to the final round of the d' circuit; every other round keeps its number" (map_round).
    In circuit.py the final round is round T-1 (round_lines('final'): the data measurement error, noiseless
    CNOTs, no ancilla measurement error), followed by the final data measurement, "round T" here; both map
    to their counterparts T'-1 and T' of the d' circuit.  Rounds 0..T-2 keep their number.  A translation in
    time (d' = d, shift dr != 0) is r + dr, as before.

HOW IT IS DONE (nothing here is assumed about Stim's instruction counts; every check is made on the
circuits themselves)
  * The fault of a member mechanism is Stim's own representative circuit error of that mechanism
    (circuit.FaultInjector: explain_detector_error_model_errors with reduce_to_one_representative_error,
    the representative session 2's fault injection used): the Pauli product, the instruction (its offset
    in the flattened circuit, its name, its arguments) and the targets of the gate application it sits
    on (stim's instruction_targets.targets_in_range: one qubit, or the pair of a two-qubit channel).
  * Rounds and positions (CircuitLayout): in the flattened circuit, every instruction that is not an
    annotation (DETECTOR, OBSERVABLE_INCLUDE, QUBIT_COORDS, SHIFT_COORDS) belongs to a round; round t
    ends with its measurement of the Z ancillas (MRZ) and the noise instructions that follow it before
    the next annotation (circuit.py writes the detectors of round t right after them).  The data
    preparation before round 0 belongs to round 0; the final data measurement is "round T".  The
    position of an instruction is its index among the non-annotation instructions of its round.  The
    layout checks that there are T measurement rounds.
  * Coordinates: circuit.geometry (data qubit q = i d + j at (2i+1, 2j+1), ancillas at their plaquette
    centres).  The four corners of a patch are (0,0), (0,2d), (2d,0), (2d,2d).  The corner nearest to the
    centre of the bounding box of the qubits the case's Pauli products act on (Euclidean; a tie goes to
    the first in that order).  A coordinate relative to a corner at 0 is unchanged; relative to a corner
    at 2d it moves by 2(d' - d) (a translation, so X and Z plaquettes stay X and Z: d' - d is even).
  * The image of a fault: the instruction at (map_round(round), same position) of the target circuit; it
    must have the same name and the same arguments (else "a different gate"); every qubit of the gate
    application must have an image of the same kind (data, X ancilla, Z ancilla; else "outside the
    patch" or "a qubit of another kind"); the image qubits must be one target group of that instruction
    (aligned pairs for a two-qubit channel; else "a different gate").
  * The mechanism that contains an image fault: the fault is put alone into the noiseless target circuit
    (circuit.FaultInjector.measure) and its detection events and observable flip are looked up among the
    target model's mechanisms (unique by construction of the undecomposed model).  No symptom at all, or
    a symptom that is no mechanism: "not possible".  Two faults of a case with the same image mechanism:
    "not possible".  Then (confirm_with_explanation) Stim's own explanation of the target model, filtered
    to the image mechanisms (reduce_to_one_representative_error=False, every circuit location), must list
    the image fault under that mechanism; and the image faults put together give the XOR of the image
    mechanisms' symptoms (two independent paths, as session 2's check).

Nothing from NVIDIA is imported.  numpy and stim (through circuit.py).
"""
from __future__ import annotations

import numpy as np
import stim

import circuit

ANNOTATIONS = frozenset(["DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"])
# circuit.py writes "MRZ" for the Z ancillas; Stim reports it under its canonical name "MR" (circuit.py's own
# gate lists use "MR", "R", "M"); both spellings are accepted
ROUND_END_MEASUREMENTS = frozenset(["MR", "MRZ"])
CORNER_NAMES = ("(0,0)", "(0,2d)", "(2d,0)", "(2d,2d)")


class CircuitLayout(object):
    """Round and position inside the round of every instruction of the flattened circuit."""

    def __init__(self, circ, T):
        self.flat = circ.flattened()
        self.insts = [inst for inst in self.flat]
        self.round_of = []
        self.pos_of = []
        self.index = {}
        rnd, pos, after_mrz, n_mrz = 0, 0, False, 0
        for k, inst in enumerate(self.insts):
            name = inst.name
            if name in ANNOTATIONS:
                if after_mrz:
                    rnd += 1
                    pos = 0
                    after_mrz = False
                self.round_of.append(None)
                self.pos_of.append(None)
                continue
            self.round_of.append(rnd)
            self.pos_of.append(pos)
            self.index[(rnd, pos)] = k
            pos += 1
            if name in ROUND_END_MEASUREMENTS:
                after_mrz = True
                n_mrz += 1
        if n_mrz != int(T) or rnd != int(T):
            raise AssertionError("circuit layout: %d measurement rounds (MRZ) and last round %d; expected T = %d"
                                 % (n_mrz, rnd, int(T)))
        self.T = int(T)

    def instruction(self, k):
        return self.insts[int(k)]

    def signature(self, k):
        inst = self.insts[int(k)]
        return inst.name, [float(a) for a in inst.gate_args_copy()]

    def qubit_targets(self, k):
        out = []
        for t in self.insts[int(k)].targets_copy():
            if not t.is_qubit_target:
                raise AssertionError("instruction %d (%s) has a non-qubit target %r" % (k, self.insts[k].name, t))
            out.append(int(t.value))
        return out


def qubit_maps(d):
    """(coords {qubit: (x, y)}, kind {qubit: 'data' / 'X' / 'Z'}, inverse {(x, y): qubit})."""
    g = circuit.geometry(d)
    coords, kind = {}, {}
    for q in range(g.n_data):
        i, j = divmod(q, d)
        coords[q] = (2 * i + 1, 2 * j + 1)
        kind[q] = "data"
    for k in range(g.h):
        coords[int(g.x_ids[k])] = (int(g.x_coords[k][0]), int(g.x_coords[k][1]))
        kind[int(g.x_ids[k])] = "X"
        coords[int(g.z_ids[k])] = (int(g.z_coords[k][0]), int(g.z_coords[k][1]))
        kind[int(g.z_ids[k])] = "Z"
    inverse = dict((c, q) for q, c in coords.items())
    if len(inverse) != len(coords):
        raise AssertionError("two qubits share a coordinate at d=%d" % (d,))
    return coords, kind, inverse


def corners(d):
    return [(0, 0), (0, 2 * d), (2 * d, 0), (2 * d, 2 * d)]


def nearest_corner(points, d):
    """Index (0..3) of the corner nearest to the centre of the bounding box of the points."""
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    best = None
    for i, (x0, y0) in enumerate(corners(d)):
        dist2 = (cx - x0) ** 2 + (cy - y0) ** 2
        if best is None or dist2 < best[0]:
            best = (dist2, i)
    return best[1], (cx, cy)


def map_coord(c, corner_index, d_src, d_dst):
    """Coordinate relative to the corner, carried to the patch of distance d_dst."""
    x, y = int(c[0]), int(c[1])
    cx, cy = corners(d_src)[int(corner_index)]
    shift = 2 * (int(d_dst) - int(d_src))
    return (x if cx == 0 else x + shift, y if cy == 0 else y + shift)


class CodeFrame(object):
    """Everything the map needs about one circuit: a search_multi.BasisState (circuits at both p, the
    mechanisms of the undecomposed model at its reference p, the fault injector), the layout and the
    coordinates."""

    def __init__(self, st):
        self.st = st
        self.d, self.T, self.basis = int(st.d), int(st.T), st.basis
        self.circ = st.circuits[st.ref_p]
        self.layout = CircuitLayout(self.circ, self.T)
        self.coords, self.kind, self.inverse = qubit_maps(self.d)
        self.injector = st.injector()
        if set(self.injector.by_key.keys()) != set(st.index_of.keys()):
            raise AssertionError("d=%d basis %s: Stim's explained errors and the undecomposed model list different "
                                 "symptom sets" % (self.d, self.basis))
        self._fault_cache = {}
        self._image_cache = {}

    def representative_fault(self, m):
        """The representative circuit fault of mechanism m (Stim's, as session 2's fault injection)."""
        m = int(m)
        r = self._fault_cache.get(m)
        if r is None:
            loc = self.injector.by_key[self.st.ref.key(m)]
            r = fault_from_location(self, loc)
            self._fault_cache[m] = r
        return r

    def mechanism_of(self, offset, paulis):
        """(mechanism index, None) or (None, reason) for one circuit fault of this circuit."""
        key = (int(offset), tuple(sorted((str(a), int(q)) for a, q in paulis)))
        r = self._image_cache.get(key)
        if r is None:
            dets, obs = self.injector.measure([(int(offset), [(a, int(q)) for a, q in paulis])])
            sym = (tuple(int(x) for x in np.flatnonzero(dets)), tuple(int(x) for x in np.flatnonzero(obs)))
            if not sym[0] and not sym[1]:
                r = (None, "the image fault has no symptom (no detection event, no logical flip): no mechanism")
            elif sym not in self.st.index_of:
                r = (None, "no mechanism of the target model has the symptom of the image fault")
            else:
                r = (int(self.st.index_of[sym]), None)
            self._image_cache[key] = r
        return r


def fault_from_location(frame, loc):
    """A circuit fault as a plain dict, from a stim CircuitErrorLocation of frame's flattened circuit."""
    k, paulis = frame.injector.location_fault(loc)
    tr = loc.instruction_targets
    gate_qubits = []
    for t in tr.targets_in_range:
        gt = getattr(t, "gate_target", t)
        gate_qubits.append(int(gt.value))
    name, args = frame.layout.signature(k)
    return {"offset": int(k), "round": frame.layout.round_of[k], "position": frame.layout.pos_of[k], "gate": name,
            "args": args, "gate_qubits": gate_qubits, "paulis": [(str(a), int(q)) for a, q in paulis],
            "range_start": int(tr.target_range_start)}


def describe_fault(frame, f):
    return {"round": f["round"], "position_in_round": f["position"], "instruction_offset": f["offset"],
            "gate": f["gate"], "args": f["args"],
            "gate_qubits": [{"qubit": q, "kind": frame.kind[q], "coords": list(frame.coords[q])} for q in f["gate_qubits"]],
            "pauli": " ".join("%s%d" % (a, q) for a, q in f["paulis"])}


def map_round(r, T_src, T_dst, dround=0):
    """The round of the image of a fault of round r (PLAN_SESION_3.md section 2 and its precision of 2026-11-19,
    section 6).  dround != 0 (a translation in time at the same distance, section 4): r + dround.  dround = 0:
    the final round T_src - 1 and the final data measurement T_src go to T_dst - 1 and T_dst; every other round
    keeps its number."""
    r, T_src, T_dst, dround = int(r), int(T_src), int(T_dst), int(dround)
    if dround != 0:
        return r + dround
    if r >= T_src - 1:
        return r + (T_dst - T_src)
    return r


def image_fault(f, src, dst, corner_index, dround):
    """(image fault dict, None) or (None, reason)."""
    r = map_round(f["round"], src.T, dst.T, dround)
    k2 = dst.layout.index.get((r, f["position"]))
    if k2 is None:
        return None, "no instruction at round %d, position %d of the target circuit" % (r, f["position"])
    name2, args2 = dst.layout.signature(k2)
    if name2 != f["gate"] or args2 != list(f["args"]):
        return None, ("a different gate: round %d position %d is %s%r in the target circuit, %s%r in the source"
                      % (r, f["position"], name2, args2, f["gate"], list(f["args"])))
    qmap = {}
    for q in list(f["gate_qubits"]) + [q for _a, q in f["paulis"]]:
        if q in qmap:
            continue
        c2 = map_coord(src.coords[q], corner_index, src.d, dst.d)
        q2 = dst.inverse.get(c2)
        if q2 is None:
            return None, "outside the patch: qubit %d at %r has no image at %r" % (q, src.coords[q], c2)
        if dst.kind[q2] != src.kind[q]:
            return None, "a qubit of another kind: %s qubit %d maps onto %s qubit %d" % (src.kind[q], q, dst.kind[q2], q2)
        qmap[q] = q2
    gate2 = [qmap[q] for q in f["gate_qubits"]]
    targets2 = dst.layout.qubit_targets(k2)
    n = len(gate2)
    if n < 1 or not any(targets2[s:s + n] == gate2 for s in range(0, len(targets2) - n + 1, n)):
        return None, ("a different gate: the image qubits %r are not a target group of %s at round %d position %d"
                      % (gate2, name2, r, f["position"]))
    return {"offset": int(k2), "round": r, "position": f["position"], "gate": name2, "args": args2,
            "gate_qubits": gate2, "paulis": [(a, qmap[q]) for a, q in f["paulis"]]}, None


def image_of_set(src, dst, members, corner_index=None, dround=0):
    """The image of a set of mechanisms of src in dst.  corner_index None: the nearest corner of the case
    (section 2); for a translation in time (d' = d) the corner does not matter.  Returns a dict:
    possible (bool), reason, corner, members (sorted image mechanisms), faults, image_faults."""
    members = [int(m) for m in members]
    faults = [src.representative_fault(m) for m in members]
    pts = [src.coords[q] for f in faults for _a, q in f["paulis"]]
    if corner_index is None:
        corner_index, centre = nearest_corner(pts, src.d)
    else:
        centre = None
    out = {"possible": False, "reason": None, "corner": CORNER_NAMES[int(corner_index)], "corner_index": int(corner_index),
           "bounding_box_centre": None if centre is None else [centre[0], centre[1]], "dround": int(dround),
           "source_members": members, "faults": [describe_fault(src, f) for f in faults], "members": None,
           "image_faults": None, "member_map": None}
    imgs, mechs = [], []
    for m, f in zip(members, faults):
        img, why = image_fault(f, src, dst, corner_index, dround)
        if img is None:
            out["reason"] = "fault of mechanism %d: %s" % (m, why)
            return out
        mech, why = dst.mechanism_of(img["offset"], img["paulis"])
        if mech is None:
            out["reason"] = "fault of mechanism %d: %s" % (m, why)
            return out
        imgs.append(img)
        mechs.append(mech)
    if len(set(mechs)) != len(mechs):
        out["reason"] = "two faults of the case have the same image mechanism"
        return out
    # two independent paths: all image faults together against the XOR of the image mechanisms
    d1, o1 = circuit.symptom_xor(dst.st.ref, mechs)
    d2, o2 = dst.injector.measure([(g["offset"], g["paulis"]) for g in imgs])
    if not (np.array_equal(d1, d2) and np.array_equal(o1, o2)):
        raise AssertionError("image of %r at d=%d: the image faults together do not give the XOR of the image "
                             "mechanisms (fault injection %r, model %r)"
                             % (members, dst.d, np.flatnonzero(d2).tolist(), np.flatnonzero(d1).tolist()))
    out.update({"possible": True, "members": sorted(mechs), "member_map": [[m, g] for m, g in zip(members, mechs)],
                "image_faults": [describe_fault(dst, g) for g in imgs],
                "_image_locations": [(g["offset"], tuple(sorted(g["paulis"]))) for g in imgs]})
    return out


def _dem_filter(st, mechs):
    lines = []
    for m in sorted(set(int(x) for x in mechs)):
        dets, obs = st.ref.key(m)
        targets = ["D%d" % (k,) for k in dets] + ["L%d" % (o,) for o in obs]
        lines.append("error(0.125) " + " ".join(targets))
    return stim.DetectorErrorModel("\n".join(lines) + "\n")


def listed_locations(frame, mechs):
    """{mechanism: set of (offset, sorted Pauli product)} of every circuit location Stim's explanation lists
    for the given mechanisms of frame (reduce_to_one_representative_error=False)."""
    mechs = sorted(set(int(m) for m in mechs))
    out = dict((m, set()) for m in mechs)
    if not mechs:
        return out
    expl = frame.injector.flat.explain_detector_error_model_errors(
        dem_filter=_dem_filter(frame.st, mechs), reduce_to_one_representative_error=False)
    for ex in expl:
        dset, oset = set(), set()
        for term in ex.dem_error_terms:
            t = term.dem_target
            if t.is_relative_detector_id():
                dset ^= {int(t.val)}
            elif t.is_logical_observable_id():
                oset ^= {int(t.val)}
        key = (tuple(sorted(dset)), tuple(sorted(oset)))
        m = frame.st.index_of.get(key)
        if m is None or m not in out:
            continue
        for loc in ex.circuit_error_locations:
            try:
                k, paulis = frame.injector.location_fault(loc)
            except AssertionError:
                continue
            out[m].add((int(k), tuple(sorted((str(a), int(q)) for a, q in paulis))))
    return out


def confirm_with_explanation(dst, results):
    """For every possible image in results (dicts of image_of_set into dst): Stim's explanation of dst must
    list each image fault under its image mechanism.  Sets 'explanation_confirms' on each result; an image
    that is not confirmed becomes "not possible" (with the reason).  Returns (the number not confirmed,
    the listing of dst's image mechanisms, reusable by alternatives_information)."""
    todo = [r for r in results if r.get("possible")]
    listed = listed_locations(dst, [m for r in todo for _s, m in r["member_map"]])
    bad = 0
    for r in todo:
        ok = True
        for (_src_m, m), loc in zip(r["member_map"], r["_image_locations"]):
            if loc not in listed.get(m, set()):
                ok = False
        r["explanation_confirms"] = ok
        if not ok:
            bad += 1
            r["possible"] = False
            r["reason"] = ("Stim's explanation of the target model does not list an image fault under the mechanism of "
                           "its symptom")
            r["members"] = None
    return bad, listed


REASON_CLASSES = (
    ("outside the patch", "outside the patch"),
    ("a qubit of another kind", "a qubit of another kind"),
    ("no instruction at round", "no instruction at that round and position"),
    ("a different gate", "a different gate"),
    ("has no symptom", "the image fault has no symptom"),
    ("no mechanism of the target model", "no mechanism has the image's symptom"),
    ("same image mechanism", "two faults with the same image mechanism"),
    ("explanation of the target model does not list", "not confirmed by Stim's explanation"),
)


def reason_class(reason):
    """The category of a 'not possible' reason (for the counts of the summaries)."""
    text = str(reason or "")
    for key, name in REASON_CLASSES:
        if key in text:
            return name
    return "other: " + text[:80]


def strip_private(r):
    """The result without the fields used only inside this module."""
    return dict((k, v) for k, v in r.items() if not k.startswith("_"))


def alternatives_information(src, dst, result, listed_src, listed_dst):
    """Information only: for each member, how many circuit locations Stim lists for its mechanism at the
    source, and how many of their images (same corner and shift) are listed under the same image mechanism.
    listed_src / listed_dst: listed_locations of the members at the source and of the images at the target
    (computed once for all the cases of a circuit)."""
    if not result.get("possible"):
        return None
    src_listed = listed_src
    out = []
    for s, m in result["member_map"]:
        n_alt = n_same = n_unmapped = 0
        for (k, paulis) in sorted(src_listed.get(s, ())):
            n_alt += 1
            f = {"offset": k, "round": src.layout.round_of[k], "position": src.layout.pos_of[k],
                 "gate": src.layout.signature(k)[0], "args": src.layout.signature(k)[1],
                 "paulis": list(paulis), "gate_qubits": sorted(set(q for _a, q in paulis))}
            if src.layout.signature(k)[0] in ("PAULI_CHANNEL_2", "DEPOLARIZE2"):
                f["gate_qubits"] = None
            img = None
            if f["gate_qubits"] is not None:
                img, _why = image_fault(f, src, dst, result["corner_index"], result["dround"])
            if img is None:
                n_unmapped += 1
                continue
            if (img["offset"], tuple(sorted(img["paulis"]))) in listed_dst.get(m, set()):
                n_same += 1
        out.append({"member": s, "image": m, "locations_at_source": n_alt, "images_listed_under_the_same_mechanism": n_same,
                    "not_mapped (two-qubit channels and images outside the rule)": n_unmapped})
    return out
