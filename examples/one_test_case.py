#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
one_test_case.py -- one certified test case, step by step.

    pip install numpy==2.1.3 stim==1.16.0 pymatching==2.4.0
    python -B examples/one_test_case.py                                   # the three-fault set of the paper's Fig. 3
    python -B examples/one_test_case.py --file data/certified_fast_d17.json --label d17:X:7848    # the set of Fig. 4
    python -B examples/one_test_case.py --list                            # the labels of a file, smallest sets first

What is computed here, from the circuit: the syndrome of the fault set, its logical flip, and both runs of
PyMatching (on the syndrome, and on what the pre-decoder leaves of it).
What is read from the record: what the pre-decoder did (its residual syndrome and its logical frame; running the
network needs NVIDIA's weight file, see docs/REPRODUCE.md, level 2) and the three certificates.
No weight file and no graphics card are needed.
"""
import argparse
import json
import os
import sys

TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TOP, "src"))


def describe(layout, k):
    kind = "readout" if layout["readout"][k] else "XZ"[int(layout["kind"][k])] + " check"
    return "detector %d: %s at (%d, %d), round %d" % (k, kind, layout["x"][k], layout["y"][k], layout["round"][k])


def main():
    ap = argparse.ArgumentParser(description="One certified test case, step by step.")
    ap.add_argument("--file", default="data/certified_fast_d9.json", help="a file data/certified_*.json")
    ap.add_argument("--label", default=None, help="label of the set (default: Z:11602 in the default file, else the first set)")
    ap.add_argument("--p", default=None, choices=["0.003", "0.006"], help="default: the largest p at which the set is certified")
    ap.add_argument("--list", action="store_true", help="print the labels of the file and stop")
    a = ap.parse_args()
    path = a.file if os.path.isabs(a.file) else os.path.join(TOP, *a.file.replace("\\", "/").split("/"))
    with open(path, encoding="utf-8") as f:
        head = json.load(f)
    sets = head["sets"]
    if a.list:
        for s in sorted(sets, key=lambda s: (s["n_faults"], s["label"])):
            print("%-22s %d faults, certified at p = %s" % (s["label"], s["n_faults"], ", ".join(s["certified_at"])))
        return 0
    label = a.label or ("Z:11602" if os.path.basename(path) == "certified_fast_d9.json" else sets[0]["label"])
    found = [s for s in sets if s["label"] == label]
    if not found:
        sys.exit("no set %r in %s (try --list)" % (label, a.file))
    s = found[0]
    p = a.p or max(s["certified_at"])
    if p not in s["certified_at"]:
        sys.exit("the set %s is not certified at p = %s (it is at %s)" % (label, p, ", ".join(s["certified_at"])))
    try:
        import numpy as np
        import pymatching
        import circuit
    except ImportError as exc:
        sys.exit("this example needs numpy, stim and pymatching (%s): pip install numpy==2.1.3 stim==1.16.0 pymatching==2.4.0" % exc)

    d, T, basis = head["distance"], head["rounds"], s["basis"]
    print("Certified test case %s: %s model, distance %d, %d rounds, %s-basis memory, %d faults"
          % (label, head["model"].capitalize(), d, T, basis, s["n_faults"]))
    print("(half the distance is %.1f)" % (d / 2.0))

    # the mechanism index is defined on the circuit at p = 0.006, whatever p the matcher is built with
    reference = circuit.build_circuit(d, T, basis, p=0.006)
    mechs = circuit.mechanisms_from_dem(circuit.dem_plain(reference))
    layout = circuit.detector_layout(d, T, basis)

    print("\n1. The faults: %d mechanisms of the detector error model of the circuit" % len(s["members"]))
    stored = s.get("member_faults") or [None] * len(s["members"])
    for i, m in enumerate(s["members"]):
        print("   fault %d = mechanism %d: flips detectors %s%s" % (i + 1, m, list(mechs.dets[m]),
                                                                    ", and the logical observable" if mechs.obs[m] else ""))
        text = (stored[i] or {}).get("representative_circuit_fault")
        if isinstance(text, str):
            print("      one circuit fault with this effect: %s" % text)

    dets, obs = circuit.symptom_xor(mechs, s["members"])
    events = [int(k) for k in np.flatnonzero(dets)]
    flip = int(obs[0])
    print("\n2. Their syndrome: %d detection events (computed here; equal to the stored one: %s)"
          % (len(events), "yes" if events == s["syndrome"] and flip == s["logical_flip"] else "NO"))
    for k in events:
        print("   " + describe(layout, k))
    print("   true logical flip of the fault set: %d" % flip)

    circ = reference if p == "0.006" else circuit.build_circuit(d, T, basis, p=float(p))
    matcher = pymatching.Matching.from_detector_error_model(circuit.dem_for_matching(circ))
    alone = int(np.asarray(matcher.decode(dets)).ravel()[0])
    print("\n3. PyMatching alone, on that syndrome (weights of p = %s): predicts %d -> %s"
          % (p, alone, "right" if alone == flip else "WRONG"))

    residual = np.zeros(reference.num_detectors, dtype=np.uint8)
    residual[s["residual"]] = 1
    frame = int(s["predecoder_frame"])
    print("\n4. The pre-decoder (read from the record: running the network needs NVIDIA's weight file)")
    for text in s.get("accepted_proposals") or []:
        print("   accepted: %s" % text)
    print("   it leaves %d detection event(s) and a logical frame of %d" % (len(s["residual"]), frame))
    for k in s["residual"]:
        print("   " + describe(layout, k))

    after = int(np.asarray(matcher.decode(residual)).ravel()[0])
    pipeline = frame ^ after
    print("\n5. PyMatching on what is left: predicts %d; the pipeline predicts %d XOR %d = %d -> %s"
          % (after, frame, after, pipeline, "right" if pipeline == flip else "wrong"))

    rec = s["per_p"][p]
    ic, ew = s["interval_certificate"], rec["exact_weights"]
    print("\n6. The certificates on record at p = %s (certified: %s)" % (p, "yes" if rec["certified"] else "no"))
    print("   rounding: the interval enclosure fixes the sign of all %d decisions of the network: %s (smallest margin %.3g)"
          % (ic["n_decisions"], "holds" if ic["holds"] else "does not hold", ic["min_gap"]))
    print("   ties, syndrome: exact minimum weight of the right class %.4f, of the wrong class %.4f (gap %.3g, must exceed %.1e)"
          % (ew["raw"]["W_right"], ew["raw"]["W_wrong"], ew["raw"]["gap"], ew["raw"]["delta"]))
    print("   ties, residual: exact minimum weight of the class that would be right %.4f, of the other %.4f (gap %.3g)"
          % (ew["residual"]["W_right"], ew["residual"]["W_wrong"], ew["residual"]["gap"]))
    runs = rec.get("vendor_runs") or {}
    print("   NVIDIA's code as shipped returns the same failure: %s"
          % ("yes" if runs.get("confirmed_as_shipped") else "see the field vendor_runs of the record"))

    ok = events == s["syndrome"] and flip == s["logical_flip"] and alone == flip and pipeline != flip
    print("\n%s" % ("RESULT: the matcher alone is right and the pipeline is wrong on this set of %d faults, as recorded."
                    % s["n_faults"] if ok else "RESULT: this run does NOT reproduce the record."))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
