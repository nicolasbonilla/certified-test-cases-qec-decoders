#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_your_decoder.py -- run a decoder on the certified test cases.

    pip install numpy==2.1.3 stim==1.16.0 pymatching==2.4.0
    python -B examples/test_your_decoder.py                                  # PyMatching alone: right on every set
    python -B examples/test_your_decoder.py --decoder recorded-pipeline      # the recorded pre-decoder, then PyMatching
    python -B examples/test_your_decoder.py --decoder examples/my_decoder.py # your own (copy the template and edit it)
    python -B examples/test_your_decoder.py --all                            # every file data/certified_*.json

Each test case is a small set of circuit-level faults.  The script builds the circuit, computes the syndrome of
the set and its true logical flip, hands the syndrome to the decoder and compares the prediction with the truth.

A decoder is a Python file with one function (examples/my_decoder.py is a template):

    def make_decoder(context):          # called once per file, basis and p
        ...
        return decode                   # decode(detection_events: numpy uint8 array) -> 0 or 1

`context` holds: distance, rounds, basis, p (float), circuit (the stim.Circuit), dem (the detector error model
that the matcher is built from), layout (check type, round and coordinates of each detector) and, for the built-in
decoders, record (see below).

What a result means.  These sets were found by searching for failures of NVIDIA's two released pre-decoders.  On
every one of them minimum-weight matching alone is right (that is part of the definition, and the exact-weight
certificate proves it beyond ties).  A decoder that is wrong on one of them fails on a fault set that matching
handles.  A decoder that is right on all of them has passed a regression test, nothing more: its own smallest
failing set has to be searched for with its own outputs (src/, docs/MODULE_MAP.md).  The circuit is the memory
experiment that NVIDIA's code builds, with its noise model at one physical error rate p; a decoder trained for
another circuit or another noise model is not what these sets test.
"""
import argparse
import glob
import importlib.util
import json
import os
import sys

TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TOP, "src"))


def pymatching_alone(context):
    """The reference: minimum-weight matching on the syndrome."""
    import numpy as np
    import pymatching
    matcher = pymatching.Matching.from_detector_error_model(context["dem"])
    return lambda dets: int(np.asarray(matcher.decode(dets)).ravel()[0])


def recorded_pipeline(context):
    """NVIDIA's pre-decoder as recorded for each set (its residual syndrome and its logical frame, in double
    precision), then PyMatching on the residual.  The network is not run: the record is looked up by the syndrome."""
    import numpy as np
    import pymatching
    matcher = pymatching.Matching.from_detector_error_model(context["dem"])
    record = context["record"]

    def decode(dets):
        residual_events, frame = record[tuple(int(k) for k in np.flatnonzero(dets))]
        residual = np.zeros(len(dets), dtype=np.uint8)
        residual[list(residual_events)] = 1
        return frame ^ int(np.asarray(matcher.decode(residual)).ravel()[0])
    return decode


BUILT_IN = {"pymatching": pymatching_alone, "recorded-pipeline": recorded_pipeline}


def load_decoder(name):
    if name in BUILT_IN:
        return BUILT_IN[name]
    if not os.path.isfile(name):
        sys.exit("--decoder: %r is neither a built-in decoder (%s) nor a Python file" % (name, ", ".join(sorted(BUILT_IN))))
    spec = importlib.util.spec_from_file_location("user_decoder", name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "make_decoder"):
        sys.exit("%s defines no function make_decoder(context)" % name)
    return mod.make_decoder


def main():
    ap = argparse.ArgumentParser(description="Run a decoder on the certified test cases.")
    ap.add_argument("--decoder", default="pymatching",
                    help="pymatching (default), recorded-pipeline, or the path of a Python file with make_decoder(context)")
    ap.add_argument("--file", action="append", help="a file data/certified_*.json (may be given more than once); "
                                                    "default: data/certified_fast_d9.json")
    ap.add_argument("--all", action="store_true", help="every file data/certified_*.json")
    ap.add_argument("--p", default="0.006", choices=["0.003", "0.006"],
                    help="physical error rate of the circuit and of the matching weights; only the sets certified "
                         "at this value are used (default 0.006; some sets are certified at one of the two values only)")
    ap.add_argument("--show", type=int, default=5, help="how many of the sets the decoder gets wrong are listed per file")
    a = ap.parse_args()
    try:
        import numpy as np
        import circuit
    except ImportError as exc:
        sys.exit("this example needs numpy, stim and pymatching (%s): pip install numpy==2.1.3 stim==1.16.0 pymatching==2.4.0" % exc)
    make = load_decoder(a.decoder)
    if a.all:
        files = sorted(glob.glob(os.path.join(TOP, "data", "certified_*.json")))
    else:
        files = [f if os.path.isabs(f) else os.path.join(TOP, *f.replace("\\", "/").split("/"))
                 for f in (a.file or ["data/certified_fast_d9.json"])]

    print("decoder: %s; p = %s" % (a.decoder, a.p))
    total, total_wrong, smallest = 0, 0, None
    for path in files:
        with open(path, encoding="utf-8") as f:
            head = json.load(f)
        d, T = head["distance"], head["rounds"]
        n, wrong = 0, []
        for basis in ("X", "Z"):
            mine = [s for s in head["sets"] if s["basis"] == basis and a.p in s["certified_at"]]
            if not mine:
                continue
            # the mechanism index is defined on the circuit at p = 0.006 (docs/DATA_FORMAT.md)
            reference = circuit.build_circuit(d, T, basis, p=0.006)
            mechs = circuit.mechanisms_from_dem(circuit.dem_plain(reference))
            circ = reference if a.p == "0.006" else circuit.build_circuit(d, T, basis, p=float(a.p))
            context = {"distance": d, "rounds": T, "basis": basis, "p": float(a.p), "circuit": circ,
                       "dem": circuit.dem_for_matching(circ), "layout": circuit.detector_layout(d, T, basis),
                       "record": {tuple(s["syndrome"]): (tuple(s["residual"]), int(s["predecoder_frame"])) for s in mine}}
            decode = make(context)
            for s in mine:
                dets, obs = circuit.symptom_xor(mechs, s["members"])
                if [int(k) for k in np.flatnonzero(dets)] != s["syndrome"] or int(obs[0]) != s["logical_flip"]:
                    sys.exit("%s, %s: the syndrome computed here is not the stored one (is Stim at version 1.16.0?)"
                             % (os.path.basename(path), s["label"]))
                n += 1
                if int(decode(dets.copy())) != int(obs[0]):
                    wrong.append(s)
        wrong.sort(key=lambda s: (s["n_faults"], s["label"]))
        print("\n%s: %s model, distance %d: %d set%s certified at p = %s, right on %d, wrong on %d"
              % (os.path.basename(path), head["model"].capitalize(), d, n, "" if n == 1 else "s", a.p, n - len(wrong), len(wrong)))
        if wrong:
            by = {}
            for s in wrong:
                by[s["n_faults"]] = by.get(s["n_faults"], 0) + 1
            print("   wrong, by number of faults: %s (half the distance is %.1f)"
                  % (", ".join("%d faults: %d" % kv for kv in sorted(by.items())), d / 2.0))
            for s in wrong[:a.show]:
                print("   %-22s %d faults, %d detection events" % (s["label"], s["n_faults"], len(s["syndrome"])))
            if smallest is None or wrong[0]["n_faults"] < smallest[0]:
                smallest = (wrong[0]["n_faults"], d, wrong[0]["label"])
        total += n
        total_wrong += len(wrong)

    print("\nTOTAL: %d test cases, right on %d, wrong on %d" % (total, total - total_wrong, total_wrong))
    if smallest:
        print("smallest set this decoder gets wrong here: %d faults at distance %d (%s); matching alone is right on it"
              % smallest)
    else:
        print("this decoder is right on every test case used here; that does not bound its smallest failing set")
    return 1 if total_wrong else 0


if __name__ == "__main__":
    sys.exit(main())
