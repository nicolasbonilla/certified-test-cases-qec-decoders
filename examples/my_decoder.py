# -*- coding: utf-8 -*-
"""
my_decoder.py -- template of a decoder for examples/test_your_decoder.py.  Copy it and edit it:

    python -B examples/test_your_decoder.py --decoder examples/my_decoder.py

As it stands it is a pre-decoder that corrects nothing, followed by PyMatching, so it gives the answers of
PyMatching alone.  Put your own first stage where the comment says.
"""
import numpy as np
import pymatching


def make_decoder(context):
    """Called once per file of test cases, basis and physical error rate.

    context["distance"], context["rounds"], context["basis"], context["p"]
    context["circuit"]   the stim.Circuit of the memory experiment (NVIDIA's circuit and noise model at p)
    context["dem"]       its detector error model, as the matcher takes it
    context["layout"]    per detector: "kind" (0 = X check, 1 = Z check), "round", "x", "y", "readout"
    """
    matcher = pymatching.Matching.from_detector_error_model(context["dem"])

    def predecode(detection_events):
        """Your first stage: returns (residual detection events, logical frame of the corrections applied).
        Here: no correction, so the syndrome goes to the matcher unchanged and the frame is 0."""
        return detection_events, 0

    def decode(detection_events):
        """detection_events: numpy uint8 array, one entry per detector of the circuit.  Returns 0 or 1: the
        predicted flip of the logical observable."""
        residual, frame = predecode(detection_events)
        return int(frame) ^ int(np.asarray(matcher.decode(residual)).ravel()[0])

    return decode
