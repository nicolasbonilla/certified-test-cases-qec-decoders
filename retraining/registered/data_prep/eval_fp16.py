# -*- coding: utf-8 -*-
"""
eval_fp16.py -- primary evaluation of every arm on weights ROUNDED TO FP16, as NVIDIA ships the model (review 68,
B-7).  A fine-tuned fp32 checkpoint is evaluated twice: (primary) every weight and bias rounded to the nearest fp16
(ties to even, as numpy/torch .half()), then our f64 evaluation and the certificates exactly as for A0; (secondary)
the fp32 weights.  The released A0 is fp16-exact, so rounding is the identity for it (checked on Kaggle, phase C).

Functions:
  round_half(x)            pure Python, via struct format 'e' (IEEE binary16, round to nearest even); for tests.
  round_net_fp16(net)      our model.Net -> a new Net whose weights are fp16-rounded (numpy; Kaggle only).
  export_fp16_safetensors(state_dict, path)  torch state dict -> fp16 safetensors + SHA-256 (training venue only).
"""
from __future__ import annotations

import hashlib
import struct


def round_half(x):
    """Nearest IEEE binary16 value of a Python float (ties to even), returned as float.  OverflowError if |x| is
    beyond the fp16 range (as the audit's round_to raises on overflow)."""
    return struct.unpack("<e", struct.pack("<e", float(x)))[0]


def round_net_fp16(net):
    import model as M  # our release/src/model.py
    return M.Net([M.Layer(M.round_to(l.W, "fp16"), M.round_to(l.b, "fp16"), l.name) for l in net.layers],
                 source=(net.source or "") + " [fp16-rounded]", metadata=dict(net.metadata, rounded="fp16"))


def export_fp16_safetensors(state_dict, path, metadata=None):
    import torch
    from safetensors.torch import save_file
    sd = {k: v.detach().to(torch.float16).contiguous().cpu() for k, v in state_dict.items()}
    save_file(sd, path, metadata=dict(metadata or {}, rounded="fp16"))
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
