"""inspect_weights_header.py -- read-only look at a .safetensors file: no third-party library, nothing executed
from the file. Prints size, SHA-256, the metadata, and each tensor's name, dtype, shape and byte range; checks that
the byte ranges tile the data section exactly.

    python -B -I inspect_weights_header.py <file.safetensors> [<file2> ...]
"""
import hashlib
import json
import struct
import sys

ITEM = {"F16": 2, "F32": 4, "F64": 8, "BF16": 2, "I8": 1, "U8": 1, "I16": 2, "I32": 4, "I64": 8, "BOOL": 1}


def look(path):
    with open(path, "rb") as fh:
        raw = fh.read()
    n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:8 + n].decode("utf-8"))
    meta = head.pop("__metadata__", {})
    data_len = len(raw) - 8 - n
    print("file:", path.replace("\\", "/").split("/")[-1])
    print("  bytes: %d | header: %d | data: %d" % (len(raw), n, data_len))
    print("  sha256:", hashlib.sha256(raw).hexdigest())
    print("  metadata:", json.dumps(meta, ensure_ascii=True)[:600])
    total = 0
    spans = []
    for name in sorted(head, key=lambda k: head[k]["data_offsets"][0]):
        t = head[name]
        count = 1
        for s in t["shape"]:
            count *= s
        a, b = t["data_offsets"]
        ok = (b - a) == count * ITEM.get(t["dtype"], 0)
        total += count
        spans.append((a, b))
        print("  %-44s %-5s %-22s %9d values  bytes [%d, %d)%s" % (name, t["dtype"], t["shape"], count, a, b,
                                                                  "" if ok else "  <-- SIZE MISMATCH"))
    tiled = bool(spans) and spans[0][0] == 0 and spans[-1][1] == data_len and all(
        spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))
    print("  tensors: %d | values in all: %d | byte ranges tile the data section: %s" % (len(spans), total, tiled))


for p in sys.argv[1:]:
    look(p)
