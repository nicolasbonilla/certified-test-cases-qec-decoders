# -*- coding: utf-8 -*-
"""
test_nvidia_patches_p6.py -- pure text tests of nvidia_patches_p6.py (no torch, nothing executed from NVIDIA's code).

Usage:  python -B test_nvidia_patches_p6.py <dir holding NVIDIA files at 2747f529: code/training/train.py,
        code/workflows/config_validator.py, code/data/generator_torch.py>
Checks:
  1. P1, P2h, P3 (registered nvidia_patches.py) then F1/F2 + P4h/P4v/P5h/P6R apply, each anchor exactly once;
  2. the patched train.py and config_validator.py compile (syntax only);
  3. applying the P6 train patch twice fails (no silent double patch);
  4. the speed test's validator transform reproduces, hunk for hunk, the diff recorded by the T4 measurement
     (kaggle/resultados/2026-11-30_195632_train_feasibility/feas_results/patches.diff);
  5. every inserted call names a function that exists in gcp_kit/jobs/lib/p6_resume.py.
"""
import difflib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import nvidia_patches  # noqa: E402
import nvidia_patches_p6 as p6  # noqa: E402


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def main(nv):
    ok = True
    train = read(os.path.join(nv, "code/training/train.py"))
    val = read(os.path.join(nv, "code/workflows/config_validator.py"))
    gen = read(os.path.join(nv, "code/data/generator_torch.py"))

    t1 = nvidia_patches.patch_train_seed(train)
    g1 = nvidia_patches.patch_generator_seed_hashed(gen)
    v1 = nvidia_patches.patch_batch_schedule(val)
    t2 = p6.patch_train_p6(t1)
    v2 = p6.patch_feas_validator(v1)
    for name, src in (("train.py", t2), ("config_validator.py", v2), ("generator_torch.py", g1)):
        compile(src, name, "exec")
    print("1-2. all anchors found once; patched files compile")

    try:
        p6.patch_train_p6(t2)
        print("3. FAIL: double application did not raise")
        ok = False
    except ValueError as e:
        print("3. double application refused: %s" % str(e)[:80])

    vt = p6.patch_feas_validator_t4ref(val)
    mine = "".join(difflib.unified_diff(val.splitlines(True), vt.splitlines(True),
                                        fromfile="a/code/workflows/config_validator.py",
                                        tofile="b/code/workflows/config_validator.py", n=2))
    ref_path = os.path.join(ROOT, "kaggle/resultados/2026-11-30_195632_train_feasibility/feas_results/patches.diff")
    ref = read(ref_path)
    same = mine.strip() == ref.strip()
    print("4. T4-reference validator diff identical to the recorded one: %s" % same)
    ok &= same

    # 6. P7 (shared GPU): applies once on top of P6, compiles, and every changed line keeps NVIDIA's branch when off
    dist_src = read(os.path.join(nv, "code/training/distributed.py"))
    t3 = p6.patch_p7_train(t2)
    d3 = p6.patch_p7_distributed(dist_src)
    compile(t3, "train.py", "exec")
    compile(d3, "distributed.py", "exec")
    checks = {
        "four AVG all-reduces routed": t3.count("_p7_all_reduce_avg(") == 5,          # 1 def + 4 calls
        "no ReduceOp.AVG call left outside the helper": t3.count("op=torch.distributed.ReduceOp.AVG)") == 1,
        "DDP default branch is dist.local_rank": "else dist.local_rank)]" in t3,
        "generator rank args untouched": t3.count("rank=dist.local_rank,") == t2.count("rank=dist.local_rank,"),
        "NVIDIA backend line kept": 'backend = "nccl" if torch.cuda.is_available() else "gloo"' in d3,
        "NVIDIA device line kept": d3.count('self.device = torch.device("cuda", local_rank)') == 1,
        "every P7 branch gated by P6_SHARED_GPU": (t3.count('os.environ.get("P6_SHARED_GPU", "0") == "1"') == 3 and
                                                   d3.count('os.environ.get("P6_SHARED_GPU", "0") == "1"') == 2),
    }
    removed = [l for l in difflib.unified_diff(t2.splitlines(), t3.splitlines(), lineterm="", n=0)
               if l.startswith("-") and not l.startswith("---")]
    removed_d = [l for l in difflib.unified_diff(dist_src.splitlines(), d3.splitlines(), lineterm="", n=0)
                 if l.startswith("-") and not l.startswith("---")]
    checks["distributed.py: no NVIDIA line removed"] = not removed_d
    checks["train.py: only the 4 AVG calls and the DDP device line replaced"] = len(removed) == 5
    try:
        p6.patch_p7_distributed(d3)
        checks["P7 double application refused"] = False
    except ValueError:
        checks["P7 double application refused"] = True
    print("6. P7: %s" % json.dumps(checks))
    ok &= all(checks.values())

    # 7. P8/P9 (variants): applies once after P7, compiles, NVIDIA's loss unchanged when p6_extra_loss is None
    t4 = p6.patch_p89_train(t3)
    compile(t4, "train.py", "exec")
    rem = [l for l in difflib.unified_diff(t3.splitlines(), t4.splitlines(), lineterm="", n=0)
           if l.startswith("-") and not l.startswith("---")]
    c7 = {"no line removed": not rem, "three insertions": t4.count("PATCH P8/P9") == 3,
          "loss term guarded": "if p6_extra_loss is not None:  # PATCH P8/P9" in t4}
    try:
        p6.patch_p89_train(t4)
        c7["double application refused"] = False
    except ValueError:
        c7["double application refused"] = True
    print("7. P8/P9: %s" % json.dumps(c7))
    ok &= all(c7.values())
    t2 = t4                                  # the names check below covers every patch

    lib = read(os.path.join(ROOT, "gcp_kit/jobs/lib/p6_resume.py"))
    names = set(re.findall(r"_p6r(?:_det)?\.(\w+)\(", t2)) | set(re.findall(r"_p6_ctl\.(\w+)", t2))
    missing = [n for n in sorted(names) if not re.search(r"^\s*(def|class) %s\b" % n, lib, flags=re.M)
               and not re.search(r"self\.%s\b[^\n=]*= " % n, lib)]          # attributes too (extra_loss)
    print("5. names used by the patch: %s; missing in p6_resume.py: %s" % (sorted(names), missing))
    ok &= not missing
    hooks = len(re.findall(r"PATCH P6R", t2))
    print("   P6R markers in train.py: %d" % hooks)
    print("RESULT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
