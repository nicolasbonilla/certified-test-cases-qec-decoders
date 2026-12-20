# -*- coding: utf-8 -*-
"""End-to-end self-checks of compare_reference.py and scan_weight1.py at d = 3, in seconds.

A FAKE reference dump is written here by my own pipeline playing NVIDIA's part (same file
names and formats as reference_dump.py), with a one-layer network whose arithmetic is exact
in double precision and in fp16:
    weights of the two syndrome channels in {1/8, 2/8, 3/8, 4/8}, weights of the two presence
    channels 0, bias -5/16  ->  every logit is (2k - 5)/16 for an integer k >= 0: never zero,
    negative when no detection event is near, exactly representable in fp16.
So the verdict of every scenario is known in advance:
    clean dump                                  -> exit 0
    one bit of NVIDIA's fp64 residual flipped   -> exit 1 (hard)
    fewer exact shots than required             -> exit 1 (hard)
    a deployed decision flipped far from zero   -> exit 1 (rule 1b)
    deployed run from a network shifted by 1/8  -> exit 5 (explained by the margin; cap exceeded)
    network that corrects the zero syndrome     -> exit 4 (rule 2); with --smoke: not enforced
    dump without any deployed-arithmetic run    -> exit 6
    one of NVIDIA's unmodified runs missing     -> exit 7 (rule 1b INCOMPLETE, not PASS)
    compiled run not confirmed as wrapped by
    torch.compile after the warm-up             -> exit 7 (rule 1b INCOMPLETE, not PASS)
    a deployed output flipped on a cell NVIDIA
    reads without effect                        -> exit 3 (reported; neither counts nor stops)
    deployed run from a network shifted by 1/2  -> exit 1 (largest calibration difference not < 0.5)
    network input of one late shot altered      -> exit 1 (inputs are compared on every shot)
    NVIDIA's double-precision outputs kept for
    a part of the test shots only               -> exit 1 (outputs are compared on every shot)
These tests exercise the code paths of the two scripts before any long step of the session."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import struct
import tempfile

import numpy as np
import pymatching
import stim

import circuit
import compare_reference
import encode
import model
import pipeline
import scan_weight1
from _util import pack_bits, package_versions, read_json, unpack_bits

D, T, P = 3, 3, 0.006
CASE = "fast_d3_T3_p0.0060"


def _weights():
    W = np.zeros((4, 4, 3, 3, 3))
    for o in range(4):
        for c in range(2):
            for a in range(3):
                for be in range(3):
                    for ga in range(3):
                        W[o, c, a, be, ga] = ((o + c + a + be + ga) % 4 + 1) / 8.0
    return W


def _write_checkpoint(path, bias_value):
    """One-layer fp16 checkpoint with the released key naming (net.0.weight, net.0.bias)."""
    tensors = [("net.0.weight", _weights().astype("<f2")), ("net.0.bias", np.full(4, bias_value).astype("<f2"))]
    header = {"__metadata__": {"model_id": "1", "quant_format": "fp16"}}
    blobs = []
    off = 0
    for name, arr in tensors:
        raw = arr.tobytes()
        header[name] = {"dtype": "F16", "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    hjson = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hjson += b" " * ((8 - len(hjson) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for raw in blobs:
            f.write(raw)
    return model.load_net(path, require_release_shape=False)


def _save_set(vdir, prefix, out, logit_dtype, logits_name):
    np.save(os.path.join(vdir, prefix + "decisions_packed.npy"), out["dec_packed"])
    np.save(os.path.join(vdir, prefix + "residual.npy"), out["residual"])
    np.save(os.path.join(vdir, prefix + "preL.npy"), out["pre_L"])
    np.save(os.path.join(vdir, prefix + "pm_residual_pred.npy"), out["pm_residual"])
    np.save(os.path.join(vdir, prefix + "final_pred.npy"), out["final"])
    np.save(os.path.join(vdir, logits_name), out["logits"].astype(logit_dtype))


def _write_fake_dump(root, net, deployed_net=None, n=120, k_cal=40, seed=5, with_deployed=True):
    """A dump folder in the format of reference_dump.py.  net plays NVIDIA's fp64 run;
    deployed_net (default: net, in my fp16 emulation) plays NVIDIA's 16-bit runs."""
    if deployed_net is None:
        deployed_net = net
    cdir = os.path.join(root, CASE)
    os.makedirs(cdir)
    noise = circuit.noise_from_single_p(P)
    info = {
        "schema": 2, "case": CASE, "status": "complete", "model_key": "fast", "model_id": "1",
        "weights_sha256": net.sha256,
        "weights_state_dict": {"net.0.weight": {"shape": [4, 4, 3, 3, 3], "dtype": "torch.float16"},
                               "net.0.bias": {"shape": [4], "dtype": "torch.float16"}},
        "weights_n_params": net.n_params, "distance": D, "n_rounds": T, "p": P,
        "noise_model": noise, "bases": {}, "runner_unmodified": {},
    }
    maps = encode.stab_maps(D)
    for bi, basis in enumerate(("X", "Z")):
        bdir = os.path.join(cdir, basis)
        os.makedirs(bdir)
        text = circuit.circuit_text(D, T, basis, noise)
        c = stim.Circuit(text)
        with open(os.path.join(bdir, "circuit_nvidia_raw.txt"), "w", encoding="utf-8") as f:
            f.write(text)
        with open(os.path.join(bdir, "circuit.stim"), "w", encoding="utf-8") as f:
            f.write(str(c) + "\n")
        dem = circuit.dem_for_matching(c)
        with open(os.path.join(bdir, "dem_decomposed.dem"), "w", encoding="utf-8") as f:
            f.write(str(dem) + "\n")
        matcher = pymatching.Matching.from_detector_error_model(dem)
        dets, obs = c.compile_detector_sampler(seed=seed + bi).sample(n, separate_observables=True)
        dets = np.ascontiguousarray(dets.astype(np.uint8))
        obs = obs.astype(np.uint8).reshape(n, 1)
        cd, co = c.compile_detector_sampler(seed=seed + 100 + bi).sample(k_cal, separate_observables=True)
        aux_dets = np.zeros((1 + k_cal, dets.shape[1]), dtype=np.uint8)
        aux_obs = np.zeros((1 + k_cal, 1), dtype=np.uint8)
        aux_dets[1:] = cd
        aux_obs[1:] = co.astype(np.uint8).reshape(k_cal, 1)
        np.save(os.path.join(bdir, "dets.npy"), dets)
        np.save(os.path.join(bdir, "obs.npy"), obs)
        np.save(os.path.join(bdir, "aux_dets.npy"), aux_dets)
        np.save(os.path.join(bdir, "aux_obs.npy"), aux_obs)
        np.save(os.path.join(bdir, "pm_baseline_pred.npy"), pipeline.pm_decode(matcher, dets).reshape(n, 1))
        np.save(os.path.join(bdir, "aux_pm_baseline_pred.npy"), pipeline.pm_decode(matcher, aux_dets).reshape(-1, 1))
        np.savez(os.path.join(bdir, "maps.npz"), Hx_hardcoded=maps["Hx"], Hz_hardcoded=maps["Hz"],
                 hx_code=maps["Hx"], hz_code=maps["Hz"], stab_x=maps["stab_x"], stab_z=maps["stab_z"],
                 w_x=maps["w_x"], w_z=maps["w_z"], lx_code=maps["Lx"], lz_code=maps["Lz"])
        # the network input of EVERY test shot and of every auxiliary shot, as the driver saves it
        np.save(os.path.join(bdir, "trainX_all.npy"), encode.encode(dets, D, T, basis))
        np.save(os.path.join(bdir, "aux_trainX_all.npy"), encode.encode(aux_dets, D, T, basis))
        plan = [("fp64", net, "f64", np.float64, "torch.float64", False)]
        if with_deployed:
            plan += [("asshipped", deployed_net, "fp16", np.float16, "torch.float16", True),
                     ("asshipped_nocompile", deployed_net, "fp16", np.float16, "torch.float16", True)]
        binfo = {"variants": {}, "trainX_from_variant": "fp64"}
        dep_out = None
        for name, nn, mode, ldt, ltxt, dep in plan:
            vdir = os.path.join(bdir, name)
            os.makedirs(vdir)
            out_t = pipeline.run_pipeline(nn, matcher, dets, D, T, basis, mode=mode, keep_logits=n)
            out_a = pipeline.run_pipeline(nn, matcher, aux_dets, D, T, basis, mode=mode, keep_logits=1 + k_cal)
            _save_set(vdir, "", out_t, ldt, "logits_first.npy")
            _save_set(vdir, "aux_", out_a, ldt, "aux_logits.npy")
            binfo["variants"][name] = {"status": "ok", "n_shots": n, "n_aux": 1 + k_cal, "logits_dtype": ltxt,
                                       "deployed_arithmetic": dep, "torch_compile": name == "asshipped",
                                       "torch_compile_confirmed": True if name == "asshipped" else None,
                                       "trainX_identical_to_first_variant": True}
            if dep:
                dep_out = out_t
        info["bases"][basis] = binfo
        if with_deployed:
            for tag in ("compile1", "compile0"):
                rdir = os.path.join(cdir, "runner_unmodified_%s" % (tag,))
                os.makedirs(rdir, exist_ok=True)
                np.save(os.path.join(rdir, "%s_observables.npy" % (basis,)), obs)
                np.save(os.path.join(rdir, "%s_pymatching_predictions.npy" % (basis,)),
                        pipeline.pm_decode(matcher, dets).reshape(n, 1))
                np.save(os.path.join(rdir, "%s_ising_decoding_pymatching_predictions.npy" % (basis,)),
                        dep_out["final"].astype(np.int64).reshape(n, 1))
                np.save(os.path.join(rdir, "%s_predecoder_residual_detectors.npy" % (basis,)),
                        dep_out["residual"].astype(np.int32))
    if with_deployed:
        for tag in ("compile1", "compile0"):
            info["runner_unmodified"][tag] = {"status": "ok", "method": "launcher", "n_shots": n,
                                              "compile_reported_on": tag == "compile1"}
    with open(os.path.join(cdir, "case.json"), "w", encoding="utf-8") as f:
        json.dump(info, f)
    with open(os.path.join(root, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump({"cases": [CASE]}, f)
    v = package_versions()
    with open(os.path.join(root, "versions.json"), "w", encoding="utf-8") as f:
        json.dump({"stim": v["stim"], "pymatching": v["pymatching"], "numpy": v["numpy"]}, f)


def _run_compare(dump, wpath, out, extra=()):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = compare_reference.main(["--dump", dump, "--weights", "fast=" + wpath, "--out", out,
                                       "--any-shape", "--lp-shots", "16"] + list(extra))
    return code, buf.getvalue(), read_json(os.path.join(out, "compare_summary.json"))


def _expect(code, text, want):
    if code not in want:
        print(text[-6000:])
        raise AssertionError("compare_reference returned exit code %r, expected one of %r" % (code, want))


def test_compare_scenarios_on_a_fake_dump():
    with tempfile.TemporaryDirectory() as tmp:
        wpath = os.path.join(tmp, "one_layer.safetensors")
        net = _write_checkpoint(wpath, -5.0 / 16.0)
        assert net.is_fp16_exact() and net.n_params == 4 * 4 * 27 + 4
        clean = os.path.join(tmp, "clean")
        os.makedirs(clean)
        _write_fake_dump(clean, net)

        # 1. clean dump: everything identical, both rules pass, nothing flagged
        code, text, s = _run_compare(clean, wpath, os.path.join(tmp, "out_clean"), ["--min-exact-shots", "200"])
        _expect(code, text, (0,))
        assert s["rule1a"] == "PASS" and s["rule1b"] == "PASS" and s["rule2"] == "PASS" and s["rule1b_cap"] == "RESPECTED"
        assert s["rule1"] == "PASS" and s["rule1b_incomplete"] == []
        assert s["smoke_checks"] is None and s["rule2_pairs_expected"] == [CASE + "/X", CASE + "/Z"]
        assert [e["pair"] for e in s["rule2_examined_on"]] == [CASE + "/X", CASE + "/Z"]
        assert s["compiled_mode"][CASE + "/X hooked run 'asshipped'"]["module_wrapped_after_the_warm_up"] == "CONFIRMED"
        assert s["per_model"]["fast"]["exact_shots"] == 240 and s["margins"]["fast_d3_T3"] == 0.0
        # a decision is a voxel that changes NVIDIA's result: every read voxel but the D*D of one channel at round 0
        assert s["per_model"]["fast"]["decisions"] == 240 * (2 * T * D * D + 2 * T * 4 - D * D)
        assert s["per_model"]["fast"]["read_only_cells"] == 240 * D * D
        assert s["decisions_per_shot"][CASE + "/X"]["decisions"] == 69
        assert s["decisions_per_shot"][CASE + "/Z"]["read_without_effect"] == 9
        assert s["per_model"]["fast"]["run_shots"] == {"asshipped": 240, "asshipped_nocompile": 240,
                                                      "runner_compile1": 240, "runner_compile0": 240}
        assert s["emulation"]["fast"]["mode"] == "fp16"
        # 1b. the same run again reads my forward passes from the cache and gives the same verdict
        code, text, s2 = _run_compare(clean, wpath, os.path.join(tmp, "out_clean"), ["--min-exact-shots", "200"])
        _expect(code, text, (0,))
        assert "read from the cache" in text and s2["per_model"]["fast"]["exact_shots"] == 240

        # 2. more exact shots required than the dump holds: hard failure
        code, text, s = _run_compare(clean, wpath, os.path.join(tmp, "out_few"), ["--min-exact-shots", "1000"])
        _expect(code, text, (1,))
        assert "RULE 1a" in s["hard_failure"]

        # 3. one bit of NVIDIA's double-precision residual flipped: hard failure
        bad = os.path.join(tmp, "bad_residual")
        shutil.copytree(clean, bad)
        path = os.path.join(bad, CASE, "X", "fp64", "residual.npy")
        r = np.load(path)
        r[7, 3] ^= 1
        np.save(path, r)
        code, text, s = _run_compare(bad, wpath, os.path.join(tmp, "out_bad"), ["--min-exact-shots", "200"])
        _expect(code, text, (1,))
        assert "MISMATCH" in s["hard_failure"]
        # the run stopped in pass A before the zero syndrome was examined: rule 2 must not read "PASS"
        assert s["rule2"].startswith("NOT CHECKED") and s["rule2_examined_on"] == []

        # 4. a deployed decision that differs although my logit is far from zero: rule 1b
        flip = os.path.join(tmp, "flip")
        shutil.copytree(clean, flip)
        vdir = os.path.join(flip, CASE, "X", "asshipped_nocompile")
        dets = np.load(os.path.join(flip, CASE, "X", "dets.npy"))
        nvox = 4 * T * D * D
        dec = unpack_bits(np.load(os.path.join(vdir, "decisions_packed.npy")), nvox)
        lg = np.load(os.path.join(vdir, "logits_first.npy"))
        dec[0, 0] ^= 1                                        # shot 0, voxel (ch 0, round 0, row 0, col 0): a decision
        assert encode.decision_voxel_mask(D, T, "X").reshape(-1)[0]
        lg.reshape(lg.shape[0], -1)[0, 0] = 1.0 if dec[0, 0] else -1.0
        pre, res = pipeline.postprocess(dets[0:1], dec[0:1].reshape(1, 4, T, D, D), D, T, "X")
        matcher, _ = pipeline.build_matcher(circuit.build_circuit(D, T, "X", p=P))
        pm = pipeline.pm_decode(matcher, res)
        for fn, row in (("residual.npy", res[0]), ("preL.npy", pre[0]), ("pm_residual_pred.npy", pm[0]),
                        ("final_pred.npy", pre[0] ^ pm[0])):
            arr = np.load(os.path.join(vdir, fn))
            arr[0] = row
            np.save(os.path.join(vdir, fn), arr)
        np.save(os.path.join(vdir, "decisions_packed.npy"), pack_bits(dec))
        np.save(os.path.join(vdir, "logits_first.npy"), lg)
        code, text, s = _run_compare(flip, wpath, os.path.join(tmp, "out_flip"), ["--min-exact-shots", "200"])
        _expect(code, text, (1,))
        assert s["rule1b"] == "FAIL" and "RULE 1b" in s["hard_failure"]

        # 5. deployed runs from a network shifted by +1/8: the calibration shots fix the margin at 0.25, every
        #    differing decision has |logit| = 1/16 (explained), and far too many decisions sit inside the margin
        shifted = os.path.join(tmp, "shifted")
        os.makedirs(shifted)
        dep_net = model.Net.from_arrays([(_weights(), np.full(4, -5.0 / 16.0 + 0.125))])
        _write_fake_dump(shifted, net, deployed_net=dep_net)
        code, text, s = _run_compare(shifted, wpath, os.path.join(tmp, "out_shifted"), ["--min-exact-shots", "200"])
        _expect(code, text, (5,))
        assert s["margins"]["fast_d3_T3"] == 0.25 and s["rule1a"] == "PASS" and s["rule1b_cap"] == "EXCEEDED"
        assert not s["rule1b_failures"] and s["per_model"]["fast"]["in_margin_decisions"] > 0

        # 6. a dump without any run in deployed arithmetic: rule 1a passes, rule 1b cannot be evaluated
        cpu = os.path.join(tmp, "cpu_only")
        os.makedirs(cpu)
        _write_fake_dump(cpu, net, with_deployed=False)
        code, text, s = _run_compare(cpu, wpath, os.path.join(tmp, "out_cpu"), ["--min-exact-shots", "200"])
        _expect(code, text, (6,))
        assert s["rule1a"] == "PASS" and s["rule1b"] == "NOT EVALUATED"

        # 7. a network that corrects the zero syndrome: stop rule 2 (enforced, then with --smoke only reported)
        w2 = os.path.join(tmp, "always_on.safetensors")
        net2 = _write_checkpoint(w2, 1.0 / 16.0)
        r2 = os.path.join(tmp, "rule2")
        os.makedirs(r2)
        _write_fake_dump(r2, net2)
        code, text, s = _run_compare(r2, w2, os.path.join(tmp, "out_rule2"), ["--min-exact-shots", "200"])
        _expect(code, text, (4,))
        assert s["rule2"] == "FAIL" and "zero syndrome" in s["rule2_failure"]
        code, text, s = _run_compare(r2, w2, os.path.join(tmp, "out_rule2_smoke"), ["--smoke"])
        _expect(code, text, (0, 3))
        # a smoke run evaluates no stop rule: its summary says NOT APPLICABLE and keeps what it saw apart
        assert s["smoke"] is True and s["rule2"].startswith("NOT APPLICABLE") and s["rule1"].startswith("NOT APPLICABLE")
        assert s["rule1a"].startswith("NOT APPLICABLE") and s["rule1b_cap"].startswith("NOT APPLICABLE")
        assert s["smoke_checks"]["zero_syndrome"].startswith("A CORRECTION ON THE ZERO SYNDROME")

        # 8. one of NVIDIA's two unmodified runs did not run: rule 1b is INCOMPLETE, not PASS
        inc = os.path.join(tmp, "incomplete")
        shutil.copytree(clean, inc)
        cj = os.path.join(inc, CASE, "case.json")
        info = read_json(cj)
        info["runner_unmodified"]["compile1"]["status"] = "failed"
        info["runner_unmodified"]["compile1"]["error"] = "synthetic: the compiled run did not start"
        with open(cj, "w", encoding="utf-8") as f:
            json.dump(info, f)
        code, text, s = _run_compare(inc, wpath, os.path.join(tmp, "out_incomplete"), ["--min-exact-shots", "200"])
        _expect(code, text, (7,))
        assert s["rule1a"] == "PASS" and s["rule1b"] == "INCOMPLETE" and s["rule1b_cap"] == "RESPECTED"
        assert s["rule1"].startswith("NOT PASSED") and len(s["rule1b_incomplete"]) >= 2
        assert all("compile1" in line for line in s["rule1b_incomplete"])
        assert s["per_model"]["fast"]["run_shots"]["runner_compile1"] == 0

        # 9. a deployed output that differs only on a cell NVIDIA's code reads without effect (X memory:
        #    channel 1 at round 0): compared and reported; it neither counts towards the cap nor stops
        ro = os.path.join(tmp, "read_only")
        shutil.copytree(clean, ro)
        vdir = os.path.join(ro, CASE, "X", "asshipped_nocompile")
        dec = unpack_bits(np.load(os.path.join(vdir, "decisions_packed.npy")), nvox)
        lg = np.load(os.path.join(vdir, "logits_first.npy"))
        f_ro = 1 * T * D * D                                  # flat index of voxel (ch 1, round 0, row 0, col 0)
        assert encode.read_only_voxel_mask(D, T, "X").reshape(-1)[f_ro]
        dec[5, f_ro] ^= 1
        lg.reshape(lg.shape[0], -1)[5, f_ro] = 1.0 if dec[5, f_ro] else -1.0
        np.save(os.path.join(vdir, "decisions_packed.npy"), pack_bits(dec))
        np.save(os.path.join(vdir, "logits_first.npy"), lg)
        code, text, s = _run_compare(ro, wpath, os.path.join(tmp, "out_read_only"), ["--min-exact-shots", "200"])
        _expect(code, text, (3,))
        assert s["rule1"] == "PASS" and s["rule1b"] == "PASS" and s["rule1b_cap"] == "RESPECTED"
        assert s["per_model"]["fast"]["read_only_differences"] == 1
        assert s["per_model"]["fast"]["in_margin_decisions"] == 0 and not s["rule1b_failures"]

        # 10. deployed runs from a network shifted by -1/2: every calibration difference is exactly 0.5, which is
        #     not below 0.5: hard stop when the margin is fixed, before any test shot is compared
        far = os.path.join(tmp, "half")
        os.makedirs(far)
        half_net = model.Net.from_arrays([(_weights(), np.full(4, -5.0 / 16.0 - 0.5))])
        _write_fake_dump(far, net, deployed_net=half_net)
        code, text, s = _run_compare(far, wpath, os.path.join(tmp, "out_half"), ["--min-exact-shots", "200"])
        _expect(code, text, (1,))
        assert s["rule1b"] == "FAIL" and "ALL calibration decisions" in s["hard_failure"]
        assert s["margins"]["fast_d3_T3"] == 1.0 and s["largest_calibration_difference"]["fast_d3_T3"] == 0.5
        assert s["per_model"] == {}

        # 11. the network input of ONE late test shot is altered: the inputs are compared on every shot
        bad_in = os.path.join(tmp, "bad_input")
        shutil.copytree(clean, bad_in)
        path = os.path.join(bad_in, CASE, "Z", "trainX_all.npy")
        x = np.load(path)
        x[100, 0, 0, 0, 0] = 1.0 - x[100, 0, 0, 0, 0]
        np.save(path, x)
        code, text, s = _run_compare(bad_in, wpath, os.path.join(tmp, "out_bad_input"), ["--min-exact-shots", "200"])
        _expect(code, text, (1,))
        assert "INPUT TENSOR MISMATCH" in s["hard_failure"] and "[100, 0, 0, 0, 0]" in s["hard_failure"]
        # basis X had been examined, basis Z had not: rule 2 is neither PASS nor FAIL
        assert s["rule2"].startswith("PARTLY CHECKED") and len(s["rule2_examined_on"]) == 1

        # 12. the dump does not confirm that the compiled run was wrapped by torch.compile after the warm-up
        #     (the flag alone only says that torch.compile was called): rule 1b is INCOMPLETE, not PASS
        unc = os.path.join(tmp, "compile_unconfirmed")
        shutil.copytree(clean, unc)
        cj = os.path.join(unc, CASE, "case.json")
        info = read_json(cj)
        info["bases"]["Z"]["variants"]["asshipped"]["torch_compile_confirmed"] = False
        with open(cj, "w", encoding="utf-8") as f:
            json.dump(info, f)
        code, text, s = _run_compare(unc, wpath, os.path.join(tmp, "out_unconfirmed"), ["--min-exact-shots", "200"])
        _expect(code, text, (7,))
        assert s["rule1a"] == "PASS" and s["rule1b"] == "INCOMPLETE" and s["rule1"].startswith("NOT PASSED")
        assert len(s["rule1b_incomplete"]) == 1 and "wrapped" in s["rule1b_incomplete"][0]
        assert s["compiled_mode"][CASE + "/Z hooked run 'asshipped'"]["module_wrapped_after_the_warm_up"] == "NO"
        assert s["compiled_mode"][CASE + "/X hooked run 'asshipped'"]["module_wrapped_after_the_warm_up"] == "CONFIRMED"
        assert s["rule2"] == "PASS"

        # 13. NVIDIA's double-precision outputs kept for a part of the test shots only: my outputs are
        #     compared with them on every shot (the 1e-6 check), so the comparison refuses the dump
        part = os.path.join(tmp, "partial_logits")
        shutil.copytree(clean, part)
        path = os.path.join(part, CASE, "X", "fp64", "logits_first.npy")
        lg = np.load(path)
        assert lg.shape[0] == 120
        np.save(path, lg[:50])
        code, text, s = _run_compare(part, wpath, os.path.join(tmp, "out_partial_logits"), ["--min-exact-shots", "200"])
        _expect(code, text, (1,))
        assert "variant fp64" in s["hard_failure"] and "only 50 of its 120 test shots" in s["hard_failure"]


def test_scan_runs_resumes_and_applies_rule_2():
    with tempfile.TemporaryDirectory() as tmp:
        wpath = os.path.join(tmp, "one_layer.safetensors")
        net = _write_checkpoint(wpath, -5.0 / 16.0)
        out = os.path.join(tmp, "scan")
        argv = ["--weights", wpath, "--expect-sha256", net.sha256, "--d", "3", "--bases", "X,Z", "--ps", "0.006,0.003",
                "--out", out, "--any-shape", "--verify-injection", "40", "--batch", "16", "--lp-max", "50"]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = scan_weight1.main(argv)
        if code != 0:
            print(buf.getvalue()[-6000:])
            raise AssertionError("scan_weight1 returned %r, expected 0" % (code,))
        s = read_json(os.path.join(out, "fast_d3_T3_summary.json"))
        assert s["finished"] is True and s["rule2_violated"] is False
        for basis in ("X", "Z"):
            r = s["bases"][basis]
            assert s["zero_syndrome"][basis]["f64"]["n_decisions_on"] == 0
            assert s["zero_syndrome"][basis]["f64"]["n_read_only_cells_on"] == 0
            assert r["num_mechanisms"] > 50 and r["num_scanned"] == r["num_mechanisms"]
            assert r["two_path_check"]["passed"] is True and r["two_path_check"]["checked"] == 40
            for pk in ("0.006", "0.003"):
                e = r["per_p"][pk]
                assert 0 <= e["baseline_failures"] <= r["num_mechanisms"]
                assert e["pipeline_failures_f64"] >= e["WITNESSES_f64 (pipeline fails, PyMatching alone succeeds)"]
            z = np.load(os.path.join(out, "fast_d3_T3_%s_results.npz" % (basis,)))
            assert z["residual_f64"].shape == (r["num_mechanisms"], 2 * T * 4)
        # a second call resumes from the finished checkpoint, keeps the two-path result and agrees
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = scan_weight1.main(argv)
        assert code == 0 and "already passed" in buf.getvalue() and "resuming from the checkpoint" in buf.getvalue()
        s2 = read_json(os.path.join(out, "fast_d3_T3_summary.json"))
        for basis in ("X", "Z"):
            assert s2["bases"][basis]["per_p"] == s["bases"][basis]["per_p"]
        # a wrong expected SHA-256 is refused before anything runs
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                scan_weight1.main(argv[:2] + ["--expect-sha256", "0" * 64] + argv[4:])
        except ValueError:
            pass
        else:
            raise AssertionError("a wrong expected SHA-256 was accepted by scan_weight1")
        # stop rule 2: a network whose every logit is positive on the zero syndrome
        w2 = os.path.join(tmp, "always_on.safetensors")
        _write_checkpoint(w2, 1.0 / 16.0)
        out2 = os.path.join(tmp, "scan2")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = scan_weight1.main(["--weights", w2, "--d", "3", "--out", out2, "--any-shape", "--ps", "0.006"])
        assert code == 4, code
        s = read_json(os.path.join(out2, "fast_d3_T3_summary.json"))
        assert s["rule2_violated"] is True and s["finished"] is False and s["bases"] == {}
