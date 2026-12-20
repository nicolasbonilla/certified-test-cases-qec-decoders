#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
f_reeval.py -- MY COPY IN DOUBLE PRECISION for MEASUREMENT F (PLAN_MEDIDA_F.md section 2, "Then, in double precision
with my copy (the one validated against the vendor's code by rule 1)").  Needs numpy, pymatching and stim (through
pipeline.py and circuit.py); NO torch.  Nothing from NVIDIA is imported.

  reevaluate(net, d, T, basis, dets)
        pipeline.run_network(net, dets, d, T, basis, mode="f64") -- the reviewed function, unchanged: encode,
        model.forward in double precision, threshold, pipeline.postprocess -- and returns pre_L, the residual and the
        logits of every shot.  The matching of the residual and the comparison with the screen's logits are made by
        the caller (f_measure.py), which holds the matchers and the screen.
  Reevaluator
        runs reevaluate() for the measurement.  With workers = 1 it runs in ONE separate process (started with
        'spawn', so that nothing of the graphics card is shared), which lets the double-precision passes of a block
        be made while the screen works on the next block.  The process computes exactly reevaluate(); only where the
        arithmetic runs changes.  If the process cannot start, ends, reports an error or does not answer, the jobs
        still waiting are computed HERE, in the calling process, with the same function (fallback, said in the
        results): a result is never lost and never guessed.  With workers = 0 everything is computed in the calling
        process.
  build_net(spec)
        {"kind": "file", "path", "sha256"}  the weight file (model.load_net with the released shape and the SHA-256);
        {"kind": "random", "seed", "shapes", "bias"}  a seeded RANDOM network for the self-checks, built as
        tests/test_session6.py builds its own (never the released weights; it is not my copy of the Fast network).
"""
from __future__ import annotations

import os
import queue
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import model  # noqa: E402
import pipeline  # noqa: E402

FAST_SHAPES = (4, 128, 128, 128, 4)
RANDOM_SHA = "random-network-of-the-self-checks-of-measurement-F-%s-seed-%d-bias-%s"
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def random_fast_like_net(shapes=FAST_SHAPES, seed=20261125, first_std=0.8, gain=1.8, bias=-0.6):
    """A seeded RANDOM network of 3x3x3 convolutions with the channels `shapes` (the default: those of the Fast
    model), weights representable in fp16.  The first layer reads the two syndrome channels only and the hidden
    biases are 0, so the zero syndrome gives the output bias in every voxel: with bias < 0 stop rule 2 holds by
    construction, with bias > 0 it fires (used to test the stop)."""
    def f16(a):
        return np.asarray(a, dtype=np.float64).astype(np.float16).astype(np.float64)

    rng = np.random.default_rng(int(seed))
    pairs = []
    n = len(shapes) - 1
    for i in range(n):
        cin, cout = int(shapes[i]), int(shapes[i + 1])
        std = float(first_std) if i == 0 else float(gain) / np.sqrt(27.0 * cin)
        W = f16(rng.normal(0.0, std, size=(cout, cin, 3, 3, 3)))
        if i == 0:
            W[:, 2:] = 0.0
        b = np.zeros(cout) if i < n - 1 else f16(np.full(cout, float(bias)))
        pairs.append((W, b))
    net = model.Net.from_arrays(pairs)
    net.sha256 = RANDOM_SHA % ("x".join(str(int(s)) for s in shapes), int(seed), repr(float(bias)))
    return net


def build_net(spec):
    kind = (spec or {}).get("kind")
    if kind == "file":
        return model.load_net(spec["path"], require_release_shape=True, expect_sha256=spec.get("sha256"))
    if kind == "random":
        return random_fast_like_net(shapes=tuple(spec.get("shapes") or FAST_SHAPES),
                                    seed=int(spec.get("seed", 20261125)), bias=float(spec.get("bias", -0.6)))
    raise ValueError("the network must be {'kind': 'file', ...} or {'kind': 'random', ...}, got %r" % (spec,))


def reevaluate(net, d, T, basis, dets):
    """My copy in double precision on the detection events dets (n, 2*T*h): {'pre_L' (n,), 'residual' (n, 2*T*h),
    'logits' (n, 4*T*d*d) float64, 'seconds'}."""
    dets = np.ascontiguousarray(np.asarray(dets), dtype=np.uint8)
    n = int(dets.shape[0])
    nvox = 4 * int(T) * int(d) * int(d)
    if n == 0:
        return {"pre_L": np.zeros(0, dtype=np.uint8), "residual": np.zeros((0, dets.shape[1]), dtype=np.uint8),
                "logits": np.zeros((0, nvox), dtype=np.float64), "seconds": 0.0}
    t0 = time.time()
    o = pipeline.run_network(net, dets, int(d), int(T), basis, mode="f64", keep_logits=n)
    return {"pre_L": np.asarray(o["pre_L"], dtype=np.uint8), "residual": np.asarray(o["residual"], dtype=np.uint8),
            "logits": np.ascontiguousarray(o["logits"]).reshape(n, nvox), "seconds": time.time() - t0}


def _worker_main(inq, outq, spec, d, T):
    """The separate process: builds the network once, then answers jobs (job_id, basis, dets) until None.  It ends
    by itself when the process that started it is gone (a kill from outside must not leave it behind, holding the
    session's output open)."""
    parent = os.getppid()
    try:
        net = build_net(spec)
        outq.put(("ready", {"pid": os.getpid(), "weights_sha256": getattr(net, "sha256", None),
                            "threads": dict((v, os.environ.get(v)) for v in _THREAD_VARS)}))
    except BaseException:
        outq.put(("fatal", None, traceback.format_exc()))
        return
    while True:
        try:
            job = inq.get(True, 5.0)
        except queue.Empty:
            if os.getppid() != parent:
                # nobody is left to read the answers: leave at once, without waiting for the queue's own thread
                try:
                    outq.cancel_join_thread()
                finally:
                    os._exit(0)
            continue
        if job is None:
            return
        job_id, basis, dets = job
        try:
            outq.put(("done", job_id, reevaluate(net, d, T, basis, dets)))
        except BaseException:
            outq.put(("error", job_id, traceback.format_exc()))


class Reevaluator(object):
    """See the module docstring.  submit(job_id, basis, dets) hands a job over; collect(wait) returns the finished
    ones as [(job_id, result)], in the order of submission; pending_passes() is the number of passes handed over and
    not yet returned."""

    def __init__(self, spec, d, T, workers=1, blas_threads=2, net=None, log=None, head_timeout_s=300.0,
                 stop_asked=None):
        self.spec = dict(spec)
        self.d, self.T = int(d), int(T)
        self.workers = int(workers)
        self.blas_threads = int(blas_threads)
        self.net = net
        self.log = log or (lambda *a: None)
        self.head_timeout_s = float(head_timeout_s)
        # reports/44, m2: once a stop was asked (a signal; or no_fallback set by the caller) the jobs still waiting
        # are NOT recomputed in the calling process when the separate process is gone: the mode becomes 'stopped'
        # and nothing more comes back.  stop_asked: a function without arguments that says whether a stop was asked.
        self.stop_asked = stop_asked
        self.no_fallback = False
        self.mode = "inline"
        self.proc = self.inq = self.outq = None
        self.jobs = {}
        self.order = []
        self.done = []
        self.fallback_reason = None
        self.worker_info = None
        self.passes_done = 0
        self.seconds = 0.0
        self._pending = 0
        self._head_since = None

    # ---- the process --------------------------------------------------------------------------------------
    def start(self):
        if self.workers <= 0:
            self.mode = "inline"
            return self.mode
        saved = dict((name, os.environ.get(name)) for name in _THREAD_VARS)
        try:
            import multiprocessing
            ctx = multiprocessing.get_context("spawn")
            self.inq, self.outq = ctx.Queue(), ctx.Queue()
            if self.blas_threads > 0:
                for name in _THREAD_VARS:            # read by the linear-algebra library of the NEW process only
                    os.environ[name] = str(self.blas_threads)
            self.proc = ctx.Process(target=_worker_main, args=(self.inq, self.outq, self.spec, self.d, self.T),
                                    daemon=True)
            self.proc.start()
            self.mode = "worker"
        except Exception as exc:
            self.mode = "inline"
            self.fallback_reason = "the separate process could not be started (%s: %s)" % (type(exc).__name__, exc)
            self.log("double precision: %s; the passes are made in this process" % (self.fallback_reason,))
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        return self.mode

    def _net(self):
        if self.net is None:
            self.net = build_net(self.spec)
        return self.net

    def _run_here(self, job_id):
        basis, dets = self.jobs.pop(job_id)
        self.order.remove(job_id)
        res = reevaluate(self._net(), self.d, self.T, basis, dets)
        self._pending -= int(dets.shape[0])
        self.passes_done += int(dets.shape[0])
        self.seconds += float(res["seconds"])
        self.done.append((job_id, res))

    def _stop_was_asked(self):
        if self.no_fallback:
            return True
        try:
            return bool(self.stop_asked is not None and self.stop_asked())
        except Exception:
            return False

    def _fall_back(self, reason):
        if self._stop_was_asked():
            self.fallback_reason = ("%s -- after a stop was asked: the %d job(s) still waiting are NOT recomputed"
                                    % (reason, len(self.order)))
            self.log("double precision: the separate process is gone (%s) and a stop was asked: the %d job(s) still "
                     "waiting are not recomputed; their blocks are not counted" % (reason, len(self.order)))
            self.mode = "stopped"
            self._stop_process(wait_s=0.0)
            return
        self.fallback_reason = reason
        self.log("double precision: THE SEPARATE PROCESS IS NOT USED ANY MORE (%s); the %d job(s) still waiting are "
                 "computed in this process with the same function" % (reason, len(self.order)))
        self.mode = "inline"
        self._stop_process(wait_s=0.0)
        for job_id in list(self.order):
            self._run_here(job_id)

    def _stop_process(self, wait_s=10.0):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if wait_s > 0.0 and proc.is_alive():
                self.inq.put(None)
                proc.join(wait_s)
            if proc.is_alive():
                proc.terminate()
                proc.join(10.0)
        except Exception:
            pass
        for q in (self.inq, self.outq):
            try:
                q.close()
                q.cancel_join_thread()
            except Exception:
                pass

    # ---- jobs ---------------------------------------------------------------------------------------------
    def submit(self, job_id, basis, dets):
        if job_id in self.jobs:
            raise AssertionError("job %r was already handed over" % (job_id,))
        dets = np.ascontiguousarray(np.asarray(dets), dtype=np.uint8)
        self.jobs[job_id] = (basis, dets)             # kept until its result is back (the fallback needs it)
        self.order.append(job_id)
        self._pending += int(dets.shape[0])
        if self.mode == "worker":
            if len(self.order) == 1:
                self._head_since = time.time()
            try:
                self.inq.put((job_id, basis, dets))
            except Exception as exc:
                self._fall_back("a job could not be sent (%s: %s)" % (type(exc).__name__, exc))
        elif self.mode == "stopped":
            return                                    # after a stop nothing is computed: the job stays waiting
        else:
            self._run_here(job_id)

    def pending_passes(self):
        return int(self._pending)

    def pending_jobs(self):
        return len(self.order)

    def collect(self, wait=False, max_wait_s=5.0):
        """The finished jobs.  wait=True: when jobs are waiting and none is finished, waits for one, at most
        max_wait_s seconds (the caller asks again: it can then look at the clock and at a stop signal)."""
        out, self.done = self.done, []
        t_wait = time.time()
        while self.mode == "worker" and self.order:
            block = bool(wait) and not out
            try:
                msg = self.outq.get(True, 1.0) if block else self.outq.get_nowait()
            except queue.Empty:
                if self.proc is None or not self.proc.is_alive():
                    self._fall_back("the process ended (exit code %r)" % (getattr(self.proc, "exitcode", None),))
                    break
                if not block:
                    break
                head = self.jobs[self.order[0]][1].shape[0]
                # a pass takes about 0.04 s on Kaggle's processor (reports/12): 300 s + 1 s per pass is far above it
                if time.time() - (self._head_since or time.time()) > self.head_timeout_s + 1.0 * head:
                    self._fall_back("no answer for a job of %d passes after %.0f s"
                                    % (head, time.time() - self._head_since))
                    break
                if time.time() - t_wait > float(max_wait_s):
                    break
                continue
            except Exception as exc:
                self._fall_back("the answer of the process could not be read (%s: %s)" % (type(exc).__name__, exc))
                break
            kind = msg[0]
            if kind == "ready":
                self.worker_info = msg[1]
                continue
            if kind == "done" and msg[1] in self.jobs:
                job_id, res = msg[1], msg[2]
                _basis, dets = self.jobs.pop(job_id)
                self.order.remove(job_id)
                self._pending -= int(dets.shape[0])
                self.passes_done += int(dets.shape[0])
                self.seconds += float(res["seconds"])
                self._head_since = time.time()
                out.append((job_id, res))
                continue
            if kind == "done":
                continue                              # a job already computed here after a fallback
            self._fall_back("the process reported: %s" % (str(msg[-1])[-1500:],))
            break
        out += self.done
        self.done = []
        return out

    def info(self):
        return {"mode": self.mode, "workers_asked": self.workers, "threads_of_the_process": self.blas_threads,
                "fallback": self.fallback_reason, "process": self.worker_info, "passes": self.passes_done,
                "seconds_computing": self.seconds,
                "what": "pipeline.run_network(net, dets, d, T, basis, mode='f64') -- my copy in double precision"}

    def close(self):
        self._stop_process(wait_s=10.0)
