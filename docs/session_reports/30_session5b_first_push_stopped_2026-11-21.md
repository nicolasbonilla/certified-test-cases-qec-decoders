# Session 5, part B: the first push stopped at one self-check (2026-11-21)

## What happened

Part B was sent to Kaggle at 11:58 (kernel `KAGGLE_ACCOUNT/ideaa-session-5b`, version 1, Tesla T4). It waited in
the queue until 16:00, ran 3.3 minutes and stopped with exit code 10: one of the 23 self-checks of part B failed,
and the run script starts nothing of the plan when a self-check fails.

Small results: `kaggle/resultados/2026-11-21_160601_sesion5b/`.

| | |
|---|---|
| Plan text it ran with | third text, SHA-256 `fdc0ebee…aaae9e` (equal to its pin) |
| Step reached | 01, self-checks (`work/session5b/logs/01_selfcheck_5b.log`) |
| Port checks, searches, certificates | none started |
| Passes of the Fast network | 0 (ledger: prior 132,857, started in this run 0) |
| NVIDIA's code | not downloaded, not run |
| Graphics-card time used | 0.06 h of the week's 30 h |

The rule-3 ledger is unchanged. `SESSION5B_EARLIER_RUNS.txt` stays at 0, for the reason given for part A in
`reports/29`: the plan (section 7) carries over "the ledger of a run that started any evaluation", and this run
started none.

The open question of `reports/29` (does a queued notebook read the dataset version it was sent with, or the
newest one?) is not settled by this run: the first copy of the code did receive a newer version while part B
waited, but with the same plan text and with the same files of part B, so the run would look the same either
way. The second private copy for part A stays as it is.

## The failed self-check

`test_rule_4_on_a_small_list_with_a2_after_the_certificates` (`src/tests/test_session5b.py`). It runs a small
search at d' = 5 with a seeded random network, builds a list of its hits, runs R4.3 on them, then R4.4, and asked
that R4.4 decide at least one (hit, p):

```
R4.4: 12 (hit, p): holds 0, does not hold 0, not decided 12 (more than 20 events 12, not reached 0)
assert code == 0 and ra["n_hit_p"] == 2 * n and ra["complete"] and decided > 0     -> AssertionError
```

R4.4 decides a (hit, p) only when the raw symptom s and the residual symptom s' each have at most `max_events`
events (20 in the test; 24 or 20 in the session, by memory). The code did what the plan says: "more events" is
"not decided". The expectation was wrong, and it was a statement about the test's own network: at d' = 5 there
are 120 detectors, and a random network leaves a dense residual. Session 4's test of the same step used d = 3
(24 detectors, `max_events` 24), where every symptom can be decided, which is how the expectation was carried
over without being true any more.

Neither review round caught it. No reviewer could run the tests: they need PyTorch, Stim and PyMatching, and
nothing is calculated on the author's computer. The same was true of part A (`reports/29`).

## What was changed

Only the test and the plan's pin. No function of part B was changed.

1. `src/tests/test_session5b.py`, the body of that one test:
   - with the random network's own re-evaluations, the number of decided (hit, p) must equal the number whose two
     symptoms have at most 20 events, whatever that number is (the assertions that follow hold for any count);
   - the same hits are then given, in a folder of their own, the re-evaluation of a pre-decoder that changes
     nothing (s' = s, no logical flip of its own). Every (hit, p) whose raw symptom has at most 20 events must then
     be decided, none may hold (the pipeline would be the matcher alone, which cannot be both right and wrong), and
     A2 is exercised on them, first "not reached inside the limit", then computed by a further start;
   - the last part of the test (this module's own A2 against the oracle's class weights) takes the X hit with the
     fewest events and says so when none has at most 20.
2. `src/s5b_core.py`: `PLAN5_SHA256` is now the plan's current text,
   `e14322188dc3b240d02d4ab6e4281ec1c5b5d9943489a821776fc43c3a6a9bb5` (the fourth text). The fourth entry of the
   plan's section 9 changed item 3 of A1, which belongs to part A, and section 9 itself; sections 2 to 7 are
   word for word those of the third text. That entry's sentence "part B … runs with that text" describes the first
   push; the second push of part B runs with the fourth text, and this note is where that is recorded. The plan
   itself was not changed again.

The files as they were are kept in `versions/before_s5b_selfcheck_fix_2026-11-21/`.

## Checked before the queue this time

Every line of that test after the failed assertion had never run anywhere. So, before part B goes back to the
queue of the graphics cards, its self-checks are run alone on a Kaggle machine without a graphics card, which
starts at once: private notebook `KAGGLE_ACCOUNT/ideaa-s5b-selfcheck`
(`kaggle/notebook_s5b_selfcheck/selfcheck_5b.py`). It installs what the session installs and runs
`src/tests/test_session5b.py` with the session's two environment variables. It runs nothing of the plan, makes no
pass of the real network (the self-checks use a random network of the same shape; the weight file is only read)
and counts nothing in the ledger. An independent reader also read the change.

The outcome of both, and of the second push, is added below.

## Outcome of the check without a graphics card (16:18 to 16:20)

`kaggle/resultados/2026-11-21_162024_comprobacion_parteB/`: **23 tests passed, 0 failed** (66.8 s of tests; 1.7
minutes in all), on Python 3.13.18, PyTorch 2.11.0+cpu, Stim 1.16.0, PyMatching 2.4.0, gmpy2 2.2.1, with the files
of the new dataset version (SHA-256 of `PLAN_SESION_5.md` `e1432218…`, of `src/s5b_core.py` `ac075753…`, of
`src/tests/test_session5b.py` `298807a1…`, equal to the local files).

The corrected test printed:

```
rule 4 at d = 5 on 6 sets: R4.3 6 certified; R4.4 with the random network's residuals decided 0 of 12 (hit, p)
(holds 0; the others have more than 20 events); with a pre-decoder that changes nothing it decided 12 of 12
(holds 0, as it must); A2 (s5a_radius.w_min_and_verdict (part A's module)) {'below': 12}
```

So the diagnosis holds on this machine too (0 of 12 decidable with the random network), and the certificates and
A2 now run on 12 decided (hit, p) in the self-checks, which they never did before.

What this check does not cover: it ran on Kaggle's image without a graphics card (PyTorch 2.11.0+cpu), and the
session runs on the image with one (2.11.0+cu130, Python 3.13.16). The 22 other tests passed on that image in the
first push; the corrected one has run only on the image without a card.

## The independent reader's verdict, and one more case

Verdict: **SEND**. The reader went through every key the new block reads and found no defect, found no other
test with a wrong expectation of this kind (the seven tests that run after the failed one had all passed in the
first push; the test runner goes on after a failure), and confirmed that "holds == 0" is a logical consequence
when the pre-decoder changes nothing. Points it raised:

- Still not exercised by the self-checks after the first correction: a decided (hit, p) with s' different from s
  or with a logical flip of the pre-decoder, and any `holds` that is true. It proposed a third folder; this was
  added as case (c) of the test: a pre-decoder that removes every event and flips the wrong way (s' empty,
  its flip = 1 − the true one). R4.4 must then hold exactly where the matcher alone is strictly right on s.
- `decided == want` is exact because no symptom can have an event on the isolated detectors of the graph (the
  reader inferred this from the layout; it was not computed). The two checks on Kaggle agree with it.
- Two lines of `kaggle/CONTENIDO_DE_LOS_CONJUNTOS.txt` still showed the old hash of the plan: corrected.
- The sentence of the plan's fourth entry "part B … runs with that text" is not true of the second push. It is
  left as it is (changing it would make a fifth text of the plan and a new pin for both parts while part A is
  running) and is recorded here.
- A2 records from part A's module store an infinite weight as `Infinity` in the JSON files; Python reads it
  back, strict JSON readers do not. To be kept in mind for the deposit.
- Not verified by anyone before the run: everything after the self-checks (the port check on the real network,
  the searches, R4.2, R4.3 and R4.4 on real hits). None of it has ever run at d' = 13, 17, 21.

Second check without a graphics card, with case (c) (16:33 to 16:35):
`kaggle/resultados/2026-11-21_163600_comprobacion2_parteB/`: **23 passed, 0 failed**; test file SHA-256
`aff09477…652931`, equal to the local file. The corrected test printed: random residuals 0 of 12 decided; a
pre-decoder that changes nothing 12 of 12 decided, holds 0; one that removes every event and flips the wrong way
12 decided, holds 12; A2 `{'below': 12}`.

## Second push of part B

Sent at 16:36: kernel `KAGGLE_ACCOUNT/ideaa-session-5b`, version 2, private, Tesla T4, 10-hour limit, with the
first private copy of the code at the version the second check read. In the queue since then. The entry file of
the notebook is unchanged (SHA-256 `afe8751a…4b7790`). Graphics-card time before the push: 0.06 h used of 30 h.
`SESSION5B_EARLIER_RUNS.txt`: 0. Private state checked:
`kaggle/comprobar_privado/2026-11-21_163622_cuaderno_sesion5b_segundo_envio/`.

Rule while it waits or runs: the first copy of the code is not given a new version, and no other part B is sent.
