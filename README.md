<div align="center">

# Certified Test Cases for AI Decoders in Quantum Error Correction: Failures Below Half the Code Distance

**Nicolás Bonilla Vargas** &nbsp;[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--6155--4391-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0006-6155-4391)<br>
Universidad Nacional de Colombia, Bogotá, Colombia · SRH University, Munich, Germany · Daita AI, Munich, Germany

[![Deposit](https://img.shields.io/badge/deposit-1.0.0-blue.svg)](CITATION.cff)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25459425.svg)](https://doi.org/10.5281/zenodo.25459425)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](paper/main.pdf)
[![Supplemental Material](https://img.shields.io/badge/supplement-PDF-b31b1b.svg)](paper/supplement_record.pdf)
[![Registered study](https://img.shields.io/badge/registered-OSF-337ab7.svg)](https://osf.io/r4m7a/)
[![verify](https://github.com/nicolasbonilla/certified-test-cases-qec-decoders/actions/workflows/verify.yml/badge.svg)](https://github.com/nicolasbonilla/certified-test-cases-qec-decoders/actions/workflows/verify.yml)
[![Licence: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Licence: CC BY 4.0](https://img.shields.io/badge/paper%2C%20data%2C%20docs-CC--BY--4.0-lightgrey.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](requirements-verify.txt)

</div>

<p align="center"><img src="docs/img/fig3.png" width="920" alt="A certified three-fault failing set at distance 9, in space and time: PyMatching alone is right; the pre-decoder followed by PyMatching is wrong"></p>

<p align="center"><b>One of the 1,592 certified test cases</b> (Fig. 3 of the paper): three faults at distance 9, in space and time.<br>
(a) PyMatching alone pairs the four detection events and predicts no logical flip, which is right.<br>
(b) NVIDIA's Fast pre-decoder accepts four proposals and leaves one detection event; PyMatching pairs it with the
boundary, and the pipeline predicts a logical flip, which is wrong.<br>
<code>python -B examples/one_test_case.py</code> replays it on a laptop.</p>

Repository: https://github.com/nicolasbonilla/certified-test-cases-qec-decoders &nbsp;·&nbsp; Archived copy: https://doi.org/10.5281/zenodo.25459425 &nbsp;·&nbsp; Paper: [PDF](paper/main.pdf), [Supplemental Material](paper/supplement_record.pdf) &nbsp;·&nbsp; Registration of the fine-tuning study: https://osf.io/r4m7a/

## Abstract of the paper

> AI decoders for quantum error correction are fast but, unlike matching, seldom guarantee which errors they
> correct. We propose certified test cases: sets of circuit-level faults on which a pre-decoder provably turns
> a correct matching decision into a wrong one. Two proofs, an interval enclosure of the network and exact
> matching weights of both logical classes, exclude artefacts of rounding and tie-breaking. For NVIDIA's two
> open-weight pre-decoders followed by PyMatching, the smallest test cases we find have fewer faults than half
> the code distance *d*: for the Fast model, three at *d* = 9, four at *d* = 11 and 13, six at *d* = 17 and
> seven at *d* = 21; for the Accurate model, four at *d* = 13. At *d* = 9 no single fault or pair fails for the
> Fast model in our implementation, so three is the minimum there. In a pre-specified measurement at *d* = 9,
> the Fast pipeline, in our implementation, made about 1.5 and 1.6 times as many logical errors as PyMatching
> alone at *p* = 0.0015 and 0.001, and the Accurate pipeline 0.6 times as many at *p* = 0.0015. In a small
> fine-tuning of NVIDIA's released model with NVIDIA's training code (commit 2747f529, patched as listed; *N* =
> 2×10⁷ samples, about 0.3 % of NVIDIA's training), certified failure cases removed 47.4 % of failures in new
> families (failing sets that share at most one fault with any training case) (A2, noise change only: 27.1 %);
> a reduction of the logical error rate beyond the noise change was not shown at *p* = 0.001–0.0015; an
> increase at *p* = 0.003 and 0.006 of at most 5 % was not shown (upper limits 1.014, 1.022). A fallback rule
> without training (PyMatching alone if at most one detection event is left) fixed more of these sets (55.3 %);
> in this fine-tuning the logical error rate was 7 % and 4 % above the released model's at *p* = 0.001 and
> 0.0015, and new three-fault failing sets appeared. We release the test cases and propose that decoder
> releases report the smallest failing set found.

---

## Try it in a minute

```bash
git clone https://github.com/nicolasbonilla/certified-test-cases-qec-decoders.git certified-test-cases
cd certified-test-cases

# 1. check the deposit: Python 3.11+, standard library only, seconds
python -I -B verify/verify.py --level 0

# 2. replay the three-fault test case of the figure above: no weight file, no graphics card
pip install numpy==2.1.3 stim==1.16.0 pymatching==2.4.0
python -B examples/one_test_case.py

# 3. run a decoder on the certified test cases
python -B examples/test_your_decoder.py                                    # PyMatching alone
python -B examples/test_your_decoder.py --decoder recorded-pipeline        # NVIDIA's pre-decoder as recorded, then PyMatching
python -B examples/test_your_decoder.py --decoder examples/my_decoder.py   # yours: edit the template
```

Step 2 computes the syndrome of the three faults and both runs of PyMatching, reads what the pre-decoder did from
the record, and prints, among other lines:

```
3. PyMatching alone, on that syndrome (weights of p = 0.006): predicts 0 -> right
5. PyMatching on what is left: predicts 0; the pipeline predicts 1 XOR 0 = 1 -> wrong
RESULT: the matcher alone is right and the pipeline is wrong on this set of 3 faults, as recorded.
```

Step 3 prints, for the two built-in decoders:

```
certified_fast_d9.json: Fast model, distance 9: 482 sets certified at p = 0.006, right on 482, wrong on 0
certified_fast_d9.json: Fast model, distance 9: 482 sets certified at p = 0.006, right on 0, wrong on 482
   wrong, by number of faults: 3 faults: 8, 4 faults: 474 (half the distance is 4.5)
```

The full reproduction, with what each level establishes and what cannot be repeated from here, is under
[Reproduce at three levels](#reproduce-at-three-levels).

## Test your own decoder

A decoder is one Python function; [`examples/my_decoder.py`](examples/my_decoder.py) is the template:

```python
def make_decoder(context):                      # called once per file of test cases, basis and p
    matcher = pymatching.Matching.from_detector_error_model(context["dem"])

    def decode(detection_events):               # numpy uint8 array, one entry per detector of the circuit
        residual, frame = my_predecoder(detection_events)             # your first stage
        return int(frame) ^ int(matcher.decode(residual)[0])          # predicted flip of the logical observable
    return decode
```

[`examples/test_your_decoder.py`](examples/test_your_decoder.py) builds the circuit of each test case, computes
its syndrome and its true logical flip, calls `decode` and counts, by number of faults. On every one of these
sets minimum-weight matching alone is right. So a decoder that is **wrong on a set** fails on fewer faults than
half the code distance, on a set that matching handles. A decoder that is **right on all of them** has passed a
regression test, nothing more: these sets were found by searching for failures of two particular networks, and
another decoder's smallest failing set has to be searched for with its own outputs. The circuit is the memory
experiment that NVIDIA's code builds, with its noise model. [`examples/README.md`](examples/README.md) says what
the test cases do and do not test, and where the code of the searches and of the two proofs is.

---

## The figures of the paper

The four figures of the main text, as previews; Fig. 3 is at the top of this page. The captions are short forms of
those in the paper. The sources are in [`paper/figs/`](paper/figs/), and
[`docs/FIGURE_PROVENANCE.md`](docs/FIGURE_PROVENANCE.md) says where each plotted value comes from.

<p align="center"><img src="docs/img/fig1.png" width="900" alt="Figure 1 of the paper: a failing set and its three certificates"></p>

**Figure 1. A failing set and its three certificates.** A set *F* of circuit-level faults produces a syndrome and
a logical flip. PyMatching alone predicts the flip. The pre-decoder proposes corrections that turn the syndrome
into a residual and carry a logical frame; PyMatching then decodes the residual, and the pipeline's prediction is
wrong. The set is *certified* when (i) NVIDIA's code as shipped, its network module in 16-bit arithmetic and its
unmodified program, returns the same wrong prediction, (ii) an interval enclosure fixes the sign of the logit of
every decision of the network, and (iii) exact minimum weights fix both matching outcomes beyond the matcher's
integer rounding.

<p align="center"><img src="docs/img/fig2.png" width="560" alt="Figure 2 of the paper: weights of the smallest failing sets found, below half the distance"></p>

**Figure 2. Weights of the smallest failing sets found.** Filled symbols: the smallest certified failing sets of
the two pipelines. Open discs: the smallest certified failing sets of the Fast pipeline among the subsets of one
logical path per basis (at *d* = 21, certified at *p* = 0.006). All lie below half the distance (dashed). Each is
an upper bound on the smallest failing weight of its pipeline. At *d* = 9 the bound is attained for the Fast
pipeline: no single fault and no pair of faults fails, so three is its smallest failing weight. Dotted: the weights
(two to four) of the candidates sampled for the Fast pipeline at *d* = 17 and 21; none of these candidates fails,
which does not exclude failing sets of these weights. Triangles, for comparison: the smallest sets on which the
same searches recorded PyMatching alone as wrong. These are not failing sets in the sense of the paper's
definition: on them the lightest explanation in the right class weighs more than half the lightest logical path,
outside the matcher's guarantee. The searches were aimed at the pipelines, so the two kinds of symbol are not on an
equal footing. No dependence on *d* is fitted.

<p align="center"><img src="docs/img/fig4.png" width="900" alt="Figure 4 of the paper: how a failure arises on a logical path"></p>

**Figure 4. How a failure arises on a logical path** (a six-fault set of the path search at *d* = 17, Fast model;
weights at *p* = 0.006; `python -B examples/one_test_case.py --file data/certified_fast_d17.json --label d17:X:7848`).
(a) PyMatching alone sees five detection events and joins them along the six faulty edges, the lighter of the two
explanations. (b) The pre-decoder corrects three edges that the faults did not touch, joining neighbouring events.
Faults and corrections now form one string of nine edges, heavier than half the path, with a single event at its
end. (c) PyMatching sees only that event and completes the string the lighter way, through the other eight edges.
Faults, corrections and matching together flip every edge of the path: a logical error. The pre-decoder commits to
its corrections before the matcher weighs the whole syndrome.

---

## What the paper establishes

Learned decoders are fast but, unlike minimum-weight matching, seldom guarantee which errors they correct. The
paper proposes **certified test cases**: sets of circuit-level faults on which a pre-decoder provably turns a
correct matching decision into a wrong one, that is, **sets on which the pipeline returns the wrong logical
outcome while PyMatching alone, on the same syndrome, returns the right one**. The *smallest failing weight* is
the smallest number of faults in any such set; each test case bounds it from above. The paper applies this to
NVIDIA's two open-weight pre-decoders, each followed by PyMatching, with searches whose rules and budget were
written before they ran.

- **What is certified.** For the Fast model, the smallest certified failing sets found have **three faults at
  distance 9**, **four at distances 11 and 13**, **six at distance 17** and **seven at distance 21** (at
  `p = 0.006`, the one value at which NVIDIA's code was run there). For the Accurate model, **four faults at
  distance 13**, among **584 certified sets** (331 placements of eleven four-fault patterns and 253 five-fault
  subsets of logical paths). Every one has fewer faults than half the code distance.
- **Three is the smallest failing weight of the Fast pipeline at distance 9.** Every single fault (23,797) and
  every pair of faults (141,562,404) was evaluated at both values of `p`, and none is a failing set. That three
  faults can fail is certified; that no smaller set fails is an exhaustive evaluation in the audit's
  implementation, not a proof (the single-precision screen evaluated every pair, 1,563,754 of them were
  evaluated again in double precision, and NVIDIA's code was not run on the pairs).
- **How.** A failing set is certified at `p` when three certificates hold. Two are computer-assisted proofs: an
  interval enclosure of the whole network fixes the sign of every decision, so the failure does not depend on
  floating-point rounding; and exact minimum weights of both logical classes fix the outcome of both matchings,
  so it does not depend on tie-breaking. The third is NVIDIA's code as shipped, which returns the same failure
  in the 16-bit arithmetic of its network module and through its unmodified program, each with and without its
  compilation step, on one type of graphics card.
- **What the sets imply.** At distance 9, in the detector error model, the three-fault sets bound the Fast
  pipeline's logical error probability from below by a term of order `p³`, at the grid values of `p` between
  `10⁻⁵` and `10⁻⁴`.
- **The sampled measurements.** In a measurement specified in advance, the Fast pipeline at distance 9, in the
  audit's implementation, made about 1.5 and 1.6 times as many logical errors as PyMatching alone on the same
  shots at `p = 0.0015` and `0.001`, below the noise of NVIDIA's tables; a prediction of an excess at
  distance 11 (`p = 0.0015`) also held. In a comparison fixed in advance, the Accurate pipeline made fewer
  logical errors than PyMatching alone at distance 9, below its receptive field of 13, where NVIDIA's model
  card claims no performance. An earlier, exploratory measurement at distance 9 is reported separately and
  never pooled with it.
- **The registered fine-tuning study.** The paper also tests, in a registered study, whether training the Fast
  model further on the certified test cases helps. In a small fine-tuning of NVIDIA's released model with
  NVIDIA's training code (commit 2747f529, patched as listed; N=2×10⁷ samples, about 0.3 % of NVIDIA's
  training), certified failure cases removed 47.4 % of failures in new families (failing sets that share at
  most one fault with any training case) (A2, noise change only: 27.1 %); a reduction of the logical error rate
  beyond the noise change was not shown at p=0.001–0.0015; an increase at p=0.003 and 0.006 of at most 5 % was
  not shown (upper limits 1.014, 1.022). Fine-tuning with the test cases fixed failing sets that share at most
  one fault with any training case more often than the same fine-tuning without them. It did not lower the
  logical error rate: at p=0.001 and 0.0015 the fine-tuned models made 7 and 4 % more logical errors than the
  released model, and more in every seed. A fallback rule that needs no training fixed more of these sets (55.3
  %) and made fewer logical errors at these two values of p. No guarantee is restored: more than half of the
  sets were not fixed, and each model fine-tuned with the test cases has failing sets of three faults that the
  released model does not have. The study says nothing about what training at NVIDIA's scale would do.
  (Registration: https://osf.io/r4m7a/.)
- **What the certified sets do not show.** They are not a comparison of error rates: the paper gives no
  estimate of what they contribute at the values of `p` of NVIDIA's tables. The sampled results hold for the
  audit's implementation, one noise family and the points measured; NVIDIA's program ran only on the shots the
  implementation selected; the measurement does not identify the faults of a shot, so it does not show that
  the certified sets cause the excess; nothing is extrapolated in `p` or `d`, and no entry of NVIDIA's tables
  is contradicted (they stop at `p = 0.003`). Outside the Fast model at distance 9 the searches are not
  exhaustive, so the weights found are upper bounds on the smallest failing weight. The 584 sets of the
  Accurate model are not 584 independent failure modes. PyMatching alone also fails on some four-fault sets at
  distance 9. NVIDIA's code was run on one type of graphics card and in one of the arithmetics in which the
  models can be run.

This repository is the **reproduction record** of the paper: the fault sets with their certificates and the
recorded outcomes of the runs of NVIDIA's code, the rules and plans written before each stage, the audit code as
it ran, the stored results and logs of every run, the counts of both sampled measurements, the registered
fine-tuning study with its outputs, and a verification script.
**It is not a claim that everything re-runs here**: the searches, the study of all pairs and the runs of
NVIDIA's code are recorded, not repeated; [`docs/REPRODUCE.md`](docs/REPRODUCE.md) says what a clean clone
reaches.

---

## The certified sets at a glance

| model | distance | candidates searched | fail (double precision) | certified (at both `p`) | smallest certified | data file |
|---|---|---|---|---|---|---|
| Fast | 9 | all 23,797 single faults | 0 | -- | -- | (in `results/`) |
| Fast | 9 | all 141,562,404 pairs of faults (a separate study) | 0 | -- | -- | [`data/pairs_d9_study.json`](data/pairs_d9_study.json) |
| Fast | 9 | 97,756 sets of 2 to 4 faults (stage 1) | 490 | 490 (480) | 3 faults (8 sets) | [`data/certified_fast_d9.json`](data/certified_fast_d9.json) |
| Fast | 11 | 48 images of sets of d = 9 | 11 | 11 (11) | 4 faults (11 sets) | [`data/certified_fast_d11.json`](data/certified_fast_d11.json) |
| Fast | 13 | 48 images | 1 | 1 (1) | 4 faults (1 set) | [`data/certified_fast_d13.json`](data/certified_fast_d13.json) |
| Fast | 13 | 90,000 sets of 2 to 4 faults (stage 4) | 184 | 184 (172) | 4 faults (184 sets) | [`data/certified_fast_d13_search.json`](data/certified_fast_d13_search.json) |
| Fast | 17, 21 | 100,000 sets of 2 to 4 faults at each (stage 4) | 0 | -- | -- | (in `results/`) |
| Fast | 17 | 39,128 subsets of 5 to 8 edges of one logical path per basis (stage 5) | 367 | 256 (256), of 256 examined | 6 faults (74 sets) | [`data/certified_fast_d17.json`](data/certified_fast_d17.json), [`data/failing_fast_d17.csv`](data/failing_fast_d17.csv) |
| Fast | 21 | 148 sets fixed in advance, in four families (stage 6) | 0; 0; 41; 25 | --; --; 41; 25, at `p = 0.006` | 7 faults (6 sets) | [`data/certified_fast_d21.json`](data/certified_fast_d21.json), [`data/candidates_fast_d21.csv`](data/candidates_fast_d21.csv) |
| Accurate | 13 | 48 images | 0 | -- | -- | [`data/transferred_images.csv`](data/transferred_images.csv) |
| Accurate | 13 | 499,952 sets of 1 to 6 faults (stage 3) | 22,025 | 584 (584), of 1,929 examined by the interval certificate | 4 faults (331 sets) | [`data/certified_accurate_d13.json`](data/certified_accurate_d13.json) |

At distance 21 the failing sets satisfy the two proofs at both values of `p`; NVIDIA's code was run on them at
`p = 0.006` only, so they are certified at `p = 0.006`.

The sampled logical error rates of the two measurements (counts on the same shots, ratios, sign tests, and
NVIDIA's outcome on the shots given to it) are in [`data/rates_measure_f.csv`](data/rates_measure_f.csv)
(exploratory) and [`data/rates_measure_g.csv`](data/rates_measure_g.csv) (pre-specified).

For the Accurate model the two proofs ran within fixed time limits and NVIDIA's code received the first 2,000
failing sets of each basis; the 21,441 failing sets that are not certified are **undecided, not refuted**, and
are listed with their status in [`data/uncertified_accurate_d13.csv`](data/uncertified_accurate_d13.csv).

Each set is given by its mechanisms (entries of Stim's undecomposed detector error model), with its syndrome,
its residual syndrome, its logical flip, the margin of the closest decision, the summary of the interval
certificate, the exact weights of both logical classes at each `p`, and the outcome of each run of NVIDIA's
code: [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md).

---

## What is in the deposit, and what is not

**In it**

- `data/` — the certified sets and the uncertified ones, the summary of the study of all pairs at d = 9 and
  the counts of the sampled measurements, in a documented form, built from the stored results by
  `tools/build_data.py`.
- `results/` — the stored results and logs of every run, as downloaded from the Kaggle notebooks where they
  ran, minus the exclusions below.
- `rules/` — the rules and plans written before each stage, before each sampled measurement, before the study of
  all pairs (with its three amendments) and before the second-level re-check, byte for byte apart from one word
  in two of them (in Spanish), with their SHA-256; an English summary is in [`docs/RULES_AND_PLANS.md`](docs/RULES_AND_PLANS.md).
- `src/`, `src_pairs_d9/`, `vm/`, `notebooks/` — the audit code as it ran, unchanged apart from the same word in
  five test files ([`docs/MODULE_MAP.md`](docs/MODULE_MAP.md)); `src_pairs_d9/` is the code of the study of all pairs.
- `examples/` — three small programs: one certified test case step by step, and a decoder of your own on all of
  them ([`examples/README.md`](examples/README.md)); they need Stim and PyMatching and no weight file.
- `verify/verify.py` — the verification script, three levels; `verify/reference_reports/` — the reports of
  the runs quoted below; `tests/` — tests of its first level.
- `retraining/` — the registered fine-tuning study: the registered package, the log of departures from it, the
  ledgers and training records, the evaluation outputs (one value per shot) and the programs that turn them into the
  tables of the paper; it has its own [`README.md`](retraining/README.md).
- `paper/` — the paper and its Supplemental Material as PDF ([`paper/main.pdf`](paper/main.pdf),
  [`paper/supplement_record.pdf`](paper/supplement_record.pdf)), their sources (`paper/main.tex`,
  `paper/supplement_record.tex`), the figure sources and their data, and the number files of each later stage
  with the scripts that wrote them.

**Not in it** ([`docs/WHAT_IS_NOT_INCLUDED.md`](docs/WHAT_IS_NOT_INCLUDED.md))

- **The weight files of the two models, and the fine-tuned ones derived from them.** NVIDIA distributes the
  former under the NVIDIA Open Model License; the latter are not part of this release. The
  deposit identifies all of them by name, size and SHA-256 ([`NOTICE`](NOTICE),
  `retraining/NOT_DEPOSITED.tsv`); level 2 of the script needs them,
  and the reader obtains them from NVIDIA.
- **Any file of NVIDIA's code repository, and anything made by copying its content**: its circuit text, its
  configuration dumps and the output of its launcher were removed from the stored results (525 files under
  rules V1, G1 and G2, each listed with its SHA-256 in `results/EXCLUDED_FILES.tsv`). The deposit identifies
  the code by its commit; the audit's own comparison with that code is kept. One exception: the patch files in
  `retraining/` that record our changes to its training code show the lines around each change; they are kept with
  the licence (Apache 2.0) and the notice file of that repository (`retraining/licenses/`).
- **The names of the Kaggle accounts.** Kaggle prints the owner of a private dataset or notebook in its
  paths and identifiers, so the name stood in the stored results and logs, the session reports, two plans and
  five test files. In every file of the deposit it is written `KAGGLE_ACCOUNT`, and nothing else in those files
  changes. `results/FILTERED_FILES.tsv` lists each of them with the SHA-256 of the stored file and of the
  deposited one, and level 0 compares the digests that the runs recorded with the former. `retraining/` has its own
  list, and there the name of any other account is written `OTHER_KAGGLE_ACCOUNT`.

Six large result files (179 MB of JSON) are in the repository as one compressed archive of 5 MB,
`results/LARGE_FILES.zip`; `python -I -B tools/large_results.py unpack` writes them in place.

---

## Reproduce at three levels

```bash
# level 0: Python 3.11+, standard library only, seconds
python -I -B tools/large_results.py unpack        # optional: without it level 0 passes and skips the checks that need these files
python -I -B verify/verify.py --level 0 --report level0.json

# the fine-tuning study alone: its files against the registration, then its tables written again from its outputs
python -I -B verify/verify_study.py
python -I -B tools/rebuild_study_tables.py . ../rebuild_scratch              # needs requirements-verify.txt

# level 1: Stim and PyMatching, no weight file, no graphics card
pip install numpy==2.1.3 stim==1.16.0 pymatching==2.4.0
python -B verify/verify.py --level 1 --report level1.json                   # every certified set
python -B verify/verify.py --level 1 --only-stages --report level1_s.json   # only stages 4 to 6 (d = 13, 17, 21)
python -B verify/verify.py --level 1 --fault-injection --report level1_fi.json   # also insert the faults in the circuit

# level 2: the two weight files, which you obtain from NVIDIA yourself (their SHA-256 is checked first)
pip install -r requirements-verify.txt
python -B verify/verify.py --level 2 --weights-fast <file> --weights-accurate <file> --report level2.json
```

Level 0 checks the deposited files against their digests, rebuilds the data files from the stored results, and
checks statements, tables and figure coordinates of the paper against them. Level 1 rebuilds the circuits and
recomputes the syndrome and the exact-weight certificate of every certified set. Level 2 identifies the two
weight files by their digests and recomputes the decisions of the network and the interval certificate. Each
level prints one line per check and a `PASS` / `FAIL` summary, and writes a JSON report. Exit code 0 = pass,
1 = a mismatch, 2 = the level could not run.

## Reproducibility at a glance

*What the script has been run on, as the Supplemental Material ("The verification script: what it has been run
on") states it. The reports are in [`verify/reference_reports/`](verify/reference_reports/) or, for the first
runs of levels 1 and 2, in the stored results of the run that made them.*

| Layer | Reproducible here? | How |
|---|---|---|
| **Integrity and consistency of the deposit; the paper's tables, plotted points and numbers of every stage and of both sampled measurements compared with the data; the paper's own scripts of stages 1 to 3 regenerating their outputs** | ✅ **PASS** (2026-12-20) — 585 checks, 0 failures, 0 skipped (large result files unpacked) | `python -I -B verify/verify.py --level 0` |
| **The same on a fresh clone**, before the six large result files are unpacked | ✅ **PASS** (2026-12-20) — 576 checks, 0 failures, 8 skipped | the same command |
| **Syndromes and the exact-weight certificate of the 1,086 sets certified by stages 1 to 3** | ✅ run once, on the folder as it stood after stage 3, as part of the analyses of stage 4: no set differed | level 1 |
| **The same for the 506 sets certified by stages 4 to 6** (184 at d = 13, 256 at d = 17, 66 at d = 21) | ✅ **PASS** (2026-11-28), on a copy of the folder, without and with `--fault-injection`: no set differed | level 1, `--only-stages` |
| **Decisions of the network and the interval certificate** | ✅ run on the 502 sets of the Fast model certified by stages 1 to 3 and 50 of the Accurate model drawn with a fixed seed, and (2026-11-28) on the 506 sets of stages 4 to 6: no set differed. Every certified set of the Fast model has been through the three levels; for the Accurate model, whose budget is spent, level 2 covers the 50 sets. Needs the weight files from NVIDIA | level 2 |
| **NVIDIA's unmodified code in 16-bit arithmetic** (the third certificate) | ❌ not from this deposit: its outcomes are recorded in `results/`, observed on one NVIDIA Tesla T4 | `results/.../confirm_hits.csv` |
| **The searches, the study of all pairs, the sampled measurements** | ❌ recorded, not re-run; their counts are checked against the stored summaries | level 0 |
| **The fine-tuning study**: its files against the registration; every table and number of its section written again from the deposited outputs | ✅ **PASS** (2026-12-20): PASS, 6 checks with `--account-name`; PASS, every rebuilt table and number equals the deposited one | `verify/verify_study.py`, `tools/rebuild_study_tables.py` |
| **The training runs and the evaluation of the fine-tuned models** | ❌ recorded, not re-run: they need NVIDIA's code and weights and a graphics card | `retraining/records/`, `retraining/results/` |
| **Continuous integration** | ⚠️ level 0, its tests and level 1 run on GitHub at every push; no result of this deposit is taken from those runs | `.github/workflows/verify.yml` |

Level 1 compares class weights to a relative tolerance of `1e-9`, the verdicts exactly. The level-2 re-check of
the 506 sets made 1,012 passes of the network, counted with the Fast model's budget, which stands at 497,155 of
500,000 after it.

---

## Stages and run folders

The paper's six stages, the two sampled measurements and the study of all pairs are the runs below. The folder
names in `results/resultados/`, `notebooks/` and `rules/` keep their original names (Spanish: *sesion* = session,
*medida* = measurement, *parejas* = pairs).

| in the paper | run folders and notebooks |
|---|---|
| validation against NVIDIA's code; all single faults at d = 9 | session 1 |
| stage 1: search over sets of two to four faults, Fast, d = 9 | session 2 |
| stage 2: certificates of the 490 failing sets; the 48 images | session 3 |
| stage 3: search of the Accurate model, d = 13 | session 4 |
| stage 4: analyses of the sets already found; search at d = 13, 17, 21 | session 5, parts A and B |
| stage 5: path search at d = 17 | session 6 |
| stage 6: the 148 sets fixed in advance at d = 21 | session 7, parts A and B |
| reading of the stored outputs (how a failure arises on a logical path) | analysis C, C v2, C7 |
| exploratory measurement | measurement F |
| pre-specified measurement | measurement G (technical test T; runs A, B, C) |
| all pairs of faults at d = 9 | pairs_d9 (timing; runs 2 to 4) |

---

## Repository structure

```
.
├── data/                      # the fault sets, clean and documented (built from results/)
│   ├── certified_fast_d9.json, certified_fast_d11.json, certified_fast_d13.json
│   ├── certified_accurate_d13.json, uncertified_accurate_d13.csv
│   ├── two_proofs_only_fast_d9_time_translations.json, floor_fast_d9.csv, transferred_images.csv
│   ├── certified_fast_d13_search.json, certified_fast_d17.json, failing_fast_d17.csv   # stages 4, 5
│   ├── certified_fast_d21.json, candidates_fast_d21.csv                                 # stage 6
│   ├── pairs_d9_study.json                                                              # all pairs at d = 9
│   ├── rates_measure_f.csv, rates_measure_g.csv                                         # the sampled measurements
│   ├── sessions.json, ledgers.json, MANIFEST.sha256   # sessions.json, ledgers.json: runs up to stage 3 only
│   └── session5/README.md     #   where the data of stages 4 to 6 and of the measurements are
├── results/                   # the stored results and logs of every run, minus the exclusions
│   ├── resultados/<run>/      #   one folder per run, as downloaded (README.md inside results/)
│   ├── dataset_code/          #   what travelled between runs (session4_prior/; session7_inputs/: the 148 sets)
│   ├── EXCLUDED_FILES.tsv, FILTERED_FILES.tsv, DEDUPLICATED.tsv, SESSION_INPUTS.tsv
│   └── LARGE_FILES.tsv, LARGE_FILES.zip   # six large result files, compressed (tools/large_results.py unpack)
├── retraining/                # the registered fine-tuning study (README.md inside)
├── rules/                     # the rules (Spanish) and the plans, and SHA256SUMS
├── src/                       # the audit code as it ran: the independent pipeline, the two proofs,
│   └── tests/                 #   the searches, the drivers; and its 154 self-checks
├── src_pairs_d9/              # the code of the study of all pairs at d = 9, with its tests
├── vm/, notebooks/            # the ordered steps of each run and the entry file of each notebook
├── examples/                  # one test case step by step; a decoder of your own on all of them
├── verify/verify.py           # the verification script: levels 0, 1, 2
├── verify/reference_reports/  # the reports of the runs quoted above
├── tests/test_level0.py       # tests of level 0 (standard library)
├── tools/                     # build_data.py (results -> data), make_manifest.py, large_results.py,
│                              #   assemble_release.py (how this tree was assembled; cannot be re-run from a clone)
├── paper/                     # main.pdf, supplement_record.pdf, their sources (.tex, refs.bib), figs/, tables/, data/
│                              #   (numbers_for_text.md and the *_numbers.md of each later stage: the origin of every number)
├── docs/                      # REPRODUCE, DATA_FORMAT, FIGURE_PROVENANCE, RULES_AND_PLANS,
│                              #   WHAT_IS_NOT_INCLUDED, MODULE_MAP, session_reports/ (the report written after each run),
│                              #   img/ (the previews of the figures shown on this page)
├── MANIFEST.sha256            # SHA-256 of every file of the Git repository
└── CITATION.cff, .zenodo.json, LICENSE, NOTICE, requirements-verify.txt
```

---

## Citation

If you use this work, please cite the manuscript and the deposit (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@unpublished{BonillaVargas2026Predecoders,
  title  = {Certified Test Cases for AI Decoders in Quantum Error Correction: Failures Below Half the Code Distance},
  author = {Bonilla Vargas, Nicol\'as},
  note   = {Manuscript},
  year   = {2026}
}

@software{BonillaVargas2026PredecodersRepository,
  title     = {Certified Test Cases for AI Decoders in Quantum Error Correction: Failures Below Half the Code Distance
               (reproduction repository)},
  author    = {Bonilla Vargas, Nicol\'as},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.25459425},
  url       = {https://github.com/nicolasbonilla/certified-test-cases-qec-decoders},
  year      = {2026}
}
```

## Licences

The repository is dual-licensed ([`LICENSE`](LICENSE)):

- **Code** — [MIT](LICENSE): `src/`, `examples/`, `vm/`, `notebooks/`, `tools/`, `verify/`, `tests/`, `.github/`, the
  scripts `paper/data/*.py` and `paper/figs/*.py`, and the programs under `retraining/`.
- **Paper, data and documentation** — [CC BY 4.0](LICENSE): `paper/` (text, figures, tables and their data),
  `data/`, `results/`, `rules/`, `docs/`, `README.md` and the rest of `retraining/`.
- **Neither licence covers anything of NVIDIA.** Neither the weight files of the audited models nor the code
  of NVIDIA's public repository is in this repository, except the lines quoted in the patch files of `retraining/`
  (Apache 2.0, NVIDIA), and nothing here licenses them ([`NOTICE`](NOTICE)).
  This work is independent of NVIDIA and is not endorsed by it.
