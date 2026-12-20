# examples/ — use the certified test cases

Three small programs for a reader who wants to see a certified test case, or run a decoder on all of them. They
need Python 3.11+, `numpy`, `stim` and `pymatching`; no weight file and no graphics card.

```bash
pip install numpy==2.1.3 stim==1.16.0 pymatching==2.4.0
```

Stim must be at version 1.16.0: a fault is named by its position in the detector error model that this version
writes for the circuit ([`docs/DATA_FORMAT.md`](../docs/DATA_FORMAT.md)). The second program stops if a syndrome
it computes is not the stored one.

| program | what it does |
|---|---|
| [`one_test_case.py`](one_test_case.py) | One certified test case, step by step: the faults, their syndrome, PyMatching alone (right), what the pre-decoder left (from the record), PyMatching on that (wrong), and the certificates on record. Default: the three-fault set of the paper's Fig. 3; `--file data/certified_fast_d17.json --label d17:X:7848` gives the set of Fig. 4; `--list` prints the labels of a file. |
| [`test_your_decoder.py`](test_your_decoder.py) | Runs a decoder on the certified test cases and counts the sets it gets right and wrong, by number of faults. Built in: `pymatching` (the reference) and `recorded-pipeline` (NVIDIA's pre-decoder as recorded for each set, then PyMatching). `--decoder FILE.py` runs yours; `--all` uses every file `data/certified_*.json`. |
| [`my_decoder.py`](my_decoder.py) | The template of a decoder: one function `make_decoder(context)` that returns `decode(detection_events) -> 0 or 1`. As it stands it corrects nothing before the matcher. |

## What the two built-in decoders give

With `--all` at `p = 0.006` (1,584 of the 1,592 certified sets are certified at that value; the other 8 at
`p = 0.003` only):

| decoder | right | wrong | smallest set it gets wrong |
|---|---|---|---|
| `pymatching` | 1,584 | 0 | none |
| `recorded-pipeline` | 0 | 1,584 | 3 faults at distance 9 |

Both lines must come out this way: a failing set is, by definition, a set on which the pipeline is wrong and
PyMatching alone is right. The first line recomputes that for the matcher; the second replays the pre-decoder's
recorded output through the matcher. Running the network itself is level 2 of `verify/verify.py` and needs the
weight files, which NVIDIA distributes ([`docs/REPRODUCE.md`](../docs/REPRODUCE.md)).

## What a result on your own decoder means

- **Wrong on a set**: your decoder fails on a fault set that minimum-weight matching decodes correctly. The
  set has fewer faults than half the code distance.
- **Right on every set**: a regression test passed, nothing more. These sets were found by searching for
  failures of two particular networks; another decoder has its own failing sets, and its smallest failing
  weight has to be searched for with its own outputs. The paper's fine-tuning study is an example: after the
  Fast model was trained further on certified sets, new failing sets of three faults appeared
  ([`retraining/README.md`](../retraining/README.md)).
- **The circuit matters.** The test cases belong to the memory experiment that NVIDIA's code builds (rotated
  surface code, `T = d` rounds, its noise model at one physical error rate `p`), rebuilt here by
  `src/circuit.py`. A decoder made for another circuit or noise model is not what they test.

## Searching for the failing sets of another decoder

The code that found and certified these sets is in `src/` as it ran ([`docs/MODULE_MAP.md`](../docs/MODULE_MAP.md)).
The parts that do not depend on NVIDIA's networks:

| step | module |
|---|---|
| the circuit, its detector error models, the syndrome of a set of faults | `src/circuit.py` |
| is the matcher right, beyond ties? exact minimum weights of both logical classes | `src/exact_matching.py` |
| is the network's decision fixed, beyond rounding? interval enclosure of every layer | `src/certify_interval.py` (written for these convolutional networks) |
| the searches over sets of faults, with their ledgers | `src/search_multi.py`, `src/search4.py`, `src/search5.py`, `src/search6.py` |
| every pair of faults at distance 9 | `src_pairs_d9/` |
