# Measurement G: numbers for the paper

Written by `paper/data/make_measure_g_numbers.py` from: `kaggle/resultados/2026-11-27_182404_medidaG_a`, `kaggle/resultados/2026-11-27_222329_medidaG_b`, `kaggle/resultados/2026-11-28_034748_medidaG_c`

## Run G-A

- exit code 0 (every order of the run ran to its number of shots); stop None; plan 2f2e7074dc8843084355978d5f2a7900e11001a5f7dcbd7c762207154a208d02; code 805f4f90b01425bcbcc544be6eb88aee76f2a6eaf954c071dc75bad8214ed488; numbers as planned: True; flags: none
- ledger: 20000000 screened shots; 9705 double-precision passes (of which the shots of E 9301); 47618 passes of NVIDIA's module (0 counted after they were made); spent: True

### Order 1 (G1; fast model, d = 9, p = 0.0015): G.01, confirmed
- status complete; 6000000 shots of the 6000000 fixed in advance; 104.9 min of 115.0
- counts (two bases): both right 5999474, pipeline wrong only 302, matcher wrong only 181, both wrong 43
- logical errors: pipeline 345 (rate 5.75e-05, 5.159e-05 to 6.39e-05), PyMatching alone 224 (rate 3.733e-05, 3.26e-05 to 4.256e-05)
- ratio 1.54, 95 % conditional interval 1.316 to 1.802
- five pairs: (a) 302 against 181, p = 4.07e-08, rejects (more); (b) 302 against 181, p = 4.07e-08, rejects (more); (c) 302 against 181, p = 4.07e-08, rejects (more); (d) 302 against 181, p = 4.07e-08, rejects (more); (e) 302 against 181, p = 4.07e-08, rejects (more)
- N_in 42482, s 4199; shots given to NVIDIA's code 4725; vendor's outcome same as ours on 4725 of 4725 (different 0)
- decisions of NVIDIA's module differing from ours, all inside the margin: {'asshipped': 120, 'asshipped_nocompile': 122}
- basis X alone (descriptive): (a) 155 against 89, p = 2.85e-05
- basis Z alone (descriptive): (a) 147 against 92, p = 0.000453
- F at the same p (exploratory): ratio 1.402 (1.218 to 1.613), 322 against 211 in 6600000 shots

### Order 2 (G1; fast model, d = 9, p = 0.001): G.01, confirmed
- status complete; 14000000 shots of the 14000000 fixed in advance; 244.9 min of 265.0
- counts (two bases): both right 13999820, pipeline wrong only 104, matcher wrong only 57, both wrong 19
- logical errors: pipeline 123 (rate 8.786e-06, 7.302e-06 to 1.048e-05), PyMatching alone 76 (rate 5.429e-06, 4.277e-06 to 6.795e-06)
- ratio 1.618, 95 % conditional interval 1.242 to 2.102
- five pairs: (a) 104 against 57, p = 0.000263, rejects (more); (b) 104 against 57, p = 0.000263, rejects (more); (c) 104 against 57, p = 0.000263, rejects (more); (d) 104 against 57, p = 0.000263, rejects (more); (e) 104 against 57, p = 0.000263, rejects (more)
- N_in 44221, s 4396; shots given to NVIDIA's code 4576; vendor's outcome same as ours on 4576 of 4576 (different 0)
- decisions of NVIDIA's module differing from ours, all inside the margin: {'asshipped': 119, 'asshipped_nocompile': 135}
- basis X alone (descriptive): (a) 53 against 25, p = 0.00203
- basis Z alone (descriptive): (a) 51 against 32, p = 0.0475
- F at the same p (exploratory): ratio 2.057 (1.622 to 2.604), 161 against 68 in 15600000 shots

## Run G-B

- exit code 0 (every order of the run ran to its number of shots); stop None; plan 2f2e7074dc8843084355978d5f2a7900e11001a5f7dcbd7c762207154a208d02; code 805f4f90b01425bcbcc544be6eb88aee76f2a6eaf954c071dc75bad8214ed488; numbers as planned: True; flags: none
- ledger: 8000000 screened shots; 9513 double-precision passes (of which the shots of E 9311); 47514 passes of NVIDIA's module (0 counted after they were made); spent: True

### Order 3 (G2; fast model, d = 11, p = 0.0015): G.03, more
- status complete; 8000000 shots of the 8000000 fixed in advance; 223.1 min of 360.0
- counts (two bases): both right 7999789, pipeline wrong only 127, matcher wrong only 72, both wrong 12
- logical errors: pipeline 139 (rate 1.737e-05, 1.461e-05 to 2.052e-05), PyMatching alone 84 (rate 1.05e-05, 8.375e-06 to 1.3e-05)
- ratio 1.655, 95 % conditional interval 1.273 to 2.154
- five pairs: (a) 127 against 72, p = 0.000118, rejects (more); (b) 127 against 72, p = 0.000118, rejects (more); (c) 127 against 72, p = 0.000118, rejects (more); (d) 127 against 72, p = 0.000118, rejects (more); (e) 127 against 72, p = 0.000118, rejects (more)
- N_in 90778, s 9100; shots given to NVIDIA's code 9311; vendor's outcome same as ours on 9311 of 9311 (different 0)
- decisions of NVIDIA's module differing from ours, all inside the margin: {'asshipped': 265, 'asshipped_nocompile': 313}
- basis X alone (descriptive): (a) 58 against 35, p = 0.022
- basis Z alone (descriptive): (a) 69 against 37, p = 0.00244

## Run G-C

- exit code 0 (every order of the run ran to its number of shots); stop None; plan 2f2e7074dc8843084355978d5f2a7900e11001a5f7dcbd7c762207154a208d02; code 805f4f90b01425bcbcc544be6eb88aee76f2a6eaf954c071dc75bad8214ed488; numbers as planned: True; flags: none
- ledger: 6000000 screened shots; 3995 double-precision passes (of which the shots of E 3793); 19494 passes of NVIDIA's module (0 counted after they were made); spent: True

### Order 4 (G3; accurate model, d = 9, p = 0.0015): G.03, fewer
- status complete; 6000000 shots of the 6000000 fixed in advance; 158.3 min of 360.0
- counts (two bases): both right 5999657, pipeline wrong only 111, matcher wrong only 204, both wrong 28
- logical errors: pipeline 139 (rate 2.317e-05, 1.948e-05 to 2.735e-05), PyMatching alone 232 (rate 3.867e-05, 3.385e-05 to 4.398e-05)
- ratio 0.5991, 95 % conditional interval 0.4923 to 0.7296
- five pairs: (a) 111 against 204, p = 1.79e-07, rejects (fewer); (b) 111 against 204, p = 1.79e-07, rejects (fewer); (c) 111 against 204, p = 1.79e-07, rejects (fewer); (d) 111 against 204, p = 1.79e-07, rejects (fewer); (e) 111 against 204, p = 1.79e-07, rejects (fewer)
- N_in 35098, s 3450; shots given to NVIDIA's code 3793; vendor's outcome same as ours on 3793 of 3793 (different 0)
- decisions of NVIDIA's module differing from ours, all inside the margin: {'asshipped': 64, 'asshipped_nocompile': 87}
- basis X alone (descriptive): (a) 54 against 115, p = 3.1e-06
- basis Z alone (descriptive): (a) 57 against 89, p = 0.0101

## Problems found

none
