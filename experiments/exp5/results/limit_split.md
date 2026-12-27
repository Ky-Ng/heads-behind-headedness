# Experiment 5: M2 at the shared verb in `verb_into_adj`, split into its two logits

Written by `run_limit_split.py`; offset 0; an extra check, not part of the confirmed design. The counterfactual's (the verb sentence's) residual stream is written into the original (the adjective sentence) at the shared verb's position and one site, and `logit(swapped verb)` and `logit(shared verb)` are read at the original's M2 position before and after. M2 is the sum of two parts: the change of the swapped verb's logit, and minus the change of the shared verb's logit, each divided by `LD_counterfactual - LD_original`. A grid is one seed, contrast and variant with at least 16 kept pairs; its numbers are means over its kept pairs, and a range is over the grids. The rows, unrounded, are in `limit_split.json`.

The mean of M2 computed here differs from the saved mean of the same cell (`seed<seed>/grids.json`) by at most 5.0e-07, over 225 of the 225 rows.

| Site | Grids | Change of logit(shared verb), mean per grid | The shared verb's part of M2 | Change of logit(swapped verb), mean per grid | The swapped verb's part of M2 | Grids where the swapped verb's logit rises | Grids where the shared verb's part is the larger one | M2, mean per grid |
|---|---|---|---|---|---|---|---|---|
| Layer 0 | 75 | -24.7 to +1.3 | -0.04 to +0.79 | -7.6 to +8.9 | -0.26 to +0.25 | 45 of 75 | 64 of 75 | 0.00 to 0.55 |
| Layer 1 | 75 | -24.2 to +0.3 | -0.01 to +0.78 | -7.0 to +10.1 | -0.24 to +0.29 | 44 of 75 | 69 of 75 | 0.01 to 0.55 |
| Layer 2 | 75 | -23.2 to +1.3 | -0.04 to +0.70 | -7.3 to +9.9 | -0.24 to +0.29 | 36 of 75 | 53 of 75 | 0.00 to 0.54 |

Per seed, after layer 0:

| Seed | Grids | Change of logit(shared verb), mean per grid | The shared verb's part of M2 | Change of logit(swapped verb), mean per grid | The swapped verb's part of M2 | Grids where the swapped verb's logit rises | Grids where the shared verb's part is the larger one | M2, mean per grid |
|---|---|---|---|---|---|---|---|---|
| 42 | 16 | -19.9 to -5.4 | +0.17 to +0.64 | -4.3 to +2.1 | -0.14 to +0.06 | 10 of 16 | 16 of 16 | 0.23 to 0.49 |
| 43 | 15 | -19.6 to -2.1 | +0.07 to +0.63 | -4.2 to +6.4 | -0.15 to +0.20 | 9 of 15 | 13 of 15 | 0.09 to 0.49 |
| 44 | 16 | -13.3 to +1.3 | -0.04 to +0.41 | -1.5 to +8.9 | -0.05 to +0.25 | 8 of 16 | 13 of 16 | 0.00 to 0.52 |
| 45 | 14 | -22.2 to +0.5 | -0.02 to +0.72 | -6.3 to +3.2 | -0.21 to +0.10 | 12 of 14 | 9 of 14 | 0.06 to 0.51 |
| 46 | 14 | -24.7 to -0.6 | +0.02 to +0.79 | -7.6 to +1.8 | -0.26 to +0.04 | 6 of 14 | 13 of 14 | 0.04 to 0.55 |
