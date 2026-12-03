# Depth budget and backup positions (Sec 4.1)

Written by `run_depth_budget.py`: residual-stream patching of the checkpoint it loaded (default: the paper's); the 12 frames F002, F009, F045, F006, F012, F053, F037, F061, F101, F001, F003, F029; skeleton `full`; 32 pairs per frame; 171 prediction positions. Every prediction position is first averaged over its pairs; a cell with brackets is the mean over the prediction positions of a part of speech with their [smallest, largest] value. The per-position rows are in `depth_budget_positions.csv`.

## Where each part of speech migrates

Migration site: the first site at which patching the prediction position makes at least half of the pairs predict the counterfactual's token. Source released at: the first site at which patching the source position no longer does. A site is the output of a layer. Cells count prediction positions.

| Part of speech | Positions | Migration site | Source released at |
|---|---|---|---|
| Relativizer | 21 | Layer 2: 21 | Layer 2: 21 |
| Determiner | 28 | Layer 3: 28 | Layer 3: 28 |
| Noun | 28 | Layer 2: 28 | Layer 2: 28 |
| Adjective | 28 | Layer 2: 28 | Layer 2: 28 |
| Verb | 33 | Layer 2: 33 | Layer 2: 33 |
| Adverb | 33 | Layer 2: 30, Layer 3: 3 | Layer 2: 27, Layer 3: 6 |

## LogitDif when the head-final prediction position is patched

Zero at the embedding and at layers 0 and 1 is "patching the head-final residual stream too early"; the value at layer 2 is how much of the word has arrived by layer 2.

| Part of speech | Positions | Embedding | Layer 0 | Layer 1 | Layer 2 | Layer 3 |
|---|---|---|---|---|---|---|
| Relativizer | 21 | 0.000 [-0.001, 0.000] | 0.000 [-0.001, 0.001] | 0.000 [-0.001, 0.001] | 0.999 [0.995, 1.003] | 1.000 [1.000, 1.000] |
| Determiner | 28 | -0.001 [-0.007, 0.001] | 0.001 [-0.004, 0.048] | -0.001 [-0.008, 0.007] | -0.002 [-0.015, 0.001] | 1.000 [1.000, 1.000] |
| Noun | 28 | 0.000 [-0.001, 0.002] | 0.000 [-0.002, 0.008] | 0.000 [-0.002, 0.002] | 0.806 [0.701, 0.859] | 1.000 [1.000, 1.000] |
| Adjective | 28 | 0.000 [-0.001, 0.001] | 0.000 [-0.002, 0.003] | 0.000 [-0.002, 0.002] | 0.805 [0.716, 0.879] | 1.000 [1.000, 1.000] |
| Verb | 33 | 0.000 [-0.001, 0.002] | 0.000 [-0.002, 0.002] | 0.000 [-0.002, 0.003] | 0.792 [0.727, 0.909] | 1.000 [1.000, 1.000] |
| Adverb | 33 | 0.000 [-0.002, 0.001] | 0.000 [-0.003, 0.002] | 0.000 [-0.002, 0.001] | 0.662 [0.428, 0.866] | 1.000 [1.000, 1.000] |

## LogitDif when the head-initial source position is patched

Zero at layer 3 (for relativizers from layer 2) is "patching the head-initial residual stream after the depth-budget".

| Part of speech | Positions | Embedding | Layer 0 | Layer 1 | Layer 2 | Layer 3 |
|---|---|---|---|---|---|---|
| Relativizer | 21 | 1.000 [0.998, 1.003] | 1.000 [0.999, 1.003] | 1.000 [0.995, 1.004] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Determiner | 28 | 1.001 [0.997, 1.012] | 1.001 [0.991, 1.008] | 1.002 [0.998, 1.018] | 1.002 [0.996, 1.020] | 0.000 [0.000, 0.000] |
| Noun | 28 | 1.000 [0.994, 1.006] | 1.000 [0.993, 1.006] | 1.000 [0.994, 1.006] | 0.194 [0.150, 0.296] | 0.000 [0.000, 0.000] |
| Adjective | 28 | 1.000 [0.997, 1.004] | 1.000 [0.997, 1.003] | 1.000 [0.997, 1.003] | 0.192 [0.107, 0.278] | 0.000 [0.000, 0.000] |
| Verb | 33 | 1.000 [0.996, 1.004] | 0.999 [0.996, 1.003] | 1.000 [0.996, 1.003] | 0.217 [0.096, 0.285] | 0.000 [0.000, 0.000] |
| Adverb | 33 | 1.000 [0.990, 1.015] | 1.000 [0.988, 1.017] | 0.999 [0.979, 1.016] | 0.351 [0.123, 0.583] | 0.000 [0.000, 0.000] |

## Other positions (backup positions)

With a stored copy: prediction positions for which patching some third position, at any site, makes at least half of the pairs predict the counterfactual's token. Largest LogitDif elsewhere: the largest absolute mean LogitDif over all sites and all patched positions other than the prediction position and the source position. Others intact: the share of patched runs, over all pairs, sites and patched positions that can reach this prediction position, in which another prediction position keeps the original's token (a patch at that other position or at its source is not counted); the smallest share among the positions of the row.

| Part of speech | Positions | With a stored copy | Largest LogitDif elsewhere | Others intact (smallest) |
|---|---|---|---|---|
| Relativizer | 21 | 0 | 0.004 | 99.999% |
| Determiner | 28 | 0 | 0.008 | 99.999% |
| Noun | 28 | 0 | 0.005 | 99.999% |
| Adjective | 28 | 0 | 0.005 | 99.999% |
| Verb | 33 | 0 | 0.009 | 99.999% |
| Adverb | 33 | 0 | 0.027 | 99.999% |
