# Table 2: Migration Heads by part of speech

Written by `run_table2_head_patching.py` for the checkpoint it loaded (default: the paper's): the 12 frames F002, F009, F045, F006, F012, F053, F037, F061, F101, F001, F003, F029; skeleton `full`; 32 pairs per frame. A cell is the mean of LogitDif over the prediction positions of a part of speech, each position being a mean over its pairs. The ± is the population standard deviation (`ddof=0`) over those positions, printed when it is not 0.00; it is not a standard error. Bold: mean LogitDif > 0.5.

| Part of speech | Layer 2 Head 0 | Layer 2 Head 1 | Layer 2 Both | Layer 3 Head 0 | Layer 3 Head 1 | Layer 3 Both |
|---|---|---|---|---|---|---|
| Relativizer | 0.00 | **1.00** | **1.00** | 0.00 | 0.00 | 0.00 |
| Determiner | 0.00 | 0.00 | 0.00 | **0.89 ± 0.04** | 0.11 ± 0.03 | **1.00** |
| Noun | 0.23 ± 0.02 | 0.40 ± 0.03 | **0.81 ± 0.04** | -0.02 ± 0.02 | 0.19 ± 0.04 | 0.15 ± 0.02 |
| Adjective | 0.24 ± 0.02 | 0.40 ± 0.03 | **0.80 ± 0.04** | -0.02 ± 0.03 | 0.19 ± 0.05 | 0.13 ± 0.05 |
| Verb | 0.23 ± 0.02 | 0.39 ± 0.03 | **0.79 ± 0.05** | -0.04 ± 0.03 | 0.21 ± 0.06 | 0.12 ± 0.04 |
| Adverb | 0.14 ± 0.12 | 0.45 ± 0.10 | **0.66 ± 0.14** | -0.04 ± 0.02 | 0.35 ± 0.15 | 0.25 ± 0.11 |

## Unrounded values, pooled positions and labels

Positions: prediction positions pooled. Labels: how many of them the flip rate of the prediction (`residualpatching.metrics.head_label`) reads as moved by head 0 alone, by head 1 alone, by either head alone, only by both together (joint), or by neither.

| Part of speech | Layer | Positions | Head 0 | Head 1 | Both | h0 | h1 | either | joint | none |
|---|---|---|---|---|---|---|---|---|---|---|
| Relativizer | 2 | 21 | 0.0014 ± 0.0011 | 1.0006 ± 0.0012 | 0.9992 ± 0.0019 | 0 | 21 | 0 | 0 | 0 |
| Relativizer | 3 | 21 | -0.0006 ± 0.0015 | 0.0000 ± 0.0008 | 0.0002 ± 0.0021 | 0 | 0 | 0 | 0 | 21 |
| Determiner | 2 | 28 | -0.0001 ± 0.0010 | -0.0008 ± 0.0016 | -0.0007 ± 0.0020 | 0 | 0 | 0 | 0 | 28 |
| Determiner | 3 | 28 | 0.8897 ± 0.0397 | 0.1083 ± 0.0348 | 1.0015 ± 0.0036 | 28 | 0 | 0 | 0 | 0 |
| Noun | 2 | 28 | 0.2307 ± 0.0232 | 0.3958 ± 0.0333 | 0.8068 ± 0.0429 | 0 | 0 | 0 | 28 | 0 |
| Noun | 3 | 28 | -0.0175 ± 0.0199 | 0.1907 ± 0.0441 | 0.1452 ± 0.0214 | 0 | 0 | 0 | 0 | 28 |
| Adjective | 2 | 28 | 0.2392 ± 0.0246 | 0.3966 ± 0.0278 | 0.8046 ± 0.0434 | 0 | 0 | 0 | 28 | 0 |
| Adjective | 3 | 28 | -0.0243 ± 0.0288 | 0.1884 ± 0.0452 | 0.1302 ± 0.0469 | 0 | 0 | 0 | 0 | 28 |
| Verb | 2 | 33 | 0.2348 ± 0.0229 | 0.3876 ± 0.0293 | 0.7919 ± 0.0483 | 0 | 0 | 0 | 33 | 0 |
| Verb | 3 | 33 | -0.0409 ± 0.0294 | 0.2125 ± 0.0557 | 0.1171 ± 0.0380 | 0 | 0 | 0 | 0 | 33 |
| Adverb | 2 | 33 | 0.1406 ± 0.1215 | 0.4486 ± 0.0970 | 0.6626 ± 0.1441 | 0 | 12 | 0 | 19 | 2 |
| Adverb | 3 | 33 | -0.0362 ± 0.0172 | 0.3510 ± 0.1506 | 0.2461 ± 0.1077 | 0 | 0 | 0 | 0 | 33 |
