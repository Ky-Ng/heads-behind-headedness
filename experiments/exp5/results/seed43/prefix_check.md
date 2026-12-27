# Experiment 5, seed 43: how much of a head-final measurement each side of the input decides

Written by `run_prefix_check.py`; offset 0; an extra check, not part of the confirmed design. A value is the grid's normalized measurement (0 = the original's value, 1 = the counterfactual's), mean ± population standard deviation over the kept pairs. `top` is the share of kept pairs whose top prediction is the original's gold word / the counterfactual's gold word at the reading position of the measurement.

- **Source swapped:** the counterfactual's head-initial words and `<sep>`, then the original's head-final words up to the reading position. This is the measurement when the whole head-initial side is the counterfactual's; a patch of one cell leaves the run in a mixed state and can overshoot it.
- **Head-final words swapped:** the original's head-initial words and `<sep>`, then the counterfactual's head-final words up to its own reading position.
- **Joint patches:** the counterfactual's residual stream written into the original at several positions at once, after layer 0 or after layer 1.
- **M2** is `LD = logit(swapped verb) - logit(shared verb)` where the relative clause's noun has just been written. The head-final words up to that position end with the noun in both sentences; the adjective sentence has the adjective before it.
- **The relativizer measurement** is `LD = logit(relativizer) - logit(shared verb)` where head-final word `j` is predicted. The `j` head-final words before it differ between the two sentences.

## M2

| Contrast | Variant | Direction | Kept | Source swapped | top | Head-final words swapped | top | Swapped word + shared verb, layer 0 | layer 1 | Positions 1 to shared verb, layer 0 | layer 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | bare | verb_into_adj | 32 | 1.00 ± 0.01 | 0.00 / 1.00 | -0.01 ± 0.01 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.01 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.01 |
| C1 | bare | adj_into_verb | 32 | 1.01 ± 0.01 | 0.00 / 1.00 | -0.00 ± 0.01 | 1.00 / 0.00 | 1.02 ± 0.03 | 1.04 ± 0.09 | 1.04 ± 0.04 | 1.03 ± 0.03 |
| C1 | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.01 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.01 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.01 |
| C1 | det | adj_into_verb | 64 | 1.00 ± 0.01 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 0.99 ± 0.01 | 0.99 ± 0.03 | 1.00 ± 0.01 | 1.00 ± 0.01 |
| C2 | bare | verb_into_adj | 8 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C2 | bare | adj_into_verb | 8 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 0.75 ± 0.13 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C2 | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C2 | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 0.71 ± 0.15 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C3 | bare | verb_into_adj | 42 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C3 | bare | adj_into_verb | 42 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C3 | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C3 | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C4 | bare | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.01 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C4 | bare | adj_into_verb | 64 | 1.00 ± 0.01 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C4 | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C4 | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C5 | bare | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C5 | bare | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C5 | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C5 | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C1-trained | bare | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C1-trained | bare | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C1-trained | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C1-trained | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C2-trained | bare | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C2-trained | bare | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 0.86 ± 0.08 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C2-trained | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C2-trained | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 0.88 ± 0.07 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C3-trained | bare | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C3-trained | bare | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C3-trained | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C3-trained | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |

## The relativizer measurement (the first design's M2, for the record)

| Contrast | Variant | Direction | Kept | Source swapped | top | Head-final words swapped | top | Swapped word + shared verb, layer 0 | layer 1 | Positions 1 to shared verb, layer 0 | layer 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | bare | verb_into_adj | 32 | 0.36 ± 0.08 | 0.00 / 0.00 | 0.99 ± 0.02 | 0.00 / 1.00 | 0.36 ± 0.09 | 0.36 ± 0.09 | 0.36 ± 0.08 | 0.36 ± 0.08 |
| C1 | bare | adj_into_verb | 32 | 0.01 ± 0.02 | 1.00 / 0.00 | 0.64 ± 0.08 | 0.00 / 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.02 |
| C1 | det | verb_into_adj | 64 | 0.39 ± 0.07 | 0.00 / 0.00 | 1.00 ± 0.02 | 0.00 / 1.00 | 0.39 ± 0.07 | 0.39 ± 0.07 | 0.39 ± 0.07 | 0.39 ± 0.07 |
| C1 | det | adj_into_verb | 64 | -0.00 ± 0.02 | 1.00 / 0.00 | 0.61 ± 0.07 | 0.00 / 0.00 | -0.00 ± 0.02 | -0.00 ± 0.01 | -0.00 ± 0.02 | -0.00 ± 0.02 |
| C2 | bare | verb_into_adj | 8 | 0.38 ± 0.06 | 0.00 / 0.00 | 0.98 ± 0.01 | 0.00 / 1.00 | 0.38 ± 0.07 | 0.38 ± 0.07 | 0.38 ± 0.06 | 0.38 ± 0.07 |
| C2 | bare | adj_into_verb | 8 | 0.02 ± 0.01 | 1.00 / 0.00 | 0.62 ± 0.06 | 0.00 / 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.02 ± 0.01 |
| C2 | det | verb_into_adj | 64 | 0.39 ± 0.07 | 0.00 / 0.00 | 1.00 ± 0.01 | 0.00 / 1.00 | 0.39 ± 0.07 | 0.39 ± 0.07 | 0.39 ± 0.07 | 0.39 ± 0.07 |
| C2 | det | adj_into_verb | 64 | 0.00 ± 0.01 | 1.00 / 0.00 | 0.61 ± 0.07 | 0.00 / 0.00 | -0.00 ± 0.01 | -0.00 ± 0.00 | -0.00 ± 0.01 | -0.00 ± 0.01 |
| C3 | bare | verb_into_adj | 42 | 0.38 ± 0.08 | 0.00 / 0.00 | 0.97 ± 0.01 | 0.00 / 1.00 | 0.38 ± 0.08 | 0.39 ± 0.08 | 0.38 ± 0.08 | 0.38 ± 0.08 |
| C3 | bare | adj_into_verb | 42 | 0.03 ± 0.01 | 1.00 / 0.00 | 0.62 ± 0.08 | 0.00 / 0.00 | 0.03 ± 0.01 | 0.02 ± 0.01 | 0.03 ± 0.01 | 0.03 ± 0.01 |
| C3 | det | verb_into_adj | 64 | 0.37 ± 0.07 | 0.00 / 0.00 | 0.98 ± 0.01 | 0.00 / 1.00 | 0.38 ± 0.07 | 0.38 ± 0.07 | 0.37 ± 0.07 | 0.37 ± 0.07 |
| C3 | det | adj_into_verb | 64 | 0.02 ± 0.01 | 1.00 / 0.00 | 0.63 ± 0.07 | 0.00 / 0.00 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 |
| C4 | bare | verb_into_adj | 64 | 0.36 ± 0.07 | 0.00 / 0.00 | 0.98 ± 0.01 | 0.00 / 1.00 | 0.37 ± 0.07 | 0.37 ± 0.07 | 0.37 ± 0.07 | 0.37 ± 0.07 |
| C4 | bare | adj_into_verb | 64 | 0.02 ± 0.01 | 1.00 / 0.00 | 0.64 ± 0.07 | 0.00 / 0.00 | 0.02 ± 0.01 | 0.01 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 |
| C4 | det | verb_into_adj | 64 | 0.37 ± 0.07 | 0.00 / 0.00 | 0.99 ± 0.00 | 0.00 / 1.00 | 0.37 ± 0.07 | 0.37 ± 0.07 | 0.37 ± 0.07 | 0.37 ± 0.07 |
| C4 | det | adj_into_verb | 64 | 0.01 ± 0.00 | 1.00 / 0.00 | 0.63 ± 0.07 | 0.00 / 0.00 | 0.02 ± 0.01 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 |
| C5 | bare | verb_into_adj | 64 | 0.36 ± 0.07 | 0.00 / 0.00 | 1.00 ± 0.01 | 0.00 / 1.00 | 0.36 ± 0.07 | 0.36 ± 0.07 | 0.36 ± 0.07 | 0.36 ± 0.07 |
| C5 | bare | adj_into_verb | 64 | 0.00 ± 0.01 | 1.00 / 0.00 | 0.64 ± 0.07 | 0.00 / 0.00 | 0.01 ± 0.01 | -0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| C5 | det | verb_into_adj | 64 | 0.36 ± 0.07 | 0.00 / 0.00 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.37 ± 0.07 | 0.36 ± 0.07 | 0.35 ± 0.07 | 0.36 ± 0.07 |
| C5 | det | adj_into_verb | 64 | 0.00 ± 0.00 | 1.00 / 0.00 | 0.64 ± 0.07 | 0.00 / 0.00 | 0.00 ± 0.01 | -0.00 ± 0.00 | -0.00 ± 0.00 | -0.00 ± 0.00 |
| C1-trained | bare | verb_into_adj | 64 | 0.38 ± 0.07 | 0.00 / 0.00 | 1.00 ± 0.01 | 0.00 / 1.00 | 0.38 ± 0.07 | 0.38 ± 0.07 | 0.39 ± 0.07 | 0.39 ± 0.07 |
| C1-trained | bare | adj_into_verb | 64 | 0.00 ± 0.01 | 1.00 / 0.00 | 0.62 ± 0.07 | 0.00 / 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| C1-trained | det | verb_into_adj | 64 | 0.39 ± 0.07 | 0.00 / 0.00 | 1.00 ± 0.02 | 0.00 / 1.00 | 0.39 ± 0.07 | 0.39 ± 0.07 | 0.39 ± 0.07 | 0.39 ± 0.07 |
| C1-trained | det | adj_into_verb | 64 | -0.00 ± 0.02 | 1.00 / 0.00 | 0.61 ± 0.07 | 0.00 / 0.00 | 0.01 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| C2-trained | bare | verb_into_adj | 64 | 0.38 ± 0.07 | 0.00 / 0.00 | 0.99 ± 0.01 | 0.00 / 1.00 | 0.37 ± 0.07 | 0.37 ± 0.07 | 0.38 ± 0.07 | 0.37 ± 0.07 |
| C2-trained | bare | adj_into_verb | 64 | 0.01 ± 0.01 | 1.00 / 0.00 | 0.62 ± 0.07 | 0.00 / 0.00 | 0.00 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| C2-trained | det | verb_into_adj | 64 | 0.38 ± 0.07 | 0.00 / 0.00 | 0.99 ± 0.01 | 0.00 / 1.00 | 0.38 ± 0.07 | 0.38 ± 0.07 | 0.38 ± 0.07 | 0.38 ± 0.07 |
| C2-trained | det | adj_into_verb | 64 | 0.01 ± 0.01 | 1.00 / 0.00 | 0.62 ± 0.07 | 0.00 / 0.00 | -0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| C3-trained | bare | verb_into_adj | 64 | 0.37 ± 0.07 | 0.00 / 0.00 | 0.98 ± 0.01 | 0.00 / 1.00 | 0.38 ± 0.07 | 0.38 ± 0.07 | 0.37 ± 0.07 | 0.37 ± 0.07 |
| C3-trained | bare | adj_into_verb | 64 | 0.02 ± 0.01 | 1.00 / 0.00 | 0.63 ± 0.07 | 0.00 / 0.00 | 0.02 ± 0.01 | 0.01 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 |
| C3-trained | det | verb_into_adj | 64 | 0.38 ± 0.07 | 0.00 / 0.00 | 0.98 ± 0.01 | 0.00 / 1.00 | 0.38 ± 0.07 | 0.38 ± 0.07 | 0.38 ± 0.07 | 0.38 ± 0.07 |
| C3-trained | det | adj_into_verb | 64 | 0.02 ± 0.01 | 1.00 / 0.00 | 0.62 ± 0.07 | 0.00 / 0.00 | 0.02 ± 0.01 | 0.01 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 |
