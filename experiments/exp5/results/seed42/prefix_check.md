# Experiment 5, seed 42: how much of a head-final measurement each side of the input decides

Written by `run_prefix_check.py`; offset 0; an extra check, not part of the confirmed design. A value is the grid's normalized measurement (0 = the original's value, 1 = the counterfactual's), mean ± population standard deviation over the kept pairs. `top` is the share of kept pairs whose top prediction is the original's gold word / the counterfactual's gold word at the reading position of the measurement.

- **Source swapped:** the counterfactual's head-initial words and `<sep>`, then the original's head-final words up to the reading position. This is the measurement when the whole head-initial side is the counterfactual's; a patch of one cell leaves the run in a mixed state and can overshoot it.
- **Head-final words swapped:** the original's head-initial words and `<sep>`, then the counterfactual's head-final words up to its own reading position.
- **Joint patches:** the counterfactual's residual stream written into the original at several positions at once, after layer 0 or after layer 1.
- **M2** is `LD = logit(swapped verb) - logit(shared verb)` where the relative clause's noun has just been written. The head-final words up to that position end with the noun in both sentences; the adjective sentence has the adjective before it.
- **The relativizer measurement** is `LD = logit(relativizer) - logit(shared verb)` where head-final word `j` is predicted. The `j` head-final words before it differ between the two sentences.

## M2

| Contrast | Variant | Direction | Kept | Source swapped | top | Head-final words swapped | top | Swapped word + shared verb, layer 0 | layer 1 | Positions 1 to shared verb, layer 0 | layer 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | bare | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 |
| C1 | bare | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 0.99 ± 0.02 | 1.00 ± 0.00 | 0.99 ± 0.02 |
| C1 | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.01 |
| C1 | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.01 |
| C2 | bare | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.01 |
| C2 | bare | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 0.87 ± 0.09 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.01 |
| C2 | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C2 | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 0.97 ± 0.04 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.00 |
| C3 | bare | verb_into_adj | 64 | 1.00 ± 0.01 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 |
| C3 | bare | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.01 | 1.00 / 0.00 | 1.00 ± 0.01 | 0.99 ± 0.01 | 1.00 ± 0.01 | 0.99 ± 0.01 |
| C3 | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C3 | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C4 | bare | verb_into_adj | 64 | 1.00 ± 0.01 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.01 |
| C4 | bare | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.01 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 |
| C4 | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C4 | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C5 | bare | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C5 | bare | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.01 |
| C5 | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C5 | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C1-trained | bare | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C1-trained | bare | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C1-trained | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C1-trained | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C2-trained | bare | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 |
| C2-trained | bare | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 0.80 ± 0.11 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.01 |
| C2-trained | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C2-trained | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 0.95 ± 0.06 | 1.00 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C3-trained | bare | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 |
| C3-trained | bare | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C3-trained | det | verb_into_adj | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | 0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| C3-trained | det | adj_into_verb | 64 | 1.00 ± 0.00 | 0.00 / 1.00 | -0.00 ± 0.00 | 1.00 / 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |

## The relativizer measurement (the first design's M2, for the record)

| Contrast | Variant | Direction | Kept | Source swapped | top | Head-final words swapped | top | Swapped word + shared verb, layer 0 | layer 1 | Positions 1 to shared verb, layer 0 | layer 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | bare | verb_into_adj | 64 | 0.37 ± 0.06 | 0.00 / 0.00 | 0.96 ± 0.02 | 0.00 / 1.00 | 0.37 ± 0.06 | 0.37 ± 0.06 | 0.37 ± 0.06 | 0.37 ± 0.06 |
| C1 | bare | adj_into_verb | 64 | 0.04 ± 0.02 | 1.00 / 0.00 | 0.63 ± 0.06 | 0.00 / 0.00 | 0.04 ± 0.01 | 0.00 ± 0.02 | 0.04 ± 0.01 | 0.01 ± 0.02 |
| C1 | det | verb_into_adj | 64 | 0.36 ± 0.06 | 0.00 / 0.00 | 0.98 ± 0.01 | 0.00 / 1.00 | 0.37 ± 0.06 | 0.37 ± 0.06 | 0.37 ± 0.06 | 0.37 ± 0.06 |
| C1 | det | adj_into_verb | 64 | 0.02 ± 0.01 | 1.00 / 0.00 | 0.64 ± 0.06 | 0.00 / 0.00 | 0.03 ± 0.01 | 0.02 ± 0.01 | 0.03 ± 0.01 | 0.03 ± 0.01 |
| C2 | bare | verb_into_adj | 64 | 0.39 ± 0.06 | 0.00 / 0.00 | 0.97 ± 0.01 | 0.00 / 1.00 | 0.37 ± 0.06 | 0.37 ± 0.06 | 0.38 ± 0.06 | 0.37 ± 0.06 |
| C2 | bare | adj_into_verb | 64 | 0.03 ± 0.01 | 1.00 / 0.00 | 0.61 ± 0.06 | 0.00 / 0.00 | 0.03 ± 0.01 | 0.02 ± 0.01 | 0.04 ± 0.01 | 0.02 ± 0.02 |
| C2 | det | verb_into_adj | 64 | 0.39 ± 0.06 | 0.00 / 0.00 | 0.98 ± 0.01 | 0.00 / 1.00 | 0.38 ± 0.06 | 0.38 ± 0.06 | 0.39 ± 0.06 | 0.38 ± 0.06 |
| C2 | det | adj_into_verb | 64 | 0.02 ± 0.01 | 1.00 / 0.00 | 0.61 ± 0.06 | 0.00 / 0.00 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 |
| C3 | bare | verb_into_adj | 64 | 0.38 ± 0.06 | 0.00 / 0.00 | 0.96 ± 0.02 | 0.00 / 1.00 | 0.38 ± 0.06 | 0.38 ± 0.06 | 0.38 ± 0.06 | 0.38 ± 0.06 |
| C3 | bare | adj_into_verb | 64 | 0.04 ± 0.02 | 1.00 / 0.00 | 0.62 ± 0.06 | 0.00 / 0.00 | 0.04 ± 0.01 | 0.02 ± 0.02 | 0.04 ± 0.02 | 0.04 ± 0.02 |
| C3 | det | verb_into_adj | 64 | 0.39 ± 0.07 | 0.00 / 0.00 | 0.99 ± 0.01 | 0.00 / 1.00 | 0.39 ± 0.07 | 0.39 ± 0.07 | 0.39 ± 0.07 | 0.39 ± 0.07 |
| C3 | det | adj_into_verb | 64 | 0.01 ± 0.01 | 1.00 / 0.00 | 0.61 ± 0.07 | 0.00 / 0.00 | 0.02 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.02 ± 0.01 |
| C4 | bare | verb_into_adj | 64 | 0.34 ± 0.06 | 0.00 / 0.00 | 0.97 ± 0.01 | 0.00 / 1.00 | 0.34 ± 0.06 | 0.34 ± 0.06 | 0.34 ± 0.06 | 0.34 ± 0.06 |
| C4 | bare | adj_into_verb | 64 | 0.03 ± 0.01 | 1.00 / 0.00 | 0.66 ± 0.06 | 0.00 / 0.00 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 |
| C4 | det | verb_into_adj | 64 | 0.36 ± 0.07 | 0.00 / 0.00 | 0.97 ± 0.01 | 0.00 / 1.00 | 0.36 ± 0.07 | 0.36 ± 0.07 | 0.36 ± 0.07 | 0.36 ± 0.07 |
| C4 | det | adj_into_verb | 64 | 0.03 ± 0.01 | 1.00 / 0.00 | 0.64 ± 0.07 | 0.00 / 0.00 | 0.02 ± 0.01 | 0.01 ± 0.01 | 0.02 ± 0.01 | 0.01 ± 0.01 |
| C5 | bare | verb_into_adj | 64 | 0.38 ± 0.06 | 0.00 / 0.00 | 1.00 ± 0.01 | 0.00 / 1.00 | 0.39 ± 0.06 | 0.39 ± 0.06 | 0.39 ± 0.06 | 0.39 ± 0.06 |
| C5 | bare | adj_into_verb | 64 | -0.00 ± 0.01 | 1.00 / 0.00 | 0.62 ± 0.06 | 0.00 / 0.00 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 |
| C5 | det | verb_into_adj | 64 | 0.39 ± 0.06 | 0.00 / 0.00 | 0.98 ± 0.01 | 0.00 / 1.00 | 0.38 ± 0.06 | 0.38 ± 0.06 | 0.39 ± 0.06 | 0.39 ± 0.06 |
| C5 | det | adj_into_verb | 64 | 0.02 ± 0.01 | 1.00 / 0.00 | 0.61 ± 0.06 | 0.00 / 0.00 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 |
| C1-trained | bare | verb_into_adj | 64 | 0.37 ± 0.06 | 0.00 / 0.00 | 0.98 ± 0.03 | 0.00 / 1.00 | 0.36 ± 0.06 | 0.36 ± 0.06 | 0.36 ± 0.06 | 0.36 ± 0.06 |
| C1-trained | bare | adj_into_verb | 64 | 0.02 ± 0.03 | 1.00 / 0.00 | 0.63 ± 0.06 | 0.00 / 0.00 | 0.03 ± 0.02 | 0.03 ± 0.02 | 0.03 ± 0.02 | 0.03 ± 0.02 |
| C1-trained | det | verb_into_adj | 64 | 0.36 ± 0.06 | 0.00 / 0.00 | 0.99 ± 0.01 | 0.00 / 1.00 | 0.37 ± 0.06 | 0.37 ± 0.06 | 0.37 ± 0.06 | 0.37 ± 0.06 |
| C1-trained | det | adj_into_verb | 64 | 0.01 ± 0.01 | 1.00 / 0.00 | 0.64 ± 0.06 | 0.00 / 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| C2-trained | bare | verb_into_adj | 64 | 0.38 ± 0.06 | 0.00 / 0.00 | 0.96 ± 0.01 | 0.00 / 1.00 | 0.38 ± 0.06 | 0.38 ± 0.06 | 0.38 ± 0.06 | 0.38 ± 0.06 |
| C2-trained | bare | adj_into_verb | 64 | 0.04 ± 0.01 | 1.00 / 0.00 | 0.62 ± 0.06 | 0.00 / 0.00 | 0.03 ± 0.01 | 0.03 ± 0.01 | 0.04 ± 0.01 | 0.03 ± 0.02 |
| C2-trained | det | verb_into_adj | 64 | 0.38 ± 0.06 | 0.00 / 0.00 | 0.99 ± 0.01 | 0.00 / 1.00 | 0.39 ± 0.06 | 0.39 ± 0.06 | 0.39 ± 0.06 | 0.38 ± 0.06 |
| C2-trained | det | adj_into_verb | 64 | 0.01 ± 0.01 | 1.00 / 0.00 | 0.62 ± 0.06 | 0.00 / 0.00 | 0.01 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 |
| C3-trained | bare | verb_into_adj | 64 | 0.38 ± 0.06 | 0.00 / 0.00 | 0.97 ± 0.01 | 0.00 / 1.00 | 0.38 ± 0.06 | 0.37 ± 0.06 | 0.38 ± 0.06 | 0.37 ± 0.06 |
| C3-trained | bare | adj_into_verb | 64 | 0.03 ± 0.01 | 1.00 / 0.00 | 0.62 ± 0.06 | 0.00 / 0.00 | 0.03 ± 0.01 | 0.02 ± 0.01 | 0.03 ± 0.01 | 0.03 ± 0.01 |
| C3-trained | det | verb_into_adj | 64 | 0.39 ± 0.06 | 0.00 / 0.00 | 0.99 ± 0.01 | 0.00 / 1.00 | 0.39 ± 0.06 | 0.39 ± 0.06 | 0.39 ± 0.06 | 0.39 ± 0.06 |
| C3-trained | det | adj_into_verb | 64 | 0.01 ± 0.01 | 1.00 / 0.00 | 0.61 ± 0.06 | 0.00 / 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 |
