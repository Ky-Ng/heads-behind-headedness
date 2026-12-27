# Experiment 5, seed 46: attention from the M2 reading position and from the shared verb

Written by `run_attention.py` from `attention.json`. The M2 reading position is the head-final position that holds the relative clause's noun, where M2 (`logit(swapped verb) − logit(shared verb)`, normalized) is read. An intervened run is the original with the counterfactual's residual stream written at one head-initial position after one layer, as in a cell of the residual grid. Statistics are over the kept pairs (both sentences translated); a grid with fewer than 16 kept pairs is not reported. Offset 0 only; the other offsets are in `attention.json`.

## Grids at offset 0

### C1, bare, verb_into_adj (verb sentence copied into adjective sentence)

23 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who zany dog touches waits <sep> zany dog touches who iguana waits`
- counterfactual: `<bos> iguana who kicks dog touches tiger <sep> dog kicks who iguana tiger touches`

The swapped word is at position 3 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 5 (`touches`). The M2 reading position is 9 in the original and 8 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.10 ± 0.00 / 0.12 ± 0.00<br>0.00 / 0.74 / 0.26 | 0.13 ± 0.00 / 0.13 ± 0.00<br>0.17 / 0.09 / 0.74 | 0.10 ± 0.00 / 0.12 ± 0.00<br>0.00 / 0.74 / 0.26 | 0.10 ± 0.00 / 0.12 ± 0.00<br>0.00 / 0.74 / 0.26 | 0.10 ± 0.00 / 0.12 ± 0.00<br>0.00 / 0.74 / 0.26 | 0.10 ± 0.00 / 0.12 ± 0.00<br>0.00 / 0.74 / 0.26 | 0.10 ± 0.00 / 0.12 ± 0.00<br>0.00 / 0.74 / 0.26 | 0.10 ± 0.00 / 0.12 ± 0.00<br>0.00 / 0.74 / 0.26 |
| L0H1 | 0.06 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.03 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.01 ± 0.00 / 0.96 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.96 ± 0.01 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.18 ± 0.04 / 0.11 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.20 ± 0.05 / 0.09 ± 0.04<br>0.04 / 0.00 / 0.96 | 0.01 ± 0.00 / 0.96 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.39 ± 0.08 / 0.60 ± 0.08<br>0.04 / 0.96 / 0.00 | 0.41 ± 0.09 / 0.57 ± 0.09<br>0.13 / 0.87 / 0.00 | 0.01 ± 0.00 / 0.96 ± 0.02<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.01 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.02 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.02 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.02 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.01 ± 0.01 / 0.97 ± 0.03<br>0.00 / 1.00 / 0.00 | 0.12 ± 0.07 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.37 ± 0.12 / 0.13 ± 0.10<br>0.65 / 0.04 / 0.30 | 0.27 ± 0.10 / 0.10 ± 0.10<br>0.30 / 0.04 / 0.65 | 0.41 ± 0.11 / 0.05 ± 0.06<br>0.57 / 0.00 / 0.43 | 0.36 ± 0.12 / 0.64 ± 0.11<br>0.22 / 0.78 / 0.00 | 0.56 ± 0.13 / 0.43 ± 0.13<br>0.61 / 0.39 / 0.00 | 0.58 ± 0.13 / 0.41 ± 0.13<br>0.65 / 0.35 / 0.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 9 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 5 | 0.49 ± 0.18 | partial | 0.09 / 0.04 / 0.87 |
| shared verb patched after Layer 1 | 5 | 0.51 ± 0.19 | carries | 0.13 / 0.00 / 0.87 |
| shared verb patched after Layer 2 | 5 | 0.16 ± 0.10 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 3 | 0.35 ± 0.18 | partial | 0.91 / 0.04 / 0.04 |
| swapped word patched after Layer 1 | 3 | 0.56 ± 0.23 | carries | 0.57 / 0.43 / 0.00 |
| swapped word patched after Layer 2 | 3 | 0.35 ± 0.15 | partial | 0.96 / 0.04 / 0.00 |

**(b) Attention from the shared verb** (position 5, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `zany` / `kicks` (swapped word) | 4 `dog` | 5 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|
| L0H0 | 0.26 ± 0.02<br>0.24 ± 0.01 | 0.10 ± 0.01<br>0.09 ± 0.01 | 0.19 ± 0.01<br>0.18 ± 0.00 | 0.13 ± 0.01<br>0.20 ± 0.01 | 0.10 ± 0.01<br>0.09 ± 0.01 | 0.22 ± 0.01<br>0.20 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.25 ± 0.00<br>0.24 ± 0.00 | 0.16 ± 0.00<br>0.15 ± 0.00 | 0.17 ± 0.00<br>0.16 ± 0.00 | 0.10 ± 0.00<br>0.15 ± 0.00 | 0.16 ± 0.00<br>0.15 ± 0.00 | 0.16 ± 0.00<br>0.15 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.06 ± 0.00<br>0.03 ± 0.00 | 0.11 ± 0.01<br>0.08 ± 0.00 | 0.24 ± 0.01<br>0.18 ± 0.01 | 0.10 ± 0.01<br>0.20 ± 0.01 | 0.19 ± 0.01<br>0.22 ± 0.01 | 0.30 ± 0.01<br>0.28 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.94 ± 0.02<br>0.99 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.01 ± 0.01<br>0.76 ± 0.14 | 0.98 ± 0.01<br>0.03 ± 0.01 | 0.01 ± 0.00<br>0.19 ± 0.12 | 0.00 / 0.00 / 1.00<br>0.96 / 0.04 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |

![attention, C1, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C1_bare_verb_into_adj_offset0.png)

### C1, bare, adj_into_verb (adjective sentence copied into verb sentence)

23 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who kicks dog touches tiger <sep> dog kicks who iguana tiger touches`
- counterfactual: `<bos> iguana who zany dog touches waits <sep> zany dog touches who iguana waits`

The swapped word is at position 3 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 5 (`touches`). The M2 reading position is 8 in the original and 9 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.13 ± 0.00 / 0.13 ± 0.00<br>0.17 / 0.09 / 0.74 | 0.10 ± 0.00 / 0.12 ± 0.00<br>0.00 / 0.74 / 0.26 | 0.13 ± 0.00 / 0.13 ± 0.00<br>0.17 / 0.09 / 0.74 | 0.13 ± 0.00 / 0.13 ± 0.00<br>0.17 / 0.09 / 0.74 | 0.13 ± 0.00 / 0.13 ± 0.00<br>0.17 / 0.09 / 0.74 | 0.13 ± 0.00 / 0.13 ± 0.00<br>0.17 / 0.09 / 0.74 | 0.13 ± 0.00 / 0.13 ± 0.00<br>0.17 / 0.09 / 0.74 | 0.13 ± 0.00 / 0.13 ± 0.00<br>0.17 / 0.09 / 0.74 |
| L0H1 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.10 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.96 ± 0.01 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.00 / 0.96 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.40 ± 0.09 / 0.59 ± 0.09<br>0.13 / 0.87 / 0.00 | 0.41 ± 0.10 / 0.58 ± 0.10<br>0.26 / 0.74 / 0.00 | 0.96 ± 0.01 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.42 ± 0.05 / 0.12 ± 0.03<br>0.83 / 0.00 / 0.17 | 0.36 ± 0.05 / 0.10 ± 0.03<br>0.09 / 0.00 / 0.91 | 0.96 ± 0.01 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.03 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.12 ± 0.07 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.01 / 0.97 ± 0.03<br>0.00 / 1.00 / 0.00 | 0.06 ± 0.03 / 0.35 ± 0.13<br>0.00 / 0.22 / 0.78 | 0.10 ± 0.05 / 0.14 ± 0.07<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.06 / 0.13 ± 0.07<br>0.00 / 0.00 / 1.00 | 0.96 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.71 ± 0.07 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.10 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 8 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 5 | 0.72 ± 0.12 | carries | 0.00 / 0.96 / 0.04 |
| shared verb patched after Layer 1 | 5 | 0.56 ± 0.14 | carries | 0.22 / 0.61 / 0.17 |
| shared verb patched after Layer 2 | 5 | 0.08 ± 0.06 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 3 | 0.44 ± 0.20 | partial | 0.00 / 0.00 / 1.00 |
| swapped word patched after Layer 1 | 3 | 0.45 ± 0.20 | partial | 0.00 / 0.00 / 1.00 |
| swapped word patched after Layer 2 | 3 | 0.06 ± 0.06 | none | 0.57 / 0.00 / 0.43 |

**(b) Attention from the shared verb** (position 5, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `kicks` / `zany` (swapped word) | 4 `dog` | 5 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|
| L0H0 | 0.24 ± 0.01<br>0.26 ± 0.02 | 0.09 ± 0.01<br>0.10 ± 0.01 | 0.18 ± 0.00<br>0.19 ± 0.01 | 0.20 ± 0.01<br>0.13 ± 0.01 | 0.09 ± 0.01<br>0.10 ± 0.01 | 0.20 ± 0.00<br>0.22 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.24 ± 0.00<br>0.25 ± 0.00 | 0.15 ± 0.00<br>0.16 ± 0.00 | 0.16 ± 0.00<br>0.17 ± 0.00 | 0.15 ± 0.00<br>0.10 ± 0.00 | 0.15 ± 0.00<br>0.16 ± 0.00 | 0.15 ± 0.00<br>0.16 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.11 ± 0.01 | 0.18 ± 0.01<br>0.24 ± 0.01 | 0.20 ± 0.01<br>0.10 ± 0.01 | 0.22 ± 0.01<br>0.19 ± 0.01 | 0.28 ± 0.01<br>0.30 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>0.94 ± 0.02 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.76 ± 0.14<br>0.01 ± 0.01 | 0.03 ± 0.01<br>0.98 ± 0.01 | 0.19 ± 0.12<br>0.01 ± 0.00 | 0.96 / 0.04 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.99 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C1, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C1_bare_adj_into_verb_offset0.png)

### C1, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who zany dog touches waits <sep> this zany dog touches who iguana waits`
- counterfactual: `<bos> this iguana who kicks dog touches this tiger <sep> this dog kicks who iguana this tiger touches`

The swapped word is at position 4 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 6 (`touches`). The M2 reading position is 11 in the original and 11 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.08 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.06 / 0.05 / 0.89 | 0.08 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 | 0.08 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 | 0.08 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 | 0.08 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 | 0.08 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 | 0.08 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 |
| L0H1 | 0.05 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.01 ± 0.00 / 0.95 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.97 ± 0.01 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.14 ± 0.05 / 0.15 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.15 ± 0.05 / 0.13 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.95 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.43 ± 0.06 / 0.56 ± 0.07<br>0.19 / 0.81 / 0.00 | 0.42 ± 0.07 / 0.56 ± 0.07<br>0.19 / 0.81 / 0.00 | 0.01 ± 0.00 / 0.95 ± 0.02<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.02 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.01 ± 0.01 / 0.97 ± 0.03<br>0.00 / 1.00 / 0.00 | 0.99 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.21 ± 0.12 / 0.16 ± 0.10<br>0.14 / 0.11 / 0.75 | 0.14 ± 0.08 / 0.14 ± 0.10<br>0.02 / 0.08 / 0.91 | 0.22 ± 0.10 / 0.07 ± 0.06<br>0.09 / 0.00 / 0.91 | 0.37 ± 0.10 / 0.62 ± 0.10<br>0.12 / 0.88 / 0.00 | 0.53 ± 0.12 / 0.46 ± 0.12<br>0.55 / 0.45 / 0.00 | 0.55 ± 0.12 / 0.44 ± 0.11<br>0.69 / 0.31 / 0.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 11 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 6 | 0.46 ± 0.16 | partial | 0.05 / 0.02 / 0.94 |
| shared verb patched after Layer 1 | 6 | 0.49 ± 0.17 | partial | 0.03 / 0.02 / 0.95 |
| shared verb patched after Layer 2 | 6 | 0.16 ± 0.10 | none | 0.75 / 0.00 / 0.25 |
| swapped word patched after Layer 0 | 4 | 0.34 ± 0.10 | partial | 0.89 / 0.09 / 0.02 |
| swapped word patched after Layer 1 | 4 | 0.47 ± 0.13 | partial | 0.69 / 0.31 / 0.00 |
| swapped word patched after Layer 2 | 4 | 0.29 ± 0.10 | partial | 0.98 / 0.02 / 0.00 |

**(b) Attention from the shared verb** (position 6, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `zany` / `kicks` (swapped word) | 5 `dog` | 6 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.24 ± 0.02<br>0.23 ± 0.01 | 0.10 ± 0.01<br>0.09 ± 0.01 | 0.08 ± 0.01<br>0.08 ± 0.01 | 0.17 ± 0.00<br>0.16 ± 0.00 | 0.12 ± 0.01<br>0.18 ± 0.00 | 0.09 ± 0.01<br>0.08 ± 0.01 | 0.20 ± 0.01<br>0.18 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.22 ± 0.00<br>0.21 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.09 ± 0.00<br>0.14 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.05 ± 0.00<br>0.03 ± 0.00 | 0.04 ± 0.00<br>0.02 ± 0.00 | 0.10 ± 0.01<br>0.08 ± 0.00 | 0.27 ± 0.01<br>0.20 ± 0.01 | 0.08 ± 0.01<br>0.20 ± 0.01 | 0.17 ± 0.01<br>0.20 ± 0.01 | 0.29 ± 0.01<br>0.28 ± 0.01 | 0.00 / 0.91 / 0.09<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.05 ± 0.02<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.93 ± 0.02<br>1.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.79 ± 0.12 | 0.98 ± 0.01<br>0.03 ± 0.02 | 0.01 ± 0.00<br>0.16 ± 0.11 | 0.00 / 0.00 / 1.00<br>1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |

![attention, C1, det, verb_into_adj (verb sentence copied into adjective sentence)](attention_C1_det_verb_into_adj_offset0.png)

### C1, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who kicks dog touches this tiger <sep> this dog kicks who iguana this tiger touches`
- counterfactual: `<bos> this iguana who zany dog touches waits <sep> this zany dog touches who iguana waits`

The swapped word is at position 4 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 6 (`touches`). The M2 reading position is 11 in the original and 11 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.06 / 0.05 / 0.89 | 0.08 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.06 / 0.05 / 0.89 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.06 / 0.05 / 0.89 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.06 / 0.05 / 0.89 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.06 / 0.05 / 0.89 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.06 / 0.05 / 0.89 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.06 / 0.05 / 0.89 |
| L0H1 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.09 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.97 ± 0.01 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.00 / 0.95 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.41 ± 0.06 / 0.57 ± 0.06<br>0.09 / 0.91 / 0.00 | 0.41 ± 0.08 / 0.58 ± 0.08<br>0.16 / 0.84 / 0.00 | 0.97 ± 0.01 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.21 ± 0.05 / 0.14 ± 0.04<br>0.03 / 0.00 / 0.97 | 0.19 ± 0.04 / 0.14 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.97 ± 0.01 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.09 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.02 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.02 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.03 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.99 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.01 / 0.97 ± 0.03<br>0.00 / 1.00 / 0.00 | 0.36 ± 0.09 / 0.64 ± 0.09<br>0.09 / 0.91 / 0.00 | 0.55 ± 0.11 / 0.44 ± 0.11<br>0.69 / 0.31 / 0.00 | 0.61 ± 0.12 / 0.38 ± 0.12<br>0.84 / 0.16 / 0.00 | 0.04 ± 0.02 / 0.20 ± 0.09<br>0.00 / 0.06 / 0.94 | 0.02 ± 0.01 / 0.17 ± 0.08<br>0.00 / 0.03 / 0.97 | 0.00 ± 0.00 / 0.05 ± 0.04<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 11 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 6 | 0.69 ± 0.09 | carries | 0.06 / 0.94 / 0.00 |
| shared verb patched after Layer 1 | 6 | 0.53 ± 0.13 | carries | 0.33 / 0.67 / 0.00 |
| shared verb patched after Layer 2 | 6 | 0.19 ± 0.09 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 4 | 0.61 ± 0.12 | carries | 0.00 / 0.25 / 0.75 |
| swapped word patched after Layer 1 | 4 | 0.60 ± 0.15 | carries | 0.03 / 0.17 / 0.80 |
| swapped word patched after Layer 2 | 4 | 0.22 ± 0.11 | partial | 0.81 / 0.02 / 0.17 |

**(b) Attention from the shared verb** (position 6, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `kicks` / `zany` (swapped word) | 5 `dog` | 6 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.23 ± 0.01<br>0.24 ± 0.02 | 0.09 ± 0.01<br>0.10 ± 0.01 | 0.08 ± 0.01<br>0.08 ± 0.01 | 0.16 ± 0.00<br>0.17 ± 0.00 | 0.18 ± 0.00<br>0.12 ± 0.01 | 0.08 ± 0.01<br>0.09 ± 0.01 | 0.18 ± 0.00<br>0.20 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.21 ± 0.00<br>0.22 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.14 ± 0.00<br>0.09 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.00<br>0.05 ± 0.00 | 0.02 ± 0.00<br>0.04 ± 0.00 | 0.08 ± 0.00<br>0.10 ± 0.01 | 0.20 ± 0.01<br>0.27 ± 0.01 | 0.20 ± 0.01<br>0.08 ± 0.01 | 0.20 ± 0.01<br>0.17 ± 0.01 | 0.28 ± 0.01<br>0.29 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 0.91 / 0.09 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.05 ± 0.02 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.93 ± 0.02 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.79 ± 0.12<br>0.01 ± 0.00 | 0.03 ± 0.02<br>0.98 ± 0.01 | 0.16 ± 0.11<br>0.01 ± 0.00 | 1.00 / 0.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.99 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C1, det, adj_into_verb (adjective sentence copied into verb sentence)](attention_C1_det_adj_into_verb_offset0.png)

### C2, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who zany dog which pauses touches waits <sep> pauses which zany dog touches who iguana waits`
- counterfactual: `<bos> iguana who kicks dog which pauses touches tiger <sep> pauses which dog kicks who iguana tiger touches`

The swapped word is at position 3 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 7 (`touches`). The M2 reading position is 13 in the original and 12 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.39 / 0.02 / 0.59 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.06 / 0.94 |
| L0H1 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.02 ± 0.01 / 0.88 ± 0.04<br>0.00 / 1.00 / 0.00 | 0.97 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.16 ± 0.03 / 0.04 ± 0.02<br>0.02 / 0.00 / 0.98 | 0.18 ± 0.03 / 0.04 ± 0.02<br>0.02 / 0.00 / 0.98 | 0.02 ± 0.01 / 0.88 ± 0.04<br>0.00 / 1.00 / 0.00 | 0.78 ± 0.05 / 0.19 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.77 ± 0.07 / 0.21 ± 0.07<br>1.00 / 0.00 / 0.00 | 0.02 ± 0.01 / 0.88 ± 0.04<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.07 ± 0.02 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.14 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.03 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.11 ± 0.04 / 0.06 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.03 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.06 ± 0.04 / 0.39 ± 0.30<br>0.00 / 0.56 / 0.44 | 0.06 ± 0.05 / 0.50 ± 0.31<br>0.00 / 0.67 / 0.33 | 0.06 ± 0.04 / 0.02 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.83 ± 0.11 / 0.17 ± 0.11<br>0.98 / 0.02 / 0.00 | 0.67 ± 0.16 / 0.33 ± 0.16<br>0.84 / 0.16 / 0.00 | 0.60 ± 0.16 / 0.40 ± 0.16<br>0.75 / 0.25 / 0.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 13 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 7 | 0.27 ± 0.18 | partial | 0.73 / 0.02 / 0.25 |
| shared verb patched after Layer 1 | 7 | 0.23 ± 0.17 | partial | 0.80 / 0.02 / 0.19 |
| shared verb patched after Layer 2 | 7 | 0.19 ± 0.08 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 3 | 0.84 ± 0.10 | carries | 0.02 / 0.98 / 0.00 |
| swapped word patched after Layer 1 | 3 | 0.70 ± 0.17 | carries | 0.17 / 0.83 / 0.00 |
| swapped word patched after Layer 2 | 3 | 0.37 ± 0.15 | partial | 0.80 / 0.20 / 0.00 |

**(b) Attention from the shared verb** (position 7, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `zany` / `kicks` (swapped word) | 4 `dog` | 5 `which` | 6 `pauses` | 7 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.18 ± 0.01<br>0.17 ± 0.01 | 0.08 ± 0.01<br>0.07 ± 0.01 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.11 ± 0.01<br>0.16 ± 0.00 | 0.08 ± 0.01<br>0.07 ± 0.01 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.10 ± 0.01<br>0.09 ± 0.01 | 0.16 ± 0.00<br>0.15 ± 0.00 | 0.00 / 0.05 / 0.95<br>0.09 / 0.00 / 0.91 |
| L0H1 | 0.18 ± 0.00<br>0.17 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.07 ± 0.00<br>0.11 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.02 ± 0.00<br>0.01 ± 0.00 | 0.04 ± 0.00<br>0.03 ± 0.00 | 0.11 ± 0.01<br>0.07 ± 0.01 | 0.03 ± 0.00<br>0.09 ± 0.01 | 0.08 ± 0.00<br>0.09 ± 0.01 | 0.19 ± 0.01<br>0.25 ± 0.01 | 0.30 ± 0.01<br>0.26 ± 0.01 | 0.23 ± 0.01<br>0.20 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.02 ± 0.01 | 0.01 ± 0.00<br>0.01 ± 0.01 | 0.96 ± 0.02<br>0.96 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.89 ± 0.07 | 0.96 ± 0.02<br>0.06 ± 0.04 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.03 ± 0.04 | 0.00 / 0.00 / 1.00<br>1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.04 ± 0.14 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.96 ± 0.14 | 0.00 / 0.00 / 1.00<br>0.00 / 0.97 / 0.03 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |

![attention, C2, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C2_bare_verb_into_adj_offset0.png)

### C2, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who kicks dog which pauses touches tiger <sep> pauses which dog kicks who iguana tiger touches`
- counterfactual: `<bos> iguana who zany dog which pauses touches waits <sep> pauses which zany dog touches who iguana waits`

The swapped word is at position 3 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 7 (`touches`). The M2 reading position is 12 in the original and 13 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.39 / 0.02 / 0.59 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.39 / 0.02 / 0.59 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.39 / 0.02 / 0.59 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.39 / 0.02 / 0.59 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.39 / 0.02 / 0.59 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.39 / 0.02 / 0.59 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.39 / 0.02 / 0.59 |
| L0H1 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.97 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.02 ± 0.01 / 0.88 ± 0.04<br>0.00 / 1.00 / 0.00 | 0.92 ± 0.03 / 0.06 ± 0.03<br>1.00 / 0.00 / 0.00 | 0.75 ± 0.08 / 0.23 ± 0.08<br>0.98 / 0.02 / 0.00 | 0.97 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.10 ± 0.02 / 0.04 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.02 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.97 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.14 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.02 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.13 ± 0.03 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.13 ± 0.03 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.14 ± 0.03 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.87 ± 0.09 / 0.13 ± 0.09<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.19 ± 0.21<br>0.00 / 0.14 / 0.86 | 0.00 ± 0.00 / 0.08 ± 0.11<br>0.00 / 0.03 / 0.97 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 12 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 7 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 7 | 0.05 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 2 | 7 | 0.07 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 3 | 0.63 ± 0.17 | carries | 0.03 / 0.36 / 0.61 |
| swapped word patched after Layer 1 | 3 | 0.55 ± 0.16 | carries | 0.05 / 0.08 / 0.88 |
| swapped word patched after Layer 2 | 3 | 0.37 ± 0.10 | partial | 0.47 / 0.02 / 0.52 |

**(b) Attention from the shared verb** (position 7, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `kicks` / `zany` (swapped word) | 4 `dog` | 5 `which` | 6 `pauses` | 7 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.17 ± 0.01<br>0.18 ± 0.01 | 0.07 ± 0.01<br>0.08 ± 0.01 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.16 ± 0.00<br>0.11 ± 0.01 | 0.07 ± 0.01<br>0.08 ± 0.01 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.09 ± 0.01<br>0.10 ± 0.01 | 0.15 ± 0.00<br>0.16 ± 0.00 | 0.09 / 0.00 / 0.91<br>0.00 / 0.05 / 0.95 |
| L0H1 | 0.17 ± 0.00<br>0.18 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.11 ± 0.00<br>0.07 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.01 ± 0.00<br>0.02 ± 0.00 | 0.03 ± 0.00<br>0.04 ± 0.00 | 0.07 ± 0.01<br>0.11 ± 0.01 | 0.09 ± 0.01<br>0.03 ± 0.00 | 0.09 ± 0.01<br>0.08 ± 0.00 | 0.25 ± 0.01<br>0.19 ± 0.01 | 0.26 ± 0.01<br>0.30 ± 0.01 | 0.20 ± 0.01<br>0.23 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.02 ± 0.01 | 0.01 ± 0.01<br>0.01 ± 0.00 | 0.96 ± 0.01<br>0.96 ± 0.02 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.89 ± 0.07<br>0.03 ± 0.01 | 0.06 ± 0.04<br>0.96 ± 0.02 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.04<br>0.01 ± 0.00 | 1.00 / 0.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.14<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.96 ± 0.14<br>0.00 ± 0.00 | 0.00 / 0.97 / 0.03<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C2, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C2_bare_adj_into_verb_offset0.png)

### C2, det, verb_into_adj (verb sentence copied into adjective sentence)

0 of 64 pairs translated: fewer than 16, not reported.

### C2, det, adj_into_verb (adjective sentence copied into verb sentence)

0 of 64 pairs translated: fewer than 16, not reported.

### C3, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who lifts dog which zany tiger touches waits <sep> zany tiger touches which dog lifts who iguana waits`
- counterfactual: `<bos> iguana who lifts dog which kicks tiger touches jaguar <sep> tiger kicks which dog lifts who iguana jaguar touches`

The swapped word is at position 6 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 8 (`touches`). The M2 reading position is 12 in the original and 11 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.03 / 0.03 / 0.94 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 |
| L0H1 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.01 ± 0.00 / 0.94 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.95 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.11 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.11 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.94 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.55 ± 0.09 / 0.43 ± 0.09<br>0.70 / 0.30 / 0.00 | 0.51 ± 0.09 / 0.47 ± 0.09<br>0.59 / 0.41 / 0.00 | 0.01 ± 0.00 / 0.94 ± 0.02<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.10 ± 0.04 / 0.16 ± 0.03<br>0.00 / 0.03 / 0.97 | 0.16 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.12 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.12 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.12 ± 0.04 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.19 ± 0.04 / 0.14 ± 0.03<br>0.19 / 0.02 / 0.80 | 0.19 ± 0.04 / 0.16 ± 0.03<br>0.22 / 0.05 / 0.73 | 0.19 ± 0.04 / 0.15 ± 0.03<br>0.19 / 0.03 / 0.78 |
| L3H1 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.92 ± 0.06 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.05 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.04 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.06 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.15 ± 0.10 / 0.85 ± 0.10<br>0.02 / 0.98 / 0.00 | 0.09 ± 0.07 / 0.91 ± 0.07<br>0.02 / 0.98 / 0.00 | 0.08 ± 0.07 / 0.92 ± 0.07<br>0.02 / 0.98 / 0.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 12 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 8 | 0.54 ± 0.10 | carries | 0.00 / 0.08 / 0.92 |
| shared verb patched after Layer 1 | 8 | 0.54 ± 0.11 | carries | 0.00 / 0.08 / 0.92 |
| shared verb patched after Layer 2 | 8 | 0.30 ± 0.09 | partial | 0.88 / 0.02 / 0.11 |
| swapped word patched after Layer 0 | 6 | 0.21 ± 0.09 | partial | 0.98 / 0.02 / 0.00 |
| swapped word patched after Layer 1 | 6 | 0.16 ± 0.07 | none | 0.98 / 0.02 / 0.00 |
| swapped word patched after Layer 2 | 6 | 0.04 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**(b) Attention from the shared verb** (position 8, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `lifts` | 4 `dog` | 5 `which` | 6 `zany` / `kicks` (swapped word) | 7 `tiger` | 8 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.18 ± 0.01<br>0.17 ± 0.01 | 0.06 ± 0.01<br>0.06 ± 0.01 | 0.13 ± 0.00<br>0.12 ± 0.00 | 0.15 ± 0.01<br>0.14 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.13 ± 0.00<br>0.12 ± 0.00 | 0.09 ± 0.00<br>0.14 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.01 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.17 ± 0.00<br>0.16 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.07 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.03 ± 0.00<br>0.02 ± 0.00 | 0.09 ± 0.00<br>0.07 ± 0.00 | 0.11 ± 0.01<br>0.09 ± 0.01 | 0.10 ± 0.00<br>0.09 ± 0.00 | 0.27 ± 0.01<br>0.24 ± 0.01 | 0.06 ± 0.00<br>0.15 ± 0.01 | 0.13 ± 0.01<br>0.15 ± 0.01 | 0.20 ± 0.01<br>0.18 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.01<br>0.00 ± 0.00 | 0.02 ± 0.00<br>0.00 ± 0.00 | 0.65 ± 0.06<br>0.02 ± 0.01 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.28 ± 0.05<br>0.96 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.87 ± 0.07 | 0.00 ± 0.00<br>0.05 ± 0.03 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.02<br>0.01 ± 0.00 | 0.96 ± 0.02<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.04 ± 0.04 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.99 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |

![attention, C3, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C3_bare_verb_into_adj_offset0.png)

### C3, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who lifts dog which kicks tiger touches jaguar <sep> tiger kicks which dog lifts who iguana jaguar touches`
- counterfactual: `<bos> iguana who lifts dog which zany tiger touches waits <sep> zany tiger touches which dog lifts who iguana waits`

The swapped word is at position 6 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 8 (`touches`). The M2 reading position is 11 in the original and 12 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.03 / 0.03 / 0.94 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.05 / 0.95 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.03 / 0.03 / 0.94 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.03 / 0.03 / 0.94 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.03 / 0.03 / 0.94 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.03 / 0.03 / 0.94 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.03 / 0.03 / 0.94 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.03 / 0.03 / 0.94 |
| L0H1 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.95 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.00 / 0.94 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.55 ± 0.09 / 0.42 ± 0.09<br>0.70 / 0.30 / 0.00 | 0.50 ± 0.10 / 0.48 ± 0.10<br>0.53 / 0.47 / 0.00 | 0.95 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.21 ± 0.04 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.22 ± 0.05 / 0.00 ± 0.00<br>0.02 / 0.00 / 0.98 | 0.95 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.16 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.04 / 0.16 ± 0.03<br>0.00 / 0.03 / 0.97 | 0.15 ± 0.03 / 0.06 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.16 ± 0.03 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.13 ± 0.03 / 0.15 ± 0.03<br>0.00 / 0.02 / 0.98 | 0.23 ± 0.04 / 0.00 ± 0.00<br>0.05 / 0.00 / 0.95 | 0.25 ± 0.04 / 0.00 ± 0.00<br>0.02 / 0.00 / 0.98 | 0.13 ± 0.04 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.92 ± 0.06 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.35 ± 0.16 / 0.60 ± 0.16<br>0.19 / 0.81 / 0.00 | 0.25 ± 0.15 / 0.72 ± 0.15<br>0.06 / 0.94 / 0.00 | 0.03 ± 0.04 / 0.97 ± 0.04<br>0.00 / 1.00 / 0.00 | 0.02 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 11 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 8 | 0.63 ± 0.16 | carries | 0.16 / 0.84 / 0.00 |
| shared verb patched after Layer 1 | 8 | 0.74 ± 0.15 | carries | 0.08 / 0.92 / 0.00 |
| shared verb patched after Layer 2 | 8 | 0.75 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 0 | 6 | 0.46 ± 0.16 | partial | 0.03 / 0.00 / 0.97 |
| swapped word patched after Layer 1 | 6 | 0.47 ± 0.17 | partial | 0.02 / 0.00 / 0.98 |
| swapped word patched after Layer 2 | 6 | 0.31 ± 0.15 | partial | 0.25 / 0.02 / 0.73 |

**(b) Attention from the shared verb** (position 8, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `lifts` | 4 `dog` | 5 `which` | 6 `kicks` / `zany` (swapped word) | 7 `tiger` | 8 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.17 ± 0.01<br>0.18 ± 0.01 | 0.06 ± 0.01<br>0.06 ± 0.01 | 0.12 ± 0.00<br>0.13 ± 0.00 | 0.14 ± 0.00<br>0.15 ± 0.01 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.12 ± 0.00<br>0.13 ± 0.00 | 0.14 ± 0.00<br>0.09 ± 0.00 | 0.06 ± 0.01<br>0.06 ± 0.00 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.16 ± 0.00<br>0.17 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.07 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.02 ± 0.00<br>0.03 ± 0.00 | 0.07 ± 0.00<br>0.09 ± 0.00 | 0.09 ± 0.01<br>0.11 ± 0.01 | 0.09 ± 0.00<br>0.10 ± 0.00 | 0.24 ± 0.01<br>0.27 ± 0.01 | 0.15 ± 0.01<br>0.06 ± 0.00 | 0.15 ± 0.01<br>0.13 ± 0.01 | 0.18 ± 0.01<br>0.20 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.04 ± 0.01 | 0.00 ± 0.00<br>0.02 ± 0.00 | 0.02 ± 0.01<br>0.65 ± 0.06 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.96 ± 0.01<br>0.28 ± 0.05 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.87 ± 0.07<br>0.00 ± 0.00 | 0.05 ± 0.03<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.03 ± 0.02 | 0.00 ± 0.00<br>0.96 ± 0.02 | 0.04 ± 0.04<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.01<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C3, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C3_bare_adj_into_verb_offset0.png)

### C3, det, verb_into_adj (verb sentence copied into adjective sentence)

10 of 64 pairs translated: fewer than 16, not reported.

### C3, det, adj_into_verb (adjective sentence copied into verb sentence)

10 of 64 pairs translated: fewer than 16, not reported.

### C4, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who dog which zany tiger touches admires waits <sep> zany tiger touches which dog admires who iguana waits`
- counterfactual: `<bos> iguana who dog which kicks tiger touches waits <sep> tiger kicks which dog touches who iguana waits`

The swapped word is at position 5 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 7 (`touches`). The M2 reading position is 12 in the original and 10 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.11 ± 0.00 / 0.11 ± 0.00<br>0.23 / 0.11 / 0.66 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.06 / 0.94 |
| L0H1 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00 / 0.98 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.12 ± 0.03 / 0.04 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.11 ± 0.03 / 0.05 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.98 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.50 ± 0.07 / 0.49 ± 0.07<br>0.55 / 0.45 / 0.00 | 0.56 ± 0.06 / 0.43 ± 0.06<br>0.89 / 0.11 / 0.00 | 0.00 ± 0.00 / 0.98 ± 0.01<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.10 ± 0.03 / 0.21 ± 0.04<br>0.00 / 0.38 / 0.62 | 0.58 ± 0.08 / 0.00 ± 0.00<br>0.98 / 0.00 / 0.02 | 0.13 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.14 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.13 ± 0.04 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.44 ± 0.07 / 0.09 ± 0.02<br>0.98 / 0.00 / 0.02 | 0.44 ± 0.07 / 0.10 ± 0.02<br>1.00 / 0.00 / 0.00 | 0.32 ± 0.06 / 0.15 ± 0.03<br>0.92 / 0.00 / 0.08 |
| L3H1 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.07 ± 0.05 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.05 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.07 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.89 ± 0.08 / 0.11 ± 0.08<br>1.00 / 0.00 / 0.00 | 0.73 ± 0.13 / 0.27 ± 0.13<br>0.95 / 0.05 / 0.00 | 0.30 ± 0.10 / 0.70 ± 0.10<br>0.03 / 0.97 / 0.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 12 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 7 | 0.50 ± 0.13 | carries | 0.02 / 0.03 / 0.95 |
| shared verb patched after Layer 1 | 7 | 0.50 ± 0.13 | carries | 0.02 / 0.03 / 0.95 |
| shared verb patched after Layer 2 | 7 | 0.29 ± 0.10 | partial | 0.81 / 0.00 / 0.19 |
| swapped word patched after Layer 0 | 5 | 0.82 ± 0.08 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 5 | 0.71 ± 0.12 | carries | 0.06 / 0.94 / 0.00 |
| swapped word patched after Layer 2 | 5 | 0.15 ± 0.06 | none | 1.00 / 0.00 / 0.00 |

**(b) Attention from the shared verb** (position 7, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `dog` | 4 `which` | 5 `zany` / `kicks` (swapped word) | 6 `tiger` | 7 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.18 ± 0.01<br>0.17 ± 0.01 | 0.08 ± 0.01<br>0.07 ± 0.01 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.08 ± 0.01<br>0.07 ± 0.01 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.11 ± 0.01<br>0.16 ± 0.00 | 0.08 ± 0.01<br>0.08 ± 0.01 | 0.17 ± 0.01<br>0.16 ± 0.00 | 0.00 / 0.05 / 0.95<br>0.09 / 0.00 / 0.91 |
| L0H1 | 0.19 ± 0.00<br>0.18 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.13 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.13 ± 0.00<br>0.12 ± 0.00 | 0.08 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.00<br>0.02 ± 0.00 | 0.05 ± 0.00<br>0.04 ± 0.00 | 0.15 ± 0.01<br>0.11 ± 0.01 | 0.11 ± 0.00<br>0.09 ± 0.00 | 0.22 ± 0.00<br>0.18 ± 0.00 | 0.08 ± 0.00<br>0.16 ± 0.01 | 0.15 ± 0.00<br>0.16 ± 0.01 | 0.23 ± 0.01<br>0.26 ± 0.01 | 0.00 / 0.69 / 0.31<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.08 ± 0.01<br>0.00 ± 0.00 | 0.18 ± 0.02<br>0.00 ± 0.00 | 0.03 ± 0.00<br>0.00 ± 0.00 | 0.40 ± 0.04<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.02 ± 0.00<br>0.01 ± 0.00 | 0.27 ± 0.04<br>0.97 ± 0.01 | 0.00 / 0.05 / 0.95<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.95 ± 0.03 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.14 ± 0.04<br>0.01 ± 0.01 | 0.80 ± 0.05<br>0.03 ± 0.02 | 0.05 ± 0.02<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C4, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C4_bare_verb_into_adj_offset0.png)

### C4, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who dog which kicks tiger touches waits <sep> tiger kicks which dog touches who iguana waits`
- counterfactual: `<bos> iguana who dog which zany tiger touches admires waits <sep> zany tiger touches which dog admires who iguana waits`

The swapped word is at position 5 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 7 (`touches`). The M2 reading position is 10 in the original and 12 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.11 ± 0.00 / 0.11 ± 0.00<br>0.23 / 0.11 / 0.66 | 0.07 ± 0.00 / 0.09 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.11 ± 0.00 / 0.11 ± 0.00<br>0.23 / 0.11 / 0.66 | 0.11 ± 0.00 / 0.11 ± 0.00<br>0.23 / 0.11 / 0.66 | 0.11 ± 0.00 / 0.11 ± 0.00<br>0.23 / 0.11 / 0.66 | 0.11 ± 0.00 / 0.11 ± 0.00<br>0.23 / 0.11 / 0.66 | 0.11 ± 0.00 / 0.11 ± 0.00<br>0.23 / 0.11 / 0.66 | 0.11 ± 0.00 / 0.11 ± 0.00<br>0.23 / 0.11 / 0.66 |
| L0H1 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.09 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.98 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.49 ± 0.08 / 0.50 ± 0.08<br>0.47 / 0.53 / 0.00 | 0.57 ± 0.07 / 0.42 ± 0.07<br>0.80 / 0.20 / 0.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.16 ± 0.04 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.11 ± 0.03 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.58 ± 0.08 / 0.00 ± 0.00<br>0.98 / 0.00 / 0.02 | 0.10 ± 0.03 / 0.21 ± 0.04<br>0.00 / 0.38 / 0.62 | 0.49 ± 0.07 / 0.09 ± 0.02<br>0.97 / 0.00 / 0.03 | 0.52 ± 0.07 / 0.09 ± 0.02<br>0.98 / 0.00 / 0.02 | 0.45 ± 0.07 / 0.22 ± 0.03<br>0.97 / 0.02 / 0.02 | 0.19 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.20 ± 0.04 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.18 ± 0.04 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.95 ± 0.03 / 0.05 ± 0.03<br>1.00 / 0.00 / 0.00 | 0.94 ± 0.04 / 0.06 ± 0.04<br>1.00 / 0.00 / 0.00 | 0.21 ± 0.08 / 0.79 ± 0.08<br>0.02 / 0.98 / 0.00 | 0.03 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 10 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 7 | 0.14 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 7 | 0.13 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 2 | 7 | 0.56 ± 0.09 | carries | 0.20 / 0.80 / 0.00 |
| swapped word patched after Layer 0 | 5 | 0.48 ± 0.14 | partial | 0.05 / 0.02 / 0.94 |
| swapped word patched after Layer 1 | 5 | 0.47 ± 0.15 | partial | 0.03 / 0.02 / 0.95 |
| swapped word patched after Layer 2 | 5 | 0.29 ± 0.14 | partial | 0.45 / 0.03 / 0.52 |

**(b) Attention from the shared verb** (position 7, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `dog` | 4 `which` | 5 `kicks` / `zany` (swapped word) | 6 `tiger` | 7 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.17 ± 0.01<br>0.18 ± 0.01 | 0.07 ± 0.01<br>0.08 ± 0.01 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.07 ± 0.01<br>0.08 ± 0.01 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.16 ± 0.00<br>0.11 ± 0.01 | 0.08 ± 0.01<br>0.08 ± 0.01 | 0.16 ± 0.00<br>0.17 ± 0.01 | 0.09 / 0.00 / 0.91<br>0.00 / 0.05 / 0.95 |
| L0H1 | 0.18 ± 0.00<br>0.19 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.13 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.13 ± 0.00 | 0.12 ± 0.00<br>0.08 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.02 ± 0.00<br>0.03 ± 0.00 | 0.04 ± 0.00<br>0.05 ± 0.00 | 0.11 ± 0.01<br>0.15 ± 0.01 | 0.09 ± 0.00<br>0.11 ± 0.00 | 0.18 ± 0.00<br>0.22 ± 0.00 | 0.16 ± 0.01<br>0.08 ± 0.00 | 0.16 ± 0.01<br>0.15 ± 0.00 | 0.26 ± 0.01<br>0.23 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 0.69 / 0.31 |
| L1H1 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.08 ± 0.01 | 0.00 ± 0.00<br>0.18 ± 0.02 | 0.00 ± 0.00<br>0.03 ± 0.00 | 0.01 ± 0.00<br>0.40 ± 0.04 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.02 ± 0.00 | 0.97 ± 0.01<br>0.27 ± 0.04 | 0.00 / 1.00 / 0.00<br>0.00 / 0.05 / 0.95 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.95 ± 0.03<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.01<br>0.14 ± 0.04 | 0.03 ± 0.02<br>0.80 ± 0.05 | 0.00 ± 0.00<br>0.05 ± 0.02 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C4, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C4_bare_adj_into_verb_offset0.png)

### C4, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who the dog which zany tiger touches admires waits <sep> this the zany tiger touches which dog admires who iguana waits`
- counterfactual: `<bos> this iguana who the dog which kicks tiger touches waits <sep> this the tiger kicks which dog touches who iguana waits`

The swapped word is at position 7 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 9 (`touches`). The M2 reading position is 16 in the original and 14 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.05 / 0.11 / 0.84 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.06 / 0.94 |
| L0H1 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00 / 0.99 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.13 ± 0.04 / 0.04 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.13 ± 0.04 / 0.03 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.99 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.60 ± 0.07 / 0.40 ± 0.07<br>0.89 / 0.11 / 0.00 | 0.61 ± 0.06 / 0.39 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.99 ± 0.00<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.02 ± 0.01 / 0.19 ± 0.04<br>0.00 / 0.16 / 0.84 | 0.41 ± 0.06 / 0.01 ± 0.00<br>0.83 / 0.00 / 0.17 | 0.04 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.28 ± 0.05 / 0.10 ± 0.02<br>0.61 / 0.00 / 0.39 | 0.31 ± 0.05 / 0.12 ± 0.02<br>0.81 / 0.00 / 0.19 | 0.22 ± 0.05 / 0.15 ± 0.03<br>0.50 / 0.05 / 0.45 |
| L3H1 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.02 ± 0.01 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.02 / 0.02 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.83 ± 0.11 / 0.17 ± 0.11<br>1.00 / 0.00 / 0.00 | 0.54 ± 0.16 / 0.46 ± 0.16<br>0.59 / 0.41 / 0.00 | 0.20 ± 0.08 / 0.80 ± 0.08<br>0.02 / 0.98 / 0.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 16 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 9 | 0.51 ± 0.11 | carries | 0.02 / 0.05 / 0.94 |
| shared verb patched after Layer 1 | 9 | 0.51 ± 0.11 | carries | 0.03 / 0.05 / 0.92 |
| shared verb patched after Layer 2 | 9 | 0.33 ± 0.09 | partial | 0.83 / 0.00 / 0.17 |
| swapped word patched after Layer 0 | 7 | 0.78 ± 0.10 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 7 | 0.53 ± 0.16 | carries | 0.42 / 0.58 / 0.00 |
| swapped word patched after Layer 2 | 7 | 0.08 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**(b) Attention from the shared verb** (position 9, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `the` | 5 `dog` | 6 `which` | 7 `zany` / `kicks` (swapped word) | 8 `tiger` | 9 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.17 ± 0.01<br>0.16 ± 0.01 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.13 ± 0.00<br>0.12 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.07 ± 0.00<br>0.06 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.09 ± 0.00<br>0.14 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.15 ± 0.01<br>0.14 ± 0.00 | 0.00 / 0.05 / 0.95<br>0.03 / 0.02 / 0.95 |
| L0H1 | 0.16 ± 0.00<br>0.15 ± 0.00 | 0.08 ± 0.00<br>0.07 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.07 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.02 ± 0.00<br>0.01 ± 0.00 | 0.02 ± 0.00<br>0.01 ± 0.00 | 0.04 ± 0.00<br>0.03 ± 0.00 | 0.16 ± 0.01<br>0.12 ± 0.01 | 0.04 ± 0.00<br>0.03 ± 0.00 | 0.09 ± 0.00<br>0.07 ± 0.00 | 0.23 ± 0.01<br>0.19 ± 0.01 | 0.06 ± 0.00<br>0.17 ± 0.01 | 0.13 ± 0.00<br>0.13 ± 0.01 | 0.20 ± 0.01<br>0.23 ± 0.01 | 0.00 / 0.03 / 0.97<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.07 ± 0.01<br>0.00 ± 0.00 | 0.29 ± 0.04<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.46 ± 0.04<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.14 ± 0.03<br>0.97 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.86 ± 0.07 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.06 ± 0.02<br>0.03 ± 0.02 | 0.85 ± 0.04<br>0.10 ± 0.06 | 0.08 ± 0.03<br>0.01 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C4, det, verb_into_adj (verb sentence copied into adjective sentence)](attention_C4_det_verb_into_adj_offset0.png)

### C4, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who the dog which kicks tiger touches waits <sep> this the tiger kicks which dog touches who iguana waits`
- counterfactual: `<bos> this iguana who the dog which zany tiger touches admires waits <sep> this the zany tiger touches which dog admires who iguana waits`

The swapped word is at position 7 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 9 (`touches`). The M2 reading position is 14 in the original and 16 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.05 / 0.11 / 0.84 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.06 / 0.94 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.05 / 0.11 / 0.84 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.05 / 0.11 / 0.84 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.05 / 0.11 / 0.84 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.05 / 0.11 / 0.84 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.05 / 0.11 / 0.84 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.05 / 0.11 / 0.84 |
| L0H1 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.08 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.99 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.58 ± 0.08 / 0.41 ± 0.08<br>0.80 / 0.20 / 0.00 | 0.62 ± 0.07 / 0.38 ± 0.07<br>0.98 / 0.02 / 0.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.17 ± 0.05 / 0.03 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.14 ± 0.04 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.41 ± 0.06 / 0.01 ± 0.00<br>0.83 / 0.00 / 0.17 | 0.02 ± 0.01 / 0.19 ± 0.04<br>0.00 / 0.16 / 0.84 | 0.32 ± 0.05 / 0.09 ± 0.02<br>0.66 / 0.00 / 0.34 | 0.34 ± 0.05 / 0.09 ± 0.02<br>0.78 / 0.00 / 0.22 | 0.34 ± 0.05 / 0.18 ± 0.03<br>0.83 / 0.00 / 0.17 | 0.06 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.92 ± 0.05 / 0.08 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.84 ± 0.09 / 0.16 ± 0.09<br>1.00 / 0.00 / 0.00 | 0.15 ± 0.06 / 0.85 ± 0.06<br>0.00 / 1.00 / 0.00 | 0.02 ± 0.01 / 0.05 ± 0.08<br>0.00 / 0.02 / 0.98 | 0.01 ± 0.01 / 0.00 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.02 / 0.01 ± 0.02<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 14 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 9 | 0.15 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 9 | 0.20 ± 0.08 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 2 | 9 | 0.65 ± 0.06 | carries | 0.02 / 0.98 / 0.00 |
| swapped word patched after Layer 0 | 7 | 0.52 ± 0.15 | carries | 0.03 / 0.09 / 0.88 |
| swapped word patched after Layer 1 | 7 | 0.48 ± 0.13 | partial | 0.05 / 0.03 / 0.92 |
| swapped word patched after Layer 2 | 7 | 0.30 ± 0.11 | partial | 0.58 / 0.00 / 0.42 |

**(b) Attention from the shared verb** (position 9, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `the` | 5 `dog` | 6 `which` | 7 `kicks` / `zany` (swapped word) | 8 `tiger` | 9 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.16 ± 0.01<br>0.17 ± 0.01 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.12 ± 0.00<br>0.13 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.06 ± 0.00<br>0.07 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.14 ± 0.00<br>0.09 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.14 ± 0.00<br>0.15 ± 0.01 | 0.03 / 0.02 / 0.95<br>0.00 / 0.05 / 0.95 |
| L0H1 | 0.15 ± 0.00<br>0.16 ± 0.00 | 0.07 ± 0.00<br>0.08 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.07 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.01 ± 0.00<br>0.02 ± 0.00 | 0.01 ± 0.00<br>0.02 ± 0.00 | 0.03 ± 0.00<br>0.04 ± 0.00 | 0.12 ± 0.01<br>0.16 ± 0.01 | 0.03 ± 0.00<br>0.04 ± 0.00 | 0.07 ± 0.00<br>0.09 ± 0.00 | 0.19 ± 0.01<br>0.23 ± 0.01 | 0.17 ± 0.01<br>0.06 ± 0.00 | 0.13 ± 0.01<br>0.13 ± 0.00 | 0.23 ± 0.01<br>0.20 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 0.03 / 0.97 |
| L1H1 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.07 ± 0.01 | 0.01 ± 0.00<br>0.29 ± 0.04 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.46 ± 0.04 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.97 ± 0.01<br>0.14 ± 0.03 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.86 ± 0.07<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.03 ± 0.02<br>0.06 ± 0.02 | 0.10 ± 0.06<br>0.85 ± 0.04 | 0.01 ± 0.00<br>0.08 ± 0.03 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C4, det, adj_into_verb (adjective sentence copied into verb sentence)](attention_C4_det_adj_into_verb_offset0.png)

### C5, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana lifts dog who tiger which zany jaguar touches admires <sep> iguana zany jaguar touches which tiger admires who dog lifts`
- counterfactual: `<bos> iguana lifts dog who tiger which kicks jaguar touches <sep> iguana jaguar kicks which tiger touches who dog lifts`

The swapped word is at position 7 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 9 (`touches`). The M2 reading position is 14 in the original and 12 in the counterfactual; both hold the noun `jaguar`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.02 / 0.98 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.05 / 0.12 / 0.83 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.02 / 0.98 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.02 / 0.98 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.02 / 0.98 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.02 / 0.98 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.02 / 0.98 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.02 / 0.98 |
| L0H1 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.02 ± 0.00 / 0.10 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.08 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.08 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.10 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.10 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.10 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.10 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.10 ± 0.02<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.07 ± 0.03 / 0.73 ± 0.06<br>0.00 / 1.00 / 0.00 | 0.81 ± 0.04 / 0.05 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.19 ± 0.05 / 0.17 ± 0.03<br>0.17 / 0.02 / 0.81 | 0.22 ± 0.05 / 0.11 ± 0.02<br>0.19 / 0.00 / 0.81 | 0.07 ± 0.03 / 0.73 ± 0.06<br>0.00 / 1.00 / 0.00 | 0.49 ± 0.05 / 0.38 ± 0.05<br>0.83 / 0.17 / 0.00 | 0.36 ± 0.05 / 0.50 ± 0.06<br>0.08 / 0.92 / 0.00 | 0.07 ± 0.03 / 0.73 ± 0.06<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.01 ± 0.01 / 0.06 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.29 ± 0.20<br>0.00 / 0.30 / 0.70 | 0.00 ± 0.00 / 0.08 ± 0.10<br>0.00 / 0.02 / 0.98 | 0.01 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.92 ± 0.08 / 0.08 ± 0.08<br>1.00 / 0.00 / 0.00 | 0.55 ± 0.21 / 0.45 ± 0.21<br>0.62 / 0.38 / 0.00 | 0.16 ± 0.10 / 0.84 ± 0.10<br>0.02 / 0.98 / 0.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 14 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 9 | 0.22 ± 0.17 | partial | 0.66 / 0.00 / 0.34 |
| shared verb patched after Layer 1 | 9 | 0.42 ± 0.13 | partial | 0.11 / 0.05 / 0.84 |
| shared verb patched after Layer 2 | 9 | 0.40 ± 0.09 | partial | 0.38 / 0.02 / 0.61 |
| swapped word patched after Layer 0 | 7 | 0.91 ± 0.08 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 7 | 0.54 ± 0.23 | carries | 0.39 / 0.61 / 0.00 |
| swapped word patched after Layer 2 | 7 | 0.09 ± 0.08 | none | 0.98 / 0.02 / 0.00 |

**(b) Attention from the shared verb** (position 9, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `lifts` | 3 `dog` | 4 `who` | 5 `tiger` | 6 `which` | 7 `zany` / `kicks` (swapped word) | 8 `jaguar` | 9 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.16 ± 0.01<br>0.15 ± 0.01 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.08 ± 0.00<br>0.13 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.14 ± 0.00<br>0.13 ± 0.00 | 0.00 / 0.03 / 0.97<br>0.03 / 0.00 / 0.97 |
| L0H1 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.10 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.06 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.09 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.00<br>0.01 ± 0.00 | 0.05 ± 0.00<br>0.04 ± 0.00 | 0.04 ± 0.00<br>0.04 ± 0.00 | 0.26 ± 0.01<br>0.24 ± 0.01 | 0.06 ± 0.00<br>0.07 ± 0.00 | 0.28 ± 0.01<br>0.26 ± 0.01 | 0.04 ± 0.00<br>0.12 ± 0.01 | 0.08 ± 0.00<br>0.09 ± 0.01 | 0.15 ± 0.01<br>0.13 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.08 ± 0.01<br>0.01 ± 0.00 | 0.06 ± 0.01<br>0.01 ± 0.00 | 0.27 ± 0.05<br>0.02 ± 0.01 | 0.02 ± 0.00<br>0.00 ± 0.00 | 0.30 ± 0.03<br>0.02 ± 0.01 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.26 ± 0.07<br>0.93 ± 0.02 | 0.00 / 0.28 / 0.72<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.04 ± 0.02 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.06 ± 0.04<br>0.95 ± 0.02 | 0.86 ± 0.07<br>0.01 ± 0.01 | 0.07 ± 0.04<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.30 ± 0.28 | 1.00 ± 0.00<br>0.70 ± 0.28 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C5, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C5_bare_verb_into_adj_offset0.png)

### C5, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana lifts dog who tiger which kicks jaguar touches <sep> iguana jaguar kicks which tiger touches who dog lifts`
- counterfactual: `<bos> iguana lifts dog who tiger which zany jaguar touches admires <sep> iguana zany jaguar touches which tiger admires who dog lifts`

The swapped word is at position 7 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 9 (`touches`). The M2 reading position is 12 in the original and 14 in the counterfactual; both hold the noun `jaguar`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.05 / 0.12 / 0.83 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.02 / 0.98 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.05 / 0.12 / 0.83 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.05 / 0.12 / 0.83 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.05 / 0.12 / 0.83 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.05 / 0.12 / 0.83 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.05 / 0.12 / 0.83 | 0.09 ± 0.00 / 0.09 ± 0.00<br>0.05 / 0.12 / 0.83 |
| L0H1 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.04 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.02 ± 0.00 / 0.08 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.10 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.11 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.08 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.08 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.08 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.08 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.08 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.81 ± 0.04 / 0.05 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.07 ± 0.03 / 0.73 ± 0.06<br>0.00 / 1.00 / 0.00 | 0.50 ± 0.05 / 0.40 ± 0.05<br>0.78 / 0.22 / 0.00 | 0.39 ± 0.06 / 0.54 ± 0.06<br>0.09 / 0.91 / 0.00 | 0.81 ± 0.04 / 0.05 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.28 ± 0.06 / 0.23 ± 0.04<br>0.58 / 0.17 / 0.25 | 0.36 ± 0.07 / 0.16 ± 0.04<br>0.77 / 0.02 / 0.22 | 0.81 ± 0.04 / 0.05 ± 0.01<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.01 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.01 / 0.06 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.01 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.98 ± 0.01 / 0.02 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.91 ± 0.07 / 0.09 ± 0.07<br>1.00 / 0.00 / 0.00 | 0.15 ± 0.10 / 0.85 ± 0.10<br>0.02 / 0.98 / 0.00 | 0.00 ± 0.01 / 0.81 ± 0.21<br>0.00 / 0.91 / 0.09 | 0.01 ± 0.02 / 0.30 ± 0.23<br>0.00 / 0.22 / 0.78 | 0.03 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 12 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 9 | 0.05 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 9 | 0.12 ± 0.06 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 2 | 9 | 0.78 ± 0.10 | carries | 0.03 / 0.97 / 0.00 |
| swapped word patched after Layer 0 | 7 | 0.97 ± 0.06 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 7 | 0.77 ± 0.18 | carries | 0.00 / 0.70 / 0.30 |
| swapped word patched after Layer 2 | 7 | 0.40 ± 0.09 | partial | 0.42 / 0.00 / 0.58 |

**(b) Attention from the shared verb** (position 9, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `lifts` | 3 `dog` | 4 `who` | 5 `tiger` | 6 `which` | 7 `kicks` / `zany` (swapped word) | 8 `jaguar` | 9 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.15 ± 0.01<br>0.16 ± 0.01 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.13 ± 0.00<br>0.08 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.13 ± 0.00<br>0.14 ± 0.00 | 0.03 / 0.00 / 0.97<br>0.00 / 0.03 / 0.97 |
| L0H1 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.09 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.06 ± 0.00 | 0.09 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.02 ± 0.00 | 0.04 ± 0.00<br>0.05 ± 0.00 | 0.04 ± 0.00<br>0.04 ± 0.00 | 0.24 ± 0.01<br>0.26 ± 0.01 | 0.07 ± 0.00<br>0.06 ± 0.00 | 0.26 ± 0.01<br>0.28 ± 0.01 | 0.12 ± 0.01<br>0.04 ± 0.00 | 0.09 ± 0.01<br>0.08 ± 0.00 | 0.13 ± 0.01<br>0.15 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.08 ± 0.01 | 0.01 ± 0.00<br>0.06 ± 0.01 | 0.02 ± 0.01<br>0.27 ± 0.05 | 0.00 ± 0.00<br>0.02 ± 0.00 | 0.02 ± 0.01<br>0.30 ± 0.03 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.93 ± 0.02<br>0.26 ± 0.07 | 0.00 / 1.00 / 0.00<br>0.00 / 0.28 / 0.72 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.02<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.95 ± 0.02<br>0.06 ± 0.04 | 0.01 ± 0.01<br>0.86 ± 0.07 | 0.00 ± 0.00<br>0.07 ± 0.04 | 1.00 / 0.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.30 ± 0.28<br>0.00 ± 0.00 | 0.70 ± 0.28<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C5, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C5_bare_adj_into_verb_offset0.png)

### C5, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana lifts the dog who this tiger which zany jaguar touches admires <sep> this iguana the this zany jaguar touches which tiger admires who dog lifts`
- counterfactual: `<bos> this iguana lifts the dog who this tiger which kicks jaguar touches <sep> this iguana the this jaguar kicks which tiger touches who dog lifts`

The swapped word is at position 10 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 12 (`touches`). The M2 reading position is 20 in the original and 18 in the counterfactual; both hold the noun `jaguar`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.02 / 0.98 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.06 / 0.00 / 0.94 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.02 / 0.98 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.02 / 0.98 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.02 / 0.98 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.02 / 0.98 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.02 / 0.98 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.02 / 0.98 |
| L0H1 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00 / 0.95 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.90 ± 0.03 / 0.04 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.03 ± 0.01 / 0.34 ± 0.05<br>0.00 / 0.75 / 0.25 | 0.04 ± 0.01 / 0.27 ± 0.05<br>0.00 / 0.41 / 0.59 | 0.00 ± 0.00 / 0.95 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.53 ± 0.07 / 0.44 ± 0.07<br>0.72 / 0.28 / 0.00 | 0.40 ± 0.07 / 0.57 ± 0.07<br>0.11 / 0.89 / 0.00 | 0.00 ± 0.00 / 0.95 ± 0.02<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.01 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.75 ± 0.17<br>0.00 / 0.94 / 0.06 | 0.00 ± 0.00 / 0.70 ± 0.19<br>0.00 / 0.89 / 0.11 | 0.01 ± 0.02 / 0.03 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.83 ± 0.15 / 0.17 ± 0.15<br>0.98 / 0.02 / 0.00 | 0.42 ± 0.24 / 0.58 ± 0.24<br>0.39 / 0.61 / 0.00 | 0.18 ± 0.14 / 0.82 ± 0.14<br>0.06 / 0.94 / 0.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 20 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 12 | 0.04 ± 0.06 | none | 0.95 / 0.00 / 0.05 |
| shared verb patched after Layer 1 | 12 | 0.04 ± 0.06 | none | 0.97 / 0.00 / 0.03 |
| shared verb patched after Layer 2 | 12 | 0.37 ± 0.11 | partial | 0.44 / 0.02 / 0.55 |
| swapped word patched after Layer 0 | 10 | 0.83 ± 0.14 | carries | 0.03 / 0.97 / 0.00 |
| swapped word patched after Layer 1 | 10 | 0.40 ± 0.25 | partial | 0.64 / 0.36 / 0.00 |
| swapped word patched after Layer 2 | 10 | 0.11 ± 0.10 | none | 1.00 / 0.00 / 0.00 |

**(b) Attention from the shared verb** (position 12, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `lifts` | 4 `the` | 5 `dog` | 6 `who` | 7 `this` | 8 `tiger` | 9 `which` | 10 `zany` / `kicks` (swapped word) | 11 `jaguar` | 12 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.14 ± 0.01<br>0.13 ± 0.01 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.10 ± 0.00<br>0.09 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.07 ± 0.00<br>0.11 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.05 / 0.00 / 0.95 |
| L0H1 | 0.13 ± 0.00<br>0.12 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.09 ± 0.00<br>0.08 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.05 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.00<br>0.01 ± 0.00 | 0.06 ± 0.00<br>0.05 ± 0.00 | 0.03 ± 0.00<br>0.03 ± 0.00 | 0.03 ± 0.00<br>0.03 ± 0.00 | 0.28 ± 0.01<br>0.25 ± 0.01 | 0.04 ± 0.00<br>0.04 ± 0.00 | 0.05 ± 0.00<br>0.06 ± 0.00 | 0.26 ± 0.01<br>0.24 ± 0.01 | 0.03 ± 0.00<br>0.10 ± 0.01 | 0.07 ± 0.00<br>0.08 ± 0.01 | 0.13 ± 0.01<br>0.12 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.16 ± 0.03<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.05 ± 0.01<br>0.00 ± 0.00 | 0.25 ± 0.03<br>0.01 ± 0.01 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.00<br>0.00 ± 0.00 | 0.32 ± 0.03<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.18 ± 0.05<br>0.93 ± 0.02 | 0.00 / 0.05 / 0.95<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.04 ± 0.02 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.05 ± 0.03<br>0.94 ± 0.02 | 0.82 ± 0.07<br>0.02 ± 0.01 | 0.13 ± 0.05<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.99 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.49 ± 0.32 | 1.00 ± 0.00<br>0.51 ± 0.32 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C5, det, verb_into_adj (verb sentence copied into adjective sentence)](attention_C5_det_verb_into_adj_offset0.png)

### C5, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana lifts the dog who this tiger which kicks jaguar touches <sep> this iguana the this jaguar kicks which tiger touches who dog lifts`
- counterfactual: `<bos> this iguana lifts the dog who this tiger which zany jaguar touches admires <sep> this iguana the this zany jaguar touches which tiger admires who dog lifts`

The swapped word is at position 10 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 12 (`touches`). The M2 reading position is 18 in the original and 20 in the counterfactual; both hold the noun `jaguar`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.06 / 0.00 / 0.94 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.02 / 0.98 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.06 / 0.00 / 0.94 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.06 / 0.00 / 0.94 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.06 / 0.00 / 0.94 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.06 / 0.00 / 0.94 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.06 / 0.00 / 0.94 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.06 / 0.00 / 0.94 |
| L0H1 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.04 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.90 ± 0.03 / 0.04 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.95 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.47 ± 0.06 / 0.51 ± 0.06<br>0.39 / 0.61 / 0.00 | 0.36 ± 0.06 / 0.62 ± 0.06<br>0.03 / 0.97 / 0.00 | 0.90 ± 0.03 / 0.04 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.06 ± 0.02 / 0.50 ± 0.07<br>0.00 / 1.00 / 0.00 | 0.09 ± 0.02 / 0.42 ± 0.07<br>0.00 / 0.98 / 0.02 | 0.90 ± 0.03 / 0.04 ± 0.01<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.01 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.93 ± 0.06 / 0.07 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.74 ± 0.16 / 0.26 ± 0.16<br>0.91 / 0.09 / 0.00 | 0.15 ± 0.12 / 0.85 ± 0.12<br>0.03 / 0.97 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.96 ± 0.10<br>0.00 / 0.98 / 0.02 | 0.04 ± 0.04 / 0.07 ± 0.07<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 18 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 12 | 0.09 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 12 | 0.28 ± 0.16 | partial | 0.91 / 0.09 / 0.00 |
| shared verb patched after Layer 2 | 12 | 0.79 ± 0.12 | carries | 0.05 / 0.95 / 0.00 |
| swapped word patched after Layer 0 | 10 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 10 | 1.00 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 2 | 10 | 0.44 ± 0.13 | partial | 0.27 / 0.11 / 0.62 |

**(b) Attention from the shared verb** (position 12, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `lifts` | 4 `the` | 5 `dog` | 6 `who` | 7 `this` | 8 `tiger` | 9 `which` | 10 `kicks` / `zany` (swapped word) | 11 `jaguar` | 12 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.13 ± 0.01<br>0.14 ± 0.01 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.09 ± 0.00<br>0.10 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.07 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.05 / 0.00 / 0.95<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.12 ± 0.00<br>0.13 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.09 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.05 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.02 ± 0.00 | 0.05 ± 0.00<br>0.06 ± 0.00 | 0.03 ± 0.00<br>0.03 ± 0.00 | 0.03 ± 0.00<br>0.03 ± 0.00 | 0.25 ± 0.01<br>0.28 ± 0.01 | 0.04 ± 0.00<br>0.04 ± 0.00 | 0.06 ± 0.00<br>0.05 ± 0.00 | 0.24 ± 0.01<br>0.26 ± 0.01 | 0.10 ± 0.01<br>0.03 ± 0.00 | 0.08 ± 0.01<br>0.07 ± 0.00 | 0.12 ± 0.01<br>0.13 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.16 ± 0.03 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.05 ± 0.01 | 0.01 ± 0.01<br>0.25 ± 0.03 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.00 | 0.01 ± 0.00<br>0.32 ± 0.03 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.93 ± 0.02<br>0.18 ± 0.05 | 0.00 / 1.00 / 0.00<br>0.00 / 0.05 / 0.95 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.02<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.94 ± 0.02<br>0.05 ± 0.03 | 0.02 ± 0.01<br>0.82 ± 0.07 | 0.00 ± 0.00<br>0.13 ± 0.05 | 1.00 / 0.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.49 ± 0.32<br>0.00 ± 0.00 | 0.51 ± 0.32<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C5, det, adj_into_verb (adjective sentence copied into verb sentence)](attention_C5_det_adj_into_verb_offset0.png)

### C1-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who zany dog touches watches tiger which pushes jaguar who waits <sep> zany dog touches who iguana waits who jaguar pushes which tiger watches`
- counterfactual: `<bos> iguana who kicks dog touches tiger which pushes jaguar who waits <sep> dog kicks who iguana waits who jaguar pushes which tiger touches`

The swapped word is at position 3 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 5 (`touches`). The M2 reading position is 15 in the original and 13 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.11 / 0.03 / 0.86 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.09 / 0.91 |
| L0H1 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.03 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.01 ± 0.01 / 0.97 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.97 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.37 ± 0.04 / 0.01 ± 0.01<br>0.55 / 0.00 / 0.45 | 0.36 ± 0.05 / 0.01 ± 0.01<br>0.53 / 0.00 / 0.47 | 0.01 ± 0.01 / 0.97 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.58 ± 0.08 / 0.41 ± 0.08<br>0.83 / 0.17 / 0.00 | 0.61 ± 0.09 / 0.39 ± 0.09<br>0.84 / 0.16 / 0.00 | 0.01 ± 0.01 / 0.97 ± 0.01<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.09 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.14 ± 0.05 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.14 ± 0.04 / 0.02 ± 0.00<br>0.02 / 0.00 / 0.98 | 0.14 ± 0.04 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.15 ± 0.04 / 0.01 ± 0.00<br>0.08 / 0.00 / 0.92 |
| L3H1 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.06 ± 0.05 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.06 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.07 / 0.00 ± 0.00<br>0.02 / 0.00 / 0.98 | 0.79 ± 0.12 / 0.21 ± 0.12<br>0.98 / 0.02 / 0.00 | 0.91 ± 0.07 / 0.09 ± 0.07<br>1.00 / 0.00 / 0.00 | 0.92 ± 0.06 / 0.08 ± 0.06<br>1.00 / 0.00 / 0.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 15 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 5 | 0.48 ± 0.13 | partial | 0.03 / 0.05 / 0.92 |
| shared verb patched after Layer 1 | 5 | 0.48 ± 0.13 | partial | 0.03 / 0.05 / 0.92 |
| shared verb patched after Layer 2 | 5 | 0.09 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 3 | 0.73 ± 0.12 | carries | 0.05 / 0.95 / 0.00 |
| swapped word patched after Layer 1 | 3 | 0.83 ± 0.08 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 2 | 3 | 0.57 ± 0.07 | carries | 0.17 / 0.83 / 0.00 |

**(b) Attention from the shared verb** (position 5, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `zany` / `kicks` (swapped word) | 4 `dog` | 5 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|
| L0H0 | 0.26 ± 0.02<br>0.24 ± 0.01 | 0.10 ± 0.01<br>0.09 ± 0.01 | 0.19 ± 0.01<br>0.18 ± 0.01 | 0.13 ± 0.01<br>0.20 ± 0.01 | 0.10 ± 0.01<br>0.09 ± 0.01 | 0.22 ± 0.01<br>0.20 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.02 / 0.00 / 0.98 |
| L0H1 | 0.25 ± 0.00<br>0.24 ± 0.00 | 0.16 ± 0.00<br>0.15 ± 0.00 | 0.17 ± 0.00<br>0.16 ± 0.00 | 0.10 ± 0.00<br>0.15 ± 0.00 | 0.16 ± 0.00<br>0.15 ± 0.00 | 0.16 ± 0.00<br>0.15 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.06 ± 0.00<br>0.03 ± 0.00 | 0.11 ± 0.01<br>0.08 ± 0.00 | 0.24 ± 0.01<br>0.19 ± 0.01 | 0.10 ± 0.01<br>0.20 ± 0.01 | 0.19 ± 0.01<br>0.22 ± 0.01 | 0.30 ± 0.01<br>0.28 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.94 ± 0.02<br>0.99 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.01 ± 0.00<br>0.76 ± 0.12 | 0.98 ± 0.01<br>0.03 ± 0.01 | 0.01 ± 0.00<br>0.18 ± 0.11 | 0.00 / 0.00 / 1.00<br>0.97 / 0.03 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |

![attention, C1-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C1-trained_bare_verb_into_adj_offset0.png)

### C1-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who kicks dog touches tiger which pushes jaguar who waits <sep> dog kicks who iguana waits who jaguar pushes which tiger touches`
- counterfactual: `<bos> iguana who zany dog touches watches tiger which pushes jaguar who waits <sep> zany dog touches who iguana waits who jaguar pushes which tiger watches`

The swapped word is at position 3 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 5 (`touches`). The M2 reading position is 13 in the original and 15 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.11 / 0.03 / 0.86 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.11 / 0.03 / 0.86 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.11 / 0.03 / 0.86 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.11 / 0.03 / 0.86 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.11 / 0.03 / 0.86 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.11 / 0.03 / 0.86 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.11 / 0.03 / 0.86 |
| L0H1 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.07 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.97 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.01 / 0.97 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.59 ± 0.08 / 0.39 ± 0.08<br>0.88 / 0.12 / 0.00 | 0.67 ± 0.08 / 0.31 ± 0.08<br>0.98 / 0.02 / 0.00 | 0.97 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.33 ± 0.06 / 0.01 ± 0.00<br>0.08 / 0.00 / 0.92 | 0.28 ± 0.06 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.97 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.14 ± 0.05 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.13 ± 0.04 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.15 ± 0.05 / 0.03 ± 0.01<br>0.02 / 0.00 / 0.98 | 0.14 ± 0.05 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.65 ± 0.15 / 0.35 ± 0.15<br>0.81 / 0.19 / 0.00 | 0.84 ± 0.10 / 0.16 ± 0.10<br>1.00 / 0.00 / 0.00 | 0.81 ± 0.13 / 0.19 ± 0.13<br>0.97 / 0.03 / 0.00 | 0.06 ± 0.04 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 13 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 5 | 0.39 ± 0.17 | partial | 0.73 / 0.27 / 0.00 |
| shared verb patched after Layer 1 | 5 | 0.19 ± 0.11 | none | 0.98 / 0.02 / 0.00 |
| shared verb patched after Layer 2 | 5 | 0.09 ± 0.08 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 3 | 0.51 ± 0.16 | carries | 0.03 / 0.02 / 0.95 |
| swapped word patched after Layer 1 | 3 | 0.51 ± 0.15 | carries | 0.02 / 0.00 / 0.98 |
| swapped word patched after Layer 2 | 3 | 0.26 ± 0.11 | partial | 0.83 / 0.00 / 0.17 |

**(b) Attention from the shared verb** (position 5, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `kicks` / `zany` (swapped word) | 4 `dog` | 5 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|
| L0H0 | 0.24 ± 0.01<br>0.26 ± 0.02 | 0.09 ± 0.01<br>0.10 ± 0.01 | 0.18 ± 0.01<br>0.19 ± 0.01 | 0.20 ± 0.01<br>0.13 ± 0.01 | 0.09 ± 0.01<br>0.10 ± 0.01 | 0.20 ± 0.01<br>0.22 ± 0.01 | 0.02 / 0.00 / 0.98<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.24 ± 0.00<br>0.25 ± 0.00 | 0.15 ± 0.00<br>0.16 ± 0.00 | 0.16 ± 0.00<br>0.17 ± 0.00 | 0.15 ± 0.00<br>0.10 ± 0.00 | 0.15 ± 0.00<br>0.16 ± 0.00 | 0.15 ± 0.00<br>0.16 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.11 ± 0.01 | 0.19 ± 0.01<br>0.24 ± 0.01 | 0.20 ± 0.01<br>0.10 ± 0.01 | 0.22 ± 0.01<br>0.19 ± 0.01 | 0.28 ± 0.01<br>0.30 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>0.94 ± 0.02 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.76 ± 0.12<br>0.01 ± 0.00 | 0.03 ± 0.01<br>0.98 ± 0.01 | 0.18 ± 0.11<br>0.01 ± 0.00 | 0.97 / 0.03 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.99 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C1-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C1-trained_bare_adj_into_verb_offset0.png)

### C1-trained, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who zany dog touches watches this tiger which pushes the jaguar who waits <sep> this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`
- counterfactual: `<bos> this iguana who kicks dog touches this tiger which pushes the jaguar who waits <sep> this dog kicks who iguana this the waits who jaguar pushes which tiger touches`

The swapped word is at position 4 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 6 (`touches`). The M2 reading position is 19 in the original and 17 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.11 / 0.11 / 0.78 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 |
| L0H1 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.02 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.01 ± 0.00 / 0.98 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.37 ± 0.05 / 0.02 ± 0.01<br>0.14 / 0.00 / 0.86 | 0.38 ± 0.05 / 0.01 ± 0.01<br>0.11 / 0.00 / 0.89 | 0.01 ± 0.00 / 0.98 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.60 ± 0.07 / 0.40 ± 0.07<br>0.92 / 0.08 / 0.00 | 0.61 ± 0.10 / 0.39 ± 0.10<br>0.88 / 0.12 / 0.00 | 0.01 ± 0.00 / 0.98 ± 0.01<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.02 ± 0.01 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.13 ± 0.04 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.12 ± 0.04 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.13 ± 0.04 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.12 ± 0.04 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.68 ± 0.15 / 0.32 ± 0.15<br>0.91 / 0.09 / 0.00 | 0.85 ± 0.10 / 0.15 ± 0.10<br>0.98 / 0.02 / 0.00 | 0.86 ± 0.10 / 0.14 ± 0.10<br>0.98 / 0.02 / 0.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 19 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 6 | 0.50 ± 0.13 | partial | 0.02 / 0.05 / 0.94 |
| shared verb patched after Layer 1 | 6 | 0.50 ± 0.13 | partial | 0.02 / 0.05 / 0.94 |
| shared verb patched after Layer 2 | 6 | 0.09 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 4 | 0.68 ± 0.14 | carries | 0.11 / 0.89 / 0.00 |
| swapped word patched after Layer 1 | 4 | 0.81 ± 0.10 | carries | 0.02 / 0.98 / 0.00 |
| swapped word patched after Layer 2 | 4 | 0.54 ± 0.09 | carries | 0.34 / 0.66 / 0.00 |

**(b) Attention from the shared verb** (position 6, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `zany` / `kicks` (swapped word) | 5 `dog` | 6 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.24 ± 0.02<br>0.23 ± 0.01 | 0.10 ± 0.01<br>0.09 ± 0.01 | 0.08 ± 0.01<br>0.08 ± 0.01 | 0.17 ± 0.00<br>0.16 ± 0.00 | 0.12 ± 0.01<br>0.18 ± 0.00 | 0.09 ± 0.01<br>0.08 ± 0.01 | 0.20 ± 0.01<br>0.18 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.22 ± 0.00<br>0.21 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.09 ± 0.00<br>0.14 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.05 ± 0.00<br>0.03 ± 0.00 | 0.04 ± 0.00<br>0.02 ± 0.00 | 0.10 ± 0.01<br>0.08 ± 0.00 | 0.27 ± 0.01<br>0.20 ± 0.01 | 0.08 ± 0.01<br>0.20 ± 0.01 | 0.17 ± 0.01<br>0.20 ± 0.01 | 0.29 ± 0.01<br>0.28 ± 0.01 | 0.00 / 0.91 / 0.09<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.05 ± 0.02<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.93 ± 0.02<br>1.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.79 ± 0.12 | 0.98 ± 0.01<br>0.03 ± 0.02 | 0.01 ± 0.00<br>0.16 ± 0.11 | 0.00 / 0.00 / 1.00<br>1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |

![attention, C1-trained, det, verb_into_adj (verb sentence copied into adjective sentence)](attention_C1-trained_det_verb_into_adj_offset0.png)

### C1-trained, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who kicks dog touches this tiger which pushes the jaguar who waits <sep> this dog kicks who iguana this the waits who jaguar pushes which tiger touches`
- counterfactual: `<bos> this iguana who zany dog touches watches this tiger which pushes the jaguar who waits <sep> this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`

The swapped word is at position 4 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 6 (`touches`). The M2 reading position is 17 in the original and 19 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.11 / 0.11 / 0.78 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.11 / 0.11 / 0.78 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.11 / 0.11 / 0.78 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.11 / 0.11 / 0.78 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.11 / 0.11 / 0.78 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.11 / 0.11 / 0.78 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.11 / 0.11 / 0.78 |
| L0H1 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.00 / 0.98 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.58 ± 0.08 / 0.41 ± 0.08<br>0.86 / 0.14 / 0.00 | 0.61 ± 0.10 / 0.38 ± 0.10<br>0.89 / 0.11 / 0.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.25 ± 0.05 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.23 ± 0.06 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.13 ± 0.04 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.11 ± 0.03 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.13 ± 0.04 / 0.05 ± 0.01<br>0.02 / 0.00 / 0.98 | 0.13 ± 0.04 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.65 ± 0.15 / 0.35 ± 0.15<br>0.81 / 0.19 / 0.00 | 0.82 ± 0.11 / 0.18 ± 0.11<br>1.00 / 0.00 / 0.00 | 0.78 ± 0.13 / 0.22 ± 0.13<br>0.97 / 0.03 / 0.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 17 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 6 | 0.37 ± 0.15 | partial | 0.78 / 0.22 / 0.00 |
| shared verb patched after Layer 1 | 6 | 0.22 ± 0.12 | partial | 0.98 / 0.02 / 0.00 |
| shared verb patched after Layer 2 | 6 | 0.10 ± 0.07 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 4 | 0.50 ± 0.14 | partial | 0.09 / 0.02 / 0.89 |
| swapped word patched after Layer 1 | 4 | 0.50 ± 0.15 | carries | 0.09 / 0.02 / 0.89 |
| swapped word patched after Layer 2 | 4 | 0.09 ± 0.05 | none | 1.00 / 0.00 / 0.00 |

**(b) Attention from the shared verb** (position 6, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `kicks` / `zany` (swapped word) | 5 `dog` | 6 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.23 ± 0.01<br>0.24 ± 0.02 | 0.09 ± 0.01<br>0.10 ± 0.01 | 0.08 ± 0.01<br>0.08 ± 0.01 | 0.16 ± 0.00<br>0.17 ± 0.00 | 0.18 ± 0.00<br>0.12 ± 0.01 | 0.08 ± 0.01<br>0.09 ± 0.01 | 0.18 ± 0.00<br>0.20 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.21 ± 0.00<br>0.22 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.14 ± 0.00<br>0.09 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.00<br>0.05 ± 0.00 | 0.02 ± 0.00<br>0.04 ± 0.00 | 0.08 ± 0.00<br>0.10 ± 0.01 | 0.20 ± 0.01<br>0.27 ± 0.01 | 0.20 ± 0.01<br>0.08 ± 0.01 | 0.20 ± 0.01<br>0.17 ± 0.01 | 0.28 ± 0.01<br>0.29 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 0.91 / 0.09 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.05 ± 0.02 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.93 ± 0.02 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.79 ± 0.12<br>0.01 ± 0.00 | 0.03 ± 0.02<br>0.98 ± 0.01 | 0.16 ± 0.11<br>0.01 ± 0.00 | 1.00 / 0.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.99 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C1-trained, det, adj_into_verb (adjective sentence copied into verb sentence)](attention_C1-trained_det_adj_into_verb_offset0.png)

### C2-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who zany dog which pauses touches watches tiger who waits <sep> pauses which zany dog touches who iguana waits who tiger watches`
- counterfactual: `<bos> iguana who kicks dog which pauses touches tiger who waits <sep> pauses which dog kicks who iguana waits who tiger touches`

The swapped word is at position 3 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 7 (`touches`). The M2 reading position is 16 in the original and 14 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.03 / 0.00 / 0.97 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 |
| L0H1 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.02 ± 0.01 / 0.85 ± 0.05<br>0.00 / 1.00 / 0.00 | 0.97 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.14 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.14 ± 0.03 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.85 ± 0.05<br>0.00 / 1.00 / 0.00 | 0.81 ± 0.05 / 0.15 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.81 ± 0.07 / 0.17 ± 0.07<br>0.98 / 0.02 / 0.00 | 0.02 ± 0.01 / 0.85 ± 0.05<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.10 ± 0.03 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.20 ± 0.05 / 0.00 ± 0.00<br>0.08 / 0.00 / 0.92 | 0.05 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.11 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.13 ± 0.05 / 0.05 ± 0.01<br>0.02 / 0.00 / 0.98 | 0.14 ± 0.05 / 0.06 ± 0.02<br>0.02 / 0.00 / 0.98 | 0.11 ± 0.04 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.03 ± 0.02 / 0.25 ± 0.25<br>0.00 / 0.30 / 0.70 | 0.03 ± 0.02 / 0.35 ± 0.29<br>0.00 / 0.44 / 0.56 | 0.04 ± 0.03 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.87 ± 0.10 / 0.13 ± 0.10<br>1.00 / 0.00 / 0.00 | 0.76 ± 0.15 / 0.24 ± 0.15<br>0.91 / 0.09 / 0.00 | 0.68 ± 0.16 / 0.32 ± 0.16<br>0.88 / 0.12 / 0.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 16 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 7 | 0.37 ± 0.16 | partial | 0.39 / 0.03 / 0.58 |
| shared verb patched after Layer 1 | 7 | 0.31 ± 0.18 | partial | 0.53 / 0.02 / 0.45 |
| shared verb patched after Layer 2 | 7 | 0.21 ± 0.09 | partial | 0.97 / 0.00 / 0.03 |
| swapped word patched after Layer 0 | 3 | 0.88 ± 0.09 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 3 | 0.79 ± 0.16 | carries | 0.08 / 0.92 / 0.00 |
| swapped word patched after Layer 2 | 3 | 0.46 ± 0.16 | partial | 0.55 / 0.45 / 0.00 |

**(b) Attention from the shared verb** (position 7, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `zany` / `kicks` (swapped word) | 4 `dog` | 5 `which` | 6 `pauses` | 7 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.18 ± 0.01<br>0.17 ± 0.01 | 0.08 ± 0.01<br>0.07 ± 0.01 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.11 ± 0.01<br>0.16 ± 0.00 | 0.08 ± 0.01<br>0.07 ± 0.01 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.10 ± 0.01<br>0.09 ± 0.01 | 0.16 ± 0.00<br>0.15 ± 0.00 | 0.00 / 0.05 / 0.95<br>0.09 / 0.00 / 0.91 |
| L0H1 | 0.18 ± 0.00<br>0.17 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.07 ± 0.00<br>0.11 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.02 ± 0.00<br>0.01 ± 0.00 | 0.04 ± 0.00<br>0.03 ± 0.00 | 0.11 ± 0.01<br>0.07 ± 0.01 | 0.03 ± 0.00<br>0.09 ± 0.01 | 0.08 ± 0.00<br>0.09 ± 0.01 | 0.19 ± 0.01<br>0.25 ± 0.01 | 0.30 ± 0.01<br>0.26 ± 0.01 | 0.23 ± 0.01<br>0.20 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.02 ± 0.01 | 0.01 ± 0.00<br>0.01 ± 0.01 | 0.96 ± 0.02<br>0.96 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.89 ± 0.07 | 0.96 ± 0.02<br>0.06 ± 0.04 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.03 ± 0.04 | 0.00 / 0.00 / 1.00<br>1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.04 ± 0.14 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.96 ± 0.14 | 0.00 / 0.00 / 1.00<br>0.00 / 0.97 / 0.03 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |

![attention, C2-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C2-trained_bare_verb_into_adj_offset0.png)

### C2-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who kicks dog which pauses touches tiger who waits <sep> pauses which dog kicks who iguana waits who tiger touches`
- counterfactual: `<bos> iguana who zany dog which pauses touches watches tiger who waits <sep> pauses which zany dog touches who iguana waits who tiger watches`

The swapped word is at position 3 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 7 (`touches`). The M2 reading position is 14 in the original and 16 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.03 / 0.00 / 0.97 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.03 / 0.00 / 0.97 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.03 / 0.00 / 0.97 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.03 / 0.00 / 0.97 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.03 / 0.00 / 0.97 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.03 / 0.00 / 0.97 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.03 / 0.00 / 0.97 |
| L0H1 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.05 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.97 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.02 ± 0.01 / 0.85 ± 0.05<br>0.00 / 1.00 / 0.00 | 0.92 ± 0.03 / 0.05 ± 0.02<br>1.00 / 0.00 / 0.00 | 0.80 ± 0.08 / 0.18 ± 0.08<br>0.98 / 0.02 / 0.00 | 0.97 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.12 ± 0.03 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.11 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.97 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.20 ± 0.05 / 0.00 ± 0.00<br>0.08 / 0.00 / 0.92 | 0.10 ± 0.03 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.18 ± 0.05 / 0.04 ± 0.01<br>0.03 / 0.00 / 0.97 | 0.19 ± 0.05 / 0.02 ± 0.00<br>0.06 / 0.00 / 0.94 | 0.19 ± 0.05 / 0.04 ± 0.01<br>0.08 / 0.00 / 0.92 | 0.07 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.88 ± 0.09 / 0.12 ± 0.09<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.02 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 14 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 7 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 7 | 0.04 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 2 | 7 | 0.06 ± 0.06 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 3 | 0.52 ± 0.14 | carries | 0.05 / 0.05 / 0.91 |
| swapped word patched after Layer 1 | 3 | 0.51 ± 0.13 | carries | 0.05 / 0.00 / 0.95 |
| swapped word patched after Layer 2 | 3 | 0.39 ± 0.09 | partial | 0.42 / 0.00 / 0.58 |

**(b) Attention from the shared verb** (position 7, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `kicks` / `zany` (swapped word) | 4 `dog` | 5 `which` | 6 `pauses` | 7 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.17 ± 0.01<br>0.18 ± 0.01 | 0.07 ± 0.01<br>0.08 ± 0.01 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.16 ± 0.00<br>0.11 ± 0.01 | 0.07 ± 0.01<br>0.08 ± 0.01 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.09 ± 0.01<br>0.10 ± 0.01 | 0.15 ± 0.00<br>0.16 ± 0.00 | 0.09 / 0.00 / 0.91<br>0.00 / 0.05 / 0.95 |
| L0H1 | 0.17 ± 0.00<br>0.18 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.11 ± 0.00<br>0.07 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.01 ± 0.00<br>0.02 ± 0.00 | 0.03 ± 0.00<br>0.04 ± 0.00 | 0.07 ± 0.01<br>0.11 ± 0.01 | 0.09 ± 0.01<br>0.03 ± 0.00 | 0.09 ± 0.01<br>0.08 ± 0.00 | 0.25 ± 0.01<br>0.19 ± 0.01 | 0.26 ± 0.01<br>0.30 ± 0.01 | 0.20 ± 0.01<br>0.23 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.02 ± 0.01 | 0.01 ± 0.01<br>0.01 ± 0.00 | 0.96 ± 0.01<br>0.96 ± 0.02 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.89 ± 0.07<br>0.03 ± 0.01 | 0.06 ± 0.04<br>0.96 ± 0.02 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.04<br>0.01 ± 0.00 | 1.00 / 0.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.14<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.96 ± 0.14<br>0.00 ± 0.00 | 0.00 / 0.97 / 0.03<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C2-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C2-trained_bare_adj_into_verb_offset0.png)

### C2-trained, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who zany dog which pauses touches watches this tiger who waits <sep> this pauses which zany dog touches who iguana this waits who tiger watches`
- counterfactual: `<bos> this iguana who kicks dog which pauses touches this tiger who waits <sep> this pauses which dog kicks who iguana this waits who tiger touches`

The swapped word is at position 4 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 8 (`touches`). The M2 reading position is 19 in the original and 17 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.08 / 0.92 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.20 / 0.17 / 0.62 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.08 / 0.92 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.08 / 0.92 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.08 / 0.92 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.08 / 0.92 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.08 / 0.92 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.08 / 0.92 |
| L0H1 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.01 ± 0.00 / 0.94 ± 0.03<br>0.00 / 1.00 / 0.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.15 ± 0.03 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.15 ± 0.03 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.94 ± 0.03<br>0.00 / 1.00 / 0.00 | 0.84 ± 0.05 / 0.14 ± 0.04<br>1.00 / 0.00 / 0.00 | 0.82 ± 0.08 / 0.18 ± 0.07<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.00 / 0.94 ± 0.03<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.05 ± 0.02 / 0.10 ± 0.03<br>0.00 / 0.00 / 1.00 | 0.14 ± 0.04 / 0.00 ± 0.00<br>0.03 / 0.00 / 0.97 | 0.02 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.11 ± 0.03 / 0.06 ± 0.02<br>0.05 / 0.00 / 0.95 | 0.12 ± 0.04 / 0.09 ± 0.03<br>0.03 / 0.00 / 0.97 | 0.09 ± 0.03 / 0.09 ± 0.03<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.31 ± 0.24<br>0.00 / 0.25 / 0.75 | 0.00 ± 0.00 / 0.36 ± 0.29<br>0.00 / 0.41 / 0.59 | 0.00 ± 0.00 / 0.01 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.91 ± 0.09 / 0.09 ± 0.09<br>1.00 / 0.00 / 0.00 | 0.77 ± 0.17 / 0.23 ± 0.17<br>0.89 / 0.11 / 0.00 | 0.72 ± 0.17 / 0.28 ± 0.17<br>0.88 / 0.12 / 0.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 19 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 8 | 0.37 ± 0.17 | partial | 0.36 / 0.00 / 0.64 |
| shared verb patched after Layer 1 | 8 | 0.33 ± 0.19 | partial | 0.42 / 0.00 / 0.58 |
| shared verb patched after Layer 2 | 8 | 0.12 ± 0.07 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 4 | 0.92 ± 0.06 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 4 | 0.81 ± 0.16 | carries | 0.09 / 0.91 / 0.00 |
| swapped word patched after Layer 2 | 4 | 0.46 ± 0.16 | partial | 0.56 / 0.44 / 0.00 |

**(b) Attention from the shared verb** (position 8, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `zany` / `kicks` (swapped word) | 5 `dog` | 6 `which` | 7 `pauses` | 8 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.19 ± 0.01<br>0.18 ± 0.01 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.07 ± 0.01<br>0.06 ± 0.01 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.09 ± 0.00<br>0.14 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.09 ± 0.01<br>0.08 ± 0.01 | 0.16 ± 0.01<br>0.15 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.17 ± 0.00<br>0.16 ± 0.00 | 0.08 ± 0.00<br>0.07 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.07 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.13 ± 0.00<br>0.12 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.02 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.04 ± 0.00<br>0.03 ± 0.00 | 0.12 ± 0.01<br>0.08 ± 0.01 | 0.03 ± 0.00<br>0.10 ± 0.01 | 0.07 ± 0.00<br>0.09 ± 0.01 | 0.18 ± 0.01<br>0.24 ± 0.01 | 0.31 ± 0.01<br>0.27 ± 0.01 | 0.22 ± 0.01<br>0.18 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.95 ± 0.02<br>0.97 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.90 ± 0.07 | 0.96 ± 0.02<br>0.06 ± 0.04 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.02 ± 0.03 | 0.00 / 0.00 / 1.00<br>1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.04 ± 0.13 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.96 ± 0.13 | 0.00 / 0.00 / 1.00<br>0.00 / 0.98 / 0.02 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |

![attention, C2-trained, det, verb_into_adj (verb sentence copied into adjective sentence)](attention_C2-trained_det_verb_into_adj_offset0.png)

### C2-trained, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who kicks dog which pauses touches this tiger who waits <sep> this pauses which dog kicks who iguana this waits who tiger touches`
- counterfactual: `<bos> this iguana who zany dog which pauses touches watches this tiger who waits <sep> this pauses which zany dog touches who iguana this waits who tiger watches`

The swapped word is at position 4 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 8 (`touches`). The M2 reading position is 17 in the original and 19 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.20 / 0.17 / 0.62 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.08 / 0.92 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.20 / 0.17 / 0.62 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.20 / 0.17 / 0.62 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.20 / 0.17 / 0.62 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.20 / 0.17 / 0.62 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.20 / 0.17 / 0.62 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.20 / 0.17 / 0.62 |
| L0H1 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.05 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.00 / 0.94 ± 0.03<br>0.00 / 1.00 / 0.00 | 0.96 ± 0.01 / 0.02 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.83 ± 0.07 / 0.16 ± 0.07<br>1.00 / 0.00 / 0.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.18 ± 0.04 / 0.01 ± 0.00<br>0.02 / 0.00 / 0.98 | 0.14 ± 0.03 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.14 ± 0.04 / 0.00 ± 0.00<br>0.03 / 0.00 / 0.97 | 0.05 ± 0.02 / 0.10 ± 0.03<br>0.00 / 0.00 / 1.00 | 0.13 ± 0.03 / 0.03 ± 0.01<br>0.02 / 0.00 / 0.98 | 0.13 ± 0.04 / 0.02 ± 0.00<br>0.05 / 0.00 / 0.95 | 0.13 ± 0.04 / 0.05 ± 0.01<br>0.03 / 0.00 / 0.97 | 0.04 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.84 ± 0.13 / 0.16 ± 0.13<br>0.98 / 0.02 / 0.00 | 0.00 ± 0.00 / 0.02 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 17 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 8 | 0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 8 | 0.04 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 2 | 8 | 0.08 ± 0.07 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 4 | 0.51 ± 0.13 | carries | 0.08 / 0.05 / 0.88 |
| swapped word patched after Layer 1 | 4 | 0.51 ± 0.15 | carries | 0.08 / 0.03 / 0.89 |
| swapped word patched after Layer 2 | 4 | 0.26 ± 0.12 | partial | 0.77 / 0.00 / 0.23 |

**(b) Attention from the shared verb** (position 8, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `kicks` / `zany` (swapped word) | 5 `dog` | 6 `which` | 7 `pauses` | 8 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.18 ± 0.01<br>0.19 ± 0.01 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.06 ± 0.01<br>0.07 ± 0.01 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.14 ± 0.00<br>0.09 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.08 ± 0.01<br>0.09 ± 0.01 | 0.15 ± 0.00<br>0.16 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.16 ± 0.00<br>0.17 ± 0.00 | 0.07 ± 0.00<br>0.08 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.07 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.13 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.01 ± 0.00<br>0.02 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.03 ± 0.00<br>0.04 ± 0.00 | 0.08 ± 0.01<br>0.12 ± 0.01 | 0.10 ± 0.01<br>0.03 ± 0.00 | 0.09 ± 0.01<br>0.07 ± 0.00 | 0.24 ± 0.01<br>0.18 ± 0.01 | 0.27 ± 0.01<br>0.31 ± 0.01 | 0.18 ± 0.01<br>0.22 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.03 ± 0.01 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.97 ± 0.01<br>0.95 ± 0.02 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.90 ± 0.07<br>0.03 ± 0.01 | 0.06 ± 0.04<br>0.96 ± 0.02 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.03<br>0.01 ± 0.00 | 1.00 / 0.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.13<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.96 ± 0.13<br>0.00 ± 0.00 | 0.00 / 0.98 / 0.02<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C2-trained, det, adj_into_verb (adjective sentence copied into verb sentence)](attention_C2-trained_det_adj_into_verb_offset0.png)

### C3-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who lifts dog which zany tiger touches watches jaguar who waits <sep> zany tiger touches which dog lifts who iguana waits who jaguar watches`
- counterfactual: `<bos> iguana who lifts dog which kicks tiger touches jaguar who waits <sep> tiger kicks which dog lifts who iguana waits who jaguar touches`

The swapped word is at position 6 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 8 (`touches`). The M2 reading position is 15 in the original and 13 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.03 / 0.03 / 0.94 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 |
| L0H1 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.01 ± 0.00 / 0.91 ± 0.04<br>0.00 / 1.00 / 0.00 | 0.94 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.08 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.91 ± 0.04<br>0.00 / 1.00 / 0.00 | 0.55 ± 0.09 / 0.41 ± 0.10<br>0.75 / 0.25 / 0.00 | 0.50 ± 0.10 / 0.46 ± 0.10<br>0.53 / 0.47 / 0.00 | 0.01 ± 0.00 / 0.91 ± 0.04<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.17 ± 0.05 / 0.15 ± 0.04<br>0.09 / 0.03 / 0.88 | 0.14 ± 0.04 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.22 ± 0.04 / 0.00 ± 0.00<br>0.14 / 0.00 / 0.86 | 0.22 ± 0.04 / 0.00 ± 0.00<br>0.09 / 0.00 / 0.91 | 0.20 ± 0.06 / 0.00 ± 0.00<br>0.09 / 0.00 / 0.91 | 0.16 ± 0.04 / 0.14 ± 0.04<br>0.02 / 0.00 / 0.98 | 0.16 ± 0.04 / 0.16 ± 0.04<br>0.02 / 0.03 / 0.95 | 0.15 ± 0.04 / 0.16 ± 0.04<br>0.05 / 0.02 / 0.94 |
| L3H1 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.15 ± 0.10 / 0.85 ± 0.10<br>0.02 / 0.98 / 0.00 | 0.08 ± 0.08 / 0.92 ± 0.08<br>0.02 / 0.98 / 0.00 | 0.07 ± 0.08 / 0.93 ± 0.08<br>0.02 / 0.98 / 0.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 15 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 8 | 0.55 ± 0.14 | carries | 0.00 / 0.08 / 0.92 |
| shared verb patched after Layer 1 | 8 | 0.55 ± 0.14 | carries | 0.00 / 0.08 / 0.92 |
| shared verb patched after Layer 2 | 8 | 0.27 ± 0.11 | partial | 0.88 / 0.02 / 0.11 |
| swapped word patched after Layer 0 | 6 | 0.20 ± 0.10 | none | 0.98 / 0.02 / 0.00 |
| swapped word patched after Layer 1 | 6 | 0.14 ± 0.07 | none | 0.98 / 0.02 / 0.00 |
| swapped word patched after Layer 2 | 6 | 0.03 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**(b) Attention from the shared verb** (position 8, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `lifts` | 4 `dog` | 5 `which` | 6 `zany` / `kicks` (swapped word) | 7 `tiger` | 8 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.18 ± 0.01<br>0.17 ± 0.01 | 0.06 ± 0.01<br>0.06 ± 0.01 | 0.13 ± 0.00<br>0.12 ± 0.00 | 0.15 ± 0.01<br>0.14 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.13 ± 0.00<br>0.12 ± 0.00 | 0.09 ± 0.00<br>0.14 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.01 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.17 ± 0.00<br>0.16 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.07 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.03 ± 0.00<br>0.02 ± 0.00 | 0.09 ± 0.00<br>0.07 ± 0.00 | 0.11 ± 0.01<br>0.09 ± 0.01 | 0.10 ± 0.00<br>0.09 ± 0.00 | 0.27 ± 0.01<br>0.24 ± 0.01 | 0.06 ± 0.00<br>0.15 ± 0.01 | 0.13 ± 0.01<br>0.15 ± 0.01 | 0.20 ± 0.01<br>0.18 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.01<br>0.00 ± 0.00 | 0.02 ± 0.00<br>0.00 ± 0.00 | 0.65 ± 0.06<br>0.02 ± 0.01 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.28 ± 0.05<br>0.96 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.87 ± 0.07 | 0.00 ± 0.00<br>0.05 ± 0.03 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.02<br>0.01 ± 0.00 | 0.96 ± 0.02<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.04 ± 0.04 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.99 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |

![attention, C3-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C3-trained_bare_verb_into_adj_offset0.png)

### C3-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who lifts dog which kicks tiger touches jaguar who waits <sep> tiger kicks which dog lifts who iguana waits who jaguar touches`
- counterfactual: `<bos> iguana who lifts dog which zany tiger touches watches jaguar who waits <sep> zany tiger touches which dog lifts who iguana waits who jaguar watches`

The swapped word is at position 6 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 8 (`touches`). The M2 reading position is 13 in the original and 15 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.03 / 0.03 / 0.94 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.03 / 0.97 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.03 / 0.03 / 0.94 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.03 / 0.03 / 0.94 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.03 / 0.03 / 0.94 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.03 / 0.03 / 0.94 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.03 / 0.03 / 0.94 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.03 / 0.03 / 0.94 |
| L0H1 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.94 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.00 / 0.91 ± 0.04<br>0.00 / 1.00 / 0.00 | 0.56 ± 0.10 / 0.40 ± 0.11<br>0.75 / 0.25 / 0.00 | 0.50 ± 0.11 / 0.46 ± 0.12<br>0.53 / 0.47 / 0.00 | 0.94 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.12 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.13 ± 0.04 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.94 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.14 ± 0.04 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.17 ± 0.05 / 0.15 ± 0.04<br>0.09 / 0.03 / 0.88 | 0.13 ± 0.03 / 0.04 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.14 ± 0.04 / 0.05 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.11 ± 0.03 / 0.20 ± 0.05<br>0.00 / 0.02 / 0.98 | 0.38 ± 0.05 / 0.00 ± 0.00<br>0.48 / 0.00 / 0.52 | 0.37 ± 0.05 / 0.00 ± 0.00<br>0.31 / 0.00 / 0.69 | 0.21 ± 0.05 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.61 ± 0.17 / 0.39 ± 0.17<br>0.75 / 0.25 / 0.00 | 0.41 ± 0.18 / 0.59 ± 0.18<br>0.27 / 0.73 / 0.00 | 0.05 ± 0.06 / 0.95 ± 0.06<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 13 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 8 | 0.41 ± 0.18 | partial | 0.66 / 0.33 / 0.02 |
| shared verb patched after Layer 1 | 8 | 0.62 ± 0.19 | carries | 0.23 / 0.77 / 0.00 |
| shared verb patched after Layer 2 | 8 | 0.77 ± 0.06 | carries | 0.02 / 0.98 / 0.00 |
| swapped word patched after Layer 0 | 6 | 0.46 ± 0.17 | partial | 0.03 / 0.02 / 0.95 |
| swapped word patched after Layer 1 | 6 | 0.46 ± 0.18 | partial | 0.03 / 0.02 / 0.95 |
| swapped word patched after Layer 2 | 6 | 0.32 ± 0.16 | partial | 0.31 / 0.02 / 0.67 |

**(b) Attention from the shared verb** (position 8, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `lifts` | 4 `dog` | 5 `which` | 6 `kicks` / `zany` (swapped word) | 7 `tiger` | 8 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.17 ± 0.01<br>0.18 ± 0.01 | 0.06 ± 0.01<br>0.06 ± 0.01 | 0.12 ± 0.00<br>0.13 ± 0.00 | 0.14 ± 0.00<br>0.15 ± 0.01 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.12 ± 0.00<br>0.13 ± 0.00 | 0.14 ± 0.00<br>0.09 ± 0.00 | 0.06 ± 0.01<br>0.06 ± 0.00 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.16 ± 0.00<br>0.17 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.07 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.02 ± 0.00<br>0.03 ± 0.00 | 0.07 ± 0.00<br>0.09 ± 0.00 | 0.09 ± 0.01<br>0.11 ± 0.01 | 0.09 ± 0.00<br>0.10 ± 0.00 | 0.24 ± 0.01<br>0.27 ± 0.01 | 0.15 ± 0.01<br>0.06 ± 0.00 | 0.15 ± 0.01<br>0.13 ± 0.01 | 0.18 ± 0.01<br>0.20 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.04 ± 0.01 | 0.00 ± 0.00<br>0.02 ± 0.00 | 0.02 ± 0.01<br>0.65 ± 0.06 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.96 ± 0.01<br>0.28 ± 0.05 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.87 ± 0.07<br>0.00 ± 0.00 | 0.05 ± 0.03<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.03 ± 0.02 | 0.00 ± 0.00<br>0.96 ± 0.02 | 0.04 ± 0.04<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.01<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C3-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C3-trained_bare_adj_into_verb_offset0.png)

### C3-trained, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who lifts the dog which zany tiger touches watches the jaguar who waits <sep> this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`
- counterfactual: `<bos> this iguana who lifts the dog which kicks tiger touches the jaguar who waits <sep> this the tiger kicks which dog lifts who iguana the waits who jaguar touches`

The swapped word is at position 8 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 10 (`touches`). The M2 reading position is 20 in the original and 18 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.28 / 0.72 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.28 / 0.72 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.28 / 0.72 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.28 / 0.72 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.28 / 0.72 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.28 / 0.72 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.28 / 0.72 |
| L0H1 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.01 ± 0.01 / 0.92 ± 0.05<br>0.00 / 1.00 / 0.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.09 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.01 / 0.92 ± 0.05<br>0.00 / 1.00 / 0.00 | 0.80 ± 0.08 / 0.18 ± 0.08<br>1.00 / 0.00 / 0.00 | 0.75 ± 0.10 / 0.23 ± 0.10<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.01 / 0.92 ± 0.05<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.04 ± 0.02 / 0.15 ± 0.05<br>0.00 / 0.00 / 1.00 | 0.17 ± 0.06 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.16 ± 0.05 / 0.11 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.18 ± 0.06 / 0.13 ± 0.04<br>0.02 / 0.00 / 0.98 | 0.16 ± 0.05 / 0.13 ± 0.04<br>0.02 / 0.00 / 0.98 |
| L3H1 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.57 ± 0.20 / 0.43 ± 0.20<br>0.64 / 0.36 / 0.00 | 0.39 ± 0.19 / 0.61 ± 0.19<br>0.23 / 0.77 / 0.00 | 0.36 ± 0.18 / 0.64 ± 0.18<br>0.17 / 0.83 / 0.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 20 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 10 | 0.54 ± 0.13 | carries | 0.00 / 0.06 / 0.94 |
| shared verb patched after Layer 1 | 10 | 0.54 ± 0.13 | carries | 0.00 / 0.06 / 0.94 |
| shared verb patched after Layer 2 | 10 | 0.31 ± 0.11 | partial | 0.77 / 0.02 / 0.22 |
| swapped word patched after Layer 0 | 8 | 0.66 ± 0.18 | carries | 0.19 / 0.80 / 0.02 |
| swapped word patched after Layer 1 | 8 | 0.49 ± 0.19 | partial | 0.53 / 0.47 / 0.00 |
| swapped word patched after Layer 2 | 8 | 0.20 ± 0.14 | partial | 0.95 / 0.05 / 0.00 |

**(b) Attention from the shared verb** (position 10, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `lifts` | 5 `the` | 6 `dog` | 7 `which` | 8 `zany` / `kicks` (swapped word) | 9 `tiger` | 10 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.15 ± 0.01<br>0.15 ± 0.01 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.13 ± 0.00<br>0.12 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.08 ± 0.00<br>0.12 ± 0.00 | 0.06 ± 0.00<br>0.05 ± 0.00 | 0.13 ± 0.01<br>0.13 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.05 / 0.00 / 0.95 |
| L0H1 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.07 ± 0.00<br>0.06 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.09 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.07 ± 0.00<br>0.06 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.09 ± 0.00 | 0.06 ± 0.00<br>0.09 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.03 ± 0.00<br>0.02 ± 0.00 | 0.10 ± 0.01<br>0.08 ± 0.01 | 0.11 ± 0.01<br>0.09 ± 0.01 | 0.04 ± 0.00<br>0.03 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.28 ± 0.01<br>0.25 ± 0.01 | 0.04 ± 0.00<br>0.13 ± 0.01 | 0.10 ± 0.01<br>0.11 ± 0.01 | 0.20 ± 0.01<br>0.18 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.05 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.59 ± 0.07<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.34 ± 0.07<br>0.98 ± 0.01 | 0.00 / 0.05 / 0.95<br>0.00 / 1.00 / 0.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.86 ± 0.08 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.07 ± 0.05 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.01 | 0.98 ± 0.01<br>0.01 ± 0.01 | 0.01 ± 0.00<br>0.03 ± 0.02 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |

![attention, C3-trained, det, verb_into_adj (verb sentence copied into adjective sentence)](attention_C3-trained_det_verb_into_adj_offset0.png)

### C3-trained, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who lifts the dog which kicks tiger touches the jaguar who waits <sep> this the tiger kicks which dog lifts who iguana the waits who jaguar touches`
- counterfactual: `<bos> this iguana who lifts the dog which zany tiger touches watches the jaguar who waits <sep> this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`

The swapped word is at position 8 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 10 (`touches`). The M2 reading position is 18 in the original and 20 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.28 / 0.72 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.09 / 0.91 |
| L0H1 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.05 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.01 / 0.92 ± 0.05<br>0.00 / 1.00 / 0.00 | 0.81 ± 0.08 / 0.18 ± 0.08<br>1.00 / 0.00 / 0.00 | 0.76 ± 0.10 / 0.22 ± 0.10<br>1.00 / 0.00 / 0.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.10 ± 0.04 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.11 ± 0.04 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.17 ± 0.06 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.02 / 0.15 ± 0.05<br>0.00 / 0.00 / 1.00 | 0.15 ± 0.05 / 0.04 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.17 ± 0.05 / 0.05 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.15 ± 0.05 / 0.15 ± 0.05<br>0.00 / 0.02 / 0.98 | 0.11 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.93 ± 0.07 / 0.07 ± 0.07<br>1.00 / 0.00 / 0.00 | 0.85 ± 0.13 / 0.15 ± 0.13<br>0.97 / 0.03 / 0.00 | 0.29 ± 0.17 / 0.71 ± 0.17<br>0.11 / 0.89 / 0.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 18 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 10 | 0.06 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 10 | 0.13 ± 0.11 | none | 0.98 / 0.02 / 0.00 |
| shared verb patched after Layer 2 | 10 | 0.52 ± 0.16 | carries | 0.45 / 0.55 / 0.00 |
| swapped word patched after Layer 0 | 8 | 0.46 ± 0.16 | partial | 0.05 / 0.02 / 0.94 |
| swapped word patched after Layer 1 | 8 | 0.47 ± 0.16 | partial | 0.06 / 0.02 / 0.92 |
| swapped word patched after Layer 2 | 8 | 0.33 ± 0.14 | partial | 0.44 / 0.02 / 0.55 |

**(b) Attention from the shared verb** (position 10, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `lifts` | 5 `the` | 6 `dog` | 7 `which` | 8 `kicks` / `zany` (swapped word) | 9 `tiger` | 10 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.15 ± 0.01<br>0.15 ± 0.01 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.12 ± 0.00<br>0.13 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.12 ± 0.00<br>0.08 ± 0.00 | 0.05 ± 0.00<br>0.06 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.01 | 0.05 / 0.00 / 0.95<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.06 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.09 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.06 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.09 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.06 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.02 ± 0.00<br>0.03 ± 0.00 | 0.08 ± 0.01<br>0.10 ± 0.01 | 0.09 ± 0.01<br>0.11 ± 0.01 | 0.03 ± 0.00<br>0.04 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.25 ± 0.01<br>0.28 ± 0.01 | 0.13 ± 0.01<br>0.04 ± 0.00 | 0.11 ± 0.01<br>0.10 ± 0.01 | 0.18 ± 0.01<br>0.20 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.05 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.59 ± 0.07 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.98 ± 0.01<br>0.34 ± 0.07 | 0.00 / 1.00 / 0.00<br>0.00 / 0.05 / 0.95 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.86 ± 0.08<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.07 ± 0.05<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.01 ± 0.00 | 0.01 ± 0.01<br>0.98 ± 0.01 | 0.03 ± 0.02<br>0.01 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.01<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.01<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C3-trained, det, adj_into_verb (adjective sentence copied into verb sentence)](attention_C3-trained_det_adj_into_verb_offset0.png)

## Checks, every grid

The weights from a query over the positions 0 to the query add up to 1, and so do the groups of positions. M2 of an intervened run is the cell of the saved residual grid at the same position and site.

| Grid | Largest distance from 1 of the weights over positions 0 to the query | The same over the groups | Largest difference of M2 from the saved residual grid |
|---|---|---|---|
| C1_bare_verb_into_adj_offset0 | 1.6e-07 | 1.6e-07 | 2.9e-08 |
| C1_bare_verb_into_adj_offset50 | not reported | not reported | not reported |
| C1_bare_verb_into_adj_offset99 | not reported | not reported | not reported |
| C1_bare_adj_into_verb_offset0 | 1.9e-07 | 1.9e-07 | 2.9e-08 |
| C1_bare_adj_into_verb_offset50 | not reported | not reported | not reported |
| C1_bare_adj_into_verb_offset99 | not reported | not reported | not reported |
| C1_det_verb_into_adj_offset0 | 2.0e-07 | 2.1e-07 | 3.0e-08 |
| C1_det_verb_into_adj_offset50 | 1.9e-07 | 1.9e-07 | 2.9e-08 |
| C1_det_verb_into_adj_offset99 | 2.1e-07 | 2.1e-07 | 3.0e-08 |
| C1_det_adj_into_verb_offset0 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C1_det_adj_into_verb_offset50 | 1.9e-07 | 2.0e-07 | 3.0e-08 |
| C1_det_adj_into_verb_offset99 | 2.1e-07 | 2.1e-07 | 3.0e-08 |
| C2_bare_verb_into_adj_offset0 | 2.6e-07 | 2.6e-07 | 3.0e-08 |
| C2_bare_verb_into_adj_offset50 | 2.2e-07 | 2.2e-07 | 3.0e-08 |
| C2_bare_verb_into_adj_offset99 | 2.3e-07 | 2.3e-07 | 3.0e-08 |
| C2_bare_adj_into_verb_offset0 | 2.3e-07 | 2.3e-07 | 2.9e-08 |
| C2_bare_adj_into_verb_offset50 | 2.0e-07 | 2.0e-07 | 2.9e-08 |
| C2_bare_adj_into_verb_offset99 | 2.1e-07 | 2.1e-07 | 3.0e-08 |
| C2_det_verb_into_adj_offset0 | not reported | not reported | not reported |
| C2_det_verb_into_adj_offset50 | not reported | not reported | not reported |
| C2_det_verb_into_adj_offset99 | not reported | not reported | not reported |
| C2_det_adj_into_verb_offset0 | not reported | not reported | not reported |
| C2_det_adj_into_verb_offset50 | not reported | not reported | not reported |
| C2_det_adj_into_verb_offset99 | not reported | not reported | not reported |
| C3_bare_verb_into_adj_offset0 | 1.8e-07 | 1.8e-07 | 2.9e-08 |
| C3_bare_verb_into_adj_offset50 | 2.3e-07 | 2.3e-07 | 3.0e-08 |
| C3_bare_verb_into_adj_offset99 | 2.1e-07 | 2.1e-07 | 3.0e-08 |
| C3_bare_adj_into_verb_offset0 | 1.8e-07 | 1.8e-07 | 3.0e-08 |
| C3_bare_adj_into_verb_offset50 | 1.9e-07 | 1.9e-07 | 3.0e-08 |
| C3_bare_adj_into_verb_offset99 | 1.9e-07 | 2.1e-07 | 2.9e-08 |
| C3_det_verb_into_adj_offset0 | not reported | not reported | not reported |
| C3_det_verb_into_adj_offset50 | not reported | not reported | not reported |
| C3_det_verb_into_adj_offset99 | not reported | not reported | not reported |
| C3_det_adj_into_verb_offset0 | not reported | not reported | not reported |
| C3_det_adj_into_verb_offset50 | not reported | not reported | not reported |
| C3_det_adj_into_verb_offset99 | not reported | not reported | not reported |
| C4_bare_verb_into_adj_offset0 | 1.7e-07 | 1.9e-07 | 3.0e-08 |
| C4_bare_verb_into_adj_offset50 | 1.8e-07 | 1.9e-07 | 3.0e-08 |
| C4_bare_verb_into_adj_offset99 | 1.9e-07 | 2.1e-07 | 3.0e-08 |
| C4_bare_adj_into_verb_offset0 | 1.7e-07 | 1.9e-07 | 3.0e-08 |
| C4_bare_adj_into_verb_offset50 | 1.8e-07 | 1.9e-07 | 2.9e-08 |
| C4_bare_adj_into_verb_offset99 | 1.9e-07 | 2.0e-07 | 3.0e-08 |
| C4_det_verb_into_adj_offset0 | 1.9e-07 | 2.1e-07 | 3.0e-08 |
| C4_det_verb_into_adj_offset50 | 2.2e-07 | 2.5e-07 | 3.0e-08 |
| C4_det_verb_into_adj_offset99 | 2.0e-07 | 2.0e-07 | 2.9e-08 |
| C4_det_adj_into_verb_offset0 | 1.8e-07 | 2.2e-07 | 3.0e-08 |
| C4_det_adj_into_verb_offset50 | 1.9e-07 | 2.1e-07 | 2.9e-08 |
| C4_det_adj_into_verb_offset99 | 1.8e-07 | 1.9e-07 | 3.0e-08 |
| C5_bare_verb_into_adj_offset0 | 1.8e-07 | 1.9e-07 | 3.0e-08 |
| C5_bare_verb_into_adj_offset50 | 1.9e-07 | 1.9e-07 | 3.0e-08 |
| C5_bare_verb_into_adj_offset99 | 1.8e-07 | 1.9e-07 | 3.0e-08 |
| C5_bare_adj_into_verb_offset0 | 1.7e-07 | 1.7e-07 | 5.3e-08 |
| C5_bare_adj_into_verb_offset50 | 1.8e-07 | 1.7e-07 | 5.6e-08 |
| C5_bare_adj_into_verb_offset99 | 1.8e-07 | 1.7e-07 | 5.2e-08 |
| C5_det_verb_into_adj_offset0 | 2.0e-07 | 2.5e-07 | 2.9e-08 |
| C5_det_verb_into_adj_offset50 | 1.8e-07 | 2.0e-07 | 3.0e-08 |
| C5_det_verb_into_adj_offset99 | 2.2e-07 | 2.3e-07 | 3.0e-08 |
| C5_det_adj_into_verb_offset0 | 2.0e-07 | 2.0e-07 | 5.9e-08 |
| C5_det_adj_into_verb_offset50 | 1.8e-07 | 2.0e-07 | 5.8e-08 |
| C5_det_adj_into_verb_offset99 | 2.0e-07 | 2.1e-07 | 5.9e-08 |
| C1-trained_bare_verb_into_adj_offset0 | 2.2e-07 | 2.4e-07 | 3.0e-08 |
| C1-trained_bare_verb_into_adj_offset50 | 2.2e-07 | 2.2e-07 | 3.0e-08 |
| C1-trained_bare_verb_into_adj_offset99 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C1-trained_bare_adj_into_verb_offset0 | 2.0e-07 | 2.1e-07 | 3.0e-08 |
| C1-trained_bare_adj_into_verb_offset50 | 2.2e-07 | 2.2e-07 | 3.0e-08 |
| C1-trained_bare_adj_into_verb_offset99 | 2.2e-07 | 2.2e-07 | 2.9e-08 |
| C1-trained_det_verb_into_adj_offset0 | 2.6e-07 | 2.6e-07 | 2.9e-08 |
| C1-trained_det_verb_into_adj_offset50 | 2.7e-07 | 2.8e-07 | 3.0e-08 |
| C1-trained_det_verb_into_adj_offset99 | 2.6e-07 | 2.6e-07 | 3.0e-08 |
| C1-trained_det_adj_into_verb_offset0 | 2.7e-07 | 2.5e-07 | 2.9e-08 |
| C1-trained_det_adj_into_verb_offset50 | 2.3e-07 | 2.1e-07 | 3.0e-08 |
| C1-trained_det_adj_into_verb_offset99 | 2.6e-07 | 2.6e-07 | 3.0e-08 |
| C2-trained_bare_verb_into_adj_offset0 | 2.3e-07 | 2.3e-07 | 3.0e-08 |
| C2-trained_bare_verb_into_adj_offset50 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C2-trained_bare_verb_into_adj_offset99 | 2.2e-07 | 2.2e-07 | 3.0e-08 |
| C2-trained_bare_adj_into_verb_offset0 | 2.2e-07 | 2.2e-07 | 3.0e-08 |
| C2-trained_bare_adj_into_verb_offset50 | 2.1e-07 | 2.1e-07 | 3.0e-08 |
| C2-trained_bare_adj_into_verb_offset99 | 2.3e-07 | 2.3e-07 | 3.0e-08 |
| C2-trained_det_verb_into_adj_offset0 | 2.5e-07 | 2.5e-07 | 2.9e-08 |
| C2-trained_det_verb_into_adj_offset50 | 3.1e-07 | 3.1e-07 | 3.0e-08 |
| C2-trained_det_verb_into_adj_offset99 | 2.5e-07 | 2.5e-07 | 3.0e-08 |
| C2-trained_det_adj_into_verb_offset0 | 2.2e-07 | 2.2e-07 | 3.0e-08 |
| C2-trained_det_adj_into_verb_offset50 | 2.4e-07 | 2.4e-07 | 3.0e-08 |
| C2-trained_det_adj_into_verb_offset99 | 2.5e-07 | 2.5e-07 | 3.0e-08 |
| C3-trained_bare_verb_into_adj_offset0 | 2.5e-07 | 2.4e-07 | 2.9e-08 |
| C3-trained_bare_verb_into_adj_offset50 | 2.2e-07 | 2.4e-07 | 3.0e-08 |
| C3-trained_bare_verb_into_adj_offset99 | 2.6e-07 | 2.8e-07 | 3.0e-08 |
| C3-trained_bare_adj_into_verb_offset0 | 2.1e-07 | 2.4e-07 | 3.0e-08 |
| C3-trained_bare_adj_into_verb_offset50 | 2.3e-07 | 2.4e-07 | 3.0e-08 |
| C3-trained_bare_adj_into_verb_offset99 | 2.3e-07 | 2.5e-07 | 3.0e-08 |
| C3-trained_det_verb_into_adj_offset0 | 2.5e-07 | 2.6e-07 | 3.0e-08 |
| C3-trained_det_verb_into_adj_offset50 | 2.4e-07 | 2.5e-07 | 2.9e-08 |
| C3-trained_det_verb_into_adj_offset99 | 2.3e-07 | 2.3e-07 | 3.0e-08 |
| C3-trained_det_adj_into_verb_offset0 | 2.6e-07 | 2.6e-07 | 2.9e-08 |
| C3-trained_det_adj_into_verb_offset50 | 2.1e-07 | 2.3e-07 | 2.9e-08 |
| C3-trained_det_adj_into_verb_offset99 | 2.3e-07 | 2.2e-07 | 3.0e-08 |
