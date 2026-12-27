# Experiment 5, seed 45: attention from the M2 reading position and from the shared verb

Written by `run_attention.py` from `attention.json`. The M2 reading position is the head-final position that holds the relative clause's noun, where M2 (`logit(swapped verb) − logit(shared verb)`, normalized) is read. An intervened run is the original with the counterfactual's residual stream written at one head-initial position after one layer, as in a cell of the residual grid. Statistics are over the kept pairs (both sentences translated); a grid with fewer than 16 kept pairs is not reported. Offset 0 only; the other offsets are in `attention.json`.

## Grids at offset 0

### C1, bare, verb_into_adj (verb sentence copied into adjective sentence)

5 of 64 pairs translated: fewer than 16, not reported.

### C1, bare, adj_into_verb (adjective sentence copied into verb sentence)

5 of 64 pairs translated: fewer than 16, not reported.

### C1, det, verb_into_adj (verb sentence copied into adjective sentence)

9 of 64 pairs translated: fewer than 16, not reported.

### C1, det, adj_into_verb (adjective sentence copied into verb sentence)

9 of 64 pairs translated: fewer than 16, not reported.

### C2, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who zany dog which pauses touches waits <sep> pauses which zany dog touches who iguana waits`
- counterfactual: `<bos> iguana who kicks dog which pauses touches tiger <sep> pauses which dog kicks who iguana tiger touches`

The swapped word is at position 3 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 7 (`touches`). The M2 reading position is 13 in the original and 12 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.02 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.05 ± 0.01 / 0.54 ± 0.07<br>0.00 / 1.00 / 0.00 | 0.88 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.10 ± 0.02 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.02 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.54 ± 0.07<br>0.00 / 1.00 / 0.00 | 0.70 ± 0.06 / 0.17 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.69 ± 0.06 / 0.18 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.05 ± 0.01 / 0.54 ± 0.07<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.03 ± 0.02 / 0.78 ± 0.11<br>0.00 / 1.00 / 0.00 | 0.02 ± 0.02 / 0.78 ± 0.12<br>0.00 / 1.00 / 0.00 | 0.02 ± 0.02 / 0.63 ± 0.15<br>0.00 / 1.00 / 0.00 | 0.77 ± 0.10 / 0.23 ± 0.10<br>1.00 / 0.00 / 0.00 | 0.78 ± 0.10 / 0.22 ± 0.10<br>1.00 / 0.00 / 0.00 | 0.78 ± 0.11 / 0.22 ± 0.11<br>1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 13 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 7 | 0.10 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 7 | 0.09 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 2 | 7 | 0.07 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 3 | 0.79 ± 0.10 | carries | 0.02 / 0.98 / 0.00 |
| swapped word patched after Layer 1 | 3 | 0.79 ± 0.10 | carries | 0.02 / 0.98 / 0.00 |
| swapped word patched after Layer 2 | 3 | 0.57 ± 0.14 | carries | 0.38 / 0.62 / 0.00 |

**(b) Attention from the shared verb** (position 7, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `zany` / `kicks` (swapped word) | 4 `dog` | 5 `which` | 6 `pauses` | 7 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.23 ± 0.01<br>0.22 ± 0.01 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.13 ± 0.00<br>0.12 ± 0.00 | 0.08 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.18 ± 0.00<br>0.18 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.08 ± 0.00<br>0.11 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.14 ± 0.00<br>0.13 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.91 ± 0.05<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.06 ± 0.05<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.05 ± 0.00<br>0.04 ± 0.00 | 0.01 ± 0.00<br>0.05 ± 0.00 | 0.02 ± 0.00<br>0.03 ± 0.00 | 0.28 ± 0.02<br>0.32 ± 0.02 | 0.50 ± 0.03<br>0.34 ± 0.02 | 0.13 ± 0.02<br>0.21 ± 0.03 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 1.00 ± 0.00<br>0.97 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>0.98 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>1.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.15 ± 0.23 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.85 ± 0.23 | 0.00 / 0.00 / 1.00<br>0.08 / 0.92 / 0.00 |

![attention, C2, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C2_bare_verb_into_adj_offset0.png)

### C2, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who kicks dog which pauses touches tiger <sep> pauses which dog kicks who iguana tiger touches`
- counterfactual: `<bos> iguana who zany dog which pauses touches waits <sep> pauses which zany dog touches who iguana waits`

The swapped word is at position 3 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 7 (`touches`). The M2 reading position is 12 in the original and 13 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.11 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.88 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.05 ± 0.01 / 0.54 ± 0.07<br>0.00 / 1.00 / 0.00 | 0.85 ± 0.02 / 0.03 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.74 ± 0.05 / 0.15 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.88 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.09 ± 0.02 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.10 ± 0.02 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.88 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.94 ± 0.03 / 0.06 ± 0.03<br>1.00 / 0.00 / 0.00 | 0.78 ± 0.10 / 0.22 ± 0.10<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.06 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.07 ± 0.05<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.06 ± 0.05<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 12 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 7 | 0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 7 | 0.07 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 2 | 7 | 0.14 ± 0.09 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 3 | 0.51 ± 0.14 | carries | 0.02 / 0.05 / 0.94 |
| swapped word patched after Layer 1 | 3 | 0.51 ± 0.14 | carries | 0.02 / 0.05 / 0.94 |
| swapped word patched after Layer 2 | 3 | 0.39 ± 0.13 | partial | 0.42 / 0.09 / 0.48 |

**(b) Attention from the shared verb** (position 7, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `kicks` / `zany` (swapped word) | 4 `dog` | 5 `which` | 6 `pauses` | 7 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.22 ± 0.01<br>0.23 ± 0.01 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.12 ± 0.00<br>0.13 ± 0.00 | 0.11 ± 0.00<br>0.08 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.18 ± 0.00<br>0.18 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.11 ± 0.00<br>0.08 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.13 ± 0.00<br>0.14 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.91 ± 0.05 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.06 ± 0.05 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.00<br>0.05 ± 0.00 | 0.05 ± 0.00<br>0.01 ± 0.00 | 0.03 ± 0.00<br>0.02 ± 0.00 | 0.32 ± 0.02<br>0.28 ± 0.02 | 0.34 ± 0.02<br>0.50 ± 0.03 | 0.21 ± 0.03<br>0.13 ± 0.02 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.97 ± 0.01<br>1.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.98 ± 0.01<br>0.99 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.15 ± 0.23<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.85 ± 0.23<br>0.00 ± 0.00 | 0.08 / 0.92 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C2, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C2_bare_adj_into_verb_offset0.png)

### C2, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who zany dog which pauses touches waits <sep> this pauses which zany dog touches who iguana waits`
- counterfactual: `<bos> this iguana who kicks dog which pauses touches this tiger <sep> this pauses which dog kicks who iguana this tiger touches`

The swapped word is at position 4 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 8 (`touches`). The M2 reading position is 15 in the original and 15 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.02 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.03 ± 0.01 / 0.62 ± 0.07<br>0.00 / 1.00 / 0.00 | 0.93 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.09 ± 0.02 / 0.05 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.02 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.62 ± 0.07<br>0.00 / 1.00 / 0.00 | 0.78 ± 0.06 / 0.15 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.77 ± 0.06 / 0.15 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.03 ± 0.01 / 0.62 ± 0.07<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.95 ± 0.03<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.96 ± 0.03<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.91 ± 0.06<br>0.00 / 1.00 / 0.00 | 0.68 ± 0.12 / 0.32 ± 0.12<br>0.92 / 0.08 / 0.00 | 0.69 ± 0.12 / 0.31 ± 0.12<br>0.92 / 0.08 / 0.00 | 0.69 ± 0.13 / 0.31 ± 0.13<br>0.89 / 0.11 / 0.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 15 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 8 | 0.06 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 8 | 0.05 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 2 | 8 | 0.03 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 4 | 0.74 ± 0.12 | carries | 0.03 / 0.97 / 0.00 |
| swapped word patched after Layer 1 | 4 | 0.74 ± 0.12 | carries | 0.03 / 0.97 / 0.00 |
| swapped word patched after Layer 2 | 4 | 0.47 ± 0.15 | partial | 0.59 / 0.41 / 0.00 |

**(b) Attention from the shared verb** (position 8, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `zany` / `kicks` (swapped word) | 5 `dog` | 6 `which` | 7 `pauses` | 8 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.21 ± 0.01<br>0.20 ± 0.01 | 0.08 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.07 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.16 ± 0.00<br>0.16 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.07 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.95 ± 0.02<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.99 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.04 ± 0.00<br>0.04 ± 0.00 | 0.01 ± 0.00<br>0.05 ± 0.00 | 0.02 ± 0.00<br>0.03 ± 0.00 | 0.27 ± 0.02<br>0.29 ± 0.01 | 0.52 ± 0.03<br>0.37 ± 0.03 | 0.13 ± 0.02<br>0.20 ± 0.03 | 0.00 / 0.00 / 1.00<br>0.00 / 0.02 / 0.98 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 1.00 ± 0.00<br>0.97 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>0.99 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.99 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.01 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.47 ± 0.33 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.53 ± 0.33 | 0.00 / 0.00 / 1.00<br>0.50 / 0.50 / 0.00 |

![attention, C2, det, verb_into_adj (verb sentence copied into adjective sentence)](attention_C2_det_verb_into_adj_offset0.png)

### C2, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who kicks dog which pauses touches this tiger <sep> this pauses which dog kicks who iguana this tiger touches`
- counterfactual: `<bos> this iguana who zany dog which pauses touches waits <sep> this pauses which zany dog touches who iguana waits`

The swapped word is at position 4 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 8 (`touches`). The M2 reading position is 15 in the original and 15 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.12 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.93 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.03 ± 0.01 / 0.62 ± 0.07<br>0.00 / 1.00 / 0.00 | 0.91 ± 0.02 / 0.02 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.80 ± 0.05 / 0.14 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.93 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.06 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.93 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.88 ± 0.06 / 0.12 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.66 ± 0.12 / 0.34 ± 0.12<br>0.91 / 0.09 / 0.00 | 0.00 ± 0.00 / 0.25 ± 0.13<br>0.00 / 0.06 / 0.94 | 0.00 ± 0.00 / 0.28 ± 0.13<br>0.00 / 0.06 / 0.94 | 0.00 ± 0.00 / 0.22 ± 0.12<br>0.00 / 0.03 / 0.97 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 15 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 8 | 0.10 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 2 | 8 | 0.22 ± 0.11 | partial | 0.98 / 0.02 / 0.00 |
| swapped word patched after Layer 0 | 4 | 0.61 ± 0.16 | carries | 0.02 / 0.27 / 0.72 |
| swapped word patched after Layer 1 | 4 | 0.62 ± 0.16 | carries | 0.03 / 0.42 / 0.55 |
| swapped word patched after Layer 2 | 4 | 0.44 ± 0.14 | partial | 0.50 / 0.23 / 0.27 |

**(b) Attention from the shared verb** (position 8, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `kicks` / `zany` (swapped word) | 5 `dog` | 6 `which` | 7 `pauses` | 8 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.20 ± 0.01<br>0.21 ± 0.01 | 0.07 ± 0.00<br>0.08 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.10 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.16 ± 0.00<br>0.16 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.10 ± 0.00<br>0.07 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.95 ± 0.02 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>0.01 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.00<br>0.04 ± 0.00 | 0.05 ± 0.00<br>0.01 ± 0.00 | 0.03 ± 0.00<br>0.02 ± 0.00 | 0.29 ± 0.01<br>0.27 ± 0.02 | 0.37 ± 0.03<br>0.52 ± 0.03 | 0.20 ± 0.03<br>0.13 ± 0.02 | 0.00 / 0.02 / 0.98<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.97 ± 0.01<br>1.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>0.99 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.99 ± 0.01<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.47 ± 0.33<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.53 ± 0.33<br>0.00 ± 0.00 | 0.50 / 0.50 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C2, det, adj_into_verb (adjective sentence copied into verb sentence)](attention_C2_det_adj_into_verb_offset0.png)

### C3, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who lifts dog which zany tiger touches waits <sep> zany tiger touches which dog lifts who iguana waits`
- counterfactual: `<bos> iguana who lifts dog which kicks tiger touches jaguar <sep> tiger kicks which dog lifts who iguana jaguar touches`

The swapped word is at position 6 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 8 (`touches`). The M2 reading position is 12 in the original and 11 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.01 ± 0.00 / 0.80 ± 0.07<br>0.00 / 1.00 / 0.00 | 0.93 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.02 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.80 ± 0.07<br>0.00 / 1.00 / 0.00 | 0.69 ± 0.06 / 0.23 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.61 ± 0.06 / 0.31 ± 0.06<br>0.98 / 0.02 / 0.00 | 0.01 ± 0.00 / 0.80 ± 0.07<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.10 ± 0.06 / 0.44 ± 0.14<br>0.05 / 0.83 / 0.12 | 0.13 ± 0.07 / 0.35 ± 0.12<br>0.05 / 0.72 / 0.23 | 0.14 ± 0.06 / 0.15 ± 0.08<br>0.00 / 0.09 / 0.91 | 0.69 ± 0.09 / 0.31 ± 0.09<br>0.95 / 0.05 / 0.00 | 0.62 ± 0.09 / 0.38 ± 0.09<br>0.91 / 0.09 / 0.00 | 0.59 ± 0.10 / 0.41 ± 0.10<br>0.89 / 0.11 / 0.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 12 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 8 | 0.22 ± 0.11 | partial | 0.64 / 0.00 / 0.36 |
| shared verb patched after Layer 1 | 8 | 0.26 ± 0.12 | partial | 0.52 / 0.00 / 0.48 |
| shared verb patched after Layer 2 | 8 | 0.13 ± 0.08 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 6 | 0.74 ± 0.11 | carries | 0.03 / 0.97 / 0.00 |
| swapped word patched after Layer 1 | 6 | 0.64 ± 0.12 | carries | 0.11 / 0.89 / 0.00 |
| swapped word patched after Layer 2 | 6 | 0.33 ± 0.09 | partial | 0.94 / 0.06 / 0.00 |

**(b) Attention from the shared verb** (position 8, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `lifts` | 4 `dog` | 5 `which` | 6 `zany` / `kicks` (swapped word) | 7 `tiger` | 8 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.21 ± 0.01<br>0.20 ± 0.01 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.07 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.16 ± 0.00<br>0.16 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.07 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.66 ± 0.12<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.19 ± 0.07<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.10 ± 0.07<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.06 ± 0.00<br>0.03 ± 0.00 | 0.07 ± 0.01<br>0.04 ± 0.00 | 0.02 ± 0.00<br>0.03 ± 0.00 | 0.43 ± 0.02<br>0.28 ± 0.02 | 0.08 ± 0.02<br>0.24 ± 0.02 | 0.11 ± 0.01<br>0.10 ± 0.01 | 0.22 ± 0.02<br>0.26 ± 0.03 | 0.00 / 0.00 / 1.00<br>0.08 / 0.22 / 0.70 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.00<br>0.00 ± 0.00 | 0.58 ± 0.04<br>0.01 ± 0.00 | 0.30 ± 0.03<br>0.02 ± 0.01 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.05 ± 0.02<br>0.95 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.98 ± 0.00<br>0.96 ± 0.01 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>1.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.18 ± 0.26 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.82 ± 0.27 | 0.00 / 0.00 / 1.00<br>0.00 / 0.88 / 0.12 |

![attention, C3, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C3_bare_verb_into_adj_offset0.png)

### C3, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who lifts dog which kicks tiger touches jaguar <sep> tiger kicks which dog lifts who iguana jaguar touches`
- counterfactual: `<bos> iguana who lifts dog which zany tiger touches waits <sep> zany tiger touches which dog lifts who iguana waits`

The swapped word is at position 6 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 8 (`touches`). The M2 reading position is 11 in the original and 12 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.93 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.00 / 0.80 ± 0.07<br>0.00 / 1.00 / 0.00 | 0.71 ± 0.06 / 0.24 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.64 ± 0.06 / 0.32 ± 0.07<br>0.98 / 0.02 / 0.00 | 0.93 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.04 ± 0.02 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.02 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.93 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.73 ± 0.09 / 0.27 ± 0.09<br>0.98 / 0.02 / 0.00 | 0.67 ± 0.09 / 0.33 ± 0.09<br>0.95 / 0.05 / 0.00 | 0.69 ± 0.09 / 0.31 ± 0.09<br>0.95 / 0.05 / 0.00 | 0.03 ± 0.02 / 0.48 ± 0.14<br>0.00 / 0.80 / 0.20 | 0.04 ± 0.02 / 0.32 ± 0.11<br>0.00 / 0.58 / 0.42 | 0.06 ± 0.03 / 0.27 ± 0.11<br>0.00 / 0.41 / 0.59 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 11 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 8 | 0.23 ± 0.10 | partial | 0.98 / 0.02 / 0.00 |
| shared verb patched after Layer 1 | 8 | 0.31 ± 0.11 | partial | 0.94 / 0.06 / 0.00 |
| shared verb patched after Layer 2 | 8 | 0.16 ± 0.07 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 6 | 0.83 ± 0.10 | carries | 0.00 / 0.91 / 0.09 |
| swapped word patched after Layer 1 | 6 | 0.74 ± 0.12 | carries | 0.00 / 0.77 / 0.23 |
| swapped word patched after Layer 2 | 6 | 0.36 ± 0.11 | partial | 0.81 / 0.16 / 0.03 |

**(b) Attention from the shared verb** (position 8, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `lifts` | 4 `dog` | 5 `which` | 6 `kicks` / `zany` (swapped word) | 7 `tiger` | 8 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.20 ± 0.01<br>0.21 ± 0.01 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.16 ± 0.00<br>0.16 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.07 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.66 ± 0.12 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.19 ± 0.07 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.10 ± 0.07 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.00<br>0.06 ± 0.00 | 0.04 ± 0.00<br>0.07 ± 0.01 | 0.03 ± 0.00<br>0.02 ± 0.00 | 0.28 ± 0.02<br>0.43 ± 0.02 | 0.24 ± 0.02<br>0.08 ± 0.02 | 0.10 ± 0.01<br>0.11 ± 0.01 | 0.26 ± 0.03<br>0.22 ± 0.02 | 0.08 / 0.22 / 0.70<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.00 | 0.01 ± 0.00<br>0.58 ± 0.04 | 0.02 ± 0.01<br>0.30 ± 0.03 | 0.00 ± 0.00<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.95 ± 0.01<br>0.05 ± 0.02 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.96 ± 0.01<br>0.98 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.18 ± 0.26<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.82 ± 0.27<br>0.00 ± 0.00 | 0.00 / 0.88 / 0.12<br>0.00 / 0.00 / 1.00 |

![attention, C3, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C3_bare_adj_into_verb_offset0.png)

### C3, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who lifts the dog which zany tiger touches waits <sep> this the zany tiger touches which dog lifts who iguana waits`
- counterfactual: `<bos> this iguana who lifts the dog which kicks tiger touches the jaguar <sep> this the tiger kicks which dog lifts who iguana the jaguar touches`

The swapped word is at position 8 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 10 (`touches`). The M2 reading position is 16 in the original and 16 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00 / 0.94 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.98 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.04 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.94 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.82 ± 0.05 / 0.16 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.69 ± 0.06 / 0.30 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.94 ± 0.02<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.01 / 0.85 ± 0.08<br>0.00 / 1.00 / 0.00 | 0.02 ± 0.02 / 0.71 ± 0.11<br>0.00 / 1.00 / 0.00 | 0.04 ± 0.02 / 0.36 ± 0.13<br>0.00 / 0.53 / 0.47 | 0.77 ± 0.08 / 0.23 ± 0.08<br>1.00 / 0.00 / 0.00 | 0.64 ± 0.10 / 0.36 ± 0.10<br>0.94 / 0.06 / 0.00 | 0.61 ± 0.10 / 0.39 ± 0.10<br>0.91 / 0.09 / 0.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 16 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 10 | 0.07 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 10 | 0.09 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 2 | 10 | 0.05 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 8 | 0.85 ± 0.07 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 8 | 0.69 ± 0.11 | carries | 0.05 / 0.95 / 0.00 |
| swapped word patched after Layer 2 | 8 | 0.32 ± 0.08 | partial | 1.00 / 0.00 / 0.00 |

**(b) Attention from the shared verb** (position 10, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `lifts` | 5 `the` | 6 `dog` | 7 `which` | 8 `zany` / `kicks` (swapped word) | 9 `tiger` | 10 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.18 ± 0.01<br>0.18 ± 0.01 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.06 ± 0.00<br>0.09 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.08 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.06 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.83 ± 0.06<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.11 ± 0.04<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.99 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.06 ± 0.00<br>0.04 ± 0.00 | 0.07 ± 0.01<br>0.05 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.02 ± 0.00<br>0.02 ± 0.00 | 0.41 ± 0.02<br>0.27 ± 0.01 | 0.06 ± 0.01<br>0.26 ± 0.02 | 0.13 ± 0.01<br>0.11 ± 0.01 | 0.22 ± 0.02<br>0.21 ± 0.03 | 0.00 / 0.00 / 1.00<br>0.36 / 0.06 / 0.58 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.00<br>0.00 ± 0.00 | 0.55 ± 0.04<br>0.01 ± 0.00 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.32 ± 0.04<br>0.02 ± 0.01 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.05 ± 0.01<br>0.95 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.98 ± 0.00<br>0.97 ± 0.01 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.98 ± 0.03 | 0.00 ± 0.00<br>0.02 ± 0.03 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.82 ± 0.25 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.18 ± 0.25 | 0.00 / 0.00 / 1.00<br>0.00 / 0.09 / 0.91 |

![attention, C3, det, verb_into_adj (verb sentence copied into adjective sentence)](attention_C3_det_verb_into_adj_offset0.png)

### C3, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who lifts the dog which kicks tiger touches the jaguar <sep> this the tiger kicks which dog lifts who iguana the jaguar touches`
- counterfactual: `<bos> this iguana who lifts the dog which zany tiger touches waits <sep> this the zany tiger touches which dog lifts who iguana waits`

The swapped word is at position 8 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 10 (`touches`). The M2 reading position is 16 in the original and 16 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.98 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.94 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.79 ± 0.05 / 0.20 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.68 ± 0.06 / 0.30 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.98 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.06 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.98 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.75 ± 0.08 / 0.25 ± 0.08<br>0.98 / 0.02 / 0.00 | 0.65 ± 0.10 / 0.35 ± 0.10<br>0.94 / 0.06 / 0.00 | 0.66 ± 0.10 / 0.34 ± 0.10<br>0.94 / 0.06 / 0.00 | 0.00 ± 0.00 / 0.83 ± 0.08<br>0.00 / 1.00 / 0.00 | 0.01 ± 0.01 / 0.62 ± 0.11<br>0.00 / 0.97 / 0.03 | 0.02 ± 0.01 / 0.53 ± 0.14<br>0.00 / 0.83 / 0.17 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 16 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 10 | 0.18 ± 0.08 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 10 | 0.30 ± 0.11 | partial | 0.94 / 0.06 / 0.00 |
| shared verb patched after Layer 2 | 10 | 0.16 ± 0.07 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 8 | 0.93 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 8 | 0.87 ± 0.07 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 2 | 8 | 0.48 ± 0.11 | partial | 0.53 / 0.47 / 0.00 |

**(b) Attention from the shared verb** (position 10, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `lifts` | 5 `the` | 6 `dog` | 7 `which` | 8 `kicks` / `zany` (swapped word) | 9 `tiger` | 10 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.18 ± 0.01<br>0.18 ± 0.01 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.08 ± 0.00<br>0.09 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.06 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.01<br>0.83 ± 0.06 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.11 ± 0.04 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.01<br>0.01 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.00<br>0.06 ± 0.00 | 0.05 ± 0.00<br>0.07 ± 0.01 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.02 ± 0.00<br>0.02 ± 0.00 | 0.27 ± 0.01<br>0.41 ± 0.02 | 0.26 ± 0.02<br>0.06 ± 0.01 | 0.11 ± 0.01<br>0.13 ± 0.01 | 0.21 ± 0.03<br>0.22 ± 0.02 | 0.36 / 0.06 / 0.58<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.00 | 0.01 ± 0.00<br>0.55 ± 0.04 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.02 ± 0.01<br>0.32 ± 0.04 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.95 ± 0.01<br>0.05 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.97 ± 0.01<br>0.98 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.98 ± 0.03<br>0.00 ± 0.00 | 0.02 ± 0.03<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.82 ± 0.25<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.18 ± 0.25<br>0.00 ± 0.00 | 0.00 / 0.09 / 0.91<br>0.00 / 0.00 / 1.00 |

![attention, C3, det, adj_into_verb (adjective sentence copied into verb sentence)](attention_C3_det_adj_into_verb_offset0.png)

### C4, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who dog which zany tiger touches admires waits <sep> zany tiger touches which dog admires who iguana waits`
- counterfactual: `<bos> iguana who dog which kicks tiger touches waits <sep> tiger kicks which dog touches who iguana waits`

The swapped word is at position 5 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 7 (`touches`). The M2 reading position is 12 in the original and 10 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.01 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00 / 0.94 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.98 ± 0.01 / 0.01 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.54 ± 0.07<br>0.00 / 0.81 / 0.19 | 0.01 ± 0.00 / 0.46 ± 0.07<br>0.00 / 0.69 / 0.31 | 0.00 ± 0.00 / 0.94 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.78 ± 0.06 / 0.21 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.66 ± 0.06 / 0.33 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.94 ± 0.02<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.01 / 0.48 ± 0.16<br>0.00 / 0.75 / 0.25 | 0.05 ± 0.02 / 0.15 ± 0.07<br>0.00 / 0.06 / 0.94 | 0.08 ± 0.03 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.88 ± 0.08 / 0.12 ± 0.08<br>1.00 / 0.00 / 0.00 | 0.70 ± 0.08 / 0.30 ± 0.08<br>1.00 / 0.00 / 0.00 | 0.58 ± 0.10 / 0.42 ± 0.10<br>0.72 / 0.28 / 0.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 12 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 7 | 0.11 ± 0.08 | none | 0.83 / 0.00 / 0.17 |
| shared verb patched after Layer 1 | 7 | 0.22 ± 0.10 | partial | 0.73 / 0.00 / 0.27 |
| shared verb patched after Layer 2 | 7 | 0.17 ± 0.09 | none | 0.98 / 0.00 / 0.02 |
| swapped word patched after Layer 0 | 5 | 0.88 ± 0.07 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 5 | 0.70 ± 0.10 | carries | 0.03 / 0.97 / 0.00 |
| swapped word patched after Layer 2 | 5 | 0.28 ± 0.08 | partial | 1.00 / 0.00 / 0.00 |

**(b) Attention from the shared verb** (position 7, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `dog` | 4 `which` | 5 `zany` / `kicks` (swapped word) | 6 `tiger` | 7 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.24 ± 0.01<br>0.23 ± 0.01 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.13 ± 0.00<br>0.12 ± 0.00 | 0.07 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.18 ± 0.00<br>0.18 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.13 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.08 ± 0.00<br>0.11 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.01<br>0.04 ± 0.01 | 0.97 ± 0.01<br>0.91 ± 0.05 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.05 ± 0.05 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.05 ± 0.00<br>0.04 ± 0.00 | 0.02 ± 0.00<br>0.02 ± 0.00 | 0.34 ± 0.02<br>0.20 ± 0.01 | 0.06 ± 0.01<br>0.46 ± 0.02 | 0.14 ± 0.02<br>0.11 ± 0.01 | 0.38 ± 0.03<br>0.17 ± 0.02 | 0.00 / 0.86 / 0.14<br>1.00 / 0.00 / 0.00 |
| L2H0 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.15 ± 0.02<br>0.00 ± 0.00 | 0.28 ± 0.03<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.04 ± 0.01<br>0.00 ± 0.00 | 0.08 ± 0.01<br>0.00 ± 0.00 | 0.37 ± 0.05<br>1.00 ± 0.00 | 0.00 / 0.83 / 0.17<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.96 ± 0.01<br>0.98 ± 0.01 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C4, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C4_bare_verb_into_adj_offset0.png)

### C4, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who dog which kicks tiger touches waits <sep> tiger kicks which dog touches who iguana waits`
- counterfactual: `<bos> iguana who dog which zany tiger touches admires waits <sep> zany tiger touches which dog admires who iguana waits`

The swapped word is at position 5 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 7 (`touches`). The M2 reading position is 10 in the original and 12 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.00 / 0.08 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.04 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.98 ± 0.01 / 0.01 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.94 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.76 ± 0.06 / 0.23 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.67 ± 0.06 / 0.33 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.98 ± 0.01 / 0.01 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.01 / 0.83 ± 0.06<br>0.00 / 1.00 / 0.00 | 0.03 ± 0.01 / 0.57 ± 0.10<br>0.00 / 0.95 / 0.05 | 0.98 ± 0.01 / 0.01 ± 0.01<br>1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.81 ± 0.09 / 0.19 ± 0.09<br>1.00 / 0.00 / 0.00 | 0.68 ± 0.08 / 0.32 ± 0.08<br>0.98 / 0.02 / 0.00 | 0.55 ± 0.10 / 0.45 ± 0.10<br>0.67 / 0.33 / 0.00 | 0.03 ± 0.02 / 0.38 ± 0.20<br>0.00 / 0.44 / 0.56 | 0.05 ± 0.02 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.11 ± 0.04 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 10 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 7 | 0.17 ± 0.09 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 7 | 0.31 ± 0.10 | partial | 0.97 / 0.03 / 0.00 |
| shared verb patched after Layer 2 | 7 | 0.27 ± 0.10 | partial | 0.98 / 0.02 / 0.00 |
| swapped word patched after Layer 0 | 5 | 0.91 ± 0.09 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 5 | 0.69 ± 0.13 | carries | 0.02 / 0.55 / 0.44 |
| swapped word patched after Layer 2 | 5 | 0.26 ± 0.12 | partial | 0.80 / 0.02 / 0.19 |

**(b) Attention from the shared verb** (position 7, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `dog` | 4 `which` | 5 `kicks` / `zany` (swapped word) | 6 `tiger` | 7 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.23 ± 0.01<br>0.24 ± 0.01 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.12 ± 0.00<br>0.13 ± 0.00 | 0.11 ± 0.00<br>0.07 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.18 ± 0.00<br>0.18 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.13 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.11 ± 0.00<br>0.08 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.04 ± 0.01<br>0.03 ± 0.01 | 0.91 ± 0.05<br>0.97 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.05 ± 0.05<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.00<br>0.05 ± 0.00 | 0.02 ± 0.00<br>0.02 ± 0.00 | 0.20 ± 0.01<br>0.34 ± 0.02 | 0.46 ± 0.02<br>0.06 ± 0.01 | 0.11 ± 0.01<br>0.14 ± 0.02 | 0.17 ± 0.02<br>0.38 ± 0.03 | 1.00 / 0.00 / 0.00<br>0.00 / 0.86 / 0.14 |
| L2H0 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.15 ± 0.02 | 0.00 ± 0.00<br>0.28 ± 0.03 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.04 ± 0.01 | 0.00 ± 0.00<br>0.08 ± 0.01 | 1.00 ± 0.00<br>0.37 ± 0.05 | 0.00 / 1.00 / 0.00<br>0.00 / 0.83 / 0.17 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.98 ± 0.01<br>0.96 ± 0.01 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C4, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C4_bare_adj_into_verb_offset0.png)

### C4, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who the dog which zany tiger touches admires waits <sep> this the zany tiger touches which dog admires who iguana waits`
- counterfactual: `<bos> this iguana who the dog which kicks tiger touches waits <sep> this the tiger kicks which dog touches who iguana waits`

The swapped word is at position 7 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 9 (`touches`). The M2 reading position is 16 in the original and 14 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00 / 0.99 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.00 / 0.44 ± 0.09<br>0.00 / 0.52 / 0.48 | 0.02 ± 0.01 / 0.31 ± 0.07<br>0.00 / 0.39 / 0.61 | 0.00 ± 0.00 / 0.99 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.81 ± 0.05 / 0.19 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.65 ± 0.06 / 0.34 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.99 ± 0.00<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.55 ± 0.16<br>0.00 / 0.78 / 0.22 | 0.03 ± 0.01 / 0.21 ± 0.07<br>0.00 / 0.16 / 0.84 | 0.04 ± 0.02 / 0.04 ± 0.03<br>0.00 / 0.00 / 1.00 | 0.77 ± 0.10 / 0.23 ± 0.10<br>0.98 / 0.02 / 0.00 | 0.53 ± 0.09 / 0.47 ± 0.09<br>0.61 / 0.39 / 0.00 | 0.40 ± 0.10 / 0.60 ± 0.10<br>0.14 / 0.86 / 0.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 16 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 9 | 0.11 ± 0.09 | none | 0.77 / 0.00 / 0.23 |
| shared verb patched after Layer 1 | 9 | 0.19 ± 0.09 | none | 0.80 / 0.00 / 0.20 |
| shared verb patched after Layer 2 | 9 | 0.09 ± 0.06 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 7 | 0.82 ± 0.10 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 7 | 0.55 ± 0.11 | carries | 0.36 / 0.64 / 0.00 |
| swapped word patched after Layer 2 | 7 | 0.16 ± 0.06 | none | 1.00 / 0.00 / 0.00 |

**(b) Attention from the shared verb** (position 9, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `the` | 5 `dog` | 6 `which` | 7 `zany` / `kicks` (swapped word) | 8 `tiger` | 9 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.19 ± 0.01<br>0.18 ± 0.01 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.08 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.07 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.15 ± 0.00<br>0.15 ± 0.00 | 0.08 ± 0.00<br>0.07 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.08 ± 0.00<br>0.07 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.07 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.02 ± 0.01<br>0.03 ± 0.01 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.97 ± 0.01<br>0.90 ± 0.05 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.06 ± 0.05 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.03 ± 0.00<br>0.02 ± 0.00 | 0.41 ± 0.02<br>0.25 ± 0.01 | 0.04 ± 0.01<br>0.42 ± 0.03 | 0.12 ± 0.02<br>0.09 ± 0.01 | 0.33 ± 0.03<br>0.15 ± 0.02 | 0.00 / 0.09 / 0.91<br>1.00 / 0.00 / 0.00 |
| L2H0 | 0.02 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.01<br>0.00 ± 0.00 | 0.13 ± 0.02<br>0.00 ± 0.00 | 0.07 ± 0.01<br>0.00 ± 0.00 | 0.29 ± 0.03<br>0.00 ± 0.00 | 0.03 ± 0.00<br>0.00 ± 0.00 | 0.05 ± 0.01<br>0.00 ± 0.00 | 0.08 ± 0.01<br>0.00 ± 0.00 | 0.29 ± 0.04<br>1.00 ± 0.00 | 0.00 / 0.44 / 0.56<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.98 ± 0.01<br>0.98 ± 0.00 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C4, det, verb_into_adj (verb sentence copied into adjective sentence)](attention_C4_det_verb_into_adj_offset0.png)

### C4, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who the dog which kicks tiger touches waits <sep> this the tiger kicks which dog touches who iguana waits`
- counterfactual: `<bos> this iguana who the dog which zany tiger touches admires waits <sep> this the zany tiger touches which dog admires who iguana waits`

The swapped word is at position 7 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 9 (`touches`). The M2 reading position is 14 in the original and 16 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.99 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.82 ± 0.05 / 0.18 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.66 ± 0.06 / 0.33 ± 0.06<br>1.00 / 0.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.00 / 0.74 ± 0.09<br>0.00 / 1.00 / 0.00 | 0.02 ± 0.01 / 0.33 ± 0.09<br>0.00 / 0.20 / 0.80 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.76 ± 0.10 / 0.24 ± 0.10<br>0.97 / 0.03 / 0.00 | 0.56 ± 0.09 / 0.44 ± 0.09<br>0.72 / 0.28 / 0.00 | 0.43 ± 0.10 / 0.57 ± 0.10<br>0.20 / 0.80 / 0.00 | 0.00 ± 0.00 / 0.80 ± 0.14<br>0.00 / 1.00 / 0.00 | 0.02 ± 0.01 / 0.10 ± 0.05<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.02 / 0.09 ± 0.05<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 14 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 9 | 0.18 ± 0.10 | none | 0.98 / 0.02 / 0.00 |
| shared verb patched after Layer 1 | 9 | 0.42 ± 0.11 | partial | 0.70 / 0.30 / 0.00 |
| shared verb patched after Layer 2 | 9 | 0.36 ± 0.10 | partial | 0.94 / 0.06 / 0.00 |
| swapped word patched after Layer 0 | 7 | 0.99 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 7 | 0.73 ± 0.12 | carries | 0.02 / 0.72 / 0.27 |
| swapped word patched after Layer 2 | 7 | 0.23 ± 0.10 | partial | 0.98 / 0.00 / 0.02 |

**(b) Attention from the shared verb** (position 9, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `the` | 5 `dog` | 6 `which` | 7 `kicks` / `zany` (swapped word) | 8 `tiger` | 9 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.18 ± 0.01<br>0.19 ± 0.01 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.08 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.15 ± 0.00<br>0.15 ± 0.00 | 0.07 ± 0.00<br>0.08 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.07 ± 0.00<br>0.08 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.07 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.01<br>0.02 ± 0.01 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.90 ± 0.05<br>0.97 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.06 ± 0.05<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.02 ± 0.00<br>0.03 ± 0.00 | 0.25 ± 0.01<br>0.41 ± 0.02 | 0.42 ± 0.03<br>0.04 ± 0.01 | 0.09 ± 0.01<br>0.12 ± 0.02 | 0.15 ± 0.02<br>0.33 ± 0.03 | 1.00 / 0.00 / 0.00<br>0.00 / 0.09 / 0.91 |
| L2H0 | 0.00 ± 0.00<br>0.02 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.04 ± 0.01 | 0.00 ± 0.00<br>0.13 ± 0.02 | 0.00 ± 0.00<br>0.07 ± 0.01 | 0.00 ± 0.00<br>0.29 ± 0.03 | 0.00 ± 0.00<br>0.03 ± 0.00 | 0.00 ± 0.00<br>0.05 ± 0.01 | 0.00 ± 0.00<br>0.08 ± 0.01 | 1.00 ± 0.00<br>0.29 ± 0.04 | 0.00 / 1.00 / 0.00<br>0.00 / 0.44 / 0.56 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.98 ± 0.00<br>0.98 ± 0.01 | 0.00 ± 0.00<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C4, det, adj_into_verb (adjective sentence copied into verb sentence)](attention_C4_det_adj_into_verb_offset0.png)

### C5, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana lifts dog who tiger which zany jaguar touches admires <sep> iguana zany jaguar touches which tiger admires who dog lifts`
- counterfactual: `<bos> iguana lifts dog who tiger which kicks jaguar touches <sep> iguana jaguar kicks which tiger touches who dog lifts`

The swapped word is at position 7 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 9 (`touches`). The M2 reading position is 14 in the original and 12 in the counterfactual; both hold the noun `jaguar`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.09 ± 0.04 / 0.81 ± 0.08<br>0.00 / 1.00 / 0.00 | 0.91 ± 0.03 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.39 ± 0.06 / 0.07 ± 0.02<br>0.91 / 0.00 / 0.09 | 0.45 ± 0.06 / 0.02 ± 0.01<br>0.91 / 0.00 / 0.09 | 0.09 ± 0.04 / 0.81 ± 0.08<br>0.00 / 1.00 / 0.00 | 0.60 ± 0.11 / 0.34 ± 0.10<br>0.89 / 0.11 / 0.00 | 0.49 ± 0.09 / 0.45 ± 0.10<br>0.62 / 0.38 / 0.00 | 0.09 ± 0.04 / 0.81 ± 0.08<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.40 ± 0.09<br>0.00 / 0.38 / 0.62 | 0.01 ± 0.01 / 0.32 ± 0.09<br>0.00 / 0.34 / 0.66 | 0.01 ± 0.00 / 0.20 ± 0.09<br>0.00 / 0.03 / 0.97 | 0.82 ± 0.12 / 0.18 ± 0.12<br>0.95 / 0.05 / 0.00 | 0.64 ± 0.15 / 0.36 ± 0.15<br>0.81 / 0.19 / 0.00 | 0.61 ± 0.17 / 0.39 ± 0.17<br>0.75 / 0.25 / 0.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 14 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 9 | 0.23 ± 0.13 | partial | 0.34 / 0.00 / 0.66 |
| shared verb patched after Layer 1 | 9 | 0.24 ± 0.12 | partial | 0.61 / 0.00 / 0.39 |
| shared verb patched after Layer 2 | 9 | 0.06 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 7 | 0.81 ± 0.13 | carries | 0.05 / 0.95 / 0.00 |
| swapped word patched after Layer 1 | 7 | 0.62 ± 0.17 | carries | 0.27 / 0.73 / 0.00 |
| swapped word patched after Layer 2 | 7 | 0.39 ± 0.16 | partial | 0.70 / 0.30 / 0.00 |

**(b) Attention from the shared verb** (position 9, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `lifts` | 3 `dog` | 4 `who` | 5 `tiger` | 6 `which` | 7 `zany` / `kicks` (swapped word) | 8 `jaguar` | 9 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.18 ± 0.01<br>0.17 ± 0.01 | 0.09 ± 0.00<br>0.08 ± 0.00 | 0.10 ± 0.00<br>0.09 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.07 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.07 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.97 ± 0.01<br>0.99 ± 0.01 | 0.03 ± 0.01<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.05 ± 0.01<br>0.06 ± 0.01 | 0.02 ± 0.00<br>0.02 ± 0.00 | 0.47 ± 0.03<br>0.29 ± 0.02 | 0.08 ± 0.02<br>0.28 ± 0.02 | 0.11 ± 0.01<br>0.08 ± 0.01 | 0.26 ± 0.03<br>0.25 ± 0.03 | 0.00 / 0.00 / 1.00<br>0.30 / 0.19 / 0.52 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.24 ± 0.05<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.64 ± 0.06<br>1.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.06 ± 0.02 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.97 ± 0.01<br>0.94 ± 0.02 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C5, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C5_bare_verb_into_adj_offset0.png)

### C5, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana lifts dog who tiger which kicks jaguar touches <sep> iguana jaguar kicks which tiger touches who dog lifts`
- counterfactual: `<bos> iguana lifts dog who tiger which zany jaguar touches admires <sep> iguana zany jaguar touches which tiger admires who dog lifts`

The swapped word is at position 7 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 9 (`touches`). The M2 reading position is 12 in the original and 14 in the counterfactual; both hold the noun `jaguar`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.00 / 0.07 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.03 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.05 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.91 ± 0.03 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.09 ± 0.04 / 0.81 ± 0.08<br>0.00 / 1.00 / 0.00 | 0.56 ± 0.10 / 0.39 ± 0.10<br>0.78 / 0.22 / 0.00 | 0.50 ± 0.09 / 0.46 ± 0.09<br>0.66 / 0.34 / 0.00 | 0.91 ± 0.03 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.43 ± 0.07 / 0.13 ± 0.04<br>0.91 / 0.00 / 0.09 | 0.49 ± 0.07 / 0.04 ± 0.01<br>0.97 / 0.00 / 0.03 | 0.91 ± 0.03 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.81 ± 0.10 / 0.19 ± 0.10<br>1.00 / 0.00 / 0.00 | 0.72 ± 0.12 / 0.28 ± 0.12<br>0.94 / 0.06 / 0.00 | 0.64 ± 0.15 / 0.36 ± 0.15<br>0.81 / 0.19 / 0.00 | 0.00 ± 0.00 / 0.83 ± 0.10<br>0.00 / 1.00 / 0.00 | 0.01 ± 0.00 / 0.39 ± 0.12<br>0.00 / 0.31 / 0.69 | 0.01 ± 0.01 / 0.29 ± 0.11<br>0.00 / 0.19 / 0.81 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 12 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 9 | 0.21 ± 0.12 | partial | 0.95 / 0.05 / 0.00 |
| shared verb patched after Layer 1 | 9 | 0.31 ± 0.15 | partial | 0.88 / 0.12 / 0.00 |
| shared verb patched after Layer 2 | 9 | 0.19 ± 0.12 | none | 0.97 / 0.03 / 0.00 |
| swapped word patched after Layer 0 | 7 | 0.96 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 7 | 0.81 ± 0.12 | carries | 0.00 / 0.81 / 0.19 |
| swapped word patched after Layer 2 | 7 | 0.36 ± 0.11 | partial | 0.89 / 0.11 / 0.00 |

**(b) Attention from the shared verb** (position 9, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `lifts` | 3 `dog` | 4 `who` | 5 `tiger` | 6 `which` | 7 `kicks` / `zany` (swapped word) | 8 `jaguar` | 9 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.17 ± 0.01<br>0.18 ± 0.01 | 0.08 ± 0.00<br>0.09 ± 0.00 | 0.09 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.10 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.07 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.01<br>0.97 ± 0.01 | 0.01 ± 0.01<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.06 ± 0.01<br>0.05 ± 0.01 | 0.02 ± 0.00<br>0.02 ± 0.00 | 0.29 ± 0.02<br>0.47 ± 0.03 | 0.28 ± 0.02<br>0.08 ± 0.02 | 0.08 ± 0.01<br>0.11 ± 0.01 | 0.25 ± 0.03<br>0.26 ± 0.03 | 0.30 / 0.19 / 0.52<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.24 ± 0.05 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.01 | 1.00 ± 0.00<br>0.64 ± 0.06 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.06 ± 0.02<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.94 ± 0.02<br>0.97 ± 0.01 | 0.00 ± 0.00<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C5, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C5_bare_adj_into_verb_offset0.png)

### C5, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana lifts the dog who this tiger which zany jaguar touches admires <sep> this iguana the this zany jaguar touches which tiger admires who dog lifts`
- counterfactual: `<bos> this iguana lifts the dog who this tiger which kicks jaguar touches <sep> this iguana the this jaguar kicks which tiger touches who dog lifts`

The swapped word is at position 10 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 12 (`touches`). The M2 reading position is 20 in the original and 18 in the counterfactual; both hold the noun `jaguar`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.01 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.01 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.04 ± 0.02 / 0.92 ± 0.04<br>0.00 / 1.00 / 0.00 | 0.97 ± 0.01 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.30 ± 0.06 / 0.16 ± 0.04<br>0.77 / 0.05 / 0.19 | 0.38 ± 0.06 / 0.08 ± 0.03<br>0.84 / 0.00 / 0.16 | 0.04 ± 0.02 / 0.92 ± 0.04<br>0.00 / 1.00 / 0.00 | 0.63 ± 0.09 / 0.35 ± 0.08<br>0.89 / 0.11 / 0.00 | 0.53 ± 0.08 / 0.45 ± 0.08<br>0.75 / 0.25 / 0.00 | 0.04 ± 0.02 / 0.92 ± 0.04<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.54 ± 0.12<br>0.00 / 0.66 / 0.34 | 0.00 ± 0.00 / 0.64 ± 0.09<br>0.00 / 1.00 / 0.00 | 0.01 ± 0.00 / 0.51 ± 0.13<br>0.00 / 0.83 / 0.17 | 0.81 ± 0.10 / 0.19 ± 0.10<br>1.00 / 0.00 / 0.00 | 0.66 ± 0.12 / 0.34 ± 0.12<br>0.86 / 0.14 / 0.00 | 0.63 ± 0.14 / 0.37 ± 0.14<br>0.80 / 0.20 / 0.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 20 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 12 | 0.16 ± 0.11 | none | 0.58 / 0.00 / 0.42 |
| shared verb patched after Layer 1 | 12 | 0.09 ± 0.07 | none | 0.98 / 0.00 / 0.02 |
| shared verb patched after Layer 2 | 12 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 10 | 0.80 ± 0.11 | carries | 0.02 / 0.98 / 0.00 |
| swapped word patched after Layer 1 | 10 | 0.65 ± 0.15 | carries | 0.19 / 0.81 / 0.00 |
| swapped word patched after Layer 2 | 10 | 0.37 ± 0.12 | partial | 0.81 / 0.19 / 0.00 |

**(b) Attention from the shared verb** (position 12, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `lifts` | 4 `the` | 5 `dog` | 6 `who` | 7 `this` | 8 `tiger` | 9 `which` | 10 `zany` / `kicks` (swapped word) | 11 `jaguar` | 12 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.16 ± 0.01<br>0.15 ± 0.01 | 0.06 ± 0.00<br>0.05 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.08 ± 0.00 | 0.06 ± 0.00<br>0.05 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.05 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.07 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.09 ± 0.00<br>0.08 ± 0.00 | 0.06 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.96 ± 0.01<br>0.98 ± 0.01 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.03 ± 0.01<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.00<br>0.07 ± 0.01 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.02 ± 0.00<br>0.02 ± 0.00 | 0.45 ± 0.03<br>0.34 ± 0.02 | 0.06 ± 0.01<br>0.23 ± 0.02 | 0.13 ± 0.01<br>0.09 ± 0.01 | 0.28 ± 0.03<br>0.23 ± 0.03 | 0.00 / 0.00 / 1.00<br>0.00 / 0.03 / 0.97 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.05 ± 0.01<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.02 ± 0.00<br>0.00 ± 0.00 | 0.37 ± 0.05<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.46 ± 0.06<br>0.98 ± 0.01 | 0.00 / 0.83 / 0.17<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.98 ± 0.01<br>0.97 ± 0.01 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.99 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C5, det, verb_into_adj (verb sentence copied into adjective sentence)](attention_C5_det_verb_into_adj_offset0.png)

### C5, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana lifts the dog who this tiger which kicks jaguar touches <sep> this iguana the this jaguar kicks which tiger touches who dog lifts`
- counterfactual: `<bos> this iguana lifts the dog who this tiger which zany jaguar touches admires <sep> this iguana the this zany jaguar touches which tiger admires who dog lifts`

The swapped word is at position 10 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 12 (`touches`). The M2 reading position is 18 in the original and 20 in the counterfactual; both hold the noun `jaguar`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.03 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.07 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.01 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.01 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.97 ± 0.01 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.04 ± 0.02 / 0.92 ± 0.04<br>0.00 / 1.00 / 0.00 | 0.61 ± 0.09 / 0.37 ± 0.09<br>0.88 / 0.12 / 0.00 | 0.55 ± 0.08 / 0.44 ± 0.08<br>0.77 / 0.23 / 0.00 | 0.97 ± 0.01 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.36 ± 0.07 / 0.23 ± 0.06<br>0.86 / 0.08 / 0.06 | 0.46 ± 0.06 / 0.08 ± 0.03<br>0.98 / 0.00 / 0.02 | 0.97 ± 0.01 / 0.01 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.78 ± 0.10 / 0.22 ± 0.10<br>0.98 / 0.02 / 0.00 | 0.69 ± 0.12 / 0.31 ± 0.12<br>0.94 / 0.06 / 0.00 | 0.63 ± 0.13 / 0.37 ± 0.13<br>0.81 / 0.19 / 0.00 | 0.00 ± 0.00 / 0.98 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.01 ± 0.00 / 0.81 ± 0.10<br>0.00 / 1.00 / 0.00 | 0.01 ± 0.01 / 0.64 ± 0.14<br>0.00 / 0.98 / 0.02 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 18 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 12 | 0.22 ± 0.11 | partial | 0.97 / 0.03 / 0.00 |
| shared verb patched after Layer 1 | 12 | 0.32 ± 0.14 | partial | 0.83 / 0.17 / 0.00 |
| shared verb patched after Layer 2 | 12 | 0.18 ± 0.10 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 10 | 0.98 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 10 | 0.95 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 2 | 10 | 0.58 ± 0.10 | carries | 0.28 / 0.72 / 0.00 |

**(b) Attention from the shared verb** (position 12, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `lifts` | 4 `the` | 5 `dog` | 6 `who` | 7 `this` | 8 `tiger` | 9 `which` | 10 `kicks` / `zany` (swapped word) | 11 `jaguar` | 12 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.15 ± 0.01<br>0.16 ± 0.01 | 0.05 ± 0.00<br>0.06 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.05 ± 0.00<br>0.05 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.08 ± 0.00<br>0.09 ± 0.00 | 0.05 ± 0.00<br>0.06 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.08 ± 0.00<br>0.05 ± 0.00 | 0.07 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.08 ± 0.00<br>0.09 ± 0.00 | 0.07 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.09 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.98 ± 0.01<br>0.96 ± 0.01 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.07 ± 0.01<br>0.04 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.02 ± 0.00<br>0.02 ± 0.00 | 0.34 ± 0.02<br>0.45 ± 0.03 | 0.23 ± 0.02<br>0.06 ± 0.01 | 0.09 ± 0.01<br>0.13 ± 0.01 | 0.23 ± 0.03<br>0.28 ± 0.03 | 0.00 / 0.03 / 0.97<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.05 ± 0.01 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.02 ± 0.00 | 0.00 ± 0.00<br>0.37 ± 0.05 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.98 ± 0.01<br>0.46 ± 0.06 | 0.00 / 1.00 / 0.00<br>0.00 / 0.83 / 0.17 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.97 ± 0.01<br>0.98 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |

![attention, C5, det, adj_into_verb (adjective sentence copied into verb sentence)](attention_C5_det_adj_into_verb_offset0.png)

### C1-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who zany dog touches watches tiger which pushes jaguar who waits <sep> zany dog touches who iguana waits who jaguar pushes which tiger watches`
- counterfactual: `<bos> iguana who kicks dog touches tiger which pushes jaguar who waits <sep> dog kicks who iguana waits who jaguar pushes which tiger touches`

The swapped word is at position 3 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 5 (`touches`). The M2 reading position is 15 in the original and 13 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.48 ± 0.06<br>0.00 / 0.45 / 0.55 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.19 ± 0.01 / 0.07 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.20 ± 0.02 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.20 ± 0.02 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.20 ± 0.02 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.19 ± 0.01 / 0.07 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.15 ± 0.01 / 0.08 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.15 ± 0.01 / 0.07 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.19 ± 0.01 / 0.07 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.01 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.95 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.15 ± 0.04 / 0.04 ± 0.02<br>0.03 / 0.00 / 0.97 | 0.15 ± 0.04 / 0.04 ± 0.02<br>0.02 / 0.00 / 0.98 | 0.01 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.59 ± 0.06 / 0.39 ± 0.06<br>0.98 / 0.02 / 0.00 | 0.57 ± 0.05 / 0.41 ± 0.05<br>0.88 / 0.12 / 0.00 | 0.01 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.52 ± 0.06 / 0.02 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.51 ± 0.06 / 0.02 ± 0.02<br>1.00 / 0.00 / 0.00 | 0.36 ± 0.07 / 0.01 ± 0.01<br>0.59 / 0.00 / 0.41 | 0.66 ± 0.08 / 0.34 ± 0.08<br>1.00 / 0.00 / 0.00 | 0.70 ± 0.08 / 0.30 ± 0.08<br>1.00 / 0.00 / 0.00 | 0.59 ± 0.10 / 0.41 ± 0.10<br>0.77 / 0.23 / 0.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 15 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 5 | 0.51 ± 0.15 | carries | 0.05 / 0.02 / 0.94 |
| shared verb patched after Layer 1 | 5 | 0.51 ± 0.15 | carries | 0.05 / 0.02 / 0.94 |
| shared verb patched after Layer 2 | 5 | 0.18 ± 0.11 | none | 0.95 / 0.02 / 0.03 |
| swapped word patched after Layer 0 | 3 | 0.61 ± 0.10 | carries | 0.17 / 0.83 / 0.00 |
| swapped word patched after Layer 1 | 3 | 0.65 ± 0.10 | carries | 0.09 / 0.91 / 0.00 |
| swapped word patched after Layer 2 | 3 | 0.29 ± 0.09 | partial | 0.98 / 0.02 / 0.00 |

**(b) Attention from the shared verb** (position 5, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `zany` / `kicks` (swapped word) | 4 `dog` | 5 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|
| L0H0 | 0.30 ± 0.01<br>0.28 ± 0.01 | 0.14 ± 0.00<br>0.13 ± 0.00 | 0.17 ± 0.00<br>0.16 ± 0.00 | 0.11 ± 0.00<br>0.15 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.24 ± 0.00<br>0.23 ± 0.00 | 0.17 ± 0.00<br>0.16 ± 0.00 | 0.17 ± 0.00<br>0.16 ± 0.00 | 0.11 ± 0.00<br>0.15 ± 0.00 | 0.17 ± 0.00<br>0.16 ± 0.00 | 0.15 ± 0.00<br>0.14 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.97 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.03 ± 0.00<br>0.02 ± 0.00 | 0.02 ± 0.00<br>0.03 ± 0.00 | 0.38 ± 0.02<br>0.23 ± 0.01 | 0.10 ± 0.02<br>0.27 ± 0.02 | 0.17 ± 0.01<br>0.18 ± 0.01 | 0.31 ± 0.03<br>0.28 ± 0.02 | 0.00 / 0.05 / 0.95<br>0.33 / 0.67 / 0.00 |
| L2H0 | 0.06 ± 0.01<br>0.01 ± 0.00 | 0.06 ± 0.01<br>0.01 ± 0.00 | 0.21 ± 0.04<br>0.01 ± 0.00 | 0.03 ± 0.01<br>0.02 ± 0.00 | 0.04 ± 0.01<br>0.03 ± 0.01 | 0.59 ± 0.06<br>0.92 ± 0.02 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.01 ± 0.00<br>0.09 ± 0.02 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.98 ± 0.00<br>0.91 ± 0.02 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>1.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |

![attention, C1-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C1-trained_bare_verb_into_adj_offset0.png)

### C1-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who kicks dog touches tiger which pushes jaguar who waits <sep> dog kicks who iguana waits who jaguar pushes which tiger touches`
- counterfactual: `<bos> iguana who zany dog touches watches tiger which pushes jaguar who waits <sep> zany dog touches who iguana waits who jaguar pushes which tiger watches`

The swapped word is at position 3 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 5 (`touches`). The M2 reading position is 13 in the original and 15 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.18 ± 0.05<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.20 ± 0.02 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.19 ± 0.01 / 0.07 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.13 ± 0.01 / 0.08 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.19 ± 0.01 / 0.09 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.20 ± 0.02 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.25 ± 0.02 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.25 ± 0.02 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.20 ± 0.02 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.95 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.56 ± 0.05 / 0.39 ± 0.05<br>0.94 / 0.06 / 0.00 | 0.55 ± 0.05 / 0.42 ± 0.05<br>0.86 / 0.14 / 0.00 | 0.95 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.12 ± 0.03 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.11 ± 0.02 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.95 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.37 ± 0.11 / 0.62 ± 0.11<br>0.14 / 0.86 / 0.00 | 0.71 ± 0.08 / 0.28 ± 0.08<br>1.00 / 0.00 / 0.00 | 0.74 ± 0.07 / 0.26 ± 0.07<br>1.00 / 0.00 / 0.00 | 0.11 ± 0.03 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 13 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 5 | 0.64 ± 0.12 | carries | 0.14 / 0.86 / 0.00 |
| shared verb patched after Layer 1 | 5 | 0.35 ± 0.10 | partial | 0.91 / 0.09 / 0.00 |
| shared verb patched after Layer 2 | 5 | 0.14 ± 0.06 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 3 | 0.48 ± 0.18 | partial | 0.00 / 0.02 / 0.98 |
| swapped word patched after Layer 1 | 3 | 0.48 ± 0.17 | partial | 0.00 / 0.02 / 0.98 |
| swapped word patched after Layer 2 | 3 | 0.35 ± 0.14 | partial | 0.48 / 0.06 / 0.45 |

**(b) Attention from the shared verb** (position 5, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `kicks` / `zany` (swapped word) | 4 `dog` | 5 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|
| L0H0 | 0.28 ± 0.01<br>0.30 ± 0.01 | 0.13 ± 0.00<br>0.14 ± 0.00 | 0.16 ± 0.00<br>0.17 ± 0.00 | 0.15 ± 0.00<br>0.11 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.23 ± 0.00<br>0.24 ± 0.00 | 0.16 ± 0.00<br>0.17 ± 0.00 | 0.16 ± 0.00<br>0.17 ± 0.00 | 0.15 ± 0.00<br>0.11 ± 0.00 | 0.16 ± 0.00<br>0.17 ± 0.00 | 0.14 ± 0.00<br>0.15 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.97 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.01 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.02 ± 0.00<br>0.03 ± 0.00 | 0.03 ± 0.00<br>0.02 ± 0.00 | 0.23 ± 0.01<br>0.38 ± 0.02 | 0.27 ± 0.02<br>0.10 ± 0.02 | 0.18 ± 0.01<br>0.17 ± 0.01 | 0.28 ± 0.02<br>0.31 ± 0.03 | 0.33 / 0.67 / 0.00<br>0.00 / 0.05 / 0.95 |
| L2H0 | 0.01 ± 0.00<br>0.06 ± 0.01 | 0.01 ± 0.00<br>0.06 ± 0.01 | 0.01 ± 0.00<br>0.21 ± 0.04 | 0.02 ± 0.00<br>0.03 ± 0.01 | 0.03 ± 0.01<br>0.04 ± 0.01 | 0.92 ± 0.02<br>0.59 ± 0.06 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.09 ± 0.02<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.91 ± 0.02<br>0.98 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C1-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C1-trained_bare_adj_into_verb_offset0.png)

### C1-trained, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who zany dog touches watches this tiger which pushes the jaguar who waits <sep> this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`
- counterfactual: `<bos> this iguana who kicks dog touches this tiger which pushes the jaguar who waits <sep> this dog kicks who iguana this the waits who jaguar pushes which tiger touches`

The swapped word is at position 4 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 6 (`touches`). The M2 reading position is 19 in the original and 17 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.88 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.44 ± 0.06<br>0.00 / 0.33 / 0.67 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.17 ± 0.01 / 0.06 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.19 ± 0.01 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.18 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.18 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.17 ± 0.01 / 0.06 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.15 ± 0.01 / 0.06 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.15 ± 0.01 / 0.06 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.17 ± 0.01 / 0.06 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00 / 0.98 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.98 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.08 ± 0.02 / 0.06 ± 0.03<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.02 / 0.04 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.98 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.66 ± 0.06 / 0.33 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.58 ± 0.06 / 0.41 ± 0.06<br>0.91 / 0.09 / 0.00 | 0.00 ± 0.00 / 0.98 ± 0.01<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.35 ± 0.07 / 0.13 ± 0.08<br>0.77 / 0.08 / 0.16 | 0.31 ± 0.07 / 0.17 ± 0.10<br>0.66 / 0.16 / 0.19 | 0.24 ± 0.06 / 0.10 ± 0.07<br>0.12 / 0.08 / 0.80 | 0.75 ± 0.06 / 0.25 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.80 ± 0.05 / 0.20 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.73 ± 0.08 / 0.27 ± 0.08<br>1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 19 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 6 | 0.42 ± 0.16 | partial | 0.22 / 0.03 / 0.75 |
| shared verb patched after Layer 1 | 6 | 0.40 ± 0.16 | partial | 0.33 / 0.03 / 0.64 |
| shared verb patched after Layer 2 | 6 | 0.14 ± 0.10 | none | 0.98 / 0.00 / 0.02 |
| swapped word patched after Layer 0 | 4 | 0.74 ± 0.07 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 4 | 0.75 ± 0.07 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 2 | 4 | 0.40 ± 0.08 | partial | 0.84 / 0.16 / 0.00 |

**(b) Attention from the shared verb** (position 6, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `zany` / `kicks` (swapped word) | 5 `dog` | 6 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.27 ± 0.01<br>0.26 ± 0.01 | 0.10 ± 0.00<br>0.09 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.16 ± 0.00<br>0.15 ± 0.00 | 0.09 ± 0.00<br>0.13 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.14 ± 0.00<br>0.13 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.22 ± 0.00<br>0.21 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.16 ± 0.00<br>0.15 ± 0.00 | 0.09 ± 0.00<br>0.13 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.97 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.03 ± 0.00<br>0.03 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.02 ± 0.00<br>0.03 ± 0.00 | 0.39 ± 0.02<br>0.24 ± 0.01 | 0.08 ± 0.01<br>0.25 ± 0.02 | 0.18 ± 0.02<br>0.18 ± 0.01 | 0.29 ± 0.02<br>0.26 ± 0.02 | 0.00 / 0.02 / 0.98<br>0.31 / 0.52 / 0.17 |
| L2H0 | 0.05 ± 0.01<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.06 ± 0.01<br>0.01 ± 0.00 | 0.18 ± 0.03<br>0.01 ± 0.00 | 0.03 ± 0.01<br>0.01 ± 0.00 | 0.05 ± 0.01<br>0.04 ± 0.01 | 0.61 ± 0.06<br>0.92 ± 0.02 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.06 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.98 ± 0.00<br>0.94 ± 0.01 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.98 ± 0.01 | 0.00 ± 0.00<br>0.02 ± 0.01 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |

![attention, C1-trained, det, verb_into_adj (verb sentence copied into adjective sentence)](attention_C1-trained_det_verb_into_adj_offset0.png)

### C1-trained, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who kicks dog touches this tiger which pushes the jaguar who waits <sep> this dog kicks who iguana this the waits who jaguar pushes which tiger touches`
- counterfactual: `<bos> this iguana who zany dog touches watches this tiger which pushes the jaguar who waits <sep> this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`

The swapped word is at position 4 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 6 (`touches`). The M2 reading position is 17 in the original and 19 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.88 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.10 ± 0.03<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.88 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.88 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.88 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.88 ± 0.02<br>0.00 / 1.00 / 0.00 | 0.00 ± 0.00 / 0.88 ± 0.02<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.19 ± 0.01 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.17 ± 0.01 / 0.06 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.13 ± 0.01 / 0.08 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.18 ± 0.01 / 0.08 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.19 ± 0.01 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.22 ± 0.02 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.22 ± 0.02 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.19 ± 0.01 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.98 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.98 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.67 ± 0.06 / 0.30 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.59 ± 0.06 / 0.40 ± 0.06<br>0.95 / 0.05 / 0.00 | 0.98 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.06 ± 0.02 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.07 ± 0.02 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.98 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.49 ± 0.10 / 0.51 ± 0.10<br>0.44 / 0.56 / 0.00 | 0.79 ± 0.06 / 0.21 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.80 ± 0.06 / 0.20 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.06 ± 0.02 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 17 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 6 | 0.48 ± 0.12 | partial | 0.50 / 0.50 / 0.00 |
| shared verb patched after Layer 1 | 6 | 0.25 ± 0.07 | partial | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 2 | 6 | 0.10 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 4 | 0.49 ± 0.17 | partial | 0.00 / 0.02 / 0.98 |
| swapped word patched after Layer 1 | 4 | 0.49 ± 0.16 | partial | 0.00 / 0.03 / 0.97 |
| swapped word patched after Layer 2 | 4 | 0.36 ± 0.13 | partial | 0.52 / 0.05 / 0.44 |

**(b) Attention from the shared verb** (position 6, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `kicks` / `zany` (swapped word) | 5 `dog` | 6 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.26 ± 0.01<br>0.27 ± 0.01 | 0.09 ± 0.00<br>0.10 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.15 ± 0.00<br>0.16 ± 0.00 | 0.13 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.13 ± 0.00<br>0.14 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.21 ± 0.00<br>0.22 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.15 ± 0.00<br>0.16 ± 0.00 | 0.13 ± 0.00<br>0.09 ± 0.00 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.97 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.01 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.03 ± 0.00<br>0.03 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.03 ± 0.00<br>0.02 ± 0.00 | 0.24 ± 0.01<br>0.39 ± 0.02 | 0.25 ± 0.02<br>0.08 ± 0.01 | 0.18 ± 0.01<br>0.18 ± 0.02 | 0.26 ± 0.02<br>0.29 ± 0.02 | 0.31 / 0.52 / 0.17<br>0.00 / 0.02 / 0.98 |
| L2H0 | 0.01 ± 0.00<br>0.05 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.06 ± 0.01 | 0.01 ± 0.00<br>0.18 ± 0.03 | 0.01 ± 0.00<br>0.03 ± 0.01 | 0.04 ± 0.01<br>0.05 ± 0.01 | 0.92 ± 0.02<br>0.61 ± 0.06 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.06 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.94 ± 0.01<br>0.98 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.98 ± 0.01<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C1-trained, det, adj_into_verb (adjective sentence copied into verb sentence)](attention_C1-trained_det_adj_into_verb_offset0.png)

### C2-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who zany dog which pauses touches watches tiger who waits <sep> pauses which zany dog touches who iguana waits who tiger watches`
- counterfactual: `<bos> iguana who kicks dog which pauses touches tiger who waits <sep> pauses which dog kicks who iguana waits who tiger touches`

The swapped word is at position 3 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 7 (`touches`). The M2 reading position is 16 in the original and 14 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.13 ± 0.04<br>0.00 / 0.02 / 0.98 | 0.00 ± 0.00 / 0.10 ± 0.03<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.03 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.04 ± 0.01 / 0.68 ± 0.08<br>0.00 / 1.00 / 0.00 | 0.89 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.11 ± 0.03 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.11 ± 0.03 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.01 / 0.68 ± 0.08<br>0.00 / 1.00 / 0.00 | 0.80 ± 0.05 / 0.14 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.79 ± 0.05 / 0.15 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.04 ± 0.01 / 0.68 ± 0.08<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.01 / 0.38 ± 0.09<br>0.00 / 0.27 / 0.73 | 0.01 ± 0.01 / 0.31 ± 0.11<br>0.00 / 0.12 / 0.88 | 0.01 ± 0.01 / 0.16 ± 0.07<br>0.00 / 0.00 / 1.00 | 0.81 ± 0.10 / 0.19 ± 0.10<br>1.00 / 0.00 / 0.00 | 0.82 ± 0.10 / 0.18 ± 0.10<br>1.00 / 0.00 / 0.00 | 0.82 ± 0.11 / 0.18 ± 0.11<br>0.98 / 0.02 / 0.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 16 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 7 | 0.27 ± 0.14 | partial | 0.31 / 0.00 / 0.69 |
| shared verb patched after Layer 1 | 7 | 0.30 ± 0.15 | partial | 0.22 / 0.00 / 0.78 |
| shared verb patched after Layer 2 | 7 | 0.21 ± 0.14 | partial | 0.44 / 0.00 / 0.56 |
| swapped word patched after Layer 0 | 3 | 0.84 ± 0.10 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 3 | 0.84 ± 0.10 | carries | 0.02 / 0.98 / 0.00 |
| swapped word patched after Layer 2 | 3 | 0.57 ± 0.14 | carries | 0.38 / 0.62 / 0.00 |

**(b) Attention from the shared verb** (position 7, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `zany` / `kicks` (swapped word) | 4 `dog` | 5 `which` | 6 `pauses` | 7 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.23 ± 0.01<br>0.22 ± 0.01 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.13 ± 0.00<br>0.12 ± 0.00 | 0.08 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.18 ± 0.00<br>0.18 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.08 ± 0.00<br>0.11 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.14 ± 0.00<br>0.13 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.91 ± 0.05<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.06 ± 0.05<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.05 ± 0.00<br>0.04 ± 0.00 | 0.01 ± 0.00<br>0.05 ± 0.00 | 0.02 ± 0.00<br>0.03 ± 0.00 | 0.28 ± 0.02<br>0.32 ± 0.02 | 0.50 ± 0.03<br>0.34 ± 0.02 | 0.13 ± 0.02<br>0.21 ± 0.03 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 1.00 ± 0.00<br>0.97 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>0.98 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>1.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.15 ± 0.23 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.85 ± 0.23 | 0.00 / 0.00 / 1.00<br>0.08 / 0.92 / 0.00 |

![attention, C2-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C2-trained_bare_verb_into_adj_offset0.png)

### C2-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who kicks dog which pauses touches tiger who waits <sep> pauses which dog kicks who iguana waits who tiger touches`
- counterfactual: `<bos> iguana who zany dog which pauses touches watches tiger who waits <sep> pauses which zany dog touches who iguana waits who tiger watches`

The swapped word is at position 3 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 7 (`touches`). The M2 reading position is 14 in the original and 16 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.13 ± 0.04<br>0.00 / 0.02 / 0.98 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.13 ± 0.04<br>0.00 / 0.02 / 0.98 | 0.00 ± 0.00 / 0.13 ± 0.04<br>0.00 / 0.02 / 0.98 | 0.00 ± 0.00 / 0.13 ± 0.04<br>0.00 / 0.02 / 0.98 | 0.00 ± 0.00 / 0.13 ± 0.04<br>0.00 / 0.02 / 0.98 | 0.00 ± 0.00 / 0.13 ± 0.04<br>0.00 / 0.02 / 0.98 |
| L1H1 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.12 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.89 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.04 ± 0.01 / 0.68 ± 0.08<br>0.00 / 1.00 / 0.00 | 0.87 ± 0.02 / 0.02 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.75 ± 0.06 / 0.16 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.89 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.09 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.89 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.95 ± 0.03 / 0.04 ± 0.03<br>1.00 / 0.00 / 0.00 | 0.80 ± 0.11 / 0.20 ± 0.11<br>0.98 / 0.02 / 0.00 | 0.00 ± 0.00 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 14 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 7 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 7 | 0.07 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 2 | 7 | 0.12 ± 0.09 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 3 | 0.48 ± 0.13 | partial | 0.02 / 0.05 / 0.94 |
| swapped word patched after Layer 1 | 3 | 0.49 ± 0.13 | partial | 0.02 / 0.03 / 0.95 |
| swapped word patched after Layer 2 | 3 | 0.38 ± 0.12 | partial | 0.45 / 0.06 / 0.48 |

**(b) Attention from the shared verb** (position 7, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `kicks` / `zany` (swapped word) | 4 `dog` | 5 `which` | 6 `pauses` | 7 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.22 ± 0.01<br>0.23 ± 0.01 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.12 ± 0.00<br>0.13 ± 0.00 | 0.11 ± 0.00<br>0.08 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.18 ± 0.00<br>0.18 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.11 ± 0.00<br>0.08 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.13 ± 0.00<br>0.14 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.91 ± 0.05 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.06 ± 0.05 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.00<br>0.05 ± 0.00 | 0.05 ± 0.00<br>0.01 ± 0.00 | 0.03 ± 0.00<br>0.02 ± 0.00 | 0.32 ± 0.02<br>0.28 ± 0.02 | 0.34 ± 0.02<br>0.50 ± 0.03 | 0.21 ± 0.03<br>0.13 ± 0.02 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.97 ± 0.01<br>1.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.98 ± 0.01<br>0.99 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.15 ± 0.23<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.85 ± 0.23<br>0.00 ± 0.00 | 0.08 / 0.92 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C2-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C2-trained_bare_adj_into_verb_offset0.png)

### C2-trained, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who zany dog which pauses touches watches this tiger who waits <sep> this pauses which zany dog touches who iguana this waits who tiger watches`
- counterfactual: `<bos> this iguana who kicks dog which pauses touches this tiger who waits <sep> this pauses which dog kicks who iguana this waits who tiger touches`

The swapped word is at position 4 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 8 (`touches`). The M2 reading position is 19 in the original and 17 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.06 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.06 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.02 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.03 ± 0.01 / 0.72 ± 0.06<br>0.00 / 1.00 / 0.00 | 0.92 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.11 ± 0.02 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.11 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.01 / 0.72 ± 0.06<br>0.00 / 1.00 / 0.00 | 0.79 ± 0.05 / 0.16 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.78 ± 0.05 / 0.16 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.03 ± 0.01 / 0.72 ± 0.06<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.01 / 0.48 ± 0.11<br>0.00 / 0.61 / 0.39 | 0.01 ± 0.01 / 0.47 ± 0.13<br>0.00 / 0.50 / 0.50 | 0.01 ± 0.01 / 0.30 ± 0.11<br>0.00 / 0.14 / 0.86 | 0.70 ± 0.12 / 0.30 ± 0.12<br>0.92 / 0.08 / 0.00 | 0.70 ± 0.13 / 0.30 ± 0.13<br>0.92 / 0.08 / 0.00 | 0.71 ± 0.14 / 0.29 ± 0.14<br>0.89 / 0.11 / 0.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 19 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 8 | 0.21 ± 0.12 | partial | 0.53 / 0.00 / 0.47 |
| shared verb patched after Layer 1 | 8 | 0.20 ± 0.12 | partial | 0.53 / 0.00 / 0.47 |
| shared verb patched after Layer 2 | 8 | 0.14 ± 0.11 | none | 0.67 / 0.00 / 0.33 |
| swapped word patched after Layer 0 | 4 | 0.76 ± 0.12 | carries | 0.03 / 0.97 / 0.00 |
| swapped word patched after Layer 1 | 4 | 0.76 ± 0.12 | carries | 0.03 / 0.97 / 0.00 |
| swapped word patched after Layer 2 | 4 | 0.45 ± 0.14 | partial | 0.62 / 0.38 / 0.00 |

**(b) Attention from the shared verb** (position 8, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `zany` / `kicks` (swapped word) | 5 `dog` | 6 `which` | 7 `pauses` | 8 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.21 ± 0.01<br>0.20 ± 0.01 | 0.08 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.07 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.16 ± 0.00<br>0.16 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.07 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.95 ± 0.02<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.99 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.04 ± 0.00<br>0.04 ± 0.00 | 0.01 ± 0.00<br>0.05 ± 0.00 | 0.02 ± 0.00<br>0.03 ± 0.00 | 0.27 ± 0.02<br>0.29 ± 0.01 | 0.52 ± 0.03<br>0.37 ± 0.03 | 0.13 ± 0.02<br>0.20 ± 0.03 | 0.00 / 0.00 / 1.00<br>0.00 / 0.02 / 0.98 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 1.00 ± 0.00<br>0.97 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>0.99 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.99 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.01 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.47 ± 0.33 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.53 ± 0.33 | 0.00 / 0.00 / 1.00<br>0.50 / 0.50 / 0.00 |

![attention, C2-trained, det, verb_into_adj (verb sentence copied into adjective sentence)](attention_C2-trained_det_verb_into_adj_offset0.png)

### C2-trained, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who kicks dog which pauses touches this tiger who waits <sep> this pauses which dog kicks who iguana this waits who tiger touches`
- counterfactual: `<bos> this iguana who zany dog which pauses touches watches this tiger who waits <sep> this pauses which zany dog touches who iguana this waits who tiger watches`

The swapped word is at position 4 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 8 (`touches`). The M2 reading position is 17 in the original and 19 in the counterfactual; both hold the noun `dog`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.06 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.06 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.06 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.06 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.06 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.06 ± 0.02<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.02 ± 0.00 / 0.04 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.13 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.05 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.92 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.03 ± 0.01 / 0.72 ± 0.06<br>0.00 / 1.00 / 0.00 | 0.89 ± 0.02 / 0.02 ± 0.01<br>1.00 / 0.00 / 0.00 | 0.78 ± 0.05 / 0.15 ± 0.04<br>1.00 / 0.00 / 0.00 | 0.92 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.08 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.09 ± 0.01 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.92 ± 0.02 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.89 ± 0.06 / 0.11 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.68 ± 0.13 / 0.32 ± 0.13<br>0.88 / 0.12 / 0.00 | 0.00 ± 0.00 / 0.05 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.06 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.04 ± 0.03<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 17 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 1 | 8 | 0.10 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| shared verb patched after Layer 2 | 8 | 0.20 ± 0.12 | partial | 0.98 / 0.02 / 0.00 |
| swapped word patched after Layer 0 | 4 | 0.50 ± 0.15 | carries | 0.00 / 0.05 / 0.95 |
| swapped word patched after Layer 1 | 4 | 0.50 ± 0.14 | carries | 0.00 / 0.05 / 0.95 |
| swapped word patched after Layer 2 | 4 | 0.38 ± 0.13 | partial | 0.48 / 0.09 / 0.42 |

**(b) Attention from the shared verb** (position 8, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `kicks` / `zany` (swapped word) | 5 `dog` | 6 `which` | 7 `pauses` | 8 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.20 ± 0.01<br>0.21 ± 0.01 | 0.07 ± 0.00<br>0.08 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.12 ± 0.00<br>0.12 ± 0.00 | 0.10 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.16 ± 0.00<br>0.16 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.10 ± 0.00<br>0.07 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.13 ± 0.00<br>0.13 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.95 ± 0.02 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>0.01 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.00<br>0.04 ± 0.00 | 0.05 ± 0.00<br>0.01 ± 0.00 | 0.03 ± 0.00<br>0.02 ± 0.00 | 0.29 ± 0.01<br>0.27 ± 0.02 | 0.37 ± 0.03<br>0.52 ± 0.03 | 0.20 ± 0.03<br>0.13 ± 0.02 | 0.00 / 0.02 / 0.98<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.97 ± 0.01<br>1.00 ± 0.00 | 0.00 / 1.00 / 0.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.00<br>0.99 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.99 ± 0.01<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.47 ± 0.33<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.53 ± 0.33<br>0.00 ± 0.00 | 0.50 / 0.50 / 0.00<br>0.00 / 0.00 / 1.00 |

![attention, C2-trained, det, adj_into_verb (adjective sentence copied into verb sentence)](attention_C2-trained_det_adj_into_verb_offset0.png)

### C3-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who lifts dog which zany tiger touches watches jaguar who waits <sep> zany tiger touches which dog lifts who iguana waits who jaguar watches`
- counterfactual: `<bos> iguana who lifts dog which kicks tiger touches jaguar who waits <sep> tiger kicks which dog lifts who iguana waits who jaguar touches`

The swapped word is at position 6 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 8 (`touches`). The M2 reading position is 15 in the original and 13 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.16 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.14 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.01 ± 0.00 / 0.87 ± 0.05<br>0.00 / 1.00 / 0.00 | 0.94 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.03 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.87 ± 0.05<br>0.00 / 1.00 / 0.00 | 0.76 ± 0.06 / 0.20 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.69 ± 0.06 / 0.27 ± 0.07<br>0.98 / 0.02 / 0.00 | 0.01 ± 0.00 / 0.87 ± 0.05<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.08 ± 0.04 / 0.24 ± 0.10<br>0.00 / 0.23 / 0.77 | 0.08 ± 0.03 / 0.15 ± 0.07<br>0.00 / 0.02 / 0.98 | 0.07 ± 0.03 / 0.07 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.76 ± 0.09 / 0.24 ± 0.09<br>0.98 / 0.02 / 0.00 | 0.69 ± 0.11 / 0.31 ± 0.11<br>0.95 / 0.05 / 0.00 | 0.66 ± 0.11 / 0.34 ± 0.11<br>0.92 / 0.08 / 0.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 15 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 8 | 0.29 ± 0.13 | partial | 0.66 / 0.02 / 0.33 |
| shared verb patched after Layer 1 | 8 | 0.36 ± 0.13 | partial | 0.34 / 0.05 / 0.61 |
| shared verb patched after Layer 2 | 8 | 0.10 ± 0.06 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 6 | 0.81 ± 0.10 | carries | 0.02 / 0.98 / 0.00 |
| swapped word patched after Layer 1 | 6 | 0.72 ± 0.12 | carries | 0.06 / 0.94 / 0.00 |
| swapped word patched after Layer 2 | 6 | 0.36 ± 0.11 | partial | 0.91 / 0.09 / 0.00 |

**(b) Attention from the shared verb** (position 8, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `lifts` | 4 `dog` | 5 `which` | 6 `zany` / `kicks` (swapped word) | 7 `tiger` | 8 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.21 ± 0.01<br>0.20 ± 0.01 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.12 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.07 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.16 ± 0.00<br>0.16 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.07 ± 0.00<br>0.10 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.66 ± 0.12<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.19 ± 0.07<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.10 ± 0.07<br>1.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.06 ± 0.00<br>0.03 ± 0.00 | 0.07 ± 0.01<br>0.04 ± 0.00 | 0.02 ± 0.00<br>0.03 ± 0.00 | 0.43 ± 0.02<br>0.28 ± 0.02 | 0.08 ± 0.02<br>0.24 ± 0.02 | 0.11 ± 0.01<br>0.10 ± 0.01 | 0.22 ± 0.02<br>0.26 ± 0.03 | 0.00 / 0.00 / 1.00<br>0.08 / 0.22 / 0.70 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.00<br>0.00 ± 0.00 | 0.58 ± 0.04<br>0.01 ± 0.00 | 0.30 ± 0.03<br>0.02 ± 0.01 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.05 ± 0.02<br>0.95 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.98 ± 0.00<br>0.96 ± 0.01 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>1.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.18 ± 0.26 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.82 ± 0.27 | 0.00 / 0.00 / 1.00<br>0.00 / 0.88 / 0.12 |

![attention, C3-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)](attention_C3-trained_bare_verb_into_adj_offset0.png)

### C3-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who lifts dog which kicks tiger touches jaguar who waits <sep> tiger kicks which dog lifts who iguana waits who jaguar touches`
- counterfactual: `<bos> iguana who lifts dog which zany tiger touches watches jaguar who waits <sep> zany tiger touches which dog lifts who iguana waits who jaguar watches`

The swapped word is at position 6 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 8 (`touches`). The M2 reading position is 13 in the original and 15 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.00 / 0.06 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.16 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.03 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.16 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.16 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.16 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.16 ± 0.04<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.16 ± 0.04<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.94 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.01 ± 0.00 / 0.87 ± 0.05<br>0.00 / 1.00 / 0.00 | 0.71 ± 0.07 / 0.24 ± 0.07<br>1.00 / 0.00 / 0.00 | 0.68 ± 0.07 / 0.29 ± 0.07<br>0.98 / 0.02 / 0.00 | 0.94 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.07 ± 0.03 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.03 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.94 ± 0.01 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.72 ± 0.10 / 0.28 ± 0.10<br>0.97 / 0.03 / 0.00 | 0.67 ± 0.11 / 0.33 ± 0.11<br>0.94 / 0.06 / 0.00 | 0.69 ± 0.10 / 0.31 ± 0.10<br>0.95 / 0.05 / 0.00 | 0.05 ± 0.02 / 0.09 ± 0.06<br>0.00 / 0.00 / 1.00 | 0.06 ± 0.02 / 0.05 ± 0.03<br>0.00 / 0.00 / 1.00 | 0.08 ± 0.03 / 0.05 ± 0.03<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 13 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 8 | 0.24 ± 0.12 | partial | 0.97 / 0.03 / 0.00 |
| shared verb patched after Layer 1 | 8 | 0.30 ± 0.12 | partial | 0.94 / 0.06 / 0.00 |
| shared verb patched after Layer 2 | 8 | 0.16 ± 0.08 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 6 | 0.55 ± 0.14 | carries | 0.02 / 0.09 / 0.89 |
| swapped word patched after Layer 1 | 6 | 0.52 ± 0.13 | carries | 0.00 / 0.02 / 0.98 |
| swapped word patched after Layer 2 | 6 | 0.25 ± 0.11 | partial | 0.91 / 0.00 / 0.09 |

**(b) Attention from the shared verb** (position 8, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `iguana` | 2 `who` | 3 `lifts` | 4 `dog` | 5 `which` | 6 `kicks` / `zany` (swapped word) | 7 `tiger` | 8 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.20 ± 0.01<br>0.21 ± 0.01 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.12 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.16 ± 0.00<br>0.16 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.07 ± 0.00 | 0.11 ± 0.00<br>0.11 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.66 ± 0.12 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.19 ± 0.07 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.10 ± 0.07 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.00<br>0.06 ± 0.00 | 0.04 ± 0.00<br>0.07 ± 0.01 | 0.03 ± 0.00<br>0.02 ± 0.00 | 0.28 ± 0.02<br>0.43 ± 0.02 | 0.24 ± 0.02<br>0.08 ± 0.02 | 0.10 ± 0.01<br>0.11 ± 0.01 | 0.26 ± 0.03<br>0.22 ± 0.02 | 0.08 / 0.22 / 0.70<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.00 | 0.01 ± 0.00<br>0.58 ± 0.04 | 0.02 ± 0.01<br>0.30 ± 0.03 | 0.00 ± 0.00<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.95 ± 0.01<br>0.05 ± 0.02 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.96 ± 0.01<br>0.98 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.18 ± 0.26<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.82 ± 0.27<br>0.00 ± 0.00 | 0.00 / 0.88 / 0.12<br>0.00 / 0.00 / 1.00 |

![attention, C3-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C3-trained_bare_adj_into_verb_offset0.png)

### C3-trained, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who lifts the dog which zany tiger touches watches the jaguar who waits <sep> this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`
- counterfactual: `<bos> this iguana who lifts the dog which kicks tiger touches the jaguar who waits <sep> this the tiger kicks which dog lifts who iguana the waits who jaguar touches`

The swapped word is at position 8 (`zany` in the original, `kicks` in the counterfactual) and the shared verb at position 10 (`touches`). The M2 reading position is 20 in the original and 18 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.05 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.98 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.03 ± 0.02 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.84 ± 0.05 / 0.15 ± 0.04<br>1.00 / 0.00 / 0.00 | 0.71 ± 0.06 / 0.28 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.03 ± 0.02 / 0.47 ± 0.12<br>0.00 / 0.83 / 0.17 | 0.05 ± 0.03 / 0.34 ± 0.11<br>0.00 / 0.55 / 0.45 | 0.05 ± 0.03 / 0.17 ± 0.08<br>0.00 / 0.06 / 0.94 | 0.77 ± 0.08 / 0.23 ± 0.08<br>1.00 / 0.00 / 0.00 | 0.64 ± 0.11 / 0.36 ± 0.11<br>0.94 / 0.06 / 0.00 | 0.61 ± 0.11 / 0.39 ± 0.11<br>0.89 / 0.11 / 0.00 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 20 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 10 | 0.17 ± 0.10 | none | 0.83 / 0.00 / 0.17 |
| shared verb patched after Layer 1 | 10 | 0.23 ± 0.11 | partial | 0.83 / 0.00 / 0.17 |
| shared verb patched after Layer 2 | 10 | 0.07 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 8 | 0.85 ± 0.07 | carries | 0.00 / 1.00 / 0.00 |
| swapped word patched after Layer 1 | 8 | 0.70 ± 0.11 | carries | 0.06 / 0.94 / 0.00 |
| swapped word patched after Layer 2 | 8 | 0.32 ± 0.09 | partial | 1.00 / 0.00 / 0.00 |

**(b) Attention from the shared verb** (position 10, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `lifts` | 5 `the` | 6 `dog` | 7 `which` | 8 `zany` / `kicks` (swapped word) | 9 `tiger` | 10 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.18 ± 0.01<br>0.18 ± 0.01 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.11 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.06 ± 0.00<br>0.09 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.08 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.06 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.83 ± 0.06<br>0.01 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.11 ± 0.04<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.01<br>0.99 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L1H1 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.06 ± 0.00<br>0.04 ± 0.00 | 0.07 ± 0.01<br>0.05 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.02 ± 0.00<br>0.02 ± 0.00 | 0.41 ± 0.02<br>0.27 ± 0.01 | 0.06 ± 0.01<br>0.26 ± 0.02 | 0.13 ± 0.01<br>0.11 ± 0.01 | 0.22 ± 0.02<br>0.21 ± 0.03 | 0.00 / 0.00 / 1.00<br>0.36 / 0.06 / 0.58 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.00<br>0.00 ± 0.00 | 0.55 ± 0.04<br>0.01 ± 0.00 | 0.03 ± 0.01<br>0.00 ± 0.00 | 0.32 ± 0.04<br>0.02 ± 0.01 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.05 ± 0.01<br>0.95 ± 0.01 | 0.00 / 0.00 / 1.00<br>0.00 / 1.00 / 0.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.01 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.98 ± 0.00<br>0.97 ± 0.01 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.00 ± 0.00<br>0.98 ± 0.03 | 0.00 ± 0.00<br>0.02 ± 0.03 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.82 ± 0.25 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 1.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.18 ± 0.25 | 0.00 / 0.00 / 1.00<br>0.00 / 0.09 / 0.91 |

![attention, C3-trained, det, verb_into_adj (verb sentence copied into adjective sentence)](attention_C3-trained_det_verb_into_adj_offset0.png)

### C3-trained, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who lifts the dog which kicks tiger touches the jaguar who waits <sep> this the tiger kicks which dog lifts who iguana the waits who jaguar touches`
- counterfactual: `<bos> this iguana who lifts the dog which zany tiger touches watches the jaguar who waits <sep> this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`

The swapped word is at position 8 (`kicks` in the original, `zany` in the counterfactual) and the shared verb at position 10 (`touches`). The M2 reading position is 18 in the original and 20 in the counterfactual; both hold the noun `tiger`.

**(a) Attention from the M2 reading position.** Each cell: the attention weight on the swapped word / on the shared verb (mean ± standard deviation over the kept pairs); under it the share of the kept pairs whose largest weight is on the swapped word / on the shared verb / elsewhere. The counterfactual is queried at its own M2 reading position, every other run at the original's.

| Head | original | counterfactual | shared verb patched after Layer 0 | shared verb patched after Layer 1 | shared verb patched after Layer 2 | swapped word patched after Layer 0 | swapped word patched after Layer 1 | swapped word patched after Layer 2 |
|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.03 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.05 ± 0.00 / 0.05 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.01<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.07 ± 0.02<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.02 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.01 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.01 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.98 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 0.95 ± 0.01<br>0.00 / 1.00 / 0.00 | 0.80 ± 0.06 / 0.18 ± 0.05<br>1.00 / 0.00 / 0.00 | 0.71 ± 0.06 / 0.28 ± 0.06<br>1.00 / 0.00 / 0.00 | 0.98 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.04 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.04 ± 0.02 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.98 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.00 / 0.00 ± 0.00<br>1.00 / 0.00 / 0.00 | 0.00 ± 0.00 / 1.00 ± 0.00<br>0.00 / 1.00 / 0.00 | 0.71 ± 0.10 / 0.29 ± 0.10<br>0.95 / 0.05 / 0.00 | 0.61 ± 0.11 / 0.39 ± 0.11<br>0.86 / 0.14 / 0.00 | 0.63 ± 0.11 / 0.37 ± 0.11<br>0.91 / 0.09 / 0.00 | 0.02 ± 0.01 / 0.43 ± 0.15<br>0.00 / 0.44 / 0.56 | 0.04 ± 0.02 / 0.20 ± 0.09<br>0.00 / 0.08 / 0.92 | 0.05 ± 0.02 / 0.19 ± 0.10<br>0.00 / 0.03 / 0.97 |
| L3H1 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 | 0.00 ± 0.00 / 0.00 ± 0.00<br>0.00 / 0.00 / 1.00 |

M2 of the intervened runs (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual):

| Run | Patched position | M2 at position 18 (mean ± std) | Verdict | Top prediction there: original's word / counterfactual's word / another word |
|---|---|---|---|---|
| shared verb patched after Layer 0 | 10 | 0.21 ± 0.10 | partial | 0.98 / 0.02 / 0.00 |
| shared verb patched after Layer 1 | 10 | 0.32 ± 0.12 | partial | 0.91 / 0.09 / 0.00 |
| shared verb patched after Layer 2 | 10 | 0.18 ± 0.08 | none | 1.00 / 0.00 / 0.00 |
| swapped word patched after Layer 0 | 8 | 0.75 ± 0.12 | carries | 0.00 / 0.73 / 0.27 |
| swapped word patched after Layer 1 | 8 | 0.61 ± 0.13 | carries | 0.02 / 0.34 / 0.64 |
| swapped word patched after Layer 2 | 8 | 0.33 ± 0.12 | partial | 0.84 / 0.09 / 0.06 |

**(b) Attention from the shared verb** (position 10, the same in both sentences), unpatched. Each cell: the weight in the original and, under it, in the counterfactual (mean ± standard deviation over the kept pairs). The last column is the share of the kept pairs whose largest weight is on the swapped word / on the shared verb itself / elsewhere, in the same two lines.

| Head | 0 `<bos>` | 1 `this` | 2 `iguana` | 3 `who` | 4 `lifts` | 5 `the` | 6 `dog` | 7 `which` | 8 `kicks` / `zany` (swapped word) | 9 `tiger` | 10 `touches` (shared verb, the query) | Largest weight on swapped word / query / elsewhere |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.18 ± 0.01<br>0.18 ± 0.01 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.10 ± 0.00<br>0.11 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.06 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.06 ± 0.00 | 0.08 ± 0.00<br>0.08 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L0H1 | 0.14 ± 0.00<br>0.14 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.08 ± 0.00<br>0.09 ± 0.00 | 0.07 ± 0.00<br>0.07 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.06 ± 0.00 | 0.10 ± 0.00<br>0.10 ± 0.00 | 0.09 ± 0.00<br>0.09 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L1H0 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.01 ± 0.01<br>0.83 ± 0.06 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.11 ± 0.04 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.99 ± 0.01<br>0.01 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L1H1 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.00 ± 0.00 | 0.04 ± 0.00<br>0.06 ± 0.00 | 0.05 ± 0.00<br>0.07 ± 0.01 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.02 ± 0.00<br>0.02 ± 0.00 | 0.27 ± 0.01<br>0.41 ± 0.02 | 0.26 ± 0.02<br>0.06 ± 0.01 | 0.11 ± 0.01<br>0.13 ± 0.01 | 0.21 ± 0.03<br>0.22 ± 0.02 | 0.36 / 0.06 / 0.58<br>0.00 / 0.00 / 1.00 |
| L2H0 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.02 ± 0.00 | 0.01 ± 0.00<br>0.55 ± 0.04 | 0.00 ± 0.00<br>0.03 ± 0.01 | 0.02 ± 0.01<br>0.32 ± 0.04 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.01 ± 0.00<br>0.01 ± 0.00 | 0.95 ± 0.01<br>0.05 ± 0.01 | 0.00 / 1.00 / 0.00<br>0.00 / 0.00 / 1.00 |
| L2H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.02 ± 0.01<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.97 ± 0.01<br>0.98 ± 0.00 | 0.00 ± 0.00<br>0.01 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H0 | 0.98 ± 0.03<br>0.00 ± 0.00 | 0.02 ± 0.03<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 / 0.00 / 1.00<br>0.00 / 0.00 / 1.00 |
| L3H1 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.82 ± 0.25<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>0.00 ± 0.00 | 0.00 ± 0.00<br>1.00 ± 0.00 | 0.18 ± 0.25<br>0.00 ± 0.00 | 0.00 / 0.09 / 0.91<br>0.00 / 0.00 / 1.00 |

![attention, C3-trained, det, adj_into_verb (adjective sentence copied into verb sentence)](attention_C3-trained_det_adj_into_verb_offset0.png)

## Checks, every grid

The weights from a query over the positions 0 to the query add up to 1, and so do the groups of positions. M2 of an intervened run is the cell of the saved residual grid at the same position and site.

| Grid | Largest distance from 1 of the weights over positions 0 to the query | The same over the groups | Largest difference of M2 from the saved residual grid |
|---|---|---|---|
| C1_bare_verb_into_adj_offset0 | not reported | not reported | not reported |
| C1_bare_verb_into_adj_offset50 | 1.7e-07 | 1.5e-07 | 5.4e-08 |
| C1_bare_verb_into_adj_offset99 | 1.7e-07 | 1.7e-07 | 2.9e-08 |
| C1_bare_adj_into_verb_offset0 | not reported | not reported | not reported |
| C1_bare_adj_into_verb_offset50 | 1.7e-07 | 1.5e-07 | 5.9e-08 |
| C1_bare_adj_into_verb_offset99 | 1.7e-07 | 1.6e-07 | 5.7e-08 |
| C1_det_verb_into_adj_offset0 | not reported | not reported | not reported |
| C1_det_verb_into_adj_offset50 | 1.7e-07 | 1.7e-07 | 2.9e-08 |
| C1_det_verb_into_adj_offset99 | 1.9e-07 | 1.8e-07 | 2.8e-08 |
| C1_det_adj_into_verb_offset0 | not reported | not reported | not reported |
| C1_det_adj_into_verb_offset50 | 1.7e-07 | 1.7e-07 | 2.9e-08 |
| C1_det_adj_into_verb_offset99 | 1.9e-07 | 2.0e-07 | 3.0e-08 |
| C2_bare_verb_into_adj_offset0 | 2.0e-07 | 2.0e-07 | 2.9e-08 |
| C2_bare_verb_into_adj_offset50 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C2_bare_verb_into_adj_offset99 | 2.1e-07 | 2.1e-07 | 3.0e-08 |
| C2_bare_adj_into_verb_offset0 | 2.5e-07 | 2.5e-07 | 3.0e-08 |
| C2_bare_adj_into_verb_offset50 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C2_bare_adj_into_verb_offset99 | 2.4e-07 | 2.4e-07 | 3.0e-08 |
| C2_det_verb_into_adj_offset0 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C2_det_verb_into_adj_offset50 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C2_det_verb_into_adj_offset99 | 2.1e-07 | 2.1e-07 | 3.0e-08 |
| C2_det_adj_into_verb_offset0 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C2_det_adj_into_verb_offset50 | 2.5e-07 | 2.5e-07 | 2.9e-08 |
| C2_det_adj_into_verb_offset99 | 2.1e-07 | 2.1e-07 | 2.9e-08 |
| C3_bare_verb_into_adj_offset0 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C3_bare_verb_into_adj_offset50 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C3_bare_verb_into_adj_offset99 | 1.8e-07 | 1.8e-07 | 3.0e-08 |
| C3_bare_adj_into_verb_offset0 | 1.8e-07 | 1.8e-07 | 3.0e-08 |
| C3_bare_adj_into_verb_offset50 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C3_bare_adj_into_verb_offset99 | 1.8e-07 | 1.8e-07 | 2.8e-08 |
| C3_det_verb_into_adj_offset0 | 2.5e-07 | 2.5e-07 | 2.9e-08 |
| C3_det_verb_into_adj_offset50 | 1.9e-07 | 1.9e-07 | 3.0e-08 |
| C3_det_verb_into_adj_offset99 | 2.3e-07 | 2.3e-07 | 3.0e-08 |
| C3_det_adj_into_verb_offset0 | 2.5e-07 | 2.5e-07 | 5.9e-08 |
| C3_det_adj_into_verb_offset50 | 1.9e-07 | 1.8e-07 | 4.7e-08 |
| C3_det_adj_into_verb_offset99 | 2.3e-07 | 2.3e-07 | 3.6e-08 |
| C4_bare_verb_into_adj_offset0 | 2.1e-07 | 2.1e-07 | 2.9e-08 |
| C4_bare_verb_into_adj_offset50 | 2.0e-07 | 2.0e-07 | 2.9e-08 |
| C4_bare_verb_into_adj_offset99 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C4_bare_adj_into_verb_offset0 | 2.1e-07 | 2.1e-07 | 5.8e-08 |
| C4_bare_adj_into_verb_offset50 | 2.0e-07 | 2.0e-07 | 4.6e-08 |
| C4_bare_adj_into_verb_offset99 | 2.0e-07 | 2.0e-07 | 2.9e-08 |
| C4_det_verb_into_adj_offset0 | 1.8e-07 | 1.8e-07 | 3.0e-08 |
| C4_det_verb_into_adj_offset50 | 1.9e-07 | 1.9e-07 | 2.9e-08 |
| C4_det_verb_into_adj_offset99 | 2.0e-07 | 2.1e-07 | 3.0e-08 |
| C4_det_adj_into_verb_offset0 | 1.8e-07 | 1.8e-07 | 5.5e-08 |
| C4_det_adj_into_verb_offset50 | 1.9e-07 | 1.9e-07 | 5.9e-08 |
| C4_det_adj_into_verb_offset99 | 1.9e-07 | 2.1e-07 | 5.9e-08 |
| C5_bare_verb_into_adj_offset0 | 2.2e-07 | 2.7e-07 | 3.0e-08 |
| C5_bare_verb_into_adj_offset50 | 2.0e-07 | 2.7e-07 | 3.0e-08 |
| C5_bare_verb_into_adj_offset99 | 2.4e-07 | 2.3e-07 | 3.0e-08 |
| C5_bare_adj_into_verb_offset0 | 2.2e-07 | 2.6e-07 | 5.4e-08 |
| C5_bare_adj_into_verb_offset50 | 2.0e-07 | 2.1e-07 | 5.7e-08 |
| C5_bare_adj_into_verb_offset99 | 2.1e-07 | 2.8e-07 | 5.0e-08 |
| C5_det_verb_into_adj_offset0 | 2.4e-07 | 3.1e-07 | 3.0e-08 |
| C5_det_verb_into_adj_offset50 | 2.3e-07 | 2.8e-07 | 2.9e-08 |
| C5_det_verb_into_adj_offset99 | 2.3e-07 | 2.3e-07 | 2.9e-08 |
| C5_det_adj_into_verb_offset0 | 2.0e-07 | 2.5e-07 | 5.8e-08 |
| C5_det_adj_into_verb_offset50 | 2.3e-07 | 2.6e-07 | 5.7e-08 |
| C5_det_adj_into_verb_offset99 | 2.3e-07 | 2.3e-07 | 5.4e-08 |
| C1-trained_bare_verb_into_adj_offset0 | 2.2e-07 | 2.6e-07 | 3.0e-08 |
| C1-trained_bare_verb_into_adj_offset50 | 1.8e-07 | 2.1e-07 | 2.9e-08 |
| C1-trained_bare_verb_into_adj_offset99 | 2.2e-07 | 2.2e-07 | 3.0e-08 |
| C1-trained_bare_adj_into_verb_offset0 | 2.1e-07 | 2.5e-07 | 3.0e-08 |
| C1-trained_bare_adj_into_verb_offset50 | 1.9e-07 | 2.0e-07 | 2.9e-08 |
| C1-trained_bare_adj_into_verb_offset99 | 2.2e-07 | 2.2e-07 | 2.9e-08 |
| C1-trained_det_verb_into_adj_offset0 | 2.4e-07 | 2.4e-07 | 3.0e-08 |
| C1-trained_det_verb_into_adj_offset50 | 2.1e-07 | 2.5e-07 | 3.0e-08 |
| C1-trained_det_verb_into_adj_offset99 | 2.3e-07 | 3.2e-07 | 3.0e-08 |
| C1-trained_det_adj_into_verb_offset0 | 2.4e-07 | 2.4e-07 | 3.0e-08 |
| C1-trained_det_adj_into_verb_offset50 | 2.1e-07 | 2.5e-07 | 2.9e-08 |
| C1-trained_det_adj_into_verb_offset99 | 2.1e-07 | 2.6e-07 | 3.0e-08 |
| C2-trained_bare_verb_into_adj_offset0 | 1.8e-07 | 2.1e-07 | 3.0e-08 |
| C2-trained_bare_verb_into_adj_offset50 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C2-trained_bare_verb_into_adj_offset99 | 1.9e-07 | 1.9e-07 | 3.0e-08 |
| C2-trained_bare_adj_into_verb_offset0 | 2.1e-07 | 2.1e-07 | 2.9e-08 |
| C2-trained_bare_adj_into_verb_offset50 | 2.1e-07 | 2.1e-07 | 3.0e-08 |
| C2-trained_bare_adj_into_verb_offset99 | 2.0e-07 | 2.0e-07 | 2.9e-08 |
| C2-trained_det_verb_into_adj_offset0 | 2.8e-07 | 2.8e-07 | 3.0e-08 |
| C2-trained_det_verb_into_adj_offset50 | 2.1e-07 | 2.1e-07 | 3.0e-08 |
| C2-trained_det_verb_into_adj_offset99 | 2.1e-07 | 2.1e-07 | 2.9e-08 |
| C2-trained_det_adj_into_verb_offset0 | 2.8e-07 | 2.8e-07 | 2.9e-08 |
| C2-trained_det_adj_into_verb_offset50 | 2.1e-07 | 2.1e-07 | 3.0e-08 |
| C2-trained_det_adj_into_verb_offset99 | 2.2e-07 | 2.2e-07 | 3.0e-08 |
| C3-trained_bare_verb_into_adj_offset0 | 1.9e-07 | 1.9e-07 | 3.0e-08 |
| C3-trained_bare_verb_into_adj_offset50 | 1.9e-07 | 2.0e-07 | 3.0e-08 |
| C3-trained_bare_verb_into_adj_offset99 | 1.8e-07 | 1.9e-07 | 3.0e-08 |
| C3-trained_bare_adj_into_verb_offset0 | 1.9e-07 | 1.9e-07 | 3.0e-08 |
| C3-trained_bare_adj_into_verb_offset50 | 1.8e-07 | 1.8e-07 | 3.0e-08 |
| C3-trained_bare_adj_into_verb_offset99 | 2.0e-07 | 1.7e-07 | 2.9e-08 |
| C3-trained_det_verb_into_adj_offset0 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C3-trained_det_verb_into_adj_offset50 | 2.0e-07 | 2.2e-07 | 3.0e-08 |
| C3-trained_det_verb_into_adj_offset99 | 2.5e-07 | 2.7e-07 | 3.0e-08 |
| C3-trained_det_adj_into_verb_offset0 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
| C3-trained_det_adj_into_verb_offset50 | 1.9e-07 | 2.0e-07 | 2.9e-08 |
| C3-trained_det_adj_into_verb_offset99 | 2.0e-07 | 2.0e-07 | 3.0e-08 |
