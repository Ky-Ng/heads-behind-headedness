# Experiment 5, seed 44: path patching

Written by `run_closure_paths.py` from `paths.json` (96 grids, step 75,000). Experiment 4's rule, with the one difference named below under "Which receivers are edge-patched": a receiver is the Q, K or V input of one head at one position, or the input of one MLP, and every patch is restricted to one query. A Q patch replaces that query's vector; a K patch at a position replaces the attention score from the query to that position only; a V patch at a position replaces that position's share of the head's output at the query only. A node patch replaces the receiver's input by the counterfactual's input at the aligned position. An edge patch swaps the output of one sender (the token embedding `emb`, the position embedding `pos` where the aligned position has another index, a lower head, a lower MLP) at the receiver's position. A receiver whose node patch reaches 0.2 is edge-patched; a head whose edge reaches 0.2 becomes a receiver read at its own query (its Q there, its K and V at the positions up to it), an MLP becomes its input, and the embeddings end a path (depth at most 4).

A value is the mean ± population standard deviation, over the kept pairs, of the normalized measurement: 0 = the original's value, 1 = the counterfactual's. A patch carries at a mean of at least 0.5 and is partial from 0.2. A pair is kept when the model translates both of its sentences at the offset of the run; a grid with fewer than 16 kept pairs is not reported.

- **P-M2**, every grid: scored by M2 at the original's M2 reading position, where the relative clause's noun has just been written. The counterfactual's inputs are taken at the aligned positions: the same index from the swapped word to the shared verb, `<sep>` for `<sep>`, the shared head-final words before the noun word by word, and the counterfactual's own M2 reading position for the original's. Positions without an aligned position get no receiver. The top prediction is given as the shares of the kept pairs for which it is the original's gold word / the counterfactual's gold word / another word.
- **P-M1**, where M1 is reported: scored by M1 at the shared verb, the query: in its tables "the reading position" is the shared verb. Every position has the same index in both runs.
- **Single patches do not add up.** A patch of one input of one head can stay near 0 where the same inputs of both heads together carry; the joint node patches are there for that, and the rule's recursion, which follows single patches, does not see it.
- **Which receivers are edge-patched.** Experiment 4 edge-patches every initial receiver. Here an initial receiver is edge-patched only when its node patch reaches 0.2, as a receiver the recursion reached; one below 0.2 has no edge patch.
- **What the edge tables and the tree are.** The recursion follows one sender at a time. Where the change of a receiver's input is spread over several senders, no single edge reaches 0.2 and the recursion stops there, although the node patch is large. The edge tables and the tree are therefore the routes that one edge carries alone, not every route; where they stop, the joint node patches and the score change are what there is to read.
- **The MLP inputs at the reading position are not a route of their own.** The input of a layer's MLP at the query is the stream there after that layer's heads, so it holds everything written at the query up to that layer, and what the heads moved there from the source positions with it. The input of the last MLP is nearly the whole final stream: a large node patch of it says that the decision has arrived at the query by then, not through what.
- **Key against value**: at one source position a head's K decides how much the query attends to that position, and its V decides what is copied from it.
- **Score change**, for a K receiver: the attention score from the query to the position in the original run and with the counterfactual's key, and the part of the change each sender's edge accounts for.

## Grids at offset 0

32 of 32 grids are reported.

### C1, bare, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `iguana who zany dog touches waits` -> `zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog touches tiger` -> `dog kicks who iguana tiger touches`.
- Swapped word at position 3, shared verb at position 5, `<sep>` at position 7 of the original (7 of the counterfactual), M2 reading position 9 of the original (8 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 9 → 8.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 6 (`waits`), 8 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 9 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 8)

Unpatched value of the measurement before it is normalized: -16.83 ± 3.30 in the original, +16.94 ± 3.23 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 7 (`<sep>`), 9 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@9 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 |
| 3 | the swapped word (position 3) | 0.02 ± 0.07 | 0.00 ± 0.00 | 0.02 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.12 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.50 ± 0.29 | carries | 0.47 / 0.53 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 9) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 9) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 9) | 0.00 ± 0.00 | +0.17 | -0.06 | -0.23 | -0.00 | +0.01 | +0.01 | -0.24 | – | – | – | – | – | – |
| K of L1H1@5 (query 9) | 0.00 ± 0.00 | +0.76 | +0.18 | -0.57 | +0.00 | -0.00 | -0.01 | -0.56 | – | – | – | – | – | – |
| K of L2H0@5 (query 9) | 0.00 ± 0.00 | +3.12 | +2.85 | -0.27 | -0.00 | -0.01 | -0.02 | -0.49 | -0.31 | -1.36 | +1.94 | – | – | – |
| K of L2H1@5 (query 9) | 0.00 ± 0.00 | +6.11 | +2.87 | -3.24 | -0.00 | -0.01 | -0.02 | -0.55 | +0.21 | -3.80 | +0.59 | – | – | – |
| K of L3H0@5 (query 9) | 0.00 ± 0.00 | +53.42 | +32.72 | -20.70 | -0.00 | -0.02 | -0.02 | -0.28 | -0.02 | -5.23 | -3.45 | -5.35 | -2.41 | -1.07 |
| K of L3H1@5 (query 9) | 0.00 ± 0.00 | -17.52 | -14.90 | +2.62 | -0.00 | +0.01 | +0.03 | +1.67 | +0.20 | -4.50 | -1.03 | -1.07 | +2.00 | +5.09 |
| K of L0H0@3 (query 9) | 0.00 ± 0.00 | -0.34 | +0.12 | +0.46 | +0.46 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 9) | 0.00 ± 0.00 | -0.15 | +0.10 | +0.24 | +0.24 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 9) | 0.00 ± 0.00 | -1.54 | -0.09 | +1.45 | +0.00 | +0.01 | +0.01 | +1.43 | – | – | – | – | – | – |
| K of L1H1@3 (query 9) | 0.00 ± 0.00 | +0.29 | +1.13 | +0.83 | -0.00 | -0.00 | -0.01 | +0.86 | – | – | – | – | – | – |
| K of L2H0@3 (query 9) | 0.00 ± 0.00 | -0.48 | -0.22 | +0.27 | -0.02 | +0.02 | -0.03 | +0.80 | -3.06 | +0.16 | +2.45 | – | – | – |
| K of L2H1@3 (query 9) | 0.00 ± 0.00 | +6.72 | +7.34 | +0.62 | +0.03 | +0.00 | -0.02 | +1.89 | -0.18 | +0.24 | -1.06 | – | – | – |
| K of L3H0@3 (query 9) | 0.02 ± 0.07 | +0.29 | +50.90 | +50.61 | +0.05 | -0.00 | +0.08 | +18.86 | +1.60 | +2.06 | +3.37 | +6.65 | +1.87 | +23.16 |
| K of L3H1@3 (query 9) | 0.00 ± 0.00 | -1.80 | -12.60 | -10.81 | +0.06 | +0.02 | +0.04 | -0.00 | +1.49 | +0.64 | -3.61 | -1.28 | +0.67 | -10.62 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@9**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@9: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.9e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_bare_verb_into_adj_offset0_m2](paths_C1_bare_verb_into_adj_offset0_m2.png)

![paths_C1_bare_verb_into_adj_offset0_m2_edges](paths_C1_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: +9.56 ± 0.05 in the original, -8.56 ± 0.02 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@5 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP0@5 | 0 | initial | 0.27 ± 0.14 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.09 ± 0.04 | 0.30 ± 0.17 |
| 1 | the swapped word (position 3) | -0.01 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.03 ± 0.01 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.01 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.30 ± 0.15 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.01 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.05 ± 0.02 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.04 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.08 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.40 ± 0.01 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | -0.29 | +0.14 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | -0.14 | +0.12 | +0.25 | +0.25 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | -0.01 ± 0.00 | -1.23 | +0.54 | +1.77 | -0.00 | +0.01 | -0.00 | +1.76 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | -1.48 | +0.41 | +1.90 | +0.01 | +0.00 | +0.01 | +1.87 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | -12.49 | +1.97 | +14.46 | -0.06 | +0.07 | +0.05 | +12.31 | +1.45 | +0.31 | +1.10 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | +4.92 | +5.82 | +0.91 | +0.02 | -0.02 | -0.09 | +2.38 | -1.62 | -0.17 | +0.62 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | -12.52 | +7.14 | +19.66 | -0.03 | -0.07 | +0.06 | +18.30 | +4.30 | +0.16 | -4.92 | +3.90 | -1.06 | -0.69 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | +4.92 | +32.12 | +27.21 | +0.06 | -0.06 | -0.01 | +19.45 | +1.52 | -0.97 | +4.23 | +1.02 | -0.26 | +8.04 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@5**: node patch 0.27 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.01 ± 0.01 | none | – |
| L0H1 | 0.05 ± 0.02 | none | – |

**MLP3@5**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.03 ± 0.00 | none | – |
| MLP2 | 0.19 ± 0.01 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.40 ± 0.01 | partial | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@5: 0.27 ± 0.14
- MLP3@5: 1.00 ± 0.00
  - edge from L3H1: 0.40 ± 0.01; it becomes 13 receivers (6 new, 7 already in the exploration), 13 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.2e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C1_bare_verb_into_adj_offset0_m1](paths_C1_bare_verb_into_adj_offset0_m1.png)

![paths_C1_bare_verb_into_adj_offset0_m1_edges](paths_C1_bare_verb_into_adj_offset0_m1_edges.png)

### C1, bare, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `iguana who kicks dog touches tiger` -> `dog kicks who iguana tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog touches waits` -> `zany dog touches who iguana waits`.
- Swapped word at position 3, shared verb at position 5, `<sep>` at position 7 of the original (7 of the counterfactual), M2 reading position 8 of the original (9 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 8 → 9.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 6 (`tiger`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 8 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 9)

Unpatched value of the measurement before it is normalized: +16.94 ± 3.23 in the original, -16.83 ± 3.30 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 7 (`<sep>`), 8 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@3 | 1 | MLP0 → V of L3H0@3 (query 8) | 1.00 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@3 (query 8) | 0 | initial | 1.00 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@5 (query 8) | 0 | initial | 0.82 ± 0.18 | carries | 0.09 / 0.91 / 0.00 |
| V of L3H0@3 (query 8) | 0 | initial | 0.51 ± 0.20 | carries | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| 3 | the shared verb (position 5) | 0.82 ± 0.18 | 0.00 ± 0.00 | 0.82 ± 0.18 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.85 ± 0.17 |
| 3 | the swapped word (position 3) | 1.00 ± 0.02 | 0.00 ± 0.00 | 1.00 ± 0.02 | 0.51 ± 0.20 | 0.00 ± 0.00 | 0.51 ± 0.20 | 1.00 ± 0.02 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.85 ± 0.17 | carries | 0.05 / 0.95 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 8) | 0.00 ± 0.00 | +0.06 | +0.06 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 8) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 8) | 0.00 ± 0.00 | -0.07 | +0.16 | +0.24 | +0.00 | -0.00 | -0.01 | +0.25 | – | – | – | – | – | – |
| K of L1H1@5 (query 8) | 0.00 ± 0.00 | +0.16 | +0.75 | +0.59 | +0.00 | +0.00 | +0.01 | +0.58 | – | – | – | – | – | – |
| K of L2H0@5 (query 8) | 0.00 ± 0.00 | +2.47 | +3.90 | +1.43 | -0.00 | +0.01 | +0.02 | +1.08 | +0.27 | +1.08 | -1.16 | – | – | – |
| K of L2H1@5 (query 8) | 0.00 ± 0.00 | +2.95 | +6.55 | +3.60 | +0.00 | +0.01 | +0.02 | +0.40 | -0.11 | +3.45 | -0.62 | – | – | – |
| K of L3H0@5 (query 8) | 0.82 ± 0.18 | +28.58 | +51.52 | +22.93 | -0.00 | +0.02 | +0.02 | +1.73 | +0.10 | +7.56 | +3.14 | +7.26 | +2.28 | +2.34 |
| K of L3H1@5 (query 8) | 0.00 ± 0.00 | -12.03 | -17.96 | -5.93 | +0.00 | -0.00 | -0.02 | -2.05 | -0.03 | +3.74 | +2.13 | +1.18 | -1.72 | -8.31 |
| K of L0H0@3 (query 8) | 0.00 ± 0.00 | +0.11 | -0.34 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 8) | 0.00 ± 0.00 | +0.08 | -0.13 | -0.21 | -0.21 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 8) | 0.00 ± 0.00 | -0.10 | -1.56 | -1.46 | +0.00 | -0.01 | -0.01 | -1.44 | – | – | – | – | – | – |
| K of L1H1@3 (query 8) | 0.00 ± 0.00 | +1.13 | +0.30 | -0.83 | +0.00 | +0.01 | +0.01 | -0.84 | – | – | – | – | – | – |
| K of L2H0@3 (query 8) | 0.00 ± 0.00 | +1.16 | +0.03 | -1.12 | +0.03 | -0.01 | +0.05 | -1.23 | +2.60 | -0.12 | -2.41 | – | – | – |
| K of L2H1@3 (query 8) | 0.00 ± 0.00 | +8.10 | +7.61 | -0.49 | -0.03 | +0.01 | +0.04 | -1.36 | +0.05 | -0.25 | +1.30 | – | – | – |
| K of L3H0@3 (query 8) | 1.00 ± 0.02 | +49.85 | +13.06 | -36.78 | -0.03 | +0.03 | +0.00 | -7.58 | -0.43 | -1.68 | +1.94 | -5.65 | -0.49 | -13.07 |
| K of L3H1@3 (query 8) | 0.00 ± 0.00 | -10.99 | +0.06 | +11.06 | -0.07 | -0.02 | -0.04 | -1.53 | -1.33 | -0.62 | +3.14 | +0.82 | -0.52 | +9.63 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@3 (query 8)**: node patch 1.00 ± 0.02; attention score +49.85 in the original, +13.06 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.05 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -7.58 ± 1.83 | +21% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.43 ± 0.12 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.68 ± 0.11 | +5% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.94 ± 0.35 | -5% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -5.65 ± 0.37 | +15% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.49 ± 0.16 | +1% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -13.07 ± 0.93 | +36% |

**K of L3H0@5 (query 8)**: node patch 0.82 ± 0.18; attention score +28.58 in the original, +51.52 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.73 ± 0.53 | +8% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.10 ± 0.19 | +0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +7.56 ± 0.78 | +33% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.14 ± 0.34 | +14% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +7.26 ± 0.53 | +32% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.28 ± 0.23 | +10% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.34 ± 0.59 | +10% |

**V of L3H0@3 (query 8)**: node patch 0.51 ± 0.20.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.50 ± 0.21 | carries | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.03 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@3**: node patch 1.00 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 1.00 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| L0H0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 7 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@3 (query 8): 1.00 ± 0.02
- K of L3H0@5 (query 8): 0.82 ± 0.18
- V of L3H0@3 (query 8): 0.51 ± 0.20
  - edge from MLP0: 0.50 ± 0.21; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@3: 1.00 ± 0.02
      - edge from emb: 1.00 ± 0.02; a path ends here
- MLP3@8: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 17 receivers (6 new, 11 already in the exploration), 14 below 0.2
    - K of L3H0@3 (query 8): 1.00 ± 0.02 (already in the exploration: an initial receiver)
    - K of L3H0@5 (query 8): 0.82 ± 0.18 (already in the exploration: an initial receiver)
    - V of L3H0@3 (query 8): 0.51 ± 0.20 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.9e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_bare_adj_into_verb_offset0_m2](paths_C1_bare_adj_into_verb_offset0_m2.png)

![paths_C1_bare_adj_into_verb_offset0_m2_edges](paths_C1_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: -8.56 ± 0.02 in the original, +9.56 ± 0.05 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@5 | 0 | initial | 0.99 ± 0.00 | carries | – |
| Q of L3H1@5 | 0 | initial | 0.27 ± 0.02 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.04 | 0.19 ± 0.04 | 0.20 ± 0.04 |
| 1 | the swapped word (position 3) | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | -0.01 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.06 ± 0.01 | 0.06 ± 0.01 | -0.01 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.27 ± 0.02 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.05 ± 0.04 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.27 ± 0.02 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | +0.14 | -0.29 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | +0.12 | -0.14 | -0.25 | -0.25 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | 0.01 ± 0.00 | +0.27 | -1.69 | -1.96 | +0.00 | -0.01 | -0.01 | -1.94 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | +0.85 | -1.35 | -2.20 | -0.01 | +0.00 | -0.00 | -2.19 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | -8.80 | -21.82 | -13.02 | +0.04 | -0.09 | -0.14 | -10.99 | -0.73 | +0.25 | -0.83 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | +1.54 | -1.63 | -3.17 | +0.01 | +0.01 | +0.05 | -2.75 | +0.30 | +0.50 | -1.16 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | +13.74 | -41.01 | -54.75 | +0.01 | +0.01 | -0.09 | -24.98 | -5.39 | +1.37 | -0.63 | -7.52 | +1.73 | -13.14 |
| K of L3H1@3 (query 5) | -0.01 ± 0.00 | +50.12 | -15.70 | -65.82 | +0.13 | -0.04 | -0.33 | -14.19 | -15.11 | +0.49 | -1.82 | +0.57 | -6.66 | -19.46 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@5**: node patch 0.27 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | -0.01 ± 0.00 | none | – |

**MLP3@5**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.16 ± 0.01 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.26 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@5: 0.27 ± 0.02
- MLP3@5: 0.99 ± 0.00
  - edge from L3H1: 0.26 ± 0.02; it becomes 13 receivers (6 new, 7 already in the exploration), 12 below 0.2
    - Q of L3H1@5: 0.27 ± 0.02 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): MLP0@5 0.194 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.7e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9.7e-08 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C1_bare_adj_into_verb_offset0_m1](paths_C1_bare_adj_into_verb_offset0_m1.png)

![paths_C1_bare_adj_into_verb_offset0_m1_edges](paths_C1_bare_adj_into_verb_offset0_m1_edges.png)

### C1, det, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `this iguana who zany dog touches waits` -> `this zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog touches this tiger` -> `this dog kicks who iguana this tiger touches`.
- Swapped word at position 4, shared verb at position 6, `<sep>` at position 8 of the original (9 of the counterfactual), M2 reading position 11 of the original (11 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 8 → 9, 9 → 10.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 7 (`waits`), 10 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 11 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 11)

Unpatched value of the measurement before it is normalized: -16.83 ± 3.12 in the original, +16.97 ± 3.25 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 8 (`<sep>`), 9 (head-final word), 11 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@11 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.03 | 0.00 ± 0.00 | 0.05 ± 0.03 | 0.05 ± 0.03 |
| 3 | the swapped word (position 4) | 0.01 ± 0.04 | 0.00 ± 0.00 | 0.01 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.07 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.05 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.18 ± 0.20 | none | 0.92 / 0.08 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 11) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 11) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 11) | 0.00 ± 0.00 | +0.07 | -0.22 | -0.29 | -0.00 | +0.01 | +0.01 | -0.30 | – | – | – | – | – | – |
| K of L1H1@6 (query 11) | 0.00 ± 0.00 | +0.72 | +0.15 | -0.57 | -0.00 | -0.00 | -0.01 | -0.56 | – | – | – | – | – | – |
| K of L2H0@6 (query 11) | 0.00 ± 0.00 | +1.99 | +2.18 | +0.19 | -0.00 | -0.01 | -0.02 | -0.81 | +0.23 | -1.54 | +2.45 | – | – | – |
| K of L2H1@6 (query 11) | 0.00 ± 0.00 | +6.10 | +2.32 | -3.79 | +0.00 | -0.01 | -0.02 | -0.59 | -0.06 | -4.31 | +0.74 | – | – | – |
| K of L3H0@6 (query 11) | 0.00 ± 0.00 | +56.68 | +27.34 | -29.34 | -0.00 | -0.02 | -0.02 | -2.21 | -0.31 | -7.45 | -5.00 | -7.00 | -2.91 | -2.63 |
| K of L3H1@6 (query 11) | 0.00 ± 0.00 | -16.48 | -16.68 | -0.19 | +0.00 | +0.00 | +0.02 | +1.05 | -0.17 | -4.79 | -2.02 | -1.20 | +1.78 | +4.74 |
| K of L0H0@4 (query 11) | 0.00 ± 0.00 | -0.42 | +0.05 | +0.47 | +0.47 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 11) | 0.00 ± 0.00 | -0.14 | +0.09 | +0.22 | +0.22 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 11) | 0.00 ± 0.00 | -1.92 | -0.18 | +1.74 | +0.00 | +0.01 | +0.01 | +1.72 | – | – | – | – | – | – |
| K of L1H1@4 (query 11) | 0.00 ± 0.00 | +0.06 | +1.10 | +1.04 | -0.00 | -0.00 | -0.01 | +1.06 | – | – | – | – | – | – |
| K of L2H0@4 (query 11) | 0.00 ± 0.00 | -0.56 | -0.28 | +0.28 | -0.02 | +0.01 | -0.03 | +0.29 | -2.57 | +0.30 | +2.29 | – | – | – |
| K of L2H1@4 (query 11) | 0.00 ± 0.00 | +6.15 | +7.26 | +1.12 | +0.03 | +0.00 | -0.02 | +2.32 | -0.23 | +0.35 | -1.14 | – | – | – |
| K of L3H0@4 (query 11) | 0.01 ± 0.04 | +1.08 | +53.09 | +52.01 | +0.04 | +0.01 | +0.05 | +20.61 | +0.95 | +2.29 | +3.19 | +5.77 | +2.21 | +22.40 |
| K of L3H1@4 (query 11) | 0.00 ± 0.00 | -1.31 | -13.38 | -12.07 | +0.06 | +0.02 | +0.02 | +0.93 | +1.38 | +0.66 | -3.80 | -1.44 | +0.03 | -11.55 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@11**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@11: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_det_verb_into_adj_offset0_m2](paths_C1_det_verb_into_adj_offset0_m2.png)

![paths_C1_det_verb_into_adj_offset0_m2_edges](paths_C1_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: +9.46 ± 0.06 in the original, -8.52 ± 0.02 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP0@6 | 0 | initial | 0.81 ± 0.27 | carries | – |
| MLP1@6 | 0 | initial | 0.24 ± 0.06 | partial | – |
| MLP2@6 | 0 | initial | 0.21 ± 0.01 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.04 ± 0.02 | 0.16 ± 0.09 | 0.84 ± 0.26 |
| 1 | the swapped word (position 4) | -0.01 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.06 ± 0.02 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.01 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.52 ± 0.18 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.02 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.09 ± 0.04 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.05 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.11 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.40 ± 0.01 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | -0.33 | +0.11 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | -0.17 | +0.12 | +0.29 | +0.29 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | -0.01 ± 0.00 | -1.41 | +0.70 | +2.12 | -0.00 | +0.01 | +0.00 | +2.11 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | -1.68 | +0.35 | +2.04 | +0.01 | +0.00 | +0.01 | +2.02 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | -13.24 | +2.78 | +16.02 | -0.06 | +0.06 | +0.06 | +13.96 | +1.69 | +0.30 | +0.76 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | +4.06 | +5.39 | +1.33 | +0.02 | -0.01 | -0.07 | +2.71 | -1.61 | -0.11 | +0.56 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | -9.92 | +8.36 | +18.28 | -0.03 | -0.06 | +0.06 | +19.83 | +3.75 | -0.41 | -5.49 | +3.42 | -0.04 | -2.70 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | +5.67 | +33.82 | +28.15 | +0.06 | -0.04 | -0.00 | +17.95 | +1.99 | -1.04 | +4.26 | +1.16 | -0.64 | +9.29 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@6**: node patch 0.81 ± 0.27.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.02 ± 0.01 | none | – |
| L0H1 | 0.09 ± 0.04 | none | – |

**MLP1@6**: node patch 0.24 ± 0.06.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.88 ± 0.18 | carries | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |

**MLP2@6**: node patch 0.21 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.03 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | -0.01 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.03 ± 0.00 | none | – |
| L2H1 | 0.06 ± 0.01 | none | – |

**MLP3@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.05 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.03 ± 0.00 | none | – |
| MLP1 | 0.04 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.03 ± 0.00 | none | – |
| MLP2 | 0.21 ± 0.01 | partial | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.40 ± 0.01 | partial | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@6: 0.81 ± 0.27
- MLP1@6: 0.24 ± 0.06
  - edge from MLP0: 0.88 ± 0.18; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP0@6: 0.81 ± 0.27 (already in the exploration: an initial receiver)
- MLP2@6: 0.21 ± 0.01
- MLP3@6: 1.00 ± 0.00
  - edge from MLP2: 0.21 ± 0.01; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@6: 0.21 ± 0.01 (already in the exploration: an initial receiver)
  - edge from L3H1: 0.40 ± 0.01; it becomes 15 receivers (8 new, 7 already in the exploration), 15 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): MLP2 → MLP3@6 0.209 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 7.9e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 7.8e-08 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C1_det_verb_into_adj_offset0_m1](paths_C1_det_verb_into_adj_offset0_m1.png)

![paths_C1_det_verb_into_adj_offset0_m1_edges](paths_C1_det_verb_into_adj_offset0_m1_edges.png)

### C1, det, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `this iguana who kicks dog touches this tiger` -> `this dog kicks who iguana this tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog touches waits` -> `this zany dog touches who iguana waits`.
- Swapped word at position 4, shared verb at position 6, `<sep>` at position 9 of the original (8 of the counterfactual), M2 reading position 11 of the original (11 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 9 → 8, 10 → 9.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 7 (`this`), 8 (`tiger`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 11 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 11)

Unpatched value of the measurement before it is normalized: +16.97 ± 3.25 in the original, -16.83 ± 3.12 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 9 (`<sep>`), 10 (head-final word), 11 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@11 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@4 | 1 | MLP0 → V of L3H0@4 (query 11) | 0.97 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@6 (query 11) | 0 | initial | 0.86 ± 0.15 | carries | 0.03 / 0.97 / 0.00 |
| K of L3H0@4 (query 11) | 0 | initial | 0.85 ± 0.17 | carries | 0.00 / 0.77 / 0.23 |
| V of L3H0@4 (query 11) | 0 | initial | 0.51 ± 0.19 | carries | 0.00 / 0.05 / 0.95 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| 3 | the shared verb (position 6) | 0.86 ± 0.15 | 0.00 ± 0.00 | 0.86 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.91 ± 0.14 |
| 3 | the swapped word (position 4) | 0.85 ± 0.17 | 0.00 ± 0.00 | 0.85 ± 0.17 | 0.51 ± 0.19 | 0.00 ± 0.00 | 0.51 ± 0.19 | 0.85 ± 0.17 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.91 ± 0.14 | carries | 0.02 / 0.98 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.96 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 11) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 11) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 11) | 0.00 ± 0.00 | -0.23 | +0.07 | +0.30 | +0.00 | -0.00 | -0.01 | +0.32 | – | – | – | – | – | – |
| K of L1H1@6 (query 11) | 0.00 ± 0.00 | +0.23 | +0.75 | +0.52 | +0.00 | +0.00 | +0.01 | +0.51 | – | – | – | – | – | – |
| K of L2H0@6 (query 11) | 0.00 ± 0.00 | +2.20 | +3.36 | +1.16 | +0.00 | +0.01 | +0.02 | +1.38 | -0.05 | +1.26 | -1.54 | – | – | – |
| K of L2H1@6 (query 11) | 0.00 ± 0.00 | +2.38 | +6.43 | +4.05 | +0.00 | +0.01 | +0.02 | +0.42 | +0.15 | +3.84 | -0.97 | – | – | – |
| K of L3H0@6 (query 11) | 0.86 ± 0.15 | +24.33 | +56.14 | +31.81 | -0.00 | +0.02 | +0.02 | +2.74 | +0.62 | +9.29 | +3.42 | +8.71 | +3.04 | +3.66 |
| K of L3H1@6 (query 11) | 0.00 ± 0.00 | -13.43 | -16.16 | -2.73 | +0.00 | +0.00 | -0.02 | -1.59 | +0.21 | +3.80 | +2.90 | +1.05 | -0.96 | -7.58 |
| K of L0H0@4 (query 11) | 0.00 ± 0.00 | +0.05 | -0.42 | -0.47 | -0.47 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 11) | 0.00 ± 0.00 | +0.09 | -0.14 | -0.22 | -0.22 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 11) | 0.00 ± 0.00 | -0.18 | -1.95 | -1.77 | +0.00 | -0.01 | -0.01 | -1.75 | – | – | – | – | – | – |
| K of L1H1@4 (query 11) | 0.00 ± 0.00 | +1.10 | +0.01 | -1.10 | +0.00 | +0.00 | +0.01 | -1.11 | – | – | – | – | – | – |
| K of L2H0@4 (query 11) | 0.00 ± 0.00 | +1.66 | +0.16 | -1.49 | +0.03 | -0.01 | +0.04 | -1.10 | +2.09 | -0.25 | -2.30 | – | – | – |
| K of L2H1@4 (query 11) | 0.00 ± 0.00 | +7.85 | +6.89 | -0.97 | -0.03 | +0.00 | +0.03 | -1.81 | +0.13 | -0.41 | +1.29 | – | – | – |
| K of L3H0@4 (query 11) | 0.85 ± 0.17 | +53.75 | +11.17 | -42.58 | -0.02 | +0.03 | +0.01 | -12.60 | +0.01 | -2.06 | +1.59 | -4.95 | -0.99 | -14.97 |
| K of L3H1@4 (query 11) | 0.00 ± 0.00 | -11.00 | +0.87 | +11.87 | -0.07 | -0.02 | -0.02 | -2.24 | -1.33 | -0.67 | +3.21 | +0.97 | +0.25 | +10.37 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@4 (query 11)**: node patch 0.85 ± 0.17; attention score +53.75 in the original, +11.17 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.05 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -12.60 ± 1.91 | +30% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.13 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.06 ± 0.15 | +5% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.59 ± 0.36 | -4% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.95 ± 0.40 | +12% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.99 ± 0.17 | +2% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -14.97 ± 0.98 | +35% |

**K of L3H0@6 (query 11)**: node patch 0.86 ± 0.15; attention score +24.33 in the original, +56.14 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.74 ± 0.51 | +9% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.62 ± 0.21 | +2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +9.29 ± 0.95 | +29% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.42 ± 0.39 | +11% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +8.71 ± 0.58 | +27% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.04 ± 0.21 | +10% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.66 ± 0.61 | +12% |

**V of L3H0@4 (query 11)**: node patch 0.51 ± 0.19.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.50 ± 0.20 | carries | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.03 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**MLP3@11**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@4**: node patch 0.97 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.96 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| L0H0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 9 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@4 (query 11): 0.85 ± 0.17
- K of L3H0@6 (query 11): 0.86 ± 0.15
- V of L3H0@4 (query 11): 0.51 ± 0.19
  - edge from MLP0: 0.50 ± 0.20; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@4: 0.97 ± 0.02
      - edge from emb: 0.96 ± 0.02; a path ends here
- MLP3@11: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 21 receivers (8 new, 13 already in the exploration), 18 below 0.2
    - K of L3H0@4 (query 11): 0.85 ± 0.17 (already in the exploration: an initial receiver)
    - K of L3H0@6 (query 11): 0.86 ± 0.15 (already in the exploration: an initial receiver)
    - V of L3H0@4 (query 11): 0.51 ± 0.19 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.3e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_det_adj_into_verb_offset0_m2](paths_C1_det_adj_into_verb_offset0_m2.png)

![paths_C1_det_adj_into_verb_offset0_m2_edges](paths_C1_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: -8.52 ± 0.02 in the original, +9.46 ± 0.06 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@6 | 0 | initial | 0.99 ± 0.00 | carries | – |
| Q of L3H1@6 | 0 | initial | 0.23 ± 0.01 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.12 ± 0.04 | 0.12 ± 0.04 |
| 1 | the swapped word (position 4) | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | -0.01 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.01 | 0.05 ± 0.01 | -0.01 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.23 ± 0.01 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.01 ± 0.01 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.23 ± 0.01 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | +0.11 | -0.33 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | +0.12 | -0.17 | -0.29 | -0.29 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | 0.01 ± 0.00 | +0.31 | -1.91 | -2.22 | +0.00 | -0.01 | -0.01 | -2.20 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | +0.73 | -1.62 | -2.35 | -0.01 | +0.00 | -0.00 | -2.34 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | -10.21 | -23.89 | -13.68 | +0.03 | -0.08 | -0.13 | -11.67 | -0.85 | +0.20 | -0.67 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | +0.73 | -2.34 | -3.07 | +0.01 | +0.01 | +0.03 | -2.77 | +0.31 | +0.58 | -1.16 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | +9.21 | -46.65 | -55.86 | -0.00 | +0.01 | -0.10 | -26.99 | -5.42 | +2.09 | -1.68 | -6.71 | +1.24 | -14.35 |
| K of L3H1@4 (query 6) | -0.01 ± 0.00 | +49.00 | -16.57 | -65.57 | +0.14 | -0.04 | -0.30 | -12.49 | -14.96 | +0.29 | -2.48 | +0.78 | -7.36 | -21.82 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@6**: node patch 0.23 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | -0.01 ± 0.00 | none | – |

**MLP3@6**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.15 ± 0.01 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.22 ± 0.01 | partial | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@6: 0.23 ± 0.01
- MLP3@6: 0.99 ± 0.00
  - edge from L3H1: 0.22 ± 0.01; it becomes 15 receivers (8 new, 7 already in the exploration), 14 below 0.2
    - Q of L3H1@6: 0.23 ± 0.01 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C1_det_adj_into_verb_offset0_m1](paths_C1_det_adj_into_verb_offset0_m1.png)

![paths_C1_det_adj_into_verb_offset0_m1_edges](paths_C1_det_adj_into_verb_offset0_m1_edges.png)

### C2, bare, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `iguana who zany dog which pauses touches waits` -> `pauses which zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog which pauses touches tiger` -> `pauses which dog kicks who iguana tiger touches`.
- Swapped word at position 3, shared verb at position 7, `<sep>` at position 9 of the original (9 of the counterfactual), M2 reading position 13 of the original (12 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 13 → 12.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 8 (`waits`), 12 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 13 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 12)

Unpatched value of the measurement before it is normalized: -17.06 ± 3.22 in the original, +16.93 ± 3.22 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 9 (`<sep>`), 10 (head-final word), 11 (head-final word), 13 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@13 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@7 (query 13) | 0 | initial | 0.51 ± 0.11 | carries | 0.03 / 0.02 / 0.95 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 7) | 0.51 ± 0.11 | 0.00 ± 0.00 | 0.51 ± 0.11 | 0.16 ± 0.03 | 0.00 ± 0.00 | 0.16 ± 0.03 | 0.51 ± 0.11 |
| 3 | the swapped word (position 3) | 0.01 ± 0.05 | 0.00 ± 0.00 | 0.01 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.13 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.51 ± 0.11 | carries | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.03 ± 0.12 | none | 0.98 / 0.02 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 13) | 0.00 ± 0.00 | +0.06 | +0.06 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 13) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 13) | 0.00 ± 0.00 | +0.15 | -0.11 | -0.26 | +0.00 | +0.00 | +0.01 | -0.27 | – | – | – | – | – | – |
| K of L1H1@7 (query 13) | 0.00 ± 0.00 | +0.35 | +0.17 | -0.17 | -0.00 | -0.00 | -0.01 | -0.17 | – | – | – | – | – | – |
| K of L2H0@7 (query 13) | 0.00 ± 0.00 | -0.30 | +2.05 | +2.36 | -0.00 | -0.00 | -0.01 | +0.81 | -0.24 | -1.44 | +3.63 | – | – | – |
| K of L2H1@7 (query 13) | 0.00 ± 0.00 | +9.63 | +3.05 | -6.57 | +0.00 | -0.01 | -0.01 | -1.50 | +0.64 | -2.57 | -2.98 | – | – | – |
| K of L3H0@7 (query 13) | 0.51 ± 0.11 | +79.21 | +22.34 | -56.87 | -0.00 | -0.02 | -0.04 | -12.25 | -0.41 | -9.15 | -8.91 | -16.41 | +0.74 | -7.87 |
| K of L3H1@7 (query 13) | 0.00 ± 0.00 | +9.43 | -10.71 | -20.14 | -0.00 | +0.00 | +0.00 | -2.23 | +0.12 | -2.30 | -6.34 | -1.78 | -0.49 | -8.78 |
| K of L0H0@3 (query 13) | 0.00 ± 0.00 | -0.34 | +0.11 | +0.46 | +0.46 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 13) | 0.00 ± 0.00 | -0.13 | +0.09 | +0.21 | +0.21 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 13) | 0.00 ± 0.00 | -1.79 | -0.12 | +1.67 | +0.00 | +0.01 | +0.01 | +1.64 | – | – | – | – | – | – |
| K of L1H1@3 (query 13) | 0.00 ± 0.00 | -0.07 | +1.05 | +1.11 | -0.00 | -0.00 | -0.01 | +1.13 | – | – | – | – | – | – |
| K of L2H0@3 (query 13) | 0.00 ± 0.00 | -2.52 | -3.83 | -1.31 | -0.00 | +0.02 | -0.02 | -0.15 | -3.38 | +0.17 | +2.02 | – | – | – |
| K of L2H1@3 (query 13) | 0.00 ± 0.00 | +3.93 | +4.84 | +0.92 | +0.03 | +0.01 | -0.01 | +2.31 | -0.22 | +0.12 | -1.04 | – | – | – |
| K of L3H0@3 (query 13) | 0.01 ± 0.05 | +25.36 | +74.25 | +48.89 | +0.06 | -0.00 | +0.06 | +19.34 | +1.07 | +1.31 | -1.76 | +8.33 | +4.34 | +30.51 |
| K of L3H1@3 (query 13) | 0.00 ± 0.00 | +3.12 | -14.30 | -17.42 | +0.18 | +0.07 | +0.02 | +1.23 | -2.60 | +0.46 | -3.01 | -1.44 | -1.21 | -11.86 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@7 (query 13)**: node patch 0.51 ± 0.11; attention score +79.21 in the original, +22.34 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -12.25 ± 1.09 | +22% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.41 ± 0.35 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -9.15 ± 0.92 | +16% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -8.91 ± 0.94 | +16% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -16.41 ± 2.18 | +29% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.74 ± 1.02 | -1% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -7.87 ± 1.38 | +14% |

**MLP3@13**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@7 (query 13): 0.51 ± 0.11
- MLP3@13: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 25 receivers (6 new, 19 already in the exploration), 24 below 0.2
    - K of L3H0@7 (query 13): 0.51 ± 0.11 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.3e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_bare_verb_into_adj_offset0_m2](paths_C2_bare_verb_into_adj_offset0_m2.png)

![paths_C2_bare_verb_into_adj_offset0_m2_edges](paths_C2_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: +8.56 ± 0.05 in the original, -8.54 ± 0.02 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.05 ± 0.03 | 0.14 ± 0.05 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.04 | 0.00 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.11 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.04 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.17 ± 0.03 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.04 ± 0.02 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.03 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.06 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.02 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.43 ± 0.02 | partial | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | -0.28 | +0.14 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.00 | -0.15 | +0.12 | +0.27 | +0.27 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | -1.54 | +0.45 | +1.99 | -0.00 | +0.01 | +0.00 | +1.98 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | -2.25 | -0.06 | +2.18 | +0.01 | +0.01 | +0.01 | +2.15 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | -16.62 | -1.02 | +15.60 | -0.07 | +0.08 | +0.08 | +13.02 | +2.41 | +0.52 | +0.40 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | +2.98 | +4.21 | +1.23 | +0.01 | -0.01 | -0.07 | +2.59 | -1.38 | -0.23 | +0.53 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | +3.29 | -9.10 | -12.39 | -0.10 | -0.03 | -0.05 | +3.87 | -0.51 | -0.02 | -5.92 | -1.81 | -0.27 | -8.91 |
| K of L3H1@3 (query 7) | 0.00 ± 0.04 | +7.26 | +36.09 | +28.82 | +0.08 | -0.06 | +0.04 | +9.99 | +4.19 | +0.25 | +3.90 | +0.40 | +1.65 | +14.13 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.03 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.05 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.10 ± 0.01 | none | – |
| L3H0 | 0.02 ± 0.00 | none | – |
| L3H1 | 0.43 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@7: 0.99 ± 0.00
  - edge from L3H1: 0.43 ± 0.02; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C2_bare_verb_into_adj_offset0_m1](paths_C2_bare_verb_into_adj_offset0_m1.png)

![paths_C2_bare_verb_into_adj_offset0_m1_edges](paths_C2_bare_verb_into_adj_offset0_m1_edges.png)

### C2, bare, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `iguana who kicks dog which pauses touches tiger` -> `pauses which dog kicks who iguana tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog which pauses touches waits` -> `pauses which zany dog touches who iguana waits`.
- Swapped word at position 3, shared verb at position 7, `<sep>` at position 9 of the original (9 of the counterfactual), M2 reading position 12 of the original (13 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 12 → 13.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 8 (`tiger`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 12 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 13)

Unpatched value of the measurement before it is normalized: +16.93 ± 3.22 in the original, -17.06 ± 3.22 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 9 (`<sep>`), 10 (head-final word), 11 (head-final word), 12 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@7 (query 12) | 0 | initial | 0.71 ± 0.21 | carries | 0.14 / 0.84 / 0.02 |
| MLP0@3 | 1 | MLP0 → V of L3H0@3 (query 12) | 0.55 ± 0.23 | carries | 0.00 / 0.14 / 0.86 |
| V of L3H0@3 (query 12) | 0 | initial | 0.51 ± 0.20 | carries | 0.00 / 0.00 / 1.00 |
| K of L3H0@3 (query 12) | 0 | initial | 0.48 ± 0.19 | partial | 0.00 / 0.02 / 0.98 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 7) | 0.71 ± 0.21 | 0.00 ± 0.00 | 0.71 ± 0.21 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.85 ± 0.24 |
| 3 | the swapped word (position 3) | 0.48 ± 0.19 | 0.00 ± 0.00 | 0.48 ± 0.19 | 0.51 ± 0.20 | 0.00 ± 0.00 | 0.51 ± 0.20 | 0.48 ± 0.19 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.87 ± 0.23 | carries | 0.09 / 0.91 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.48 ± 0.19 | partial | 0.00 / 0.02 / 0.98 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 12) | 0.00 ± 0.00 | +0.06 | +0.06 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 12) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 12) | 0.00 ± 0.00 | -0.11 | +0.15 | +0.26 | +0.00 | -0.00 | -0.00 | +0.27 | – | – | – | – | – | – |
| K of L1H1@7 (query 12) | 0.00 ± 0.00 | +0.18 | +0.35 | +0.17 | -0.00 | +0.00 | +0.01 | +0.16 | – | – | – | – | – | – |
| K of L2H0@7 (query 12) | 0.00 ± 0.00 | +1.73 | -0.33 | -2.05 | -0.00 | +0.01 | +0.01 | -0.37 | +0.19 | +1.35 | -2.93 | – | – | – |
| K of L2H1@7 (query 12) | 0.00 ± 0.00 | +3.11 | +9.81 | +6.70 | +0.00 | +0.00 | +0.01 | +1.32 | -0.36 | +2.51 | +3.30 | – | – | – |
| K of L3H0@7 (query 12) | 0.71 ± 0.21 | +35.22 | +80.48 | +45.26 | -0.00 | +0.01 | +0.02 | +6.54 | +2.17 | +8.53 | +10.05 | +11.43 | -1.66 | +8.82 |
| K of L3H1@7 (query 12) | 0.00 ± 0.00 | -20.48 | +5.85 | +26.32 | +0.00 | -0.01 | -0.02 | +3.43 | +0.10 | +3.17 | +6.20 | +1.88 | -0.51 | +7.68 |
| K of L0H0@3 (query 12) | 0.00 ± 0.00 | +0.12 | -0.35 | -0.47 | -0.47 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 12) | 0.00 ± 0.00 | +0.10 | -0.14 | -0.25 | -0.25 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 12) | 0.00 ± 0.00 | -0.13 | -1.81 | -1.68 | -0.00 | -0.01 | -0.01 | -1.66 | – | – | – | – | – | – |
| K of L1H1@3 (query 12) | 0.00 ± 0.00 | +1.05 | -0.06 | -1.11 | +0.00 | +0.01 | +0.01 | -1.12 | – | – | – | – | – | – |
| K of L2H0@3 (query 12) | 0.00 ± 0.00 | -3.47 | -2.33 | +1.14 | +0.00 | -0.02 | +0.02 | +0.07 | +3.18 | -0.17 | -2.05 | – | – | – |
| K of L2H1@3 (query 12) | 0.00 ± 0.00 | +5.02 | +4.13 | -0.89 | -0.03 | -0.01 | +0.01 | -1.90 | +0.09 | -0.09 | +1.30 | – | – | – |
| K of L3H0@3 (query 12) | 0.48 ± 0.19 | +78.12 | +21.68 | -56.44 | -0.04 | +0.06 | +0.02 | -12.08 | -0.79 | -1.48 | +6.17 | -7.06 | -2.22 | -22.49 |
| K of L3H1@3 (query 12) | 0.00 ± 0.00 | -16.79 | +6.78 | +23.57 | -0.17 | -0.09 | -0.01 | +2.27 | +2.55 | -0.80 | +3.06 | +1.52 | +0.60 | +12.02 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@3 (query 12)**: node patch 0.48 ± 0.19; attention score +78.12 in the original, +21.68 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.07 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.06 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -12.08 ± 2.51 | +21% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.79 ± 0.21 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.48 ± 0.10 | +3% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.17 ± 0.67 | -11% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -7.06 ± 0.92 | +13% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.22 ± 0.27 | +4% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -22.49 ± 1.14 | +40% |

**K of L3H0@7 (query 12)**: node patch 0.71 ± 0.21; attention score +35.22 in the original, +80.48 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.54 ± 0.53 | +14% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.17 ± 0.47 | +5% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +8.53 ± 0.50 | +19% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.05 ± 0.64 | +22% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +11.43 ± 1.46 | +25% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.66 ± 0.57 | -4% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +8.82 ± 1.02 | +19% |

**V of L3H0@3 (query 12)**: node patch 0.51 ± 0.20.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.50 ± 0.20 | partial | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.02 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**MLP3@12**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@3**: node patch 0.55 ± 0.23.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.50 ± 0.21 | partial | 0.00 / 0.00 / 1.00 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 7 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@3 (query 12): 0.48 ± 0.19
- K of L3H0@7 (query 12): 0.71 ± 0.21
- V of L3H0@3 (query 12): 0.51 ± 0.20
  - edge from MLP0: 0.50 ± 0.20; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@3: 0.55 ± 0.23
      - edge from emb: 0.50 ± 0.21; a path ends here
- MLP3@12: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 25 receivers (6 new, 19 already in the exploration), 22 below 0.2
    - K of L3H0@3 (query 12): 0.48 ± 0.19 (already in the exploration: an initial receiver)
    - K of L3H0@7 (query 12): 0.71 ± 0.21 (already in the exploration: an initial receiver)
    - V of L3H0@3 (query 12): 0.51 ± 0.20 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.9e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_bare_adj_into_verb_offset0_m2](paths_C2_bare_adj_into_verb_offset0_m2.png)

![paths_C2_bare_adj_into_verb_offset0_m2_edges](paths_C2_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: -8.54 ± 0.02 in the original, +8.56 ± 0.05 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@7 | 0 | initial | 0.89 ± 0.17 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.10 ± 0.14 | 0.88 ± 0.19 | 0.89 ± 0.16 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.01 | 0.05 ± 0.01 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.96 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.01 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.40 ± 0.21 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.10 ± 0.13 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.31 ± 0.02 | partial | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | +0.14 | -0.28 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.00 | +0.12 | -0.15 | -0.27 | -0.27 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | +0.24 | -1.97 | -2.21 | +0.00 | -0.01 | -0.01 | -2.19 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | +0.43 | -2.01 | -2.44 | -0.01 | -0.00 | -0.01 | -2.43 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | -11.26 | -25.45 | -14.19 | +0.04 | -0.10 | -0.16 | -11.94 | -0.94 | +0.23 | -0.73 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -0.10 | -3.22 | -3.12 | +0.01 | +0.01 | +0.04 | -2.80 | +0.46 | +0.54 | -1.28 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | +10.49 | -45.24 | -55.72 | +0.01 | +0.01 | -0.10 | -26.13 | -5.48 | +1.52 | -0.99 | -7.06 | +1.80 | -13.72 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | +47.81 | -15.92 | -63.73 | +0.14 | -0.04 | -0.31 | -14.24 | -14.43 | +0.65 | -1.70 | +0.57 | -6.39 | -19.04 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@7**: node patch 0.89 ± 0.17.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.01 ± 0.00 | none | – |
| L0H1 | 0.10 ± 0.13 | none | – |

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.01 ± 0.00 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.30 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@7: 0.89 ± 0.17
- MLP3@7: 0.99 ± 0.00
  - edge from L3H1: 0.30 ± 0.02; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C2_bare_adj_into_verb_offset0_m1](paths_C2_bare_adj_into_verb_offset0_m1.png)

![paths_C2_bare_adj_into_verb_offset0_m1_edges](paths_C2_bare_adj_into_verb_offset0_m1_edges.png)

### C2, det, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `this iguana who zany dog which pauses touches waits` -> `this pauses which zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog which pauses touches this tiger` -> `this pauses which dog kicks who iguana this tiger touches`.
- Swapped word at position 4, shared verb at position 8, `<sep>` at position 10 of the original (11 of the counterfactual), M2 reading position 15 of the original (15 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 10 → 11, 11 → 12, 12 → 13, 13 → 14.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 9 (`waits`), 14 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 15 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 15)

Unpatched value of the measurement before it is normalized: -16.83 ± 3.27 in the original, +16.96 ± 3.25 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 10 (`<sep>`), 11 (head-final word), 12 (head-final word), 13 (head-final word), 15 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@8 (query 15) | 0 | initial | 0.49 ± 0.11 | partial | 0.08 / 0.00 / 0.92 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 8) | 0.49 ± 0.11 | 0.00 ± 0.00 | 0.49 ± 0.11 | 0.18 ± 0.04 | 0.00 ± 0.00 | 0.18 ± 0.04 | 0.50 ± 0.09 |
| 3 | the swapped word (position 4) | 0.09 ± 0.18 | 0.00 ± 0.00 | 0.09 ± 0.18 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.26 ± 0.35 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.51 ± 0.06 | carries | 0.03 / 0.00 / 0.97 |
| All layers: K and V of all heads at the swapped word | 16 | 0.26 ± 0.34 | partial | 0.78 / 0.22 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 15) | 0.00 ± 0.00 | +0.03 | +0.03 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 15) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 15) | 0.00 ± 0.00 | +0.11 | -0.18 | -0.29 | +0.00 | +0.00 | +0.01 | -0.29 | – | – | – | – | – | – |
| K of L1H1@8 (query 15) | 0.00 ± 0.00 | +0.31 | +0.18 | -0.13 | +0.00 | -0.00 | -0.01 | -0.12 | – | – | – | – | – | – |
| K of L2H0@8 (query 15) | 0.00 ± 0.00 | -0.39 | +2.14 | +2.53 | +0.00 | -0.00 | -0.01 | +0.55 | +0.22 | -1.89 | +4.04 | – | – | – |
| K of L2H1@8 (query 15) | 0.00 ± 0.00 | +10.39 | +2.92 | -7.46 | +0.00 | -0.01 | -0.01 | -1.64 | +0.67 | -3.02 | -3.34 | – | – | – |
| K of L3H0@8 (query 15) | 0.49 ± 0.11 | +81.90 | +25.90 | -56.00 | -0.00 | -0.02 | -0.04 | -11.87 | -0.87 | -10.11 | -8.84 | -13.60 | +2.13 | -9.92 |
| K of L3H1@8 (query 15) | 0.00 ± 0.00 | +10.86 | -14.15 | -25.00 | -0.00 | -0.00 | -0.00 | -3.40 | +0.88 | -3.09 | -8.06 | -2.62 | -1.66 | -9.36 |
| K of L0H0@4 (query 15) | 0.00 ± 0.00 | -0.42 | +0.05 | +0.46 | +0.46 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 15) | 0.00 ± 0.00 | -0.15 | +0.09 | +0.23 | +0.23 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 15) | 0.00 ± 0.00 | -2.17 | -0.19 | +1.97 | +0.00 | +0.01 | +0.01 | +1.95 | – | – | – | – | – | – |
| K of L1H1@4 (query 15) | 0.00 ± 0.00 | -0.30 | +1.03 | +1.33 | +0.00 | -0.00 | -0.01 | +1.34 | – | – | – | – | – | – |
| K of L2H0@4 (query 15) | 0.00 ± 0.00 | -3.04 | -3.94 | -0.90 | +0.00 | +0.02 | -0.02 | -0.32 | -2.85 | +0.39 | +1.83 | – | – | – |
| K of L2H1@4 (query 15) | 0.00 ± 0.00 | +3.30 | +4.88 | +1.58 | +0.04 | +0.01 | -0.00 | +2.99 | -0.22 | +0.17 | -1.18 | – | – | – |
| K of L3H0@4 (query 15) | 0.09 ± 0.18 | +26.10 | +80.18 | +54.08 | +0.06 | +0.00 | +0.05 | +22.38 | +0.70 | +1.38 | -1.30 | +8.75 | +5.33 | +28.73 |
| K of L3H1@4 (query 15) | 0.00 ± 0.00 | +4.41 | -14.76 | -19.18 | +0.17 | +0.06 | +0.01 | +1.54 | -2.19 | +0.49 | -3.32 | -1.73 | -2.05 | -12.73 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@8 (query 15)**: node patch 0.49 ± 0.11; attention score +81.90 in the original, +25.90 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -11.87 ± 1.31 | +21% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.87 ± 0.44 | +2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -10.11 ± 1.20 | +18% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -8.84 ± 1.13 | +16% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -13.60 ± 2.25 | +24% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.13 ± 1.00 | -4% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -9.92 ± 1.58 | +18% |

**MLP3@15**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@8 (query 15): 0.49 ± 0.11
- MLP3@15: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 29 receivers (8 new, 21 already in the exploration), 28 below 0.2
    - K of L3H0@8 (query 15): 0.49 ± 0.11 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.5e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_det_verb_into_adj_offset0_m2](paths_C2_det_verb_into_adj_offset0_m2.png)

![paths_C2_det_verb_into_adj_offset0_m2_edges](paths_C2_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.49 ± 0.04 in the original, -8.51 ± 0.03 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.06 ± 0.03 | 0.14 ± 0.05 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.05 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.18 ± 0.04 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.03 ± 0.02 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.03 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.03 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.07 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.02 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.42 ± 0.02 | partial | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | -0.32 | +0.09 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | -0.14 | +0.09 | +0.23 | +0.23 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -1.71 | +0.61 | +2.33 | -0.00 | +0.01 | +0.00 | +2.32 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | -2.46 | -0.23 | +2.23 | +0.01 | +0.01 | +0.01 | +2.20 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | -14.92 | +0.00 | +14.92 | -0.07 | +0.06 | +0.06 | +13.09 | +2.18 | +0.49 | -0.17 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | +2.53 | +4.13 | +1.60 | +0.01 | -0.01 | -0.06 | +2.89 | -1.23 | -0.18 | +0.34 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | +7.55 | -7.45 | -15.00 | -0.10 | -0.02 | -0.04 | +4.29 | -1.03 | +0.02 | -6.43 | -2.16 | +0.03 | -10.44 |
| K of L3H1@4 (query 8) | 0.00 ± 0.02 | +9.45 | +33.73 | +24.28 | +0.08 | -0.05 | +0.01 | +7.11 | +3.31 | +0.31 | +3.65 | +0.43 | +1.00 | +13.07 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.05 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.10 ± 0.01 | none | – |
| L3H0 | 0.02 ± 0.00 | none | – |
| L3H1 | 0.42 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@8: 0.99 ± 0.00
  - edge from L3H1: 0.42 ± 0.02; it becomes 19 receivers (8 new, 11 already in the exploration), 19 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.2e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C2_det_verb_into_adj_offset0_m1](paths_C2_det_verb_into_adj_offset0_m1.png)

![paths_C2_det_verb_into_adj_offset0_m1_edges](paths_C2_det_verb_into_adj_offset0_m1_edges.png)

### C2, det, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `this iguana who kicks dog which pauses touches this tiger` -> `this pauses which dog kicks who iguana this tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog which pauses touches waits` -> `this pauses which zany dog touches who iguana waits`.
- Swapped word at position 4, shared verb at position 8, `<sep>` at position 11 of the original (10 of the counterfactual), M2 reading position 15 of the original (15 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 11 → 10, 12 → 11, 13 → 12, 14 → 13.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 9 (`this`), 10 (`tiger`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 15 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 15)

Unpatched value of the measurement before it is normalized: +16.96 ± 3.25 in the original, -16.83 ± 3.27 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 11 (`<sep>`), 12 (head-final word), 13 (head-final word), 14 (head-final word), 15 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@4 | 1 | MLP0 → V of L3H0@4 (query 15) | 0.60 ± 0.25 | carries | 0.00 / 0.23 / 0.77 |
| V of L3H0@4 (query 15) | 0 | initial | 0.52 ± 0.20 | carries | 0.00 / 0.02 / 0.98 |
| K of L3H0@8 (query 15) | 0 | initial | 0.48 ± 0.32 | partial | 0.45 / 0.55 / 0.00 |
| K of L3H0@4 (query 15) | 0 | initial | 0.48 ± 0.19 | partial | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 8) | 0.48 ± 0.32 | 0.00 ± 0.00 | 0.48 ± 0.32 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.56 ± 0.37 |
| 3 | the swapped word (position 4) | 0.48 ± 0.19 | 0.00 ± 0.00 | 0.48 ± 0.19 | 0.52 ± 0.20 | 0.00 ± 0.00 | 0.52 ± 0.20 | 0.48 ± 0.19 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.59 ± 0.36 | carries | 0.38 / 0.62 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.48 ± 0.19 | partial | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 15) | 0.00 ± 0.00 | +0.03 | +0.03 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 15) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 15) | 0.00 ± 0.00 | -0.18 | +0.11 | +0.28 | +0.00 | -0.00 | -0.01 | +0.29 | – | – | – | – | – | – |
| K of L1H1@8 (query 15) | 0.00 ± 0.00 | +0.16 | +0.31 | +0.15 | -0.00 | +0.00 | +0.01 | +0.15 | – | – | – | – | – | – |
| K of L2H0@8 (query 15) | 0.00 ± 0.00 | +1.90 | -0.32 | -2.22 | -0.00 | +0.01 | +0.01 | -0.12 | -0.21 | +1.78 | -3.42 | – | – | – |
| K of L2H1@8 (query 15) | 0.00 ± 0.00 | +2.87 | +10.51 | +7.64 | +0.00 | +0.00 | +0.01 | +1.42 | -0.45 | +3.04 | +3.71 | – | – | – |
| K of L3H0@8 (query 15) | 0.48 ± 0.32 | +35.49 | +83.37 | +47.88 | -0.00 | +0.02 | +0.02 | +7.15 | +2.04 | +10.26 | +11.52 | +10.16 | -3.68 | +11.05 |
| K of L3H1@8 (query 15) | 0.00 ± 0.00 | -22.16 | +7.98 | +30.14 | +0.00 | -0.01 | -0.02 | +3.80 | -0.37 | +3.75 | +7.27 | +1.94 | +0.72 | +8.12 |
| K of L0H0@4 (query 15) | 0.00 ± 0.00 | +0.05 | -0.42 | -0.46 | -0.46 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 15) | 0.00 ± 0.00 | +0.09 | -0.15 | -0.23 | -0.23 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 15) | 0.00 ± 0.00 | -0.19 | -2.17 | -1.97 | +0.00 | -0.01 | -0.01 | -1.95 | – | – | – | – | – | – |
| K of L1H1@4 (query 15) | 0.00 ± 0.00 | +1.05 | -0.28 | -1.32 | +0.00 | +0.00 | +0.01 | -1.33 | – | – | – | – | – | – |
| K of L2H0@4 (query 15) | 0.00 ± 0.00 | -2.86 | -2.44 | +0.43 | +0.00 | -0.01 | +0.02 | -0.02 | +2.66 | -0.37 | -1.94 | – | – | – |
| K of L2H1@4 (query 15) | 0.00 ± 0.00 | +5.05 | +3.59 | -1.46 | -0.03 | -0.01 | +0.01 | -2.56 | +0.11 | -0.17 | +1.39 | – | – | – |
| K of L3H0@4 (query 15) | 0.48 ± 0.19 | +83.18 | +24.25 | -58.93 | -0.03 | +0.05 | +0.03 | -15.77 | -0.34 | -1.60 | +5.87 | -7.70 | -3.44 | -21.37 |
| K of L3H1@4 (query 15) | 0.00 ± 0.00 | -15.63 | +7.40 | +23.03 | -0.18 | -0.08 | -0.00 | +1.04 | +2.02 | -0.84 | +3.31 | +1.80 | +1.38 | +12.59 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@4 (query 15)**: node patch 0.48 ± 0.19; attention score +83.18 in the original, +24.25 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.08 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -15.77 ± 2.74 | +27% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.34 ± 0.24 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.60 ± 0.12 | +3% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.87 ± 0.65 | -10% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -7.70 ± 0.99 | +13% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.44 ± 0.31 | +6% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -21.37 ± 1.16 | +36% |

**K of L3H0@8 (query 15)**: node patch 0.48 ± 0.32; attention score +35.49 in the original, +83.37 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +7.15 ± 0.80 | +15% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.04 ± 0.56 | +4% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.26 ± 0.60 | +21% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +11.52 ± 0.79 | +24% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.16 ± 1.63 | +21% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.68 ± 0.60 | -8% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +11.05 ± 1.17 | +23% |

**V of L3H0@4 (query 15)**: node patch 0.52 ± 0.20.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.50 ± 0.20 | carries | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.02 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**MLP3@15**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@4**: node patch 0.60 ± 0.25.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.57 ± 0.23 | carries | 0.00 / 0.11 / 0.89 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 9 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@4 (query 15): 0.48 ± 0.19
- K of L3H0@8 (query 15): 0.48 ± 0.32
- V of L3H0@4 (query 15): 0.52 ± 0.20
  - edge from MLP0: 0.50 ± 0.20; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@4: 0.60 ± 0.25
      - edge from emb: 0.57 ± 0.23; a path ends here
- MLP3@15: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 29 receivers (8 new, 21 already in the exploration), 26 below 0.2
    - K of L3H0@4 (query 15): 0.48 ± 0.19 (already in the exploration: an initial receiver)
    - K of L3H0@8 (query 15): 0.48 ± 0.32 (already in the exploration: an initial receiver)
    - V of L3H0@4 (query 15): 0.52 ± 0.20 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.6e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_det_adj_into_verb_offset0_m2](paths_C2_det_adj_into_verb_offset0_m2.png)

![paths_C2_det_adj_into_verb_offset0_m2_edges](paths_C2_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.51 ± 0.03 in the original, +8.49 ± 0.04 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.89 ± 0.15 | carries | – |
| Q of L3H1@8 | 0 | initial | 0.28 ± 0.08 | partial | – |
| V of L0H1@4 (query 8) | 0 | initial | 0.20 ± 0.23 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.01 | 0.20 ± 0.23 | 0.90 ± 0.13 | 0.90 ± 0.14 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | -0.01 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.06 ± 0.01 | 0.06 ± 0.01 | -0.01 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.95 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.01 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.60 ± 0.15 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.19 ± 0.21 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.32 ± 0.03 | partial | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | +0.09 | -0.32 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | +0.09 | -0.14 | -0.23 | -0.23 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | +0.31 | -2.26 | -2.57 | +0.00 | -0.01 | -0.01 | -2.55 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | +0.30 | -2.35 | -2.66 | -0.01 | -0.00 | -0.01 | -2.64 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | -11.55 | -25.93 | -14.38 | +0.04 | -0.08 | -0.14 | -12.41 | -0.93 | +0.20 | -0.49 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -0.34 | -3.25 | -2.91 | +0.01 | +0.01 | +0.03 | -2.87 | +0.52 | +0.62 | -1.13 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | +7.52 | -46.71 | -54.23 | +0.01 | +0.01 | -0.10 | -26.95 | -5.31 | +2.24 | -1.29 | -6.48 | +1.07 | -13.74 |
| K of L3H1@4 (query 8) | -0.01 ± 0.00 | +47.30 | -14.98 | -62.27 | +0.13 | -0.04 | -0.26 | -13.14 | -13.80 | +0.50 | -2.09 | +0.89 | -6.80 | -20.63 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@4 (query 8)**: node patch 0.20 ± 0.23.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.20 ± 0.23 | partial | – |

**Q of L3H1@8**: node patch 0.28 ± 0.08.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.00 ± 0.00 | none | – |

**MLP0@8**: node patch 0.89 ± 0.15.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.01 ± 0.01 | none | – |
| L0H1 | 0.18 ± 0.21 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.02 ± 0.00 | none | – |
| MLP2 | 0.00 ± 0.00 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.31 ± 0.03 | partial | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@4 (query 8): 0.20 ± 0.23
  - edge from emb: 0.20 ± 0.23; a path ends here
- Q of L3H1@8: 0.28 ± 0.08
- MLP0@8: 0.89 ± 0.15
- MLP3@8: 0.99 ± 0.00
  - edge from L3H1: 0.31 ± 0.03; it becomes 19 receivers (8 new, 11 already in the exploration), 18 below 0.2
    - Q of L3H1@8: 0.28 ± 0.08 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): V of L0H1@4 (query 8) 0.204 (reaches it); emb → V of L0H1@4 (query 8) 0.204 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.2e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C2_det_adj_into_verb_offset0_m1](paths_C2_det_adj_into_verb_offset0_m1.png)

![paths_C2_det_adj_into_verb_offset0_m1_edges](paths_C2_det_adj_into_verb_offset0_m1_edges.png)

### C3, bare, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- Swapped word at position 6, shared verb at position 8, `<sep>` at position 10 of the original (10 of the counterfactual), M2 reading position 12 of the original (11 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 12 → 11.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 9 (`waits`), 11 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 12 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 11)

Unpatched value of the measurement before it is normalized: -16.82 ± 3.33 in the original, +16.84 ± 3.25 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 10 (`<sep>`), 12 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@8 (query 12) | 0 | initial | 0.54 ± 0.13 | carries | 0.00 / 0.00 / 1.00 |
| K of L3H0@6 (query 12) | 0 | initial | 0.47 ± 0.20 | partial | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 8) | 0.54 ± 0.13 | 0.00 ± 0.00 | 0.54 ± 0.13 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.54 ± 0.13 |
| 3 | the swapped word (position 6) | 0.47 ± 0.20 | 0.00 ± 0.00 | 0.47 ± 0.20 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.03 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.54 ± 0.13 | carries | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.97 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 12) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 12) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 12) | 0.00 ± 0.00 | +0.39 | +0.06 | -0.33 | -0.00 | +0.00 | +0.01 | -0.33 | – | – | – | – | – | – |
| K of L1H1@8 (query 12) | 0.00 ± 0.00 | +0.28 | -0.03 | -0.31 | +0.00 | -0.00 | -0.01 | -0.30 | – | – | – | – | – | – |
| K of L2H0@8 (query 12) | 0.00 ± 0.00 | +0.79 | +2.30 | +1.50 | -0.00 | -0.01 | -0.02 | -0.18 | -0.07 | -0.80 | +3.04 | – | – | – |
| K of L2H1@8 (query 12) | 0.00 ± 0.00 | +13.59 | +3.76 | -9.84 | +0.00 | -0.01 | -0.03 | -1.27 | +0.04 | -3.51 | -4.84 | – | – | – |
| K of L3H0@8 (query 12) | 0.54 ± 0.13 | +72.64 | +23.32 | -49.32 | -0.00 | -0.01 | -0.00 | +3.88 | +0.94 | -8.78 | -6.54 | -19.23 | -9.13 | -4.11 |
| K of L3H1@8 (query 12) | 0.00 ± 0.00 | +1.05 | -26.23 | -27.28 | -0.00 | -0.01 | -0.02 | -5.43 | +0.18 | -4.09 | -7.10 | -5.47 | -4.13 | -4.57 |
| K of L0H0@6 (query 12) | 0.00 ± 0.00 | -0.37 | +0.10 | +0.47 | +0.47 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 12) | 0.00 ± 0.00 | -0.14 | +0.12 | +0.26 | +0.26 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 12) | 0.00 ± 0.00 | -1.31 | +0.18 | +1.49 | +0.00 | +0.01 | +0.01 | +1.47 | – | – | – | – | – | – |
| K of L1H1@6 (query 12) | 0.00 ± 0.00 | -0.11 | +0.49 | +0.60 | -0.00 | -0.00 | -0.01 | +0.62 | – | – | – | – | – | – |
| K of L2H0@6 (query 12) | 0.00 ± 0.00 | -3.35 | -0.62 | +2.73 | -0.04 | +0.01 | -0.03 | +0.59 | -1.42 | +0.20 | +3.37 | – | – | – |
| K of L2H1@6 (query 12) | 0.00 ± 0.00 | +13.95 | +14.92 | +0.97 | +0.03 | -0.01 | -0.02 | +1.62 | -0.45 | +0.27 | -0.12 | – | – | – |
| K of L3H0@6 (query 12) | 0.47 ± 0.20 | +25.72 | +77.75 | +52.03 | -0.02 | -0.00 | +0.09 | +6.19 | +0.38 | +2.44 | +11.59 | +6.65 | -1.42 | +33.70 |
| K of L3H1@6 (query 12) | 0.00 ± 0.00 | +16.95 | -9.83 | -26.78 | +0.08 | +0.00 | -0.02 | -9.15 | -2.39 | +0.69 | -5.13 | -0.49 | -0.86 | -9.75 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@6 (query 12)**: node patch 0.47 ± 0.20; attention score +25.72 in the original, +77.75 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.09 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.09 ± 0.02 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.19 ± 1.59 | +12% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.38 ± 0.09 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.44 ± 0.35 | +5% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +11.59 ± 0.70 | +22% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.65 ± 1.45 | +13% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.42 ± 0.46 | -3% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +33.70 ± 1.03 | +65% |

**K of L3H0@8 (query 12)**: node patch 0.54 ± 0.13; attention score +72.64 in the original, +23.32 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.88 ± 0.39 | -8% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.94 ± 0.11 | -2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -8.78 ± 0.81 | +18% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -6.54 ± 0.69 | +13% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -19.23 ± 1.11 | +39% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -9.13 ± 0.87 | +19% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.11 ± 1.04 | +8% |

**MLP3@12**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@6 (query 12): 0.47 ± 0.20
- K of L3H0@8 (query 12): 0.54 ± 0.13
- MLP3@12: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 23 receivers (12 new, 11 already in the exploration), 21 below 0.2
    - K of L3H0@6 (query 12): 0.47 ± 0.20 (already in the exploration: an initial receiver)
    - K of L3H0@8 (query 12): 0.54 ± 0.13 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_bare_verb_into_adj_offset0_m2](paths_C3_bare_verb_into_adj_offset0_m2.png)

![paths_C3_bare_verb_into_adj_offset0_m2_edges](paths_C3_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.42 ± 0.04 in the original, -8.50 ± 0.02 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.92 ± 0.05 | carries | – |
| Q of L3H1@8 | 0 | initial | 0.35 ± 0.01 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.19 ± 0.30 | 0.93 ± 0.05 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.68 ± 0.06 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.03 ± 0.07 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.08 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.35 ± 0.01 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | -0.28 | +0.14 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | -0.13 | +0.11 | +0.23 | +0.23 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | -0.95 | +1.07 | +2.02 | -0.00 | +0.01 | +0.00 | +2.01 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | -1.37 | +0.25 | +1.62 | +0.01 | +0.00 | +0.01 | +1.60 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -4.41 | +7.93 | +12.34 | -0.07 | +0.05 | +0.04 | +8.74 | +1.84 | +0.47 | +1.79 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | +7.35 | +8.68 | +1.33 | +0.01 | -0.01 | -0.04 | +1.81 | -0.65 | -0.28 | +0.70 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | -4.14 | +23.19 | +27.33 | -0.13 | -0.01 | -0.03 | +8.14 | -0.16 | +0.33 | +3.04 | +1.86 | +0.42 | +15.81 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | +2.79 | +1.57 | -1.21 | +0.15 | -0.05 | -0.17 | +8.15 | -5.96 | -0.57 | -2.03 | -0.57 | -4.45 | +6.36 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@8**: node patch 0.35 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.00 ± 0.00 | none | – |

**MLP0@8**: node patch 0.92 ± 0.05.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.03 ± 0.05 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.04 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.03 ± 0.00 | none | – |
| MLP2 | 0.05 ± 0.01 | none | – |
| L3H0 | 0.02 ± 0.00 | none | – |
| L3H1 | 0.35 ± 0.01 | partial | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@8: 0.35 ± 0.01
- MLP0@8: 0.92 ± 0.05
- MLP3@8: 0.99 ± 0.00
  - edge from L3H1: 0.35 ± 0.01; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - Q of L3H1@8: 0.35 ± 0.01 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 8.9e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 8.4e-08 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C3_bare_verb_into_adj_offset0_m1](paths_C3_bare_verb_into_adj_offset0_m1.png)

![paths_C3_bare_verb_into_adj_offset0_m1_edges](paths_C3_bare_verb_into_adj_offset0_m1_edges.png)

### C3, bare, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- Swapped word at position 6, shared verb at position 8, `<sep>` at position 10 of the original (10 of the counterfactual), M2 reading position 11 of the original (12 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 11 → 12.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 9 (`jaguar`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 11 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 12)

Unpatched value of the measurement before it is normalized: +16.84 ± 3.25 in the original, -16.82 ± 3.33 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 10 (`<sep>`), 11 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@11 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| V of L3H0@6 (query 11) | 0 | initial | 0.52 ± 0.20 | carries | 0.00 / 0.00 / 1.00 |
| MLP0@6 | 1 | MLP0 → V of L3H0@6 (query 11) | 0.49 ± 0.14 | partial | 0.00 / 0.02 / 0.98 |
| K of L3H0@6 (query 11) | 0 | initial | 0.46 ± 0.14 | partial | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 3 | the shared verb (position 8) | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.03 |
| 3 | the swapped word (position 6) | 0.46 ± 0.14 | 0.00 ± 0.00 | 0.46 ± 0.14 | 0.52 ± 0.20 | 0.00 ± 0.00 | 0.52 ± 0.20 | 0.46 ± 0.14 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.03 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.46 ± 0.13 | partial | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 11) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 11) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 11) | 0.00 ± 0.00 | +0.06 | +0.41 | +0.35 | +0.00 | -0.00 | -0.00 | +0.36 | – | – | – | – | – | – |
| K of L1H1@8 (query 11) | 0.00 ± 0.00 | +0.01 | +0.29 | +0.28 | +0.00 | +0.00 | +0.01 | +0.27 | – | – | – | – | – | – |
| K of L2H0@8 (query 11) | 0.00 ± 0.00 | +1.96 | +1.04 | -0.92 | +0.00 | +0.01 | +0.02 | +0.60 | +0.10 | +0.82 | -2.10 | – | – | – |
| K of L2H1@8 (query 11) | 0.00 ± 0.00 | +3.72 | +13.48 | +9.76 | +0.00 | +0.01 | +0.02 | +1.07 | +0.08 | +3.54 | +5.11 | – | – | – |
| K of L3H0@8 (query 11) | 0.02 ± 0.03 | +21.54 | +69.34 | +47.80 | -0.00 | +0.00 | -0.01 | -3.62 | -0.36 | +10.01 | +9.98 | +17.44 | +6.67 | +7.35 |
| K of L3H1@8 (query 11) | 0.00 ± 0.00 | -21.15 | +2.19 | +23.34 | +0.00 | +0.00 | -0.00 | +2.73 | +0.10 | +2.33 | +5.23 | +2.36 | +3.81 | +2.02 |
| K of L0H0@6 (query 11) | 0.00 ± 0.00 | +0.10 | -0.37 | -0.47 | -0.47 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 11) | 0.00 ± 0.00 | +0.10 | -0.12 | -0.23 | -0.23 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 11) | 0.00 ± 0.00 | +0.20 | -1.35 | -1.54 | +0.00 | -0.01 | -0.01 | -1.53 | – | – | – | – | – | – |
| K of L1H1@6 (query 11) | 0.00 ± 0.00 | +0.49 | -0.15 | -0.64 | +0.00 | +0.00 | +0.01 | -0.65 | – | – | – | – | – | – |
| K of L2H0@6 (query 11) | 0.00 ± 0.00 | -0.14 | -3.32 | -3.17 | +0.05 | -0.01 | +0.03 | -1.07 | +1.20 | -0.12 | -3.30 | – | – | – |
| K of L2H1@6 (query 11) | 0.00 ± 0.00 | +14.89 | +13.98 | -0.92 | -0.02 | +0.01 | +0.03 | -1.13 | +0.28 | -0.26 | +0.51 | – | – | – |
| K of L3H0@6 (query 11) | 0.46 ± 0.14 | +73.92 | +28.47 | -45.45 | +0.03 | +0.03 | -0.04 | -0.02 | -0.61 | -1.81 | -4.92 | -5.79 | +1.85 | -24.74 |
| K of L3H1@6 (query 11) | 0.00 ± 0.00 | -7.55 | +14.62 | +22.17 | -0.09 | -0.00 | +0.02 | +6.20 | +2.36 | -0.91 | +4.42 | +0.05 | +0.81 | +8.15 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@6 (query 11)**: node patch 0.46 ± 0.14; attention score +73.92 in the original, +28.47 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.06 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 1.46 | +0% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.61 ± 0.12 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.81 ± 0.29 | +4% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.92 ± 0.78 | +11% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -5.79 ± 1.15 | +13% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.85 ± 0.29 | -4% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -24.74 ± 0.81 | +54% |

**V of L3H0@6 (query 11)**: node patch 0.52 ± 0.20.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.51 ± 0.21 | carries | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.04 ± 0.05 | none | 1.00 / 0.00 / 0.00 |

**MLP3@11**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@6**: node patch 0.49 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.51 ± 0.21 | carries | 0.00 / 0.02 / 0.98 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 13 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@6 (query 11): 0.46 ± 0.14
- V of L3H0@6 (query 11): 0.52 ± 0.20
  - edge from MLP0: 0.51 ± 0.21; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@6: 0.49 ± 0.14
      - edge from emb: 0.51 ± 0.21; a path ends here
- MLP3@11: 0.99 ± 0.00
  - edge from L3H0: 1.00 ± 0.01; it becomes 23 receivers (12 new, 11 already in the exploration), 21 below 0.2
    - K of L3H0@6 (query 11): 0.46 ± 0.14 (already in the exploration: an initial receiver)
    - V of L3H0@6 (query 11): 0.52 ± 0.20 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.6e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_bare_adj_into_verb_offset0_m2](paths_C3_bare_adj_into_verb_offset0_m2.png)

![paths_C3_bare_adj_into_verb_offset0_m2_edges](paths_C3_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.50 ± 0.02 in the original, +8.42 ± 0.04 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.81 ± 0.23 | carries | – |
| Q of L3H1@8 | 0 | initial | 0.39 ± 0.03 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.12 ± 0.06 | 0.78 ± 0.25 | 0.82 ± 0.23 |
| 1 | the swapped word (position 6) | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.00 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.02 ± 0.01 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.58 ± 0.04 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.12 ± 0.06 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.39 ± 0.03 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | +0.14 | -0.28 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | +0.11 | -0.13 | -0.23 | -0.23 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.02 ± 0.00 | +0.76 | -1.62 | -2.38 | +0.00 | -0.01 | -0.01 | -2.36 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | +0.11 | -1.64 | -1.75 | -0.01 | +0.00 | -0.00 | -1.74 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -7.40 | -20.41 | -13.01 | +0.05 | -0.07 | -0.10 | -9.02 | -2.42 | +0.20 | -1.27 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | +0.60 | -1.73 | -2.33 | +0.01 | +0.00 | +0.03 | -1.95 | +0.05 | +0.58 | -0.99 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | -9.80 | -64.98 | -55.18 | -0.00 | +0.01 | -0.07 | -23.93 | -5.24 | +2.16 | -2.37 | -4.33 | -0.17 | -17.83 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | +24.76 | -11.48 | -36.24 | +0.11 | -0.03 | -0.22 | -8.28 | -9.34 | +0.26 | -4.81 | +0.92 | -7.84 | -2.28 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@8**: node patch 0.39 ± 0.03.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.00 ± 0.00 | none | – |

**MLP0@8**: node patch 0.81 ± 0.23.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.02 ± 0.00 | none | – |
| L0H1 | 0.12 ± 0.06 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.03 ± 0.00 | none | – |
| L3H0 | 0.01 ± 0.00 | none | – |
| L3H1 | 0.38 ± 0.03 | partial | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@8: 0.39 ± 0.03
- MLP0@8: 0.81 ± 0.23
- MLP3@8: 0.99 ± 0.00
  - edge from L3H1: 0.38 ± 0.03; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - Q of L3H1@8: 0.39 ± 0.03 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.3e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9.3e-08 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C3_bare_adj_into_verb_offset0_m1](paths_C3_bare_adj_into_verb_offset0_m1.png)

![paths_C3_bare_adj_into_verb_offset0_m1_edges](paths_C3_bare_adj_into_verb_offset0_m1_edges.png)

### C3, det, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `this iguana who lifts the dog which zany tiger touches waits` -> `this the zany tiger touches which dog lifts who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar` -> `this the tiger kicks which dog lifts who iguana the jaguar touches`.
- Swapped word at position 8, shared verb at position 10, `<sep>` at position 12 of the original (13 of the counterfactual), M2 reading position 16 of the original (16 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 12 → 13, 13 → 14, 14 → 15.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 11 (`waits`), 15 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 16 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 16)

Unpatched value of the measurement before it is normalized: -16.78 ± 3.12 in the original, +16.89 ± 3.27 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 12 (`<sep>`), 13 (head-final word), 14 (head-final word), 16 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@10 (query 16) | 0 | initial | 0.52 ± 0.10 | carries | 0.00 / 0.00 / 1.00 |
| K of L3H0@8 (query 16) | 0 | initial | 0.48 ± 0.20 | partial | 0.02 / 0.00 / 0.98 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 10) | 0.52 ± 0.10 | 0.00 ± 0.00 | 0.52 ± 0.10 | 0.06 ± 0.03 | 0.00 ± 0.00 | 0.06 ± 0.03 | 0.52 ± 0.10 |
| 3 | the swapped word (position 8) | 0.48 ± 0.20 | 0.00 ± 0.00 | 0.48 ± 0.20 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.52 ± 0.10 | carries | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 16) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 16) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 16) | 0.00 ± 0.00 | +0.00 | -0.29 | -0.29 | +0.00 | +0.00 | +0.00 | -0.30 | – | – | – | – | – | – |
| K of L1H1@10 (query 16) | 0.00 ± 0.00 | +0.20 | +0.03 | -0.18 | +0.00 | -0.00 | -0.00 | -0.17 | – | – | – | – | – | – |
| K of L2H0@10 (query 16) | 0.00 ± 0.00 | +0.68 | +2.24 | +1.56 | +0.00 | -0.00 | -0.01 | -0.49 | +0.25 | -1.16 | +3.59 | – | – | – |
| K of L2H1@10 (query 16) | 0.00 ± 0.00 | +13.75 | +3.09 | -10.66 | +0.00 | -0.01 | -0.02 | -1.29 | -0.01 | -4.12 | -4.85 | – | – | – |
| K of L3H0@10 (query 16) | 0.52 ± 0.10 | +76.86 | +19.27 | -57.59 | -0.00 | -0.01 | -0.00 | +4.16 | +1.00 | -12.09 | -9.55 | -22.44 | -9.10 | -3.29 |
| K of L3H1@10 (query 16) | 0.00 ± 0.00 | +3.53 | -27.35 | -30.89 | -0.00 | -0.01 | -0.02 | -5.76 | +0.13 | -3.94 | -7.84 | -5.64 | -5.95 | -5.53 |
| K of L0H0@8 (query 16) | 0.00 ± 0.00 | -0.38 | +0.05 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 16) | 0.00 ± 0.00 | -0.14 | +0.08 | +0.22 | +0.22 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 16) | 0.00 ± 0.00 | -1.90 | -0.02 | +1.88 | +0.00 | +0.01 | +0.01 | +1.86 | – | – | – | – | – | – |
| K of L1H1@8 (query 16) | 0.00 ± 0.00 | -0.60 | +0.37 | +0.96 | -0.00 | -0.00 | -0.00 | +0.97 | – | – | – | – | – | – |
| K of L2H0@8 (query 16) | 0.00 ± 0.00 | -2.56 | +0.21 | +2.77 | -0.04 | +0.01 | -0.02 | -0.03 | -1.34 | +0.22 | +3.81 | – | – | – |
| K of L2H1@8 (query 16) | 0.00 ± 0.00 | +12.89 | +14.48 | +1.60 | +0.03 | -0.00 | -0.01 | +1.93 | -0.68 | +0.35 | +0.04 | – | – | – |
| K of L3H0@8 (query 16) | 0.48 ± 0.20 | +31.18 | +83.66 | +52.48 | -0.02 | +0.01 | +0.05 | +7.80 | +0.46 | +2.76 | +10.19 | +4.89 | -0.38 | +32.32 |
| K of L3H1@8 (query 16) | 0.00 ± 0.00 | +16.75 | -8.57 | -25.32 | +0.09 | +0.00 | -0.03 | -6.04 | -2.87 | +0.55 | -4.71 | -0.85 | -1.41 | -9.50 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@8 (query 16)**: node patch 0.48 ± 0.20; attention score +31.18 in the original, +83.66 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.09 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +7.80 ± 1.51 | +15% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.46 ± 0.15 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.76 ± 0.40 | +5% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.19 ± 0.57 | +19% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.89 ± 1.31 | +9% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.38 ± 0.31 | -1% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +32.32 ± 1.15 | +62% |

**K of L3H0@10 (query 16)**: node patch 0.52 ± 0.10; attention score +76.86 in the original, +19.27 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.16 ± 0.42 | -7% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.00 ± 0.14 | -2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -12.09 ± 1.10 | +21% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -9.55 ± 0.75 | +17% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -22.44 ± 1.32 | +39% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -9.10 ± 0.87 | +16% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.29 ± 1.02 | +6% |

**MLP3@16**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@8 (query 16): 0.48 ± 0.20
- K of L3H0@10 (query 16): 0.52 ± 0.10
- MLP3@16: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.00; it becomes 31 receivers (16 new, 15 already in the exploration), 29 below 0.2
    - K of L3H0@8 (query 16): 0.48 ± 0.20 (already in the exploration: an initial receiver)
    - K of L3H0@10 (query 16): 0.52 ± 0.10 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 6.7e-08 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_det_verb_into_adj_offset0_m2](paths_C3_det_verb_into_adj_offset0_m2.png)

![paths_C3_det_verb_into_adj_offset0_m2_edges](paths_C3_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: +8.37 ± 0.04 in the original, -8.45 ± 0.03 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@10 | 0 | initial | 0.96 ± 0.03 | carries | – |
| Q of L3H1@10 | 0 | initial | 0.36 ± 0.01 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.49 ± 0.35 | 0.96 ± 0.03 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.01 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.71 ± 0.06 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.06 ± 0.15 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.12 ± 0.04 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.03 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.36 ± 0.01 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | -0.33 | +0.10 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | -0.13 | +0.10 | +0.24 | +0.24 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.00 ± 0.00 | -1.16 | +1.32 | +2.49 | -0.00 | +0.01 | +0.00 | +2.49 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | -1.74 | +0.15 | +1.89 | +0.01 | +0.00 | +0.01 | +1.87 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -4.31 | +9.08 | +13.39 | -0.07 | +0.04 | +0.03 | +9.92 | +2.31 | +0.47 | +1.00 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | +6.40 | +7.95 | +1.55 | +0.01 | -0.00 | -0.03 | +2.19 | -0.82 | -0.22 | +0.48 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | +1.78 | +25.32 | +23.54 | -0.14 | -0.01 | -0.03 | +9.36 | -1.11 | +0.16 | +1.14 | +0.87 | -0.16 | +14.95 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | +0.92 | +3.03 | +2.11 | +0.14 | -0.04 | -0.11 | +8.33 | -5.87 | -0.53 | -0.34 | +0.13 | -4.54 | +6.59 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@10**: node patch 0.36 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.00 ± 0.01 | none | – |

**MLP0@10**: node patch 0.96 ± 0.03.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.06 ± 0.14 | none | – |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.05 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.04 ± 0.00 | none | – |
| MLP2 | 0.06 ± 0.01 | none | – |
| L3H0 | 0.03 ± 0.00 | none | – |
| L3H1 | 0.35 ± 0.01 | partial | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@10: 0.36 ± 0.01
- MLP0@10: 0.96 ± 0.03
- MLP3@10: 0.99 ± 0.00
  - edge from L3H1: 0.35 ± 0.01; it becomes 23 receivers (16 new, 7 already in the exploration), 22 below 0.2
    - Q of L3H1@10: 0.36 ± 0.01 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C3_det_verb_into_adj_offset0_m1](paths_C3_det_verb_into_adj_offset0_m1.png)

![paths_C3_det_verb_into_adj_offset0_m1_edges](paths_C3_det_verb_into_adj_offset0_m1_edges.png)

### C3, det, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar` -> `this the tiger kicks which dog lifts who iguana the jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who lifts the dog which zany tiger touches waits` -> `this the zany tiger touches which dog lifts who iguana waits`.
- Swapped word at position 8, shared verb at position 10, `<sep>` at position 13 of the original (12 of the counterfactual), M2 reading position 16 of the original (16 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 13 → 12, 14 → 13, 15 → 14.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 11 (`the`), 12 (`jaguar`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 16 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 16)

Unpatched value of the measurement before it is normalized: +16.89 ± 3.27 in the original, -16.78 ± 3.12 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 13 (`<sep>`), 14 (head-final word), 15 (head-final word), 16 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| V of L3H0@8 (query 16) | 0 | initial | 0.52 ± 0.21 | carries | 0.00 / 0.02 / 0.98 |
| MLP0@8 | 1 | MLP0 → V of L3H0@8 (query 16) | 0.49 ± 0.10 | partial | 0.00 / 0.02 / 0.98 |
| K of L3H0@8 (query 16) | 0 | initial | 0.48 ± 0.11 | partial | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 3 | the shared verb (position 10) | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 3 | the swapped word (position 8) | 0.48 ± 0.11 | 0.00 ± 0.00 | 0.48 ± 0.11 | 0.52 ± 0.21 | 0.00 ± 0.00 | 0.52 ± 0.21 | 0.48 ± 0.11 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.48 ± 0.10 | partial | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 16) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 16) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 16) | 0.00 ± 0.00 | -0.29 | -0.00 | +0.28 | -0.00 | -0.00 | -0.00 | +0.29 | – | – | – | – | – | – |
| K of L1H1@10 (query 16) | 0.00 ± 0.00 | +0.04 | +0.21 | +0.16 | -0.00 | +0.00 | +0.00 | +0.15 | – | – | – | – | – | – |
| K of L2H0@10 (query 16) | 0.00 ± 0.00 | +2.10 | +0.65 | -1.45 | +0.00 | +0.00 | +0.01 | +0.81 | -0.12 | +1.16 | -2.81 | – | – | – |
| K of L2H1@10 (query 16) | 0.00 ± 0.00 | +3.04 | +13.77 | +10.72 | +0.00 | +0.01 | +0.02 | +1.11 | +0.21 | +4.24 | +5.28 | – | – | – |
| K of L3H0@10 (query 16) | 0.00 ± 0.01 | +19.17 | +75.43 | +56.26 | -0.00 | +0.00 | -0.01 | -3.79 | -0.25 | +12.46 | +12.18 | +20.25 | +7.10 | +6.61 |
| K of L3H1@10 (query 16) | 0.00 ± 0.00 | -24.00 | +4.03 | +28.03 | -0.00 | +0.00 | +0.00 | +2.97 | +0.10 | +2.31 | +5.51 | +2.39 | +5.31 | +3.37 |
| K of L0H0@8 (query 16) | 0.00 ± 0.00 | +0.05 | -0.38 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 16) | 0.00 ± 0.00 | +0.08 | -0.14 | -0.22 | -0.22 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 16) | 0.00 ± 0.00 | -0.02 | -1.89 | -1.87 | +0.00 | -0.00 | -0.01 | -1.85 | – | – | – | – | – | – |
| K of L1H1@8 (query 16) | 0.00 ± 0.00 | +0.37 | -0.60 | -0.97 | +0.00 | +0.00 | +0.01 | -0.98 | – | – | – | – | – | – |
| K of L2H0@8 (query 16) | 0.00 ± 0.00 | +0.36 | -2.78 | -3.14 | +0.05 | -0.00 | +0.02 | -0.43 | +1.15 | -0.16 | -3.95 | – | – | – |
| K of L2H1@8 (query 16) | 0.00 ± 0.00 | +14.55 | +13.01 | -1.54 | -0.02 | +0.01 | +0.02 | -1.69 | +0.44 | -0.36 | +0.10 | – | – | – |
| K of L3H0@8 (query 16) | 0.48 ± 0.11 | +81.81 | +32.01 | -49.80 | +0.04 | +0.01 | -0.02 | -4.45 | -1.03 | -2.20 | -5.19 | -4.06 | +1.03 | -26.26 |
| K of L3H1@8 (query 16) | 0.00 ± 0.00 | -7.39 | +14.80 | +22.19 | -0.10 | -0.01 | +0.02 | +5.04 | +2.77 | -0.87 | +3.98 | +0.57 | +1.40 | +8.84 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@8 (query 16)**: node patch 0.48 ± 0.11; attention score +81.81 in the original, +32.01 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.07 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.45 ± 1.60 | +9% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.03 ± 0.19 | +2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.20 ± 0.34 | +4% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -5.19 ± 0.78 | +10% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.06 ± 1.07 | +8% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.03 ± 0.22 | -2% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -26.26 ± 0.93 | +53% |

**V of L3H0@8 (query 16)**: node patch 0.52 ± 0.21.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.50 ± 0.21 | carries | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.03 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**MLP3@16**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@8**: node patch 0.49 ± 0.10.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.51 ± 0.17 | carries | 0.02 / 0.00 / 0.98 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 17 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@8 (query 16): 0.48 ± 0.11
- V of L3H0@8 (query 16): 0.52 ± 0.21
  - edge from MLP0: 0.50 ± 0.21; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@8: 0.49 ± 0.10
      - edge from emb: 0.51 ± 0.17; a path ends here
- MLP3@16: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.00; it becomes 31 receivers (16 new, 15 already in the exploration), 29 below 0.2
    - K of L3H0@8 (query 16): 0.48 ± 0.11 (already in the exploration: an initial receiver)
    - V of L3H0@8 (query 16): 0.52 ± 0.21 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.9e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.2e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_det_adj_into_verb_offset0_m2](paths_C3_det_adj_into_verb_offset0_m2.png)

![paths_C3_det_adj_into_verb_offset0_m2_edges](paths_C3_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: -8.45 ± 0.03 in the original, +8.37 ± 0.04 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@10 | 0 | initial | 0.48 ± 0.27 | partial | – |
| Q of L3H1@10 | 0 | initial | 0.33 ± 0.02 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.08 ± 0.05 | 0.51 ± 0.28 | 0.49 ± 0.27 |
| 1 | the swapped word (position 8) | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.00 | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.04 ± 0.02 | 0.02 ± 0.01 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.47 ± 0.03 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.08 ± 0.05 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.33 ± 0.02 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | +0.10 | -0.33 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | +0.10 | -0.13 | -0.24 | -0.24 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.02 ± 0.00 | +0.91 | -1.90 | -2.81 | +0.00 | -0.01 | -0.01 | -2.80 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | -0.05 | -2.16 | -2.11 | -0.01 | -0.00 | -0.00 | -2.09 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -9.47 | -22.84 | -13.37 | +0.05 | -0.05 | -0.08 | -9.73 | -2.95 | +0.15 | -0.42 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | -0.61 | -2.51 | -1.90 | +0.01 | +0.00 | +0.02 | -1.98 | +0.04 | +0.62 | -0.57 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | -18.34 | -77.06 | -58.72 | -0.01 | -0.00 | -0.07 | -25.82 | -6.65 | +2.70 | -2.30 | -5.08 | +0.16 | -20.47 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | +23.42 | -13.34 | -36.76 | +0.12 | -0.04 | -0.17 | -7.97 | -10.88 | +0.27 | -4.56 | +0.88 | -7.63 | -3.45 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@10**: node patch 0.33 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | -0.01 ± 0.00 | none | – |

**MLP0@10**: node patch 0.48 ± 0.27.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.01 ± 0.00 | none | – |
| L0H1 | 0.08 ± 0.05 | none | – |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.03 ± 0.00 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.32 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@10: 0.33 ± 0.02
- MLP0@10: 0.48 ± 0.27
- MLP3@10: 0.99 ± 0.00
  - edge from L3H1: 0.32 ± 0.02; it becomes 23 receivers (16 new, 7 already in the exploration), 22 below 0.2
    - Q of L3H1@10: 0.33 ± 0.02 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9.5e-08 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C3_det_adj_into_verb_offset0_m1](paths_C3_det_adj_into_verb_offset0_m1.png)

![paths_C3_det_adj_into_verb_offset0_m1_edges](paths_C3_det_adj_into_verb_offset0_m1_edges.png)

### C4, bare, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `iguana who dog which zany tiger touches admires waits` -> `zany tiger touches which dog admires who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who dog which kicks tiger touches waits` -> `tiger kicks which dog touches who iguana waits`.
- Swapped word at position 5, shared verb at position 7, `<sep>` at position 10 of the original (9 of the counterfactual), M2 reading position 12 of the original (10 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 10 → 9, 12 → 10.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 8 (`admires`), 9 (`waits`), 11 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 12 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 10)

Unpatched value of the measurement before it is normalized: -16.92 ± 3.22 in the original, +17.04 ± 3.38 in the counterfactual. Source positions: 5 (swapped word), 6, 7 (shared verb), 10 (`<sep>`), 12 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@7 (query 12) | 0 | initial | 0.51 ± 0.12 | carries | 0.00 / 0.00 / 1.00 |
| K of L3H0@5 (query 12) | 0 | initial | 0.49 ± 0.20 | partial | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 7) | 0.51 ± 0.12 | 0.00 ± 0.00 | 0.51 ± 0.12 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.51 ± 0.12 |
| 3 | the swapped word (position 5) | 0.49 ± 0.20 | 0.00 ± 0.00 | 0.49 ± 0.20 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.51 ± 0.14 | carries | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 5), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 12) | 0.00 ± 0.00 | +0.06 | +0.06 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 12) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 12) | 0.00 ± 0.00 | -0.11 | +0.32 | +0.43 | -0.00 | +0.01 | +0.01 | +0.42 | – | – | – | – | – | – |
| K of L1H1@7 (query 12) | 0.00 ± 0.00 | +0.62 | +0.30 | -0.33 | -0.00 | -0.00 | -0.01 | -0.32 | – | – | – | – | – | – |
| K of L2H0@7 (query 12) | 0.00 ± 0.00 | +1.12 | +1.81 | +0.69 | +0.00 | -0.00 | -0.01 | +1.93 | -1.10 | -0.04 | -0.21 | – | – | – |
| K of L2H1@7 (query 12) | 0.00 ± 0.00 | +13.99 | +11.05 | -2.94 | +0.00 | -0.01 | -0.02 | -2.56 | +0.28 | -0.33 | -0.34 | – | – | – |
| K of L3H0@7 (query 12) | 0.51 ± 0.12 | +70.28 | +27.30 | -42.98 | -0.00 | -0.01 | +0.00 | -6.97 | +2.85 | -1.28 | +0.12 | -15.01 | +0.40 | -20.93 |
| K of L3H1@7 (query 12) | 0.00 ± 0.00 | +2.58 | -0.24 | -2.82 | -0.00 | -0.01 | -0.02 | -1.43 | -1.90 | -0.04 | -0.62 | -1.23 | -2.89 | +5.58 |
| K of L0H0@5 (query 12) | 0.00 ± 0.00 | -0.37 | +0.09 | +0.46 | +0.46 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 12) | 0.00 ± 0.00 | -0.15 | +0.10 | +0.25 | +0.25 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 12) | 0.00 ± 0.00 | -1.25 | -0.31 | +0.94 | +0.00 | +0.01 | +0.01 | +0.92 | – | – | – | – | – | – |
| K of L1H1@5 (query 12) | 0.00 ± 0.00 | +0.22 | +0.78 | +0.55 | -0.00 | -0.00 | -0.01 | +0.56 | – | – | – | – | – | – |
| K of L2H0@5 (query 12) | 0.00 ± 0.00 | -2.84 | -0.25 | +2.58 | -0.04 | +0.01 | -0.02 | +1.02 | -0.84 | +0.18 | +2.30 | – | – | – |
| K of L2H1@5 (query 12) | 0.00 ± 0.00 | +12.73 | +15.26 | +2.53 | +0.03 | -0.00 | -0.02 | +2.73 | -0.35 | +0.42 | -0.02 | – | – | – |
| K of L3H0@5 (query 12) | 0.49 ± 0.20 | +23.70 | +77.43 | +53.74 | -0.01 | -0.00 | +0.06 | +12.21 | -1.01 | +3.04 | +5.22 | +12.84 | -1.16 | +25.97 |
| K of L3H1@5 (query 12) | 0.00 ± 0.00 | +11.93 | -3.67 | -15.60 | +0.08 | -0.01 | -0.02 | -4.04 | -1.90 | +0.53 | -2.06 | +0.16 | -1.59 | -5.61 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@5 (query 12)**: node patch 0.49 ± 0.20; attention score +23.70 in the original, +77.43 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.08 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.06 ± 0.02 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +12.21 ± 1.49 | +23% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.01 ± 0.10 | -2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.04 ± 0.25 | +6% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.22 ± 0.65 | +10% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +12.84 ± 1.32 | +24% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.16 ± 0.33 | -2% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +25.97 ± 0.95 | +48% |

**K of L3H0@7 (query 12)**: node patch 0.51 ± 0.12; attention score +70.28 in the original, +27.30 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -6.97 ± 0.94 | +16% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.85 ± 0.20 | -7% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.28 ± 0.65 | +3% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.12 ± 0.69 | -0% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -15.01 ± 1.44 | +35% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.40 ± 0.34 | -1% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -20.93 ± 1.26 | +49% |

**MLP3@12**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 10 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@5 (query 12): 0.49 ± 0.20
- K of L3H0@7 (query 12): 0.51 ± 0.12
- MLP3@12: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 21 receivers (10 new, 11 already in the exploration), 19 below 0.2
    - K of L3H0@5 (query 12): 0.49 ± 0.20 (already in the exploration: an initial receiver)
    - K of L3H0@7 (query 12): 0.51 ± 0.12 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 4.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.5e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C4_bare_verb_into_adj_offset0_m2](paths_C4_bare_verb_into_adj_offset0_m2.png)

![paths_C4_bare_verb_into_adj_offset0_m2_edges](paths_C4_bare_verb_into_adj_offset0_m2_edges.png)

P-M1 was not run: M1 is not reported for C4 (a verb follows the shared verb in both sentences).

### C4, bare, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `iguana who dog which kicks tiger touches waits` -> `tiger kicks which dog touches who iguana waits`.
- Pair 0, counterfactual (adjective sentence): `iguana who dog which zany tiger touches admires waits` -> `zany tiger touches which dog admires who iguana waits`.
- Swapped word at position 5, shared verb at position 7, `<sep>` at position 9 of the original (10 of the counterfactual), M2 reading position 10 of the original (12 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 9 → 10, 10 → 12.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 8 (`waits`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 10 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 12)

Unpatched value of the measurement before it is normalized: +17.04 ± 3.38 in the original, -16.92 ± 3.22 in the counterfactual. Source positions: 5 (swapped word), 6, 7 (shared verb), 9 (`<sep>`), 10 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@5 | 1 | MLP0 → V of L3H0@5 (query 10) | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| V of L3H0@5 (query 10) | 0 | initial | 0.51 ± 0.20 | carries | 0.00 / 0.00 / 1.00 |
| K of L3H0@5 (query 10) | 0 | initial | 0.50 ± 0.13 | partial | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 3 | the shared verb (position 7) | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 3 | the swapped word (position 5) | 0.50 ± 0.13 | 0.00 ± 0.00 | 0.50 ± 0.13 | 0.51 ± 0.20 | 0.00 ± 0.00 | 0.51 ± 0.20 | 0.50 ± 0.13 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.54 ± 0.19 | carries | 0.05 / 0.09 / 0.86 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 5), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 10) | 0.00 ± 0.00 | +0.07 | +0.07 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 10) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 10) | 0.00 ± 0.00 | +0.32 | -0.11 | -0.43 | -0.00 | -0.00 | -0.01 | -0.42 | – | – | – | – | – | – |
| K of L1H1@7 (query 10) | 0.00 ± 0.00 | +0.29 | +0.64 | +0.35 | -0.00 | +0.00 | +0.01 | +0.34 | – | – | – | – | – | – |
| K of L2H0@7 (query 10) | 0.00 ± 0.00 | +1.80 | +1.20 | -0.60 | -0.00 | +0.00 | +0.02 | -2.17 | +0.93 | +0.03 | +0.50 | – | – | – |
| K of L2H1@7 (query 10) | 0.00 ± 0.00 | +10.69 | +13.63 | +2.94 | +0.00 | +0.01 | +0.03 | +2.41 | -0.16 | +0.33 | +0.26 | – | – | – |
| K of L3H0@7 (query 10) | 0.00 ± 0.01 | +25.10 | +66.34 | +41.23 | -0.00 | +0.01 | +0.00 | +8.47 | -0.72 | +1.55 | -0.86 | +14.57 | -0.11 | +20.14 |
| K of L3H1@7 (query 10) | 0.00 ± 0.00 | +1.42 | +1.12 | -0.30 | -0.00 | +0.01 | +0.02 | +0.35 | +1.89 | -0.07 | +0.57 | +0.45 | +2.90 | -6.25 |
| K of L0H0@5 (query 10) | 0.00 ± 0.00 | +0.10 | -0.38 | -0.47 | -0.47 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 10) | 0.00 ± 0.00 | +0.09 | -0.12 | -0.21 | -0.21 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 10) | 0.00 ± 0.00 | -0.31 | -1.25 | -0.94 | -0.00 | -0.01 | -0.01 | -0.92 | – | – | – | – | – | – |
| K of L1H1@5 (query 10) | 0.00 ± 0.00 | +0.81 | +0.25 | -0.56 | +0.00 | +0.00 | +0.01 | -0.57 | – | – | – | – | – | – |
| K of L2H0@5 (query 10) | 0.00 ± 0.00 | +0.02 | -3.03 | -3.05 | +0.05 | -0.01 | +0.03 | -1.35 | +0.67 | -0.10 | -2.35 | – | – | – |
| K of L2H1@5 (query 10) | 0.00 ± 0.00 | +14.96 | +12.63 | -2.33 | -0.02 | +0.01 | +0.02 | -2.21 | +0.12 | -0.39 | +0.38 | – | – | – |
| K of L3H0@5 (query 10) | 0.50 ± 0.13 | +72.68 | +28.08 | -44.59 | +0.03 | +0.03 | -0.05 | -5.31 | +0.68 | -2.40 | -1.92 | -10.57 | +1.06 | -20.54 |
| K of L3H1@5 (query 10) | 0.00 ± 0.00 | -3.85 | +9.42 | +13.27 | -0.10 | +0.01 | +0.02 | +3.70 | +1.59 | -0.65 | +2.11 | +0.15 | +1.56 | +5.27 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@5 (query 10)**: node patch 0.50 ± 0.13; attention score +72.68 in the original, +28.08 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.06 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.05 ± 0.02 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -5.31 ± 1.50 | +12% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.68 ± 0.16 | -2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.40 ± 0.19 | +5% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.92 ± 0.52 | +4% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -10.57 ± 1.08 | +24% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.06 ± 0.25 | -2% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -20.54 ± 0.96 | +46% |

**V of L3H0@5 (query 10)**: node patch 0.51 ± 0.20.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.49 ± 0.21 | partial | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.04 ± 0.05 | none | 1.00 / 0.00 / 0.00 |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@5**: node patch 1.00 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L0H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 11 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@5 (query 10): 0.50 ± 0.13
- V of L3H0@5 (query 10): 0.51 ± 0.20
  - edge from MLP0: 0.49 ± 0.21; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@5: 1.00 ± 0.01
      - edge from emb: 1.00 ± 0.01; a path ends here
- MLP3@10: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 21 receivers (10 new, 11 already in the exploration), 19 below 0.2
    - K of L3H0@5 (query 10): 0.50 ± 0.13 (already in the exploration: an initial receiver)
    - V of L3H0@5 (query 10): 0.51 ± 0.20 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.4e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C4_bare_adj_into_verb_offset0_m2](paths_C4_bare_adj_into_verb_offset0_m2.png)

![paths_C4_bare_adj_into_verb_offset0_m2_edges](paths_C4_bare_adj_into_verb_offset0_m2_edges.png)

P-M1 was not run: M1 is not reported for C4 (a verb follows the shared verb in both sentences).

### C4, det, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `this iguana who the dog which zany tiger touches admires waits` -> `this the zany tiger touches which dog admires who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who the dog which kicks tiger touches waits` -> `this the tiger kicks which dog touches who iguana waits`.
- Swapped word at position 7, shared verb at position 9, `<sep>` at position 12 of the original (11 of the counterfactual), M2 reading position 16 of the original (14 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 12 → 11, 13 → 12, 14 → 13, 16 → 14.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 10 (`admires`), 11 (`waits`), 15 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 16 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 14)

Unpatched value of the measurement before it is normalized: -16.84 ± 3.11 in the original, +16.75 ± 3.26 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 12 (`<sep>`), 13 (head-final word), 14 (head-final word), 16 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@9 (query 16) | 0 | initial | 0.52 ± 0.09 | carries | 0.00 / 0.00 / 1.00 |
| K of L3H0@7 (query 16) | 0 | initial | 0.46 ± 0.21 | partial | 0.05 / 0.00 / 0.95 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 |
| 2 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 9) | 0.52 ± 0.09 | 0.00 ± 0.00 | 0.52 ± 0.09 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.52 ± 0.09 |
| 3 | the swapped word (position 7) | 0.46 ± 0.21 | 0.00 ± 0.00 | 0.46 ± 0.21 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.96 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.48 ± 0.15 | partial | 0.06 / 0.05 / 0.89 |
| All layers: K and V of all heads at the swapped word | 16 | 0.96 ± 0.06 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 16) | 0.00 ± 0.00 | +0.06 | +0.06 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 16) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 16) | 0.00 ± 0.00 | -0.34 | +0.09 | +0.43 | +0.00 | +0.00 | +0.01 | +0.42 | – | – | – | – | – | – |
| K of L1H1@9 (query 16) | 0.00 ± 0.00 | +0.58 | +0.23 | -0.35 | +0.00 | -0.00 | -0.00 | -0.35 | – | – | – | – | – | – |
| K of L2H0@9 (query 16) | 0.00 ± 0.00 | +1.51 | +1.38 | -0.13 | -0.00 | +0.00 | -0.01 | +0.90 | -0.99 | -0.03 | -0.11 | – | – | – |
| K of L2H1@9 (query 16) | 0.00 ± 0.00 | +13.84 | +11.41 | -2.43 | +0.00 | -0.01 | -0.02 | -2.40 | +0.04 | -0.26 | +0.07 | – | – | – |
| K of L3H0@9 (query 16) | 0.52 ± 0.09 | +79.76 | +33.57 | -46.19 | -0.00 | -0.01 | -0.01 | -7.12 | +3.10 | -1.10 | -0.01 | -17.98 | +1.28 | -21.80 |
| K of L3H1@9 (query 16) | 0.00 ± 0.00 | +4.16 | +1.63 | -2.53 | -0.00 | -0.01 | -0.02 | -1.24 | -2.63 | +0.16 | -0.18 | -1.43 | -3.84 | +6.94 |
| K of L0H0@7 (query 16) | 0.00 ± 0.00 | -0.37 | +0.07 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 16) | 0.00 ± 0.00 | -0.14 | +0.08 | +0.22 | +0.22 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 16) | 0.00 ± 0.00 | -1.71 | -0.55 | +1.15 | +0.00 | +0.01 | +0.01 | +1.14 | – | – | – | – | – | – |
| K of L1H1@7 (query 16) | 0.00 ± 0.00 | -0.11 | +0.67 | +0.77 | -0.00 | -0.00 | -0.00 | +0.78 | – | – | – | – | – | – |
| K of L2H0@7 (query 16) | 0.00 ± 0.00 | -1.53 | +0.25 | +1.78 | -0.05 | +0.01 | -0.02 | +0.52 | -0.84 | +0.22 | +2.03 | – | – | – |
| K of L2H1@7 (query 16) | 0.00 ± 0.00 | +11.88 | +14.58 | +2.70 | +0.03 | -0.00 | -0.01 | +2.73 | -0.44 | +0.51 | +0.11 | – | – | – |
| K of L3H0@7 (query 16) | 0.46 ± 0.21 | +32.71 | +83.41 | +50.70 | -0.01 | +0.00 | +0.05 | +10.07 | -1.03 | +3.69 | +5.88 | +11.30 | -0.14 | +26.75 |
| K of L3H1@7 (query 16) | 0.00 ± 0.00 | +11.02 | -4.80 | -15.82 | +0.09 | -0.01 | -0.03 | -3.30 | -1.82 | +0.48 | -1.98 | -0.03 | -2.45 | -5.83 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@7 (query 16)**: node patch 0.46 ± 0.21; attention score +32.71 in the original, +83.41 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.08 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.02 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.07 ± 1.47 | +20% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.03 ± 0.10 | -2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.69 ± 0.27 | +7% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.88 ± 0.69 | +12% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +11.30 ± 1.13 | +22% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.14 ± 0.36 | -0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +26.75 ± 1.06 | +53% |

**K of L3H0@9 (query 16)**: node patch 0.52 ± 0.09; attention score +79.76 in the original, +33.57 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -7.12 ± 1.03 | +15% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.10 ± 0.22 | -7% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.10 ± 0.65 | +2% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.59 | +0% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -17.98 ± 1.15 | +39% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.28 ± 0.32 | -3% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -21.80 ± 1.02 | +47% |

**MLP3@16**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 14 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@7 (query 16): 0.46 ± 0.21
- K of L3H0@9 (query 16): 0.52 ± 0.09
- MLP3@16: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.00; it becomes 29 receivers (14 new, 15 already in the exploration), 27 below 0.2
    - K of L3H0@7 (query 16): 0.46 ± 0.21 (already in the exploration: an initial receiver)
    - K of L3H0@9 (query 16): 0.52 ± 0.09 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.4e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C4_det_verb_into_adj_offset0_m2](paths_C4_det_verb_into_adj_offset0_m2.png)

![paths_C4_det_verb_into_adj_offset0_m2_edges](paths_C4_det_verb_into_adj_offset0_m2_edges.png)

P-M1 was not run: M1 is not reported for C4 (a verb follows the shared verb in both sentences).

### C4, det, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `this iguana who the dog which kicks tiger touches waits` -> `this the tiger kicks which dog touches who iguana waits`.
- Pair 0, counterfactual (adjective sentence): `this iguana who the dog which zany tiger touches admires waits` -> `this the zany tiger touches which dog admires who iguana waits`.
- Swapped word at position 7, shared verb at position 9, `<sep>` at position 11 of the original (12 of the counterfactual), M2 reading position 14 of the original (16 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 11 → 12, 12 → 13, 13 → 14, 14 → 16.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 10 (`waits`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 14 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 16)

Unpatched value of the measurement before it is normalized: +16.75 ± 3.26 in the original, -16.84 ± 3.11 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 11 (`<sep>`), 12 (head-final word), 13 (head-final word), 14 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@7 | 1 | MLP0 → V of L3H0@7 (query 14) | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| MLP3@14 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| V of L3H0@7 (query 14) | 0 | initial | 0.51 ± 0.21 | carries | 0.00 / 0.02 / 0.98 |
| K of L3H0@7 (query 14) | 0 | initial | 0.50 ± 0.18 | partial | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 3 | the shared verb (position 9) | 0.05 ± 0.07 | 0.00 ± 0.00 | 0.05 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.06 |
| 3 | the swapped word (position 7) | 0.50 ± 0.18 | 0.00 ± 0.00 | 0.50 ± 0.18 | 0.51 ± 0.21 | 0.00 ± 0.00 | 0.51 ± 0.21 | 0.50 ± 0.18 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.05 ± 0.08 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.59 ± 0.22 | carries | 0.00 / 0.23 / 0.77 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 14) | 0.00 ± 0.00 | +0.07 | +0.07 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 14) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 14) | 0.00 ± 0.00 | +0.07 | -0.35 | -0.42 | +0.00 | -0.00 | -0.01 | -0.41 | – | – | – | – | – | – |
| K of L1H1@9 (query 14) | 0.00 ± 0.00 | +0.21 | +0.58 | +0.37 | -0.00 | +0.00 | +0.01 | +0.37 | – | – | – | – | – | – |
| K of L2H0@9 (query 14) | 0.00 ± 0.00 | +1.35 | +1.60 | +0.24 | -0.00 | +0.00 | +0.01 | -1.05 | +0.99 | +0.03 | +0.16 | – | – | – |
| K of L2H1@9 (query 14) | 0.00 ± 0.00 | +11.29 | +13.69 | +2.40 | +0.00 | +0.01 | +0.02 | +2.16 | +0.02 | +0.27 | -0.23 | – | – | – |
| K of L3H0@9 (query 14) | 0.05 ± 0.07 | +32.91 | +77.57 | +44.66 | -0.00 | +0.01 | +0.01 | +8.57 | -0.86 | +1.21 | -1.61 | +18.72 | -0.70 | +21.73 |
| K of L3H1@9 (query 14) | 0.00 ± 0.00 | +2.16 | +3.13 | +0.97 | -0.00 | +0.01 | +0.02 | +0.65 | +2.47 | -0.16 | +0.14 | +1.20 | +3.73 | -6.83 |
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | +0.08 | -0.39 | -0.47 | -0.47 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | +0.10 | -0.16 | -0.25 | -0.25 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | -0.56 | -1.68 | -1.12 | -0.00 | -0.00 | -0.01 | -1.11 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | +0.69 | -0.04 | -0.73 | +0.00 | +0.00 | +0.00 | -0.74 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.00 ± 0.00 | +0.36 | -1.41 | -1.77 | +0.05 | -0.00 | +0.02 | -0.38 | +0.74 | -0.19 | -1.96 | – | – | – |
| K of L2H1@7 (query 14) | 0.00 ± 0.00 | +14.46 | +11.85 | -2.61 | -0.02 | +0.01 | +0.02 | -2.36 | +0.21 | -0.48 | +0.24 | – | – | – |
| K of L3H0@7 (query 14) | 0.50 ± 0.18 | +81.00 | +33.40 | -47.60 | +0.04 | +0.02 | -0.04 | -4.27 | +0.40 | -2.94 | -2.57 | -8.99 | +0.21 | -21.31 |
| K of L3H1@7 (query 14) | 0.00 ± 0.00 | -5.22 | +9.90 | +15.12 | -0.10 | +0.01 | +0.03 | +3.50 | +1.60 | -0.73 | +2.07 | +0.17 | +2.24 | +6.29 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@7 (query 14)**: node patch 0.50 ± 0.18; attention score +81.00 in the original, +33.40 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.06 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.27 ± 1.64 | +9% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.40 ± 0.18 | -1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.94 ± 0.22 | +6% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.57 ± 0.55 | +5% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -8.99 ± 0.97 | +19% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.21 ± 0.27 | -0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -21.31 ± 1.03 | +45% |

**V of L3H0@7 (query 14)**: node patch 0.51 ± 0.21.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.50 ± 0.22 | partial | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.03 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**MLP3@14**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@7**: node patch 0.99 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 15 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@7 (query 14): 0.50 ± 0.18
- V of L3H0@7 (query 14): 0.51 ± 0.21
  - edge from MLP0: 0.50 ± 0.22; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@7: 0.99 ± 0.01
      - edge from emb: 1.00 ± 0.01; a path ends here
- MLP3@14: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.00; it becomes 29 receivers (14 new, 15 already in the exploration), 27 below 0.2
    - K of L3H0@7 (query 14): 0.50 ± 0.18 (already in the exploration: an initial receiver)
    - V of L3H0@7 (query 14): 0.51 ± 0.21 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 8.9e-08 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C4_det_adj_into_verb_offset0_m2](paths_C4_det_adj_into_verb_offset0_m2.png)

![paths_C4_det_adj_into_verb_offset0_m2_edges](paths_C4_det_adj_into_verb_offset0_m2_edges.png)

P-M1 was not run: M1 is not reported for C4 (a verb follows the shared verb in both sentences).

### C5, bare, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `iguana lifts dog who tiger which zany jaguar touches admires` -> `iguana zany jaguar touches which tiger admires who dog lifts`.
- Pair 0, counterfactual (verb sentence): `iguana lifts dog who tiger which kicks jaguar touches` -> `iguana jaguar kicks which tiger touches who dog lifts`.
- Swapped word at position 7, shared verb at position 9, `<sep>` at position 11 of the original (10 of the counterfactual), M2 reading position 14 of the original (12 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 11 → 10, 12 → 11, 14 → 12.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 10 (`admires`), 13 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 14 of the original (after the noun `jaguar` in pair 0; the counterfactual's own is position 12)

Unpatched value of the measurement before it is normalized: -16.35 ± 3.14 in the original, +16.51 ± 3.18 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 11 (`<sep>`), 12 (head-final word), 14 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@14 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@9 (query 14) | 0 | initial | 0.50 ± 0.06 | carries | 0.00 / 0.00 / 1.00 |
| K of L3H0@7 (query 14) | 0 | initial | 0.36 ± 0.22 | partial | 0.23 / 0.03 / 0.73 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 9) | 0.50 ± 0.06 | 0.00 ± 0.00 | 0.50 ± 0.06 | 0.07 ± 0.03 | 0.00 ± 0.00 | 0.07 ± 0.03 | 0.50 ± 0.06 |
| 3 | the swapped word (position 7) | 0.36 ± 0.22 | 0.00 ± 0.00 | 0.36 ± 0.22 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.82 ± 0.23 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.50 ± 0.07 | carries | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.68 ± 0.30 | carries | 0.28 / 0.72 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.01 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 1.01 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 14) | 0.00 ± 0.00 | +0.07 | +0.07 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 14) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 14) | 0.00 ± 0.00 | +0.40 | +0.11 | -0.29 | -0.00 | +0.00 | +0.01 | -0.30 | – | – | – | – | – | – |
| K of L1H1@9 (query 14) | 0.00 ± 0.00 | +0.30 | +0.04 | -0.26 | +0.00 | -0.00 | -0.01 | -0.26 | – | – | – | – | – | – |
| K of L2H0@9 (query 14) | 0.00 ± 0.00 | +0.13 | -0.83 | -0.97 | +0.00 | -0.00 | +0.00 | +0.59 | -0.23 | +0.02 | -1.54 | – | – | – |
| K of L2H1@9 (query 14) | 0.00 ± 0.00 | +5.20 | +4.00 | -1.21 | -0.00 | -0.00 | -0.00 | -1.14 | +0.19 | -0.11 | -0.26 | – | – | – |
| K of L3H0@9 (query 14) | 0.50 ± 0.06 | +58.88 | +10.95 | -47.93 | +0.00 | -0.01 | -0.03 | +1.07 | +1.46 | +0.05 | -4.71 | -26.10 | -1.43 | -21.61 |
| K of L3H1@9 (query 14) | 0.00 ± 0.00 | -4.43 | -9.67 | -5.24 | -0.00 | +0.01 | +0.03 | -1.22 | +0.68 | -0.05 | -2.32 | -3.79 | +1.04 | +0.24 |
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | -0.39 | +0.08 | +0.46 | +0.46 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | -0.15 | +0.10 | +0.25 | +0.25 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | -1.32 | +0.32 | +1.64 | +0.00 | +0.01 | +0.01 | +1.63 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | -0.44 | +0.29 | +0.72 | -0.00 | -0.00 | -0.01 | +0.74 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.00 ± 0.00 | -1.47 | -2.33 | -0.86 | +0.02 | +0.01 | -0.00 | -0.64 | -1.73 | -0.10 | +1.62 | – | – | – |
| K of L2H1@7 (query 14) | 0.00 ± 0.00 | +4.79 | +5.16 | +0.36 | +0.02 | +0.01 | -0.00 | +1.50 | -0.77 | -0.04 | -0.40 | – | – | – |
| K of L3H0@7 (query 14) | 0.36 ± 0.22 | +11.34 | +60.77 | +49.43 | -0.08 | -0.03 | +0.04 | +10.12 | +1.15 | -0.73 | +7.49 | +11.57 | -2.79 | +22.45 |
| K of L3H1@7 (query 14) | 0.00 ± 0.00 | +9.26 | -4.25 | -13.51 | +0.02 | +0.02 | +0.02 | -1.02 | -1.38 | +0.12 | -3.44 | +1.57 | +0.28 | -8.71 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@7 (query 14)**: node patch 0.36 ± 0.22; attention score +11.34 in the original, +60.77 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.08 ± 0.10 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.12 ± 1.65 | +20% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.15 ± 0.22 | +2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.73 ± 0.11 | -1% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +7.49 ± 0.70 | +15% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +11.57 ± 1.28 | +23% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.79 ± 0.23 | -6% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +22.45 ± 1.28 | +45% |

**K of L3H0@9 (query 14)**: node patch 0.50 ± 0.06; attention score +58.88 in the original, +10.95 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.07 ± 0.32 | -2% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.46 ± 0.23 | -3% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.05 | -0% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.71 ± 0.44 | +10% |
| L2H0 | 0.02 ± 0.07 | none | 0.98 / 0.00 / 0.02 | -26.10 ± 1.79 | +54% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.43 ± 0.35 | +3% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -21.61 ± 1.16 | +45% |

**MLP3@14**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 14 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@7 (query 14): 0.36 ± 0.22
- K of L3H0@9 (query 14): 0.50 ± 0.06
- MLP3@14: 0.99 ± 0.00
  - edge from L3H0: 1.00 ± 0.01; it becomes 27 receivers (14 new, 13 already in the exploration), 25 below 0.2
    - K of L3H0@7 (query 14): 0.36 ± 0.22 (already in the exploration: an initial receiver)
    - K of L3H0@9 (query 14): 0.50 ± 0.06 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C5_bare_verb_into_adj_offset0_m2](paths_C5_bare_verb_into_adj_offset0_m2.png)

![paths_C5_bare_verb_into_adj_offset0_m2_edges](paths_C5_bare_verb_into_adj_offset0_m2_edges.png)

P-M1 was not run: M1 is not reported for C5 (the verb sentence ends at the shared verb, and `<sep>` is not in the training loss).

### C5, bare, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `iguana lifts dog who tiger which kicks jaguar touches` -> `iguana jaguar kicks which tiger touches who dog lifts`.
- Pair 0, counterfactual (adjective sentence): `iguana lifts dog who tiger which zany jaguar touches admires` -> `iguana zany jaguar touches which tiger admires who dog lifts`.
- Swapped word at position 7, shared verb at position 9, `<sep>` at position 10 of the original (11 of the counterfactual), M2 reading position 12 of the original (14 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 10 → 11, 11 → 12, 12 → 14.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): none.

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 12 of the original (after the noun `jaguar` in pair 0; the counterfactual's own is position 14)

Unpatched value of the measurement before it is normalized: +16.51 ± 3.18 in the original, -16.35 ± 3.14 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 10 (`<sep>`), 11 (head-final word), 12 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@7 | 1 | MLP0 → V of L3H0@7 (query 12) | 1.00 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| MLP3@12 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| V of L3H0@7 (query 12) | 0 | initial | 0.52 ± 0.18 | carries | 0.02 / 0.05 / 0.94 |
| K of L3H0@7 (query 12) | 0 | initial | 0.50 ± 0.05 | carries | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| 2 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 9) | 0.09 ± 0.12 | 0.00 ± 0.00 | 0.09 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.09 ± 0.13 |
| 3 | the swapped word (position 7) | 0.50 ± 0.05 | 0.00 ± 0.00 | 0.50 ± 0.05 | 0.52 ± 0.18 | 0.00 ± 0.00 | 0.52 ± 0.18 | 0.50 ± 0.05 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.17 ± 0.20 | none | 0.94 / 0.06 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.50 ± 0.07 | carries | 0.02 / 0.00 / 0.98 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 12) | 0.00 ± 0.00 | +0.07 | +0.07 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 12) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 12) | 0.00 ± 0.00 | +0.10 | +0.41 | +0.31 | +0.00 | -0.00 | -0.00 | +0.32 | – | – | – | – | – | – |
| K of L1H1@9 (query 12) | 0.00 ± 0.00 | +0.07 | +0.31 | +0.23 | -0.00 | +0.00 | +0.01 | +0.23 | – | – | – | – | – | – |
| K of L2H0@9 (query 12) | 0.00 ± 0.00 | -0.74 | +0.28 | +1.02 | +0.00 | +0.00 | -0.00 | -0.60 | +0.22 | -0.07 | +1.29 | – | – | – |
| K of L2H1@9 (query 12) | 0.00 ± 0.00 | +3.83 | +5.00 | +1.17 | -0.00 | +0.00 | +0.00 | +1.04 | -0.21 | +0.08 | +0.16 | – | – | – |
| K of L3H0@9 (query 12) | 0.09 ± 0.12 | +15.38 | +53.94 | +38.56 | -0.00 | +0.00 | +0.00 | -2.77 | -0.88 | -0.39 | +3.36 | +19.73 | +1.16 | +16.23 |
| K of L3H1@9 (query 12) | 0.00 ± 0.00 | -8.91 | -4.30 | +4.62 | -0.00 | -0.01 | -0.03 | +1.14 | -0.51 | +0.02 | +2.02 | +3.12 | -1.10 | -0.13 |
| K of L0H0@7 (query 12) | 0.00 ± 0.00 | +0.07 | -0.39 | -0.46 | -0.46 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 12) | 0.00 ± 0.00 | +0.10 | -0.15 | -0.25 | -0.25 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 12) | 0.00 ± 0.00 | +0.33 | -1.33 | -1.66 | +0.00 | -0.01 | -0.01 | -1.64 | – | – | – | – | – | – |
| K of L1H1@7 (query 12) | 0.00 ± 0.00 | +0.28 | -0.47 | -0.76 | +0.00 | +0.00 | +0.01 | -0.77 | – | – | – | – | – | – |
| K of L2H0@7 (query 12) | 0.00 ± 0.00 | -2.08 | -1.34 | +0.74 | -0.01 | -0.01 | +0.00 | +0.47 | +1.72 | +0.14 | -1.57 | – | – | – |
| K of L2H1@7 (query 12) | 0.00 ± 0.00 | +5.01 | +4.60 | -0.40 | -0.02 | -0.01 | +0.01 | -1.48 | +0.63 | +0.04 | +0.36 | – | – | – |
| K of L3H0@7 (query 12) | 0.50 ± 0.05 | +56.43 | +10.00 | -46.44 | +0.08 | +0.06 | -0.01 | -8.15 | -1.76 | +0.16 | -5.91 | -11.59 | +2.38 | -20.13 |
| K of L3H1@7 (query 12) | 0.00 ± 0.00 | -3.76 | +9.71 | +13.47 | -0.03 | -0.04 | -0.04 | +1.13 | +1.48 | +0.01 | +4.18 | -1.34 | -0.65 | +9.62 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@7 (query 12)**: node patch 0.50 ± 0.05; attention score +56.43 in the original, +10.00 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.08 ± 0.08 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.06 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -8.15 ± 1.48 | +18% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.76 ± 0.22 | +4% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.16 ± 0.05 | -0% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -5.91 ± 0.67 | +13% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -11.59 ± 1.08 | +25% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.38 ± 0.17 | -5% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -20.13 ± 1.16 | +43% |

**V of L3H0@7 (query 12)**: node patch 0.52 ± 0.18.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.50 ± 0.21 | carries | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.04 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.04 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**MLP3@12**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@7**: node patch 1.00 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 1.00 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 15 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@7 (query 12): 0.50 ± 0.05
- V of L3H0@7 (query 12): 0.52 ± 0.18
  - edge from MLP0: 0.50 ± 0.21; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@7: 1.00 ± 0.02
      - edge from emb: 1.00 ± 0.02; a path ends here
- MLP3@12: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 27 receivers (14 new, 13 already in the exploration), 25 below 0.2
    - K of L3H0@7 (query 12): 0.50 ± 0.05 (already in the exploration: an initial receiver)
    - V of L3H0@7 (query 12): 0.52 ± 0.18 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.4e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C5_bare_adj_into_verb_offset0_m2](paths_C5_bare_adj_into_verb_offset0_m2.png)

![paths_C5_bare_adj_into_verb_offset0_m2_edges](paths_C5_bare_adj_into_verb_offset0_m2_edges.png)

P-M1 was not run: M1 is not reported for C5 (the verb sentence ends at the shared verb, and `<sep>` is not in the training loss).

### C5, det, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `this iguana lifts the dog who this tiger which zany jaguar touches admires` -> `this iguana the this zany jaguar touches which tiger admires who dog lifts`.
- Pair 0, counterfactual (verb sentence): `this iguana lifts the dog who this tiger which kicks jaguar touches` -> `this iguana the this jaguar kicks which tiger touches who dog lifts`.
- Swapped word at position 10, shared verb at position 12, `<sep>` at position 14 of the original (13 of the counterfactual), M2 reading position 20 of the original (18 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 14 → 13, 15 → 14, 16 → 15, 17 → 16, 18 → 17, 20 → 18.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 13 (`admires`), 19 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 20 of the original (after the noun `jaguar` in pair 0; the counterfactual's own is position 18)

Unpatched value of the measurement before it is normalized: -16.85 ± 3.15 in the original, +16.78 ± 3.22 in the counterfactual. Source positions: 10 (swapped word), 11, 12 (shared verb), 14 (`<sep>`), 15 (head-final word), 16 (head-final word), 17 (head-final word), 18 (head-final word), 20 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@20 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@12 (query 20) | 0 | initial | 0.51 ± 0.08 | carries | 0.00 / 0.00 / 1.00 |
| K of L3H0@10 (query 20) | 0 | initial | 0.22 ± 0.21 | partial | 0.61 / 0.00 / 0.39 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 12) | 0.51 ± 0.08 | 0.00 ± 0.00 | 0.51 ± 0.08 | 0.07 ± 0.02 | 0.00 ± 0.00 | 0.07 ± 0.02 | 0.51 ± 0.08 |
| 3 | the swapped word (position 10) | 0.22 ± 0.21 | 0.00 ± 0.00 | 0.22 ± 0.21 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.55 ± 0.33 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.51 ± 0.09 | carries | 0.00 / 0.02 / 0.98 |
| All layers: K and V of all heads at the swapped word | 16 | 0.43 ± 0.32 | partial | 0.58 / 0.42 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 64 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 12) and to the swapped word (position 10), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@12 (query 20) | 0.00 ± 0.00 | -0.00 | -0.00 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@12 (query 20) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@12 (query 20) | 0.00 ± 0.00 | +0.08 | -0.18 | -0.26 | +0.00 | +0.00 | +0.00 | -0.27 | – | – | – | – | – | – |
| K of L1H1@12 (query 20) | 0.00 ± 0.00 | +0.19 | +0.05 | -0.14 | -0.00 | -0.00 | -0.00 | -0.14 | – | – | – | – | – | – |
| K of L2H0@12 (query 20) | 0.00 ± 0.00 | +1.23 | -0.19 | -1.43 | -0.00 | +0.00 | +0.00 | +0.34 | +0.01 | +0.02 | -1.92 | – | – | – |
| K of L2H1@12 (query 20) | 0.00 ± 0.00 | +4.91 | +3.67 | -1.24 | -0.00 | +0.00 | +0.00 | -1.13 | +0.08 | -0.10 | -0.16 | – | – | – |
| K of L3H0@12 (query 20) | 0.51 ± 0.08 | +67.99 | +14.35 | -53.64 | +0.00 | -0.01 | -0.02 | +2.02 | +1.38 | -0.11 | -5.22 | -31.74 | -0.18 | -21.92 |
| K of L3H1@12 (query 20) | 0.00 ± 0.00 | -0.68 | -8.30 | -7.62 | +0.00 | +0.00 | +0.01 | -2.26 | +0.46 | +0.01 | -2.46 | -4.53 | +0.06 | +0.91 |
| K of L0H0@10 (query 20) | 0.00 ± 0.00 | -0.37 | +0.06 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 20) | 0.00 ± 0.00 | -0.14 | +0.10 | +0.24 | +0.24 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 20) | 0.00 ± 0.00 | -1.98 | -0.03 | +1.94 | +0.00 | +0.00 | +0.01 | +1.94 | – | – | – | – | – | – |
| K of L1H1@10 (query 20) | 0.00 ± 0.00 | -0.95 | +0.19 | +1.14 | +0.00 | -0.00 | -0.00 | +1.15 | – | – | – | – | – | – |
| K of L2H0@10 (query 20) | 0.00 ± 0.00 | +0.17 | -0.86 | -1.04 | +0.00 | +0.00 | -0.01 | -0.78 | -1.66 | -0.09 | +1.39 | – | – | – |
| K of L2H1@10 (query 20) | 0.00 ± 0.00 | +3.91 | +4.47 | +0.56 | +0.02 | +0.01 | +0.00 | +1.91 | -1.12 | -0.09 | -0.30 | – | – | – |
| K of L3H0@10 (query 20) | 0.22 ± 0.21 | +20.33 | +68.21 | +47.88 | -0.08 | -0.02 | +0.02 | +12.59 | +0.65 | -1.00 | +7.48 | +8.06 | -2.65 | +22.58 |
| K of L3H1@10 (query 20) | 0.00 ± 0.00 | +10.31 | -4.33 | -14.64 | +0.02 | +0.02 | +0.00 | +1.41 | -2.46 | -0.01 | -3.80 | +1.13 | -0.86 | -8.81 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@10 (query 20)**: node patch 0.22 ± 0.21; attention score +20.33 in the original, +68.21 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.08 ± 0.10 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +12.59 ± 1.58 | +26% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.65 ± 0.33 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.00 ± 0.13 | -2% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +7.48 ± 0.46 | +16% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +8.06 ± 1.21 | +17% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.65 ± 0.33 | -6% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +22.58 ± 1.22 | +47% |

**K of L3H0@12 (query 20)**: node patch 0.51 ± 0.08; attention score +67.99 in the original, +14.35 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.02 ± 0.34 | -4% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.38 ± 0.28 | -3% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.11 ± 0.07 | +0% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -5.22 ± 0.54 | +10% |
| L2H0 | 0.10 ± 0.15 | none | 0.83 / 0.00 / 0.17 | -31.74 ± 1.70 | +59% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.18 ± 0.39 | +0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -21.92 ± 1.36 | +41% |

**MLP3@20**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 20 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@10 (query 20): 0.22 ± 0.21
- K of L3H0@12 (query 20): 0.51 ± 0.08
- MLP3@20: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.00; it becomes 39 receivers (20 new, 19 already in the exploration), 37 below 0.2
    - K of L3H0@10 (query 20): 0.22 ± 0.21 (already in the exploration: an initial receiver)
    - K of L3H0@12 (query 20): 0.51 ± 0.08 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9.6e-08 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C5_det_verb_into_adj_offset0_m2](paths_C5_det_verb_into_adj_offset0_m2.png)

![paths_C5_det_verb_into_adj_offset0_m2_edges](paths_C5_det_verb_into_adj_offset0_m2_edges.png)

P-M1 was not run: M1 is not reported for C5 (the verb sentence ends at the shared verb, and `<sep>` is not in the training loss).

### C5, det, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `this iguana lifts the dog who this tiger which kicks jaguar touches` -> `this iguana the this jaguar kicks which tiger touches who dog lifts`.
- Pair 0, counterfactual (adjective sentence): `this iguana lifts the dog who this tiger which zany jaguar touches admires` -> `this iguana the this zany jaguar touches which tiger admires who dog lifts`.
- Swapped word at position 10, shared verb at position 12, `<sep>` at position 13 of the original (14 of the counterfactual), M2 reading position 18 of the original (20 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 13 → 14, 14 → 15, 15 → 16, 16 → 17, 17 → 18, 18 → 20.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): none.

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 18 of the original (after the noun `jaguar` in pair 0; the counterfactual's own is position 20)

Unpatched value of the measurement before it is normalized: +16.78 ± 3.22 in the original, -16.85 ± 3.15 in the counterfactual. Source positions: 10 (swapped word), 11, 12 (shared verb), 13 (`<sep>`), 14 (head-final word), 15 (head-final word), 16 (head-final word), 17 (head-final word), 18 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@10 | 1 | MLP0 → V of L3H0@10 (query 18) | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| MLP3@18 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| V of L3H0@10 (query 18) | 0 | initial | 0.51 ± 0.21 | carries | 0.00 / 0.02 / 0.98 |
| K of L3H0@10 (query 18) | 0 | initial | 0.49 ± 0.09 | partial | 0.00 / 0.00 / 1.00 |
| K of L3H0@12 (query 18) | 0 | initial | 0.32 ± 0.30 | partial | 0.72 / 0.28 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 12) | 0.32 ± 0.30 | 0.00 ± 0.00 | 0.32 ± 0.30 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.35 ± 0.32 |
| 3 | the swapped word (position 10) | 0.49 ± 0.09 | 0.00 ± 0.00 | 0.49 ± 0.09 | 0.51 ± 0.21 | 0.00 ± 0.00 | 0.51 ± 0.21 | 0.49 ± 0.09 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.46 ± 0.33 | partial | 0.53 / 0.47 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.49 ± 0.09 | partial | 0.05 / 0.02 / 0.94 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 64 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 12) and to the swapped word (position 10), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@12 (query 18) | 0.00 ± 0.00 | -0.00 | -0.00 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@12 (query 18) | 0.00 ± 0.00 | +0.07 | +0.07 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@12 (query 18) | 0.00 ± 0.00 | -0.18 | +0.08 | +0.26 | -0.00 | -0.00 | -0.00 | +0.27 | – | – | – | – | – | – |
| K of L1H1@12 (query 18) | 0.00 ± 0.00 | +0.06 | +0.19 | +0.14 | -0.00 | +0.00 | +0.00 | +0.13 | – | – | – | – | – | – |
| K of L2H0@12 (query 18) | 0.00 ± 0.00 | -0.34 | +1.10 | +1.44 | -0.00 | +0.00 | +0.00 | -0.43 | -0.01 | -0.07 | +1.83 | – | – | – |
| K of L2H1@12 (query 18) | 0.00 ± 0.00 | +3.79 | +5.04 | +1.25 | +0.00 | +0.00 | +0.00 | +1.09 | -0.10 | +0.07 | +0.12 | – | – | – |
| K of L3H0@12 (query 18) | 0.32 ± 0.30 | +18.53 | +69.79 | +51.26 | -0.00 | +0.00 | -0.00 | -2.41 | -1.14 | -0.35 | +4.34 | +29.43 | +0.45 | +19.62 |
| K of L3H1@12 (query 18) | 0.00 ± 0.00 | -7.69 | -0.17 | +7.52 | -0.00 | -0.01 | -0.02 | +2.06 | -0.43 | -0.04 | +2.27 | +4.44 | -0.55 | -0.34 |
| K of L0H0@10 (query 18) | 0.00 ± 0.00 | +0.06 | -0.37 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 18) | 0.00 ± 0.00 | +0.09 | -0.13 | -0.22 | -0.22 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 18) | 0.00 ± 0.00 | -0.03 | -1.98 | -1.95 | +0.00 | -0.00 | -0.01 | -1.94 | – | – | – | – | – | – |
| K of L1H1@10 (query 18) | 0.00 ± 0.00 | +0.19 | -0.94 | -1.13 | +0.00 | +0.00 | +0.00 | -1.14 | – | – | – | – | – | – |
| K of L2H0@10 (query 18) | 0.00 ± 0.00 | -1.05 | +0.18 | +1.23 | -0.00 | -0.00 | +0.01 | +0.95 | +1.57 | +0.13 | -1.53 | – | – | – |
| K of L2H1@10 (query 18) | 0.00 ± 0.00 | +4.61 | +4.03 | -0.58 | -0.02 | -0.01 | -0.00 | -1.94 | +0.91 | +0.10 | +0.19 | – | – | – |
| K of L3H0@10 (query 18) | 0.49 ± 0.09 | +70.58 | +19.55 | -51.02 | +0.10 | +0.05 | -0.00 | -13.48 | -1.62 | +0.35 | -7.45 | -8.16 | +2.73 | -22.43 |
| K of L3H1@10 (query 18) | 0.00 ± 0.00 | -2.45 | +11.33 | +13.78 | -0.02 | -0.03 | -0.01 | -1.19 | +2.24 | +0.19 | +3.92 | -1.12 | +0.58 | +10.15 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@10 (query 18)**: node patch 0.49 ± 0.09; attention score +70.58 in the original, +19.55 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.10 ± 0.09 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -13.48 ± 1.75 | +26% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.62 ± 0.29 | +3% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.35 ± 0.09 | -1% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -7.45 ± 0.67 | +15% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -8.16 ± 1.16 | +16% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.73 ± 0.28 | -5% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -22.43 ± 1.21 | +44% |

**K of L3H0@12 (query 18)**: node patch 0.32 ± 0.30; attention score +18.53 in the original, +69.79 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.41 ± 0.33 | -5% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.14 ± 0.33 | -2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.35 ± 0.10 | -1% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.34 ± 0.43 | +8% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +29.43 ± 1.37 | +57% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.45 ± 0.37 | +1% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +19.62 ± 1.26 | +38% |

**V of L3H0@10 (query 18)**: node patch 0.51 ± 0.21.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.50 ± 0.21 | partial | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.03 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**MLP3@18**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@10**: node patch 1.00 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 21 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@10 (query 18): 0.49 ± 0.09
- K of L3H0@12 (query 18): 0.32 ± 0.30
- V of L3H0@10 (query 18): 0.51 ± 0.21
  - edge from MLP0: 0.50 ± 0.21; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@10: 1.00 ± 0.01
      - edge from emb: 1.00 ± 0.01; a path ends here
- MLP3@18: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.00; it becomes 39 receivers (20 new, 19 already in the exploration), 36 below 0.2
    - K of L3H0@10 (query 18): 0.49 ± 0.09 (already in the exploration: an initial receiver)
    - K of L3H0@12 (query 18): 0.32 ± 0.30 (already in the exploration: an initial receiver)
    - V of L3H0@10 (query 18): 0.51 ± 0.21 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C5_det_adj_into_verb_offset0_m2](paths_C5_det_adj_into_verb_offset0_m2.png)

![paths_C5_det_adj_into_verb_offset0_m2_edges](paths_C5_det_adj_into_verb_offset0_m2_edges.png)

P-M1 was not run: M1 is not reported for C5 (the verb sentence ends at the shared verb, and `<sep>` is not in the training loss).

### C1-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `iguana who zany dog touches watches tiger which pushes jaguar who waits` -> `zany dog touches who iguana waits who jaguar pushes which tiger watches`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog touches tiger which pushes jaguar who waits` -> `dog kicks who iguana waits who jaguar pushes which tiger touches`.
- Swapped word at position 3, shared verb at position 5, `<sep>` at position 13 of the original (12 of the counterfactual), M2 reading position 15 of the original (13 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 13 → 12, 15 → 13.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 6 (`watches`), 7 (`tiger`), 8 (`which`), 9 (`pushes`), 10 (`jaguar`), 11 (`who`), 12 (`waits`), 14 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 15 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 13)

Unpatched value of the measurement before it is normalized: -16.82 ± 3.33 in the original, +16.96 ± 3.22 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 13 (`<sep>`), 15 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 5) | 0.05 ± 0.09 | 0.00 ± 0.00 | 0.05 ± 0.09 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.06 ± 0.10 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.04 ± 0.08 | none | 0.95 / 0.00 / 0.05 |
| All layers: K and V of all heads at the swapped word | 16 | 0.02 ± 0.06 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 15) | 0.00 ± 0.00 | +0.07 | +0.07 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 15) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 15) | 0.00 ± 0.00 | +0.13 | -0.16 | -0.29 | -0.00 | +0.01 | +0.01 | -0.30 | – | – | – | – | – | – |
| K of L1H1@5 (query 15) | 0.00 ± 0.00 | +0.84 | +0.56 | -0.28 | +0.00 | -0.00 | -0.01 | -0.27 | – | – | – | – | – | – |
| K of L2H0@5 (query 15) | 0.00 ± 0.00 | +2.69 | +1.67 | -1.03 | -0.00 | -0.01 | -0.02 | -1.29 | -0.25 | -1.40 | +1.87 | – | – | – |
| K of L2H1@5 (query 15) | 0.00 ± 0.00 | +6.29 | +2.92 | -3.37 | -0.00 | -0.01 | -0.02 | -0.54 | +0.20 | -4.01 | +0.65 | – | – | – |
| K of L3H0@5 (query 15) | 0.05 ± 0.09 | +56.47 | +24.37 | -32.11 | -0.00 | -0.03 | -0.03 | -3.04 | +0.13 | -8.48 | -3.97 | -7.74 | -2.37 | -4.66 |
| K of L3H1@5 (query 15) | 0.00 ± 0.00 | -19.00 | -19.01 | -0.01 | -0.00 | +0.00 | +0.02 | +0.29 | +0.29 | -4.46 | -1.83 | -1.45 | +1.66 | +5.10 |
| K of L0H0@3 (query 15) | 0.00 ± 0.00 | -0.35 | +0.12 | +0.47 | +0.47 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 15) | 0.00 ± 0.00 | -0.14 | +0.09 | +0.23 | +0.23 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 15) | 0.00 ± 0.00 | -1.82 | -0.13 | +1.69 | +0.00 | +0.01 | +0.01 | +1.66 | – | – | – | – | – | – |
| K of L1H1@3 (query 15) | 0.00 ± 0.00 | -0.05 | +1.06 | +1.11 | -0.00 | -0.00 | -0.01 | +1.13 | – | – | – | – | – | – |
| K of L2H0@3 (query 15) | 0.00 ± 0.00 | -0.60 | +0.21 | +0.80 | -0.02 | +0.02 | -0.04 | +1.44 | -2.92 | +0.13 | +2.30 | – | – | – |
| K of L2H1@3 (query 15) | 0.00 ± 0.00 | +6.97 | +7.16 | +0.19 | +0.04 | +0.01 | -0.02 | +1.48 | -0.23 | +0.27 | -1.09 | – | – | – |
| K of L3H0@3 (query 15) | 0.00 ± 0.00 | +1.60 | +50.56 | +48.96 | +0.04 | -0.01 | +0.05 | +19.64 | +0.36 | +2.04 | +3.44 | +5.42 | +1.67 | +23.13 |
| K of L3H1@3 (query 15) | 0.00 ± 0.00 | -1.88 | -18.07 | -16.19 | +0.06 | +0.03 | +0.01 | -0.79 | +0.27 | +0.66 | -4.43 | -1.54 | +0.07 | -12.99 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@15**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@15: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.1e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_bare_verb_into_adj_offset0_m2](paths_C1-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C1-trained_bare_verb_into_adj_offset0_m2_edges](paths_C1-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: +9.56 ± 0.05 in the original, -8.56 ± 0.02 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@5 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP0@5 | 0 | initial | 0.27 ± 0.14 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.09 ± 0.04 | 0.30 ± 0.17 |
| 1 | the swapped word (position 3) | -0.01 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.03 ± 0.01 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.01 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.30 ± 0.15 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.01 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.05 ± 0.02 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.04 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.08 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.40 ± 0.01 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | -0.29 | +0.14 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | -0.14 | +0.12 | +0.25 | +0.25 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | -0.01 ± 0.00 | -1.23 | +0.54 | +1.77 | -0.00 | +0.01 | -0.00 | +1.76 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | -1.48 | +0.41 | +1.90 | +0.01 | +0.00 | +0.01 | +1.87 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | -12.49 | +1.97 | +14.46 | -0.06 | +0.07 | +0.05 | +12.31 | +1.45 | +0.31 | +1.10 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | +4.92 | +5.82 | +0.91 | +0.02 | -0.02 | -0.09 | +2.38 | -1.62 | -0.17 | +0.62 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | -12.52 | +7.14 | +19.66 | -0.03 | -0.07 | +0.06 | +18.30 | +4.30 | +0.16 | -4.92 | +3.90 | -1.06 | -0.69 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | +4.92 | +32.12 | +27.21 | +0.06 | -0.06 | -0.01 | +19.45 | +1.52 | -0.97 | +4.23 | +1.02 | -0.26 | +8.04 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@5**: node patch 0.27 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.01 ± 0.01 | none | – |
| L0H1 | 0.05 ± 0.02 | none | – |

**MLP3@5**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.03 ± 0.00 | none | – |
| MLP2 | 0.19 ± 0.01 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.40 ± 0.01 | partial | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@5: 0.27 ± 0.14
- MLP3@5: 1.00 ± 0.00
  - edge from L3H1: 0.40 ± 0.01; it becomes 13 receivers (6 new, 7 already in the exploration), 13 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 7.5e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C1-trained_bare_verb_into_adj_offset0_m1](paths_C1-trained_bare_verb_into_adj_offset0_m1.png)

![paths_C1-trained_bare_verb_into_adj_offset0_m1_edges](paths_C1-trained_bare_verb_into_adj_offset0_m1_edges.png)

### C1-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `iguana who kicks dog touches tiger which pushes jaguar who waits` -> `dog kicks who iguana waits who jaguar pushes which tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog touches watches tiger which pushes jaguar who waits` -> `zany dog touches who iguana waits who jaguar pushes which tiger watches`.
- Swapped word at position 3, shared verb at position 5, `<sep>` at position 12 of the original (13 of the counterfactual), M2 reading position 13 of the original (15 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 12 → 13, 13 → 15.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 6 (`tiger`), 7 (`which`), 8 (`pushes`), 9 (`jaguar`), 10 (`who`), 11 (`waits`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 13 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 15)

Unpatched value of the measurement before it is normalized: +16.96 ± 3.22 in the original, -16.82 ± 3.33 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 12 (`<sep>`), 13 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@3 | 1 | MLP0 → V of L3H0@3 (query 13) | 1.00 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| MLP3@13 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@5 (query 13) | 0 | initial | 0.98 ± 0.06 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@3 (query 13) | 0 | initial | 0.54 ± 0.12 | carries | 0.02 / 0.08 / 0.91 |
| V of L3H0@3 (query 13) | 0 | initial | 0.51 ± 0.20 | carries | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 3 | the shared verb (position 5) | 0.98 ± 0.06 | 0.00 ± 0.00 | 0.98 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.04 |
| 3 | the swapped word (position 3) | 0.54 ± 0.12 | 0.00 ± 0.00 | 0.54 ± 0.12 | 0.51 ± 0.20 | 0.00 ± 0.00 | 0.51 ± 0.20 | 0.54 ± 0.12 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.98 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.91 ± 0.14 | carries | 0.02 / 0.86 / 0.12 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 13) | 0.00 ± 0.00 | +0.07 | +0.07 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 13) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 13) | 0.00 ± 0.00 | -0.18 | +0.13 | +0.31 | +0.00 | -0.01 | -0.01 | +0.33 | – | – | – | – | – | – |
| K of L1H1@5 (query 13) | 0.00 ± 0.00 | +0.55 | +0.82 | +0.27 | +0.00 | +0.00 | +0.01 | +0.26 | – | – | – | – | – | – |
| K of L2H0@5 (query 13) | 0.00 ± 0.00 | +1.33 | +3.22 | +1.89 | -0.00 | +0.01 | +0.03 | +1.76 | +0.23 | +1.01 | -1.33 | – | – | – |
| K of L2H1@5 (query 13) | 0.00 ± 0.00 | +2.83 | +6.50 | +3.67 | +0.00 | +0.01 | +0.02 | +0.49 | -0.11 | +3.51 | -0.69 | – | – | – |
| K of L3H0@5 (query 13) | 0.98 ± 0.06 | +20.48 | +54.30 | +33.82 | -0.00 | +0.02 | +0.02 | +3.79 | +0.02 | +10.07 | +2.91 | +9.97 | +2.45 | +4.86 |
| K of L3H1@5 (query 13) | 0.00 ± 0.00 | -15.85 | -19.72 | -3.87 | +0.00 | +0.00 | -0.01 | -0.74 | -0.12 | +3.39 | +2.77 | +1.39 | -1.62 | -8.32 |
| K of L0H0@3 (query 13) | 0.00 ± 0.00 | +0.11 | -0.34 | -0.46 | -0.46 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 13) | 0.00 ± 0.00 | +0.09 | -0.13 | -0.21 | -0.21 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 13) | 0.00 ± 0.00 | -0.14 | -1.84 | -1.71 | -0.00 | -0.01 | -0.01 | -1.68 | – | – | – | – | – | – |
| K of L1H1@3 (query 13) | 0.00 ± 0.00 | +1.03 | -0.10 | -1.13 | +0.00 | +0.01 | +0.01 | -1.14 | – | – | – | – | – | – |
| K of L2H0@3 (query 13) | 0.00 ± 0.00 | +0.99 | -0.34 | -1.33 | +0.03 | -0.02 | +0.05 | -1.51 | +2.61 | -0.08 | -2.37 | – | – | – |
| K of L2H1@3 (query 13) | 0.00 ± 0.00 | +7.55 | +7.47 | -0.08 | -0.03 | -0.00 | +0.03 | -1.04 | +0.15 | -0.27 | +1.32 | – | – | – |
| K of L3H0@3 (query 13) | 0.54 ± 0.12 | +50.18 | +11.40 | -38.79 | -0.01 | +0.04 | +0.02 | -10.58 | +0.74 | -1.45 | +1.85 | -4.63 | -0.40 | -14.88 |
| K of L3H1@3 (query 13) | 0.00 ± 0.00 | -15.87 | -0.24 | +15.64 | -0.07 | -0.03 | -0.01 | -1.75 | -0.38 | -0.65 | +3.75 | +0.92 | -0.14 | +11.43 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@3 (query 13)**: node patch 0.54 ± 0.12; attention score +50.18 in the original, +11.40 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.05 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -10.58 ± 1.95 | +27% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.74 ± 0.15 | -2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.45 ± 0.16 | +4% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.85 ± 0.37 | -5% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.63 ± 0.40 | +12% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.40 ± 0.15 | +1% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -14.88 ± 0.99 | +38% |

**K of L3H0@5 (query 13)**: node patch 0.98 ± 0.06; attention score +20.48 in the original, +54.30 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.79 ± 0.60 | +11% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.24 | +0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.07 ± 0.96 | +30% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.91 ± 0.37 | +9% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +9.97 ± 0.56 | +29% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.45 ± 0.29 | +7% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.86 ± 0.76 | +14% |

**V of L3H0@3 (query 13)**: node patch 0.51 ± 0.20.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.50 ± 0.20 | carries | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.03 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**MLP3@13**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@3**: node patch 1.00 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.96 ± 0.13 | carries | 0.00 / 0.92 / 0.08 |
| L0H0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 7 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@3 (query 13): 0.54 ± 0.12
- K of L3H0@5 (query 13): 0.98 ± 0.06
- V of L3H0@3 (query 13): 0.51 ± 0.20
  - edge from MLP0: 0.50 ± 0.20; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@3: 1.00 ± 0.02
      - edge from emb: 0.96 ± 0.13; a path ends here
- MLP3@13: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 17 receivers (6 new, 11 already in the exploration), 14 below 0.2
    - K of L3H0@3 (query 13): 0.54 ± 0.12 (already in the exploration: an initial receiver)
    - K of L3H0@5 (query 13): 0.98 ± 0.06 (already in the exploration: an initial receiver)
    - V of L3H0@3 (query 13): 0.51 ± 0.20 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.2e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_bare_adj_into_verb_offset0_m2](paths_C1-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C1-trained_bare_adj_into_verb_offset0_m2_edges](paths_C1-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: -8.56 ± 0.02 in the original, +9.56 ± 0.05 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@5 | 0 | initial | 0.99 ± 0.00 | carries | – |
| Q of L3H1@5 | 0 | initial | 0.27 ± 0.02 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.04 | 0.19 ± 0.04 | 0.20 ± 0.04 |
| 1 | the swapped word (position 3) | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | -0.01 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.06 ± 0.01 | 0.06 ± 0.01 | -0.01 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.27 ± 0.02 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.05 ± 0.04 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.27 ± 0.02 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | +0.14 | -0.29 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | +0.12 | -0.14 | -0.25 | -0.25 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | 0.01 ± 0.00 | +0.27 | -1.69 | -1.96 | +0.00 | -0.01 | -0.01 | -1.94 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | +0.85 | -1.35 | -2.20 | -0.01 | +0.00 | -0.00 | -2.19 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | -8.80 | -21.82 | -13.02 | +0.04 | -0.09 | -0.14 | -10.99 | -0.73 | +0.25 | -0.83 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | +1.54 | -1.63 | -3.17 | +0.01 | +0.01 | +0.05 | -2.75 | +0.30 | +0.50 | -1.16 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | +13.74 | -41.01 | -54.75 | +0.01 | +0.01 | -0.09 | -24.98 | -5.39 | +1.37 | -0.63 | -7.52 | +1.73 | -13.14 |
| K of L3H1@3 (query 5) | -0.01 ± 0.00 | +50.12 | -15.70 | -65.82 | +0.13 | -0.04 | -0.33 | -14.19 | -15.11 | +0.49 | -1.82 | +0.57 | -6.66 | -19.46 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@5**: node patch 0.27 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | -0.01 ± 0.00 | none | – |

**MLP3@5**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.16 ± 0.01 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.26 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@5: 0.27 ± 0.02
- MLP3@5: 0.99 ± 0.00
  - edge from L3H1: 0.26 ± 0.02; it becomes 13 receivers (6 new, 7 already in the exploration), 12 below 0.2
    - Q of L3H1@5: 0.27 ± 0.02 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): MLP0@5 0.194 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.9e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9.5e-08 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C1-trained_bare_adj_into_verb_offset0_m1](paths_C1-trained_bare_adj_into_verb_offset0_m1.png)

![paths_C1-trained_bare_adj_into_verb_offset0_m1_edges](paths_C1-trained_bare_adj_into_verb_offset0_m1_edges.png)

### C1-trained, det, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `this iguana who zany dog touches watches this tiger which pushes the jaguar who waits` -> `this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog touches this tiger which pushes the jaguar who waits` -> `this dog kicks who iguana this the waits who jaguar pushes which tiger touches`.
- Swapped word at position 4, shared verb at position 6, `<sep>` at position 16 of the original (15 of the counterfactual), M2 reading position 19 of the original (17 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 16 → 15, 17 → 16, 19 → 17.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 7 (`watches`), 8 (`this`), 9 (`tiger`), 10 (`which`), 11 (`pushes`), 12 (`the`), 13 (`jaguar`), 14 (`who`), 15 (`waits`), 18 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 19 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 17)

Unpatched value of the measurement before it is normalized: -16.81 ± 3.15 in the original, +16.89 ± 3.24 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 16 (`<sep>`), 17 (head-final word), 19 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@19 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@6 (query 19) | 0 | initial | 0.47 ± 0.12 | partial | 0.09 / 0.02 / 0.89 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 6) | 0.47 ± 0.12 | 0.00 ± 0.00 | 0.47 ± 0.12 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.48 ± 0.10 |
| 3 | the swapped word (position 4) | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.02 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.31 ± 0.19 | partial | 0.44 / 0.02 / 0.55 |
| All layers: K and V of all heads at the swapped word | 16 | 0.05 ± 0.09 | none | 0.98 / 0.02 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 19) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 19) | 0.00 ± 0.00 | +0.12 | +0.12 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 19) | 0.00 ± 0.00 | +0.05 | -0.34 | -0.39 | -0.00 | +0.01 | +0.01 | -0.40 | – | – | – | – | – | – |
| K of L1H1@6 (query 19) | 0.00 ± 0.00 | +0.87 | +0.63 | -0.24 | +0.00 | -0.00 | -0.01 | -0.23 | – | – | – | – | – | – |
| K of L2H0@6 (query 19) | 0.00 ± 0.00 | +2.75 | +1.13 | -1.61 | -0.00 | -0.01 | -0.02 | -1.97 | +0.10 | -1.58 | +1.76 | – | – | – |
| K of L2H1@6 (query 19) | 0.00 ± 0.00 | +6.29 | +2.28 | -4.01 | -0.00 | -0.01 | -0.02 | -0.62 | -0.06 | -4.59 | +0.79 | – | – | – |
| K of L3H0@6 (query 19) | 0.47 ± 0.12 | +59.86 | +21.97 | -37.88 | -0.00 | -0.03 | -0.04 | -3.87 | -0.32 | -10.89 | -5.25 | -9.22 | -3.27 | -4.02 |
| K of L3H1@6 (query 19) | 0.00 ± 0.00 | -16.23 | -20.58 | -4.35 | +0.00 | -0.00 | +0.01 | -0.54 | -0.17 | -4.84 | -3.23 | -1.58 | +0.99 | +4.31 |
| K of L0H0@4 (query 19) | 0.00 ± 0.00 | -0.41 | +0.05 | +0.47 | +0.47 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 19) | 0.00 ± 0.00 | -0.18 | +0.10 | +0.28 | +0.28 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 19) | 0.00 ± 0.00 | -2.20 | -0.19 | +2.01 | +0.00 | +0.01 | +0.01 | +1.98 | – | – | – | – | – | – |
| K of L1H1@4 (query 19) | 0.00 ± 0.00 | -0.36 | +1.02 | +1.37 | +0.00 | -0.00 | -0.01 | +1.39 | – | – | – | – | – | – |
| K of L2H0@4 (query 19) | 0.00 ± 0.00 | -0.06 | +1.51 | +1.57 | -0.03 | +0.01 | -0.04 | +1.62 | -2.31 | +0.23 | +2.15 | – | – | – |
| K of L2H1@4 (query 19) | 0.00 ± 0.00 | +6.54 | +7.26 | +0.72 | +0.04 | +0.01 | -0.01 | +1.83 | -0.26 | +0.44 | -1.13 | – | – | – |
| K of L3H0@4 (query 19) | 0.00 ± 0.01 | +4.74 | +55.09 | +50.35 | +0.04 | +0.00 | +0.04 | +21.21 | +0.27 | +2.42 | +2.59 | +5.25 | +2.14 | +22.23 |
| K of L3H1@4 (query 19) | 0.00 ± 0.00 | -0.10 | -16.18 | -16.07 | +0.07 | +0.02 | -0.00 | +0.36 | +0.54 | +0.66 | -4.42 | -1.69 | -0.47 | -12.92 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@6 (query 19)**: node patch 0.47 ± 0.12; attention score +59.86 in the original, +21.97 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.87 ± 0.66 | +10% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.32 ± 0.14 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -10.89 ± 1.25 | +29% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -5.25 ± 0.48 | +14% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -9.22 ± 0.80 | +24% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.27 ± 0.24 | +9% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.02 ± 1.08 | +11% |

**MLP3@19**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@6 (query 19): 0.47 ± 0.12
- MLP3@19: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 21 receivers (8 new, 13 already in the exploration), 20 below 0.2
    - K of L3H0@6 (query 19): 0.47 ± 0.12 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.5e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_det_verb_into_adj_offset0_m2](paths_C1-trained_det_verb_into_adj_offset0_m2.png)

![paths_C1-trained_det_verb_into_adj_offset0_m2_edges](paths_C1-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: +9.46 ± 0.06 in the original, -8.52 ± 0.02 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP0@6 | 0 | initial | 0.81 ± 0.27 | carries | – |
| MLP1@6 | 0 | initial | 0.24 ± 0.06 | partial | – |
| MLP2@6 | 0 | initial | 0.21 ± 0.01 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.04 ± 0.02 | 0.16 ± 0.09 | 0.84 ± 0.26 |
| 1 | the swapped word (position 4) | -0.01 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.06 ± 0.02 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.01 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.52 ± 0.18 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.02 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.09 ± 0.04 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.05 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.11 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.40 ± 0.01 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | -0.33 | +0.11 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | -0.17 | +0.12 | +0.29 | +0.29 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | -0.01 ± 0.00 | -1.41 | +0.70 | +2.12 | -0.00 | +0.01 | +0.00 | +2.11 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | -1.68 | +0.35 | +2.04 | +0.01 | +0.00 | +0.01 | +2.02 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | -13.24 | +2.78 | +16.02 | -0.06 | +0.06 | +0.06 | +13.96 | +1.69 | +0.30 | +0.76 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | +4.06 | +5.39 | +1.33 | +0.02 | -0.01 | -0.07 | +2.71 | -1.61 | -0.11 | +0.56 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | -9.92 | +8.36 | +18.28 | -0.03 | -0.06 | +0.06 | +19.83 | +3.75 | -0.41 | -5.49 | +3.42 | -0.04 | -2.70 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | +5.67 | +33.82 | +28.15 | +0.06 | -0.04 | -0.00 | +17.95 | +1.99 | -1.04 | +4.26 | +1.16 | -0.64 | +9.29 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@6**: node patch 0.81 ± 0.27.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.02 ± 0.01 | none | – |
| L0H1 | 0.09 ± 0.04 | none | – |

**MLP1@6**: node patch 0.24 ± 0.06.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.88 ± 0.18 | carries | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |

**MLP2@6**: node patch 0.21 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.03 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | -0.01 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.03 ± 0.00 | none | – |
| L2H1 | 0.06 ± 0.01 | none | – |

**MLP3@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.05 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.03 ± 0.00 | none | – |
| MLP1 | 0.04 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.03 ± 0.00 | none | – |
| MLP2 | 0.21 ± 0.01 | partial | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.40 ± 0.01 | partial | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@6: 0.81 ± 0.27
- MLP1@6: 0.24 ± 0.06
  - edge from MLP0: 0.88 ± 0.18; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP0@6: 0.81 ± 0.27 (already in the exploration: an initial receiver)
- MLP2@6: 0.21 ± 0.01
- MLP3@6: 1.00 ± 0.00
  - edge from MLP2: 0.21 ± 0.01; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@6: 0.21 ± 0.01 (already in the exploration: an initial receiver)
  - edge from L3H1: 0.40 ± 0.01; it becomes 15 receivers (8 new, 7 already in the exploration), 15 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): MLP2 → MLP3@6 0.209 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 7.9e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 7.8e-08 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C1-trained_det_verb_into_adj_offset0_m1](paths_C1-trained_det_verb_into_adj_offset0_m1.png)

![paths_C1-trained_det_verb_into_adj_offset0_m1_edges](paths_C1-trained_det_verb_into_adj_offset0_m1_edges.png)

### C1-trained, det, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `this iguana who kicks dog touches this tiger which pushes the jaguar who waits` -> `this dog kicks who iguana this the waits who jaguar pushes which tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog touches watches this tiger which pushes the jaguar who waits` -> `this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`.
- Swapped word at position 4, shared verb at position 6, `<sep>` at position 15 of the original (16 of the counterfactual), M2 reading position 17 of the original (19 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 15 → 16, 16 → 17, 17 → 19.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 7 (`this`), 8 (`tiger`), 9 (`which`), 10 (`pushes`), 11 (`the`), 12 (`jaguar`), 13 (`who`), 14 (`waits`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 17 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 19)

Unpatched value of the measurement before it is normalized: +16.89 ± 3.24 in the original, -16.81 ± 3.15 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 15 (`<sep>`), 16 (head-final word), 17 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@17 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@4 | 1 | MLP0 → V of L3H0@4 (query 17) | 0.98 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@6 (query 17) | 0 | initial | 0.94 ± 0.06 | carries | 0.02 / 0.98 / 0.00 |
| V of L3H0@4 (query 17) | 0 | initial | 0.51 ± 0.19 | carries | 0.00 / 0.03 / 0.97 |
| K of L3H0@4 (query 17) | 0 | initial | 0.49 ± 0.07 | partial | 0.00 / 0.02 / 0.98 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 3 | the shared verb (position 6) | 0.94 ± 0.06 | 0.00 ± 0.00 | 0.94 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.05 |
| 3 | the swapped word (position 4) | 0.49 ± 0.07 | 0.00 ± 0.00 | 0.49 ± 0.07 | 0.51 ± 0.19 | 0.00 ± 0.00 | 0.51 ± 0.19 | 0.49 ± 0.07 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.98 ± 0.06 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.77 ± 0.19 | carries | 0.02 / 0.61 / 0.38 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 17) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 17) | 0.00 ± 0.00 | +0.12 | +0.12 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 17) | 0.00 ± 0.00 | -0.34 | +0.05 | +0.39 | +0.00 | -0.00 | -0.01 | +0.40 | – | – | – | – | – | – |
| K of L1H1@6 (query 17) | 0.00 ± 0.00 | +0.70 | +0.88 | +0.18 | +0.00 | +0.00 | +0.01 | +0.17 | – | – | – | – | – | – |
| K of L2H0@6 (query 17) | 0.00 ± 0.00 | +1.48 | +3.16 | +1.68 | -0.00 | +0.01 | +0.02 | +1.90 | -0.01 | +1.20 | -1.60 | – | – | – |
| K of L2H1@6 (query 17) | 0.00 ± 0.00 | +2.29 | +6.42 | +4.13 | +0.00 | +0.01 | +0.02 | +0.46 | +0.14 | +3.91 | -1.00 | – | – | – |
| K of L3H0@6 (query 17) | 0.94 ± 0.06 | +20.20 | +60.02 | +39.83 | -0.00 | +0.02 | +0.02 | +3.64 | +0.59 | +11.47 | +2.79 | +10.26 | +3.08 | +6.44 |
| K of L3H1@6 (query 17) | 0.00 ± 0.00 | -17.29 | -16.75 | +0.54 | +0.00 | +0.00 | -0.01 | -0.45 | +0.19 | +3.53 | +3.52 | +1.18 | -0.50 | -6.88 |
| K of L0H0@4 (query 17) | 0.00 ± 0.00 | +0.06 | -0.41 | -0.47 | -0.47 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 17) | 0.00 ± 0.00 | +0.10 | -0.18 | -0.28 | -0.28 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 17) | 0.00 ± 0.00 | -0.19 | -2.19 | -2.00 | +0.00 | -0.01 | -0.01 | -1.98 | – | – | – | – | – | – |
| K of L1H1@4 (query 17) | 0.00 ± 0.00 | +0.98 | -0.39 | -1.37 | +0.00 | +0.00 | +0.01 | -1.37 | – | – | – | – | – | – |
| K of L2H0@4 (query 17) | 0.00 ± 0.00 | +1.92 | -0.14 | -2.06 | +0.03 | -0.01 | +0.04 | -1.74 | +2.09 | -0.20 | -2.25 | – | – | – |
| K of L2H1@4 (query 17) | 0.00 ± 0.00 | +7.52 | +6.85 | -0.67 | -0.03 | -0.00 | +0.02 | -1.51 | +0.18 | -0.45 | +1.29 | – | – | – |
| K of L3H0@4 (query 17) | 0.49 ± 0.07 | +55.75 | +9.68 | -46.07 | -0.01 | +0.03 | +0.02 | -15.41 | +0.80 | -2.05 | +1.33 | -4.26 | -0.90 | -17.02 |
| K of L3H1@4 (query 17) | 0.00 ± 0.00 | -15.09 | +0.89 | +15.97 | -0.08 | -0.03 | +0.00 | -2.11 | -0.53 | -0.71 | +3.76 | +1.02 | +0.74 | +11.81 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@4 (query 17)**: node patch 0.49 ± 0.07; attention score +55.75 in the original, +9.68 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.06 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -15.41 ± 1.90 | +33% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.80 ± 0.15 | -2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.05 ± 0.17 | +4% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.33 ± 0.37 | -3% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.26 ± 0.46 | +9% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.90 ± 0.17 | +2% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -17.02 ± 1.02 | +37% |

**K of L3H0@6 (query 17)**: node patch 0.94 ± 0.06; attention score +20.20 in the original, +60.02 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.64 ± 0.59 | +9% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.59 ± 0.24 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +11.47 ± 1.09 | +29% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.79 ± 0.43 | +7% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.26 ± 0.63 | +26% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.08 ± 0.20 | +8% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.44 ± 0.62 | +16% |

**V of L3H0@4 (query 17)**: node patch 0.51 ± 0.19.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.50 ± 0.20 | carries | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.03 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**MLP3@17**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@4**: node patch 0.98 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.98 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| L0H0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 9 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@4 (query 17): 0.49 ± 0.07
- K of L3H0@6 (query 17): 0.94 ± 0.06
- V of L3H0@4 (query 17): 0.51 ± 0.19
  - edge from MLP0: 0.50 ± 0.20; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@4: 0.98 ± 0.02
      - edge from emb: 0.98 ± 0.02; a path ends here
- MLP3@17: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 21 receivers (8 new, 13 already in the exploration), 18 below 0.2
    - K of L3H0@4 (query 17): 0.49 ± 0.07 (already in the exploration: an initial receiver)
    - K of L3H0@6 (query 17): 0.94 ± 0.06 (already in the exploration: an initial receiver)
    - V of L3H0@4 (query 17): 0.51 ± 0.19 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.3e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.3e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_det_adj_into_verb_offset0_m2](paths_C1-trained_det_adj_into_verb_offset0_m2.png)

![paths_C1-trained_det_adj_into_verb_offset0_m2_edges](paths_C1-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: -8.52 ± 0.02 in the original, +9.46 ± 0.06 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@6 | 0 | initial | 0.99 ± 0.00 | carries | – |
| Q of L3H1@6 | 0 | initial | 0.23 ± 0.01 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.12 ± 0.04 | 0.12 ± 0.04 |
| 1 | the swapped word (position 4) | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | -0.01 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.01 | 0.05 ± 0.01 | -0.01 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.23 ± 0.01 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.01 ± 0.01 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.23 ± 0.01 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | +0.11 | -0.33 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | +0.12 | -0.17 | -0.29 | -0.29 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | 0.01 ± 0.00 | +0.31 | -1.91 | -2.22 | +0.00 | -0.01 | -0.01 | -2.20 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | +0.73 | -1.62 | -2.35 | -0.01 | +0.00 | -0.00 | -2.34 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | -10.21 | -23.89 | -13.68 | +0.03 | -0.08 | -0.13 | -11.67 | -0.85 | +0.20 | -0.67 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | +0.73 | -2.34 | -3.07 | +0.01 | +0.01 | +0.03 | -2.77 | +0.31 | +0.58 | -1.16 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | +9.21 | -46.65 | -55.86 | -0.00 | +0.01 | -0.10 | -26.99 | -5.42 | +2.09 | -1.68 | -6.71 | +1.24 | -14.35 |
| K of L3H1@4 (query 6) | -0.01 ± 0.00 | +49.00 | -16.57 | -65.57 | +0.14 | -0.04 | -0.30 | -12.49 | -14.96 | +0.29 | -2.48 | +0.78 | -7.36 | -21.82 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@6**: node patch 0.23 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | -0.01 ± 0.00 | none | – |

**MLP3@6**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.15 ± 0.01 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.22 ± 0.01 | partial | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@6: 0.23 ± 0.01
- MLP3@6: 0.99 ± 0.00
  - edge from L3H1: 0.22 ± 0.01; it becomes 15 receivers (8 new, 7 already in the exploration), 14 below 0.2
    - Q of L3H1@6: 0.23 ± 0.01 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C1-trained_det_adj_into_verb_offset0_m1](paths_C1-trained_det_adj_into_verb_offset0_m1.png)

![paths_C1-trained_det_adj_into_verb_offset0_m1_edges](paths_C1-trained_det_adj_into_verb_offset0_m1_edges.png)

### C2-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `iguana who zany dog which pauses touches watches tiger who waits` -> `pauses which zany dog touches who iguana waits who tiger watches`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog which pauses touches tiger who waits` -> `pauses which dog kicks who iguana waits who tiger touches`.
- Swapped word at position 3, shared verb at position 7, `<sep>` at position 12 of the original (11 of the counterfactual), M2 reading position 16 of the original (14 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 12 → 11, 13 → 12, 14 → 13, 16 → 14.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 8 (`watches`), 9 (`tiger`), 10 (`who`), 11 (`waits`), 15 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 16 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 14)

Unpatched value of the measurement before it is normalized: -17.04 ± 3.24 in the original, +16.91 ± 3.22 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 12 (`<sep>`), 13 (head-final word), 14 (head-final word), 16 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@7 (query 16) | 0 | initial | 0.52 ± 0.12 | carries | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 7) | 0.52 ± 0.12 | 0.00 ± 0.00 | 0.52 ± 0.12 | 0.16 ± 0.03 | 0.00 ± 0.00 | 0.16 ± 0.03 | 0.52 ± 0.11 |
| 3 | the swapped word (position 3) | 0.01 ± 0.06 | 0.00 ± 0.00 | 0.01 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.14 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.52 ± 0.12 | carries | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.04 ± 0.14 | none | 0.98 / 0.02 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 16) | 0.00 ± 0.00 | +0.05 | +0.05 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 16) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 16) | 0.00 ± 0.00 | +0.17 | -0.13 | -0.30 | +0.00 | +0.01 | +0.01 | -0.31 | – | – | – | – | – | – |
| K of L1H1@7 (query 16) | 0.00 ± 0.00 | +0.38 | +0.36 | -0.01 | +0.00 | -0.00 | -0.01 | -0.01 | – | – | – | – | – | – |
| K of L2H0@7 (query 16) | 0.00 ± 0.00 | -0.36 | +1.54 | +1.90 | -0.00 | -0.00 | -0.01 | +0.46 | -0.23 | -1.31 | +3.34 | – | – | – |
| K of L2H1@7 (query 16) | 0.00 ± 0.00 | +9.96 | +3.23 | -6.73 | +0.00 | -0.01 | -0.01 | -1.54 | +0.65 | -2.59 | -3.06 | – | – | – |
| K of L3H0@7 (query 16) | 0.52 ± 0.12 | +81.13 | +22.44 | -58.69 | -0.00 | -0.03 | -0.05 | -12.51 | -0.54 | -9.62 | -9.06 | -16.73 | +0.74 | -8.43 |
| K of L3H1@7 (query 16) | 0.00 ± 0.00 | +9.96 | -12.18 | -22.14 | -0.00 | -0.00 | -0.01 | -3.16 | +0.14 | -2.23 | -7.26 | -2.05 | -0.02 | -9.49 |
| K of L0H0@3 (query 16) | 0.00 ± 0.00 | -0.33 | +0.11 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 16) | 0.00 ± 0.00 | -0.12 | +0.09 | +0.21 | +0.21 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 16) | 0.00 ± 0.00 | -1.91 | -0.14 | +1.77 | +0.00 | +0.01 | +0.01 | +1.74 | – | – | – | – | – | – |
| K of L1H1@3 (query 16) | 0.00 ± 0.00 | -0.26 | +0.98 | +1.24 | +0.00 | -0.00 | -0.01 | +1.26 | – | – | – | – | – | – |
| K of L2H0@3 (query 16) | 0.00 ± 0.00 | -2.79 | -3.69 | -0.90 | -0.00 | +0.02 | -0.02 | +0.23 | -3.26 | +0.14 | +1.98 | – | – | – |
| K of L2H1@3 (query 16) | 0.00 ± 0.00 | +3.97 | +4.86 | +0.90 | +0.03 | +0.02 | -0.00 | +2.33 | -0.24 | +0.11 | -1.06 | – | – | – |
| K of L3H0@3 (query 16) | 0.01 ± 0.06 | +26.06 | +76.35 | +50.29 | +0.06 | -0.01 | +0.05 | +20.27 | +1.04 | +1.45 | -1.77 | +8.15 | +4.43 | +31.31 |
| K of L3H1@3 (query 16) | 0.00 ± 0.00 | +3.46 | -15.44 | -18.90 | +0.18 | +0.07 | -0.00 | +1.20 | -3.05 | +0.42 | -3.34 | -1.57 | -1.39 | -12.23 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@7 (query 16)**: node patch 0.52 ± 0.12; attention score +81.13 in the original, +22.44 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.05 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -12.51 ± 1.13 | +21% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.54 ± 0.36 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -9.62 ± 0.91 | +16% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -9.06 ± 0.90 | +15% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -16.73 ± 2.18 | +29% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.74 ± 1.00 | -1% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -8.43 ± 1.43 | +14% |

**MLP3@16**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@7 (query 16): 0.52 ± 0.12
- MLP3@16: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 25 receivers (6 new, 19 already in the exploration), 24 below 0.2
    - K of L3H0@7 (query 16): 0.52 ± 0.12 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.9e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.2e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_bare_verb_into_adj_offset0_m2](paths_C2-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C2-trained_bare_verb_into_adj_offset0_m2_edges](paths_C2-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: +8.56 ± 0.05 in the original, -8.54 ± 0.02 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.05 ± 0.03 | 0.14 ± 0.05 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.04 | 0.00 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.11 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.04 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.17 ± 0.03 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.04 ± 0.02 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.03 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.06 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.02 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.43 ± 0.02 | partial | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | -0.28 | +0.14 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.00 | -0.15 | +0.12 | +0.27 | +0.27 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | -1.54 | +0.45 | +1.99 | -0.00 | +0.01 | +0.00 | +1.98 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | -2.25 | -0.06 | +2.18 | +0.01 | +0.01 | +0.01 | +2.15 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | -16.62 | -1.02 | +15.60 | -0.07 | +0.08 | +0.08 | +13.02 | +2.41 | +0.52 | +0.40 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | +2.98 | +4.21 | +1.23 | +0.01 | -0.01 | -0.07 | +2.59 | -1.38 | -0.23 | +0.53 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | +3.29 | -9.10 | -12.39 | -0.10 | -0.03 | -0.05 | +3.87 | -0.51 | -0.02 | -5.92 | -1.81 | -0.27 | -8.91 |
| K of L3H1@3 (query 7) | 0.00 ± 0.04 | +7.26 | +36.09 | +28.82 | +0.08 | -0.06 | +0.04 | +9.99 | +4.19 | +0.25 | +3.90 | +0.40 | +1.65 | +14.13 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.03 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.05 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.10 ± 0.01 | none | – |
| L3H0 | 0.02 ± 0.00 | none | – |
| L3H1 | 0.43 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@7: 0.99 ± 0.00
  - edge from L3H1: 0.43 ± 0.02; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C2-trained_bare_verb_into_adj_offset0_m1](paths_C2-trained_bare_verb_into_adj_offset0_m1.png)

![paths_C2-trained_bare_verb_into_adj_offset0_m1_edges](paths_C2-trained_bare_verb_into_adj_offset0_m1_edges.png)

### C2-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `iguana who kicks dog which pauses touches tiger who waits` -> `pauses which dog kicks who iguana waits who tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog which pauses touches watches tiger who waits` -> `pauses which zany dog touches who iguana waits who tiger watches`.
- Swapped word at position 3, shared verb at position 7, `<sep>` at position 11 of the original (12 of the counterfactual), M2 reading position 14 of the original (16 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 11 → 12, 12 → 13, 13 → 14, 14 → 16.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 8 (`tiger`), 9 (`who`), 10 (`waits`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 14 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 16)

Unpatched value of the measurement before it is normalized: +16.91 ± 3.22 in the original, -17.04 ± 3.24 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 11 (`<sep>`), 12 (head-final word), 13 (head-final word), 14 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@14 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@7 (query 14) | 0 | initial | 0.68 ± 0.20 | carries | 0.16 / 0.84 / 0.00 |
| V of L3H0@3 (query 14) | 0 | initial | 0.51 ± 0.20 | carries | 0.00 / 0.00 / 1.00 |
| MLP0@3 | 1 | MLP0 → V of L3H0@3 (query 14) | 0.49 ± 0.19 | partial | 0.00 / 0.03 / 0.97 |
| K of L3H0@3 (query 14) | 0 | initial | 0.48 ± 0.19 | partial | 0.00 / 0.02 / 0.98 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 7) | 0.68 ± 0.20 | 0.00 ± 0.00 | 0.68 ± 0.20 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.85 ± 0.25 |
| 3 | the swapped word (position 3) | 0.48 ± 0.19 | 0.00 ± 0.00 | 0.48 ± 0.19 | 0.51 ± 0.20 | 0.00 ± 0.00 | 0.51 ± 0.20 | 0.48 ± 0.19 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.87 ± 0.23 | carries | 0.08 / 0.92 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.47 ± 0.19 | partial | 0.00 / 0.02 / 0.98 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | +0.06 | +0.06 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | -0.12 | +0.16 | +0.28 | +0.00 | -0.00 | -0.01 | +0.30 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | +0.31 | +0.38 | +0.07 | -0.00 | +0.00 | +0.01 | +0.06 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.00 ± 0.00 | +1.81 | -0.50 | -2.31 | -0.00 | +0.01 | +0.01 | -0.17 | +0.18 | +1.15 | -3.17 | – | – | – |
| K of L2H1@7 (query 14) | 0.00 ± 0.00 | +2.93 | +9.64 | +6.71 | +0.00 | +0.00 | +0.01 | +1.44 | -0.38 | +2.44 | +3.26 | – | – | – |
| K of L3H0@7 (query 14) | 0.68 ± 0.20 | +32.78 | +80.73 | +47.95 | -0.00 | +0.01 | +0.02 | +7.36 | +2.18 | +9.04 | +10.38 | +12.26 | -2.28 | +9.12 |
| K of L3H1@7 (query 14) | 0.00 ± 0.00 | -21.37 | +5.74 | +27.11 | +0.00 | -0.01 | -0.01 | +3.78 | +0.09 | +3.10 | +6.52 | +1.89 | -0.59 | +7.78 |
| K of L0H0@3 (query 14) | 0.00 ± 0.00 | +0.12 | -0.35 | -0.47 | -0.47 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 14) | 0.00 ± 0.00 | +0.11 | -0.14 | -0.25 | -0.25 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 14) | 0.00 ± 0.00 | -0.14 | -1.90 | -1.75 | -0.00 | -0.01 | -0.01 | -1.73 | – | – | – | – | – | – |
| K of L1H1@3 (query 14) | 0.00 ± 0.00 | +1.01 | -0.19 | -1.20 | +0.00 | +0.01 | +0.01 | -1.21 | – | – | – | – | – | – |
| K of L2H0@3 (query 14) | 0.00 ± 0.00 | -3.60 | -3.07 | +0.53 | +0.00 | -0.02 | +0.02 | -0.39 | +3.31 | -0.13 | -2.35 | – | – | – |
| K of L2H1@3 (query 14) | 0.00 ± 0.00 | +4.55 | +3.86 | -0.68 | -0.03 | -0.01 | +0.01 | -1.80 | +0.17 | -0.08 | +1.30 | – | – | – |
| K of L3H0@3 (query 14) | 0.48 ± 0.19 | +78.33 | +23.57 | -54.76 | -0.03 | +0.06 | +0.03 | -12.18 | -0.46 | -1.45 | +6.48 | -6.92 | -2.16 | -21.63 |
| K of L3H1@3 (query 14) | 0.00 ± 0.00 | -17.54 | +6.81 | +24.35 | -0.17 | -0.09 | +0.00 | +2.33 | +2.68 | -0.79 | +3.17 | +1.61 | +0.56 | +12.25 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@3 (query 14)**: node patch 0.48 ± 0.19; attention score +78.33 in the original, +23.57 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.08 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.06 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -12.18 ± 2.54 | +22% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.46 ± 0.25 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.45 ± 0.10 | +3% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.48 ± 0.69 | -12% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -6.92 ± 0.95 | +13% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.16 ± 0.27 | +4% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -21.63 ± 1.14 | +40% |

**K of L3H0@7 (query 14)**: node patch 0.68 ± 0.20; attention score +32.78 in the original, +80.73 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +7.36 ± 0.56 | +15% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.18 ± 0.49 | +5% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +9.04 ± 0.52 | +19% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.38 ± 0.64 | +22% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +12.26 ± 1.51 | +26% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.28 ± 0.55 | -5% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +9.12 ± 1.02 | +19% |

**V of L3H0@3 (query 14)**: node patch 0.51 ± 0.20.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.50 ± 0.20 | partial | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.02 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**MLP3@14**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@3**: node patch 0.49 ± 0.19.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.50 ± 0.21 | partial | 0.00 / 0.00 / 1.00 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 7 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@3 (query 14): 0.48 ± 0.19
- K of L3H0@7 (query 14): 0.68 ± 0.20
- V of L3H0@3 (query 14): 0.51 ± 0.20
  - edge from MLP0: 0.50 ± 0.20; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@3: 0.49 ± 0.19
      - edge from emb: 0.50 ± 0.21; a path ends here
- MLP3@14: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 25 receivers (6 new, 19 already in the exploration), 22 below 0.2
    - K of L3H0@3 (query 14): 0.48 ± 0.19 (already in the exploration: an initial receiver)
    - K of L3H0@7 (query 14): 0.68 ± 0.20 (already in the exploration: an initial receiver)
    - V of L3H0@3 (query 14): 0.51 ± 0.20 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.6e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.6e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_bare_adj_into_verb_offset0_m2](paths_C2-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C2-trained_bare_adj_into_verb_offset0_m2_edges](paths_C2-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: -8.54 ± 0.02 in the original, +8.56 ± 0.05 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@7 | 0 | initial | 0.89 ± 0.17 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.10 ± 0.14 | 0.88 ± 0.19 | 0.89 ± 0.16 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.01 | 0.05 ± 0.01 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.96 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.01 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.40 ± 0.21 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.10 ± 0.13 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.31 ± 0.02 | partial | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | +0.14 | -0.28 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.00 | +0.12 | -0.15 | -0.27 | -0.27 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | +0.24 | -1.97 | -2.21 | +0.00 | -0.01 | -0.01 | -2.19 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | +0.43 | -2.01 | -2.44 | -0.01 | -0.00 | -0.01 | -2.43 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | -11.26 | -25.45 | -14.19 | +0.04 | -0.10 | -0.16 | -11.94 | -0.94 | +0.23 | -0.73 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -0.10 | -3.22 | -3.12 | +0.01 | +0.01 | +0.04 | -2.80 | +0.46 | +0.54 | -1.28 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | +10.49 | -45.24 | -55.72 | +0.01 | +0.01 | -0.10 | -26.13 | -5.48 | +1.52 | -0.99 | -7.06 | +1.80 | -13.72 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | +47.81 | -15.92 | -63.73 | +0.14 | -0.04 | -0.31 | -14.24 | -14.43 | +0.65 | -1.70 | +0.57 | -6.39 | -19.04 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@7**: node patch 0.89 ± 0.17.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.01 ± 0.00 | none | – |
| L0H1 | 0.10 ± 0.13 | none | – |

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.01 ± 0.00 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.30 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@7: 0.89 ± 0.17
- MLP3@7: 0.99 ± 0.00
  - edge from L3H1: 0.30 ± 0.02; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C2-trained_bare_adj_into_verb_offset0_m1](paths_C2-trained_bare_adj_into_verb_offset0_m1.png)

![paths_C2-trained_bare_adj_into_verb_offset0_m1_edges](paths_C2-trained_bare_adj_into_verb_offset0_m1_edges.png)

### C2-trained, det, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `this iguana who zany dog which pauses touches watches this tiger who waits` -> `this pauses which zany dog touches who iguana this waits who tiger watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog which pauses touches this tiger who waits` -> `this pauses which dog kicks who iguana this waits who tiger touches`.
- Swapped word at position 4, shared verb at position 8, `<sep>` at position 14 of the original (13 of the counterfactual), M2 reading position 19 of the original (17 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 14 → 13, 15 → 14, 16 → 15, 17 → 16, 19 → 17.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 9 (`watches`), 10 (`this`), 11 (`tiger`), 12 (`who`), 13 (`waits`), 18 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 19 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 17)

Unpatched value of the measurement before it is normalized: -16.86 ± 3.31 in the original, +16.92 ± 3.24 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 14 (`<sep>`), 15 (head-final word), 16 (head-final word), 17 (head-final word), 19 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@19 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@8 (query 19) | 0 | initial | 0.51 ± 0.07 | carries | 0.03 / 0.00 / 0.97 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 8) | 0.51 ± 0.07 | 0.00 ± 0.00 | 0.51 ± 0.07 | 0.17 ± 0.04 | 0.00 ± 0.00 | 0.17 ± 0.04 | 0.51 ± 0.07 |
| 3 | the swapped word (position 4) | 0.08 ± 0.17 | 0.00 ± 0.00 | 0.08 ± 0.17 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.21 ± 0.33 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.51 ± 0.06 | carries | 0.03 / 0.00 / 0.97 |
| All layers: K and V of all heads at the swapped word | 16 | 0.22 ± 0.33 | partial | 0.81 / 0.19 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 19) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 19) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 19) | 0.00 ± 0.00 | +0.14 | -0.20 | -0.33 | +0.00 | +0.00 | +0.01 | -0.34 | – | – | – | – | – | – |
| K of L1H1@8 (query 19) | 0.00 ± 0.00 | +0.33 | +0.30 | -0.03 | +0.00 | -0.00 | -0.01 | -0.02 | – | – | – | – | – | – |
| K of L2H0@8 (query 19) | 0.00 ± 0.00 | -0.12 | +1.66 | +1.78 | +0.00 | -0.00 | -0.01 | +0.06 | +0.11 | -1.65 | +3.59 | – | – | – |
| K of L2H1@8 (query 19) | 0.00 ± 0.00 | +10.69 | +2.98 | -7.71 | +0.00 | -0.01 | -0.01 | -1.69 | +0.65 | -3.13 | -3.40 | – | – | – |
| K of L3H0@8 (query 19) | 0.51 ± 0.07 | +81.78 | +25.05 | -56.72 | -0.00 | -0.02 | -0.04 | -11.80 | -0.83 | -10.79 | -9.16 | -13.83 | +2.27 | -9.84 |
| K of L3H1@8 (query 19) | 0.00 ± 0.00 | +11.06 | -14.96 | -26.02 | -0.00 | -0.00 | -0.00 | -3.64 | +0.84 | -3.15 | -8.53 | -2.65 | -1.40 | -9.99 |
| K of L0H0@4 (query 19) | 0.00 ± 0.00 | -0.41 | +0.05 | +0.47 | +0.47 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 19) | 0.00 ± 0.00 | -0.18 | +0.10 | +0.28 | +0.28 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 19) | 0.00 ± 0.00 | -2.28 | -0.20 | +2.08 | +0.00 | +0.01 | +0.01 | +2.06 | – | – | – | – | – | – |
| K of L1H1@4 (query 19) | 0.00 ± 0.00 | -0.46 | +0.98 | +1.44 | +0.00 | -0.00 | -0.01 | +1.45 | – | – | – | – | – | – |
| K of L2H0@4 (query 19) | 0.00 ± 0.00 | -2.62 | -2.56 | +0.07 | -0.01 | +0.02 | -0.02 | +0.53 | -2.62 | +0.32 | +1.85 | – | – | – |
| K of L2H1@4 (query 19) | 0.00 ± 0.00 | +3.58 | +5.04 | +1.46 | +0.04 | +0.01 | -0.00 | +2.85 | -0.23 | +0.19 | -1.18 | – | – | – |
| K of L3H0@4 (query 19) | 0.08 ± 0.17 | +28.02 | +79.51 | +51.49 | +0.06 | +0.00 | +0.05 | +21.61 | +0.66 | +1.51 | -1.56 | +8.57 | +5.23 | +27.38 |
| K of L3H1@4 (query 19) | 0.00 ± 0.00 | +4.82 | -13.93 | -18.75 | +0.17 | +0.06 | -0.00 | +1.53 | -2.11 | +0.48 | -3.47 | -1.78 | -1.95 | -12.13 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@8 (query 19)**: node patch 0.51 ± 0.07; attention score +81.78 in the original, +25.05 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -11.80 ± 1.30 | +21% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.83 ± 0.44 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -10.79 ± 1.19 | +19% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -9.16 ± 1.08 | +16% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -13.83 ± 2.16 | +24% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.27 ± 0.95 | -4% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -9.84 ± 1.53 | +17% |

**MLP3@19**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@8 (query 19): 0.51 ± 0.07
- MLP3@19: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 29 receivers (8 new, 21 already in the exploration), 28 below 0.2
    - K of L3H0@8 (query 19): 0.51 ± 0.07 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_det_verb_into_adj_offset0_m2](paths_C2-trained_det_verb_into_adj_offset0_m2.png)

![paths_C2-trained_det_verb_into_adj_offset0_m2_edges](paths_C2-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.49 ± 0.04 in the original, -8.51 ± 0.03 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.06 ± 0.03 | 0.14 ± 0.05 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.05 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.18 ± 0.04 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.03 ± 0.02 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.03 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.03 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.07 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.02 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.42 ± 0.02 | partial | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | -0.32 | +0.09 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | -0.14 | +0.09 | +0.23 | +0.23 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -1.71 | +0.61 | +2.33 | -0.00 | +0.01 | +0.00 | +2.32 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | -2.46 | -0.23 | +2.23 | +0.01 | +0.01 | +0.01 | +2.20 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | -14.92 | +0.00 | +14.92 | -0.07 | +0.06 | +0.06 | +13.09 | +2.18 | +0.49 | -0.17 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | +2.53 | +4.13 | +1.60 | +0.01 | -0.01 | -0.06 | +2.89 | -1.23 | -0.18 | +0.34 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | +7.55 | -7.45 | -15.00 | -0.10 | -0.02 | -0.04 | +4.29 | -1.03 | +0.02 | -6.43 | -2.16 | +0.03 | -10.44 |
| K of L3H1@4 (query 8) | 0.00 ± 0.02 | +9.45 | +33.73 | +24.28 | +0.08 | -0.05 | +0.01 | +7.11 | +3.31 | +0.31 | +3.65 | +0.43 | +1.00 | +13.07 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.05 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.10 ± 0.01 | none | – |
| L3H0 | 0.02 ± 0.00 | none | – |
| L3H1 | 0.42 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@8: 0.99 ± 0.00
  - edge from L3H1: 0.42 ± 0.02; it becomes 19 receivers (8 new, 11 already in the exploration), 19 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.2e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C2-trained_det_verb_into_adj_offset0_m1](paths_C2-trained_det_verb_into_adj_offset0_m1.png)

![paths_C2-trained_det_verb_into_adj_offset0_m1_edges](paths_C2-trained_det_verb_into_adj_offset0_m1_edges.png)

### C2-trained, det, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `this iguana who kicks dog which pauses touches this tiger who waits` -> `this pauses which dog kicks who iguana this waits who tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog which pauses touches watches this tiger who waits` -> `this pauses which zany dog touches who iguana this waits who tiger watches`.
- Swapped word at position 4, shared verb at position 8, `<sep>` at position 13 of the original (14 of the counterfactual), M2 reading position 17 of the original (19 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 13 → 14, 14 → 15, 15 → 16, 16 → 17, 17 → 19.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 9 (`this`), 10 (`tiger`), 11 (`who`), 12 (`waits`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 17 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 19)

Unpatched value of the measurement before it is normalized: +16.92 ± 3.24 in the original, -16.86 ± 3.31 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 13 (`<sep>`), 14 (head-final word), 15 (head-final word), 16 (head-final word), 17 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@17 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@4 | 1 | MLP0 → V of L3H0@4 (query 17) | 0.61 ± 0.25 | carries | 0.00 / 0.25 / 0.75 |
| V of L3H0@4 (query 17) | 0 | initial | 0.52 ± 0.20 | carries | 0.00 / 0.03 / 0.97 |
| K of L3H0@8 (query 17) | 0 | initial | 0.51 ± 0.32 | carries | 0.41 / 0.59 / 0.00 |
| K of L3H0@4 (query 17) | 0 | initial | 0.48 ± 0.19 | partial | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 8) | 0.51 ± 0.32 | 0.00 ± 0.00 | 0.51 ± 0.32 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.59 ± 0.37 |
| 3 | the swapped word (position 4) | 0.48 ± 0.19 | 0.00 ± 0.00 | 0.48 ± 0.19 | 0.52 ± 0.20 | 0.00 ± 0.00 | 0.52 ± 0.20 | 0.48 ± 0.19 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.63 ± 0.36 | carries | 0.34 / 0.66 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.48 ± 0.19 | partial | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 17) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 17) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 17) | 0.00 ± 0.00 | -0.19 | +0.14 | +0.32 | +0.00 | -0.00 | -0.01 | +0.34 | – | – | – | – | – | – |
| K of L1H1@8 (query 17) | 0.00 ± 0.00 | +0.37 | +0.33 | -0.04 | -0.00 | +0.00 | +0.01 | -0.04 | – | – | – | – | – | – |
| K of L2H0@8 (query 17) | 0.00 ± 0.00 | +1.69 | -0.44 | -2.13 | -0.00 | +0.01 | +0.01 | +0.03 | -0.20 | +1.60 | -3.30 | – | – | – |
| K of L2H1@8 (query 17) | 0.00 ± 0.00 | +2.93 | +10.54 | +7.61 | +0.00 | +0.00 | +0.01 | +1.44 | -0.45 | +3.02 | +3.70 | – | – | – |
| K of L3H0@8 (query 17) | 0.51 ± 0.32 | +36.46 | +85.98 | +49.52 | -0.00 | +0.02 | +0.02 | +7.07 | +2.11 | +10.85 | +11.75 | +10.42 | -3.51 | +11.33 |
| K of L3H1@8 (query 17) | 0.00 ± 0.00 | -22.26 | +8.72 | +30.97 | +0.00 | -0.01 | -0.01 | +4.03 | -0.34 | +3.55 | +7.56 | +1.86 | +0.70 | +8.59 |
| K of L0H0@4 (query 17) | 0.00 ± 0.00 | +0.06 | -0.41 | -0.47 | -0.47 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 17) | 0.00 ± 0.00 | +0.10 | -0.18 | -0.28 | -0.28 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 17) | 0.00 ± 0.00 | -0.19 | -2.27 | -2.07 | +0.00 | -0.01 | -0.01 | -2.05 | – | – | – | – | – | – |
| K of L1H1@4 (query 17) | 0.00 ± 0.00 | +0.95 | -0.48 | -1.43 | +0.00 | +0.00 | +0.01 | -1.43 | – | – | – | – | – | – |
| K of L2H0@4 (query 17) | 0.00 ± 0.00 | -2.91 | -2.85 | +0.07 | +0.00 | -0.02 | +0.02 | -0.34 | +2.60 | -0.32 | -1.94 | – | – | – |
| K of L2H1@4 (query 17) | 0.00 ± 0.00 | +4.88 | +3.47 | -1.41 | -0.03 | -0.01 | +0.01 | -2.50 | +0.12 | -0.17 | +1.37 | – | – | – |
| K of L3H0@4 (query 17) | 0.48 ± 0.19 | +85.59 | +23.47 | -62.12 | -0.03 | +0.05 | +0.03 | -17.15 | -0.31 | -1.69 | +5.91 | -7.40 | -3.54 | -23.01 |
| K of L3H1@4 (query 17) | 0.00 ± 0.00 | -16.47 | +7.19 | +23.67 | -0.18 | -0.08 | +0.00 | +0.88 | +2.30 | -0.84 | +3.41 | +1.76 | +1.59 | +12.70 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@4 (query 17)**: node patch 0.48 ± 0.19; attention score +85.59 in the original, +23.47 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.08 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -17.15 ± 2.76 | +28% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.31 ± 0.25 | +0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.69 ± 0.13 | +3% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.91 ± 0.66 | -10% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -7.40 ± 0.97 | +12% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.54 ± 0.33 | +6% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -23.01 ± 1.19 | +37% |

**K of L3H0@8 (query 17)**: node patch 0.51 ± 0.32; attention score +36.46 in the original, +85.98 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +7.07 ± 0.82 | +14% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.11 ± 0.57 | +4% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.85 ± 0.62 | +22% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +11.75 ± 0.80 | +24% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.42 ± 1.63 | +21% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.51 ± 0.60 | -7% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +11.33 ± 1.15 | +23% |

**V of L3H0@4 (query 17)**: node patch 0.52 ± 0.20.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.50 ± 0.20 | carries | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.02 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**MLP3@17**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@4**: node patch 0.61 ± 0.25.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.56 ± 0.23 | carries | 0.00 / 0.11 / 0.89 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 9 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@4 (query 17): 0.48 ± 0.19
- K of L3H0@8 (query 17): 0.51 ± 0.32
- V of L3H0@4 (query 17): 0.52 ± 0.20
  - edge from MLP0: 0.50 ± 0.20; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@4: 0.61 ± 0.25
      - edge from emb: 0.56 ± 0.23; a path ends here
- MLP3@17: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 29 receivers (8 new, 21 already in the exploration), 26 below 0.2
    - K of L3H0@4 (query 17): 0.48 ± 0.19 (already in the exploration: an initial receiver)
    - K of L3H0@8 (query 17): 0.51 ± 0.32 (already in the exploration: an initial receiver)
    - V of L3H0@4 (query 17): 0.52 ± 0.20 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 8.3e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.6e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_det_adj_into_verb_offset0_m2](paths_C2-trained_det_adj_into_verb_offset0_m2.png)

![paths_C2-trained_det_adj_into_verb_offset0_m2_edges](paths_C2-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.51 ± 0.03 in the original, +8.49 ± 0.04 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.89 ± 0.15 | carries | – |
| Q of L3H1@8 | 0 | initial | 0.28 ± 0.08 | partial | – |
| V of L0H1@4 (query 8) | 0 | initial | 0.20 ± 0.23 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.01 | 0.20 ± 0.23 | 0.90 ± 0.13 | 0.90 ± 0.14 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | -0.01 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.06 ± 0.01 | 0.06 ± 0.01 | -0.01 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.95 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.01 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.60 ± 0.15 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.19 ± 0.21 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.32 ± 0.03 | partial | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | +0.09 | -0.32 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | +0.09 | -0.14 | -0.23 | -0.23 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | +0.31 | -2.26 | -2.57 | +0.00 | -0.01 | -0.01 | -2.55 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | +0.30 | -2.35 | -2.66 | -0.01 | -0.00 | -0.01 | -2.64 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | -11.55 | -25.93 | -14.38 | +0.04 | -0.08 | -0.14 | -12.41 | -0.93 | +0.20 | -0.49 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -0.34 | -3.25 | -2.91 | +0.01 | +0.01 | +0.03 | -2.87 | +0.52 | +0.62 | -1.13 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | +7.52 | -46.71 | -54.23 | +0.01 | +0.01 | -0.10 | -26.95 | -5.31 | +2.24 | -1.29 | -6.48 | +1.07 | -13.74 |
| K of L3H1@4 (query 8) | -0.01 ± 0.00 | +47.30 | -14.98 | -62.27 | +0.13 | -0.04 | -0.26 | -13.14 | -13.80 | +0.50 | -2.09 | +0.89 | -6.80 | -20.63 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@4 (query 8)**: node patch 0.20 ± 0.23.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.20 ± 0.23 | partial | – |

**Q of L3H1@8**: node patch 0.28 ± 0.08.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.00 ± 0.00 | none | – |

**MLP0@8**: node patch 0.89 ± 0.15.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.01 ± 0.01 | none | – |
| L0H1 | 0.18 ± 0.21 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.02 ± 0.00 | none | – |
| MLP2 | 0.00 ± 0.00 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.31 ± 0.03 | partial | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@4 (query 8): 0.20 ± 0.23
  - edge from emb: 0.20 ± 0.23; a path ends here
- Q of L3H1@8: 0.28 ± 0.08
- MLP0@8: 0.89 ± 0.15
- MLP3@8: 0.99 ± 0.00
  - edge from L3H1: 0.31 ± 0.03; it becomes 19 receivers (8 new, 11 already in the exploration), 18 below 0.2
    - Q of L3H1@8: 0.28 ± 0.08 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): V of L0H1@4 (query 8) 0.204 (reaches it); emb → V of L0H1@4 (query 8) 0.204 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.2e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C2-trained_det_adj_into_verb_offset0_m1](paths_C2-trained_det_adj_into_verb_offset0_m1.png)

![paths_C2-trained_det_adj_into_verb_offset0_m1_edges](paths_C2-trained_det_adj_into_verb_offset0_m1_edges.png)

### C3-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `iguana who lifts dog which zany tiger touches watches jaguar who waits` -> `zany tiger touches which dog lifts who iguana waits who jaguar watches`.
- Pair 0, counterfactual (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar who waits` -> `tiger kicks which dog lifts who iguana waits who jaguar touches`.
- Swapped word at position 6, shared verb at position 8, `<sep>` at position 13 of the original (12 of the counterfactual), M2 reading position 15 of the original (13 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 13 → 12, 15 → 13.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 9 (`watches`), 10 (`jaguar`), 11 (`who`), 12 (`waits`), 14 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 15 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 13)

Unpatched value of the measurement before it is normalized: -16.85 ± 3.33 in the original, +16.76 ± 3.23 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 13 (`<sep>`), 15 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@8 (query 15) | 0 | initial | 0.54 ± 0.14 | carries | 0.00 / 0.00 / 1.00 |
| K of L3H0@6 (query 15) | 0 | initial | 0.47 ± 0.20 | partial | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 8) | 0.54 ± 0.14 | 0.00 ± 0.00 | 0.54 ± 0.14 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.54 ± 0.14 |
| 3 | the swapped word (position 6) | 0.47 ± 0.20 | 0.00 ± 0.00 | 0.47 ± 0.20 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.54 ± 0.14 | carries | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.97 ± 0.06 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 15) | 0.00 ± 0.00 | +0.03 | +0.03 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 15) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 15) | 0.00 ± 0.00 | +0.42 | +0.06 | -0.37 | -0.00 | +0.00 | +0.01 | -0.37 | – | – | – | – | – | – |
| K of L1H1@8 (query 15) | 0.00 ± 0.00 | +0.32 | +0.12 | -0.20 | +0.00 | -0.00 | -0.01 | -0.19 | – | – | – | – | – | – |
| K of L2H0@8 (query 15) | 0.00 ± 0.00 | +0.98 | +2.01 | +1.03 | -0.00 | -0.00 | -0.02 | -0.45 | -0.07 | -0.77 | +2.82 | – | – | – |
| K of L2H1@8 (query 15) | 0.00 ± 0.00 | +13.63 | +3.84 | -9.79 | +0.00 | -0.01 | -0.02 | -1.33 | +0.05 | -3.49 | -4.75 | – | – | – |
| K of L3H0@8 (query 15) | 0.54 ± 0.14 | +73.83 | +21.59 | -52.24 | -0.00 | -0.01 | -0.00 | +3.73 | +0.98 | -9.58 | -7.05 | -20.24 | -9.43 | -4.62 |
| K of L3H1@8 (query 15) | 0.00 ± 0.00 | +1.63 | -26.83 | -28.46 | +0.00 | -0.01 | -0.02 | -5.87 | +0.21 | -4.06 | -7.38 | -5.81 | -4.38 | -4.51 |
| K of L0H0@6 (query 15) | 0.00 ± 0.00 | -0.37 | +0.10 | +0.47 | +0.47 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 15) | 0.00 ± 0.00 | -0.13 | +0.10 | +0.24 | +0.24 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 15) | 0.00 ± 0.00 | -1.39 | +0.21 | +1.59 | +0.00 | +0.01 | +0.01 | +1.58 | – | – | – | – | – | – |
| K of L1H1@6 (query 15) | 0.00 ± 0.00 | -0.23 | +0.48 | +0.71 | -0.00 | -0.00 | -0.01 | +0.72 | – | – | – | – | – | – |
| K of L2H0@6 (query 15) | 0.00 ± 0.00 | -3.42 | -0.22 | +3.20 | -0.04 | +0.01 | -0.03 | +0.99 | -1.37 | +0.18 | +3.45 | – | – | – |
| K of L2H1@6 (query 15) | 0.00 ± 0.00 | +13.92 | +14.87 | +0.95 | +0.03 | -0.01 | -0.02 | +1.55 | -0.47 | +0.26 | -0.05 | – | – | – |
| K of L3H0@6 (query 15) | 0.47 ± 0.20 | +27.39 | +78.85 | +51.46 | -0.02 | -0.00 | +0.09 | +5.90 | +0.30 | +2.49 | +11.69 | +6.46 | -1.57 | +33.75 |
| K of L3H1@6 (query 15) | 0.00 ± 0.00 | +17.44 | -9.82 | -27.26 | +0.08 | +0.00 | -0.03 | -9.23 | -2.62 | +0.65 | -5.15 | -0.52 | -1.09 | -9.55 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@6 (query 15)**: node patch 0.47 ± 0.20; attention score +27.39 in the original, +78.85 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.09 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.09 ± 0.02 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.90 ± 1.55 | +11% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.30 ± 0.10 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.49 ± 0.37 | +5% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +11.69 ± 0.73 | +23% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.46 ± 1.52 | +13% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.57 ± 0.48 | -3% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +33.75 ± 1.03 | +66% |

**K of L3H0@8 (query 15)**: node patch 0.54 ± 0.14; attention score +73.83 in the original, +21.59 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.73 ± 0.37 | -7% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.98 ± 0.12 | -2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -9.58 ± 0.83 | +18% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -7.05 ± 0.72 | +13% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -20.24 ± 1.15 | +39% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -9.43 ± 0.91 | +18% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.62 ± 1.08 | +9% |

**MLP3@15**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@6 (query 15): 0.47 ± 0.20
- K of L3H0@8 (query 15): 0.54 ± 0.14
- MLP3@15: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 23 receivers (12 new, 11 already in the exploration), 21 below 0.2
    - K of L3H0@6 (query 15): 0.47 ± 0.20 (already in the exploration: an initial receiver)
    - K of L3H0@8 (query 15): 0.54 ± 0.14 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.3e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_bare_verb_into_adj_offset0_m2](paths_C3-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C3-trained_bare_verb_into_adj_offset0_m2_edges](paths_C3-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.42 ± 0.04 in the original, -8.50 ± 0.02 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.92 ± 0.05 | carries | – |
| Q of L3H1@8 | 0 | initial | 0.35 ± 0.01 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.19 ± 0.30 | 0.93 ± 0.05 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.68 ± 0.06 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.03 ± 0.07 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.08 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.35 ± 0.01 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | -0.28 | +0.14 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | -0.13 | +0.11 | +0.23 | +0.23 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | -0.95 | +1.07 | +2.02 | -0.00 | +0.01 | +0.00 | +2.01 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | -1.37 | +0.25 | +1.62 | +0.01 | +0.00 | +0.01 | +1.60 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -4.41 | +7.93 | +12.34 | -0.07 | +0.05 | +0.04 | +8.74 | +1.84 | +0.47 | +1.79 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | +7.35 | +8.68 | +1.33 | +0.01 | -0.01 | -0.04 | +1.81 | -0.65 | -0.28 | +0.70 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | -4.14 | +23.19 | +27.33 | -0.13 | -0.01 | -0.03 | +8.14 | -0.16 | +0.33 | +3.04 | +1.86 | +0.42 | +15.81 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | +2.79 | +1.57 | -1.21 | +0.15 | -0.05 | -0.17 | +8.15 | -5.96 | -0.57 | -2.03 | -0.57 | -4.45 | +6.36 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@8**: node patch 0.35 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.00 ± 0.00 | none | – |

**MLP0@8**: node patch 0.92 ± 0.05.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.03 ± 0.05 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.04 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.03 ± 0.00 | none | – |
| MLP2 | 0.05 ± 0.01 | none | – |
| L3H0 | 0.02 ± 0.00 | none | – |
| L3H1 | 0.35 ± 0.01 | partial | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@8: 0.35 ± 0.01
- MLP0@8: 0.92 ± 0.05
- MLP3@8: 0.99 ± 0.00
  - edge from L3H1: 0.35 ± 0.01; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - Q of L3H1@8: 0.35 ± 0.01 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 8.9e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 8.4e-08 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C3-trained_bare_verb_into_adj_offset0_m1](paths_C3-trained_bare_verb_into_adj_offset0_m1.png)

![paths_C3-trained_bare_verb_into_adj_offset0_m1_edges](paths_C3-trained_bare_verb_into_adj_offset0_m1_edges.png)

### C3-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar who waits` -> `tiger kicks which dog lifts who iguana waits who jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who lifts dog which zany tiger touches watches jaguar who waits` -> `zany tiger touches which dog lifts who iguana waits who jaguar watches`.
- Swapped word at position 6, shared verb at position 8, `<sep>` at position 12 of the original (13 of the counterfactual), M2 reading position 13 of the original (15 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 12 → 13, 13 → 15.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 9 (`jaguar`), 10 (`who`), 11 (`waits`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 13 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 15)

Unpatched value of the measurement before it is normalized: +16.76 ± 3.23 in the original, -16.85 ± 3.33 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 12 (`<sep>`), 13 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@13 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| V of L3H0@6 (query 13) | 0 | initial | 0.52 ± 0.20 | carries | 0.00 / 0.00 / 1.00 |
| MLP0@6 | 1 | MLP0 → V of L3H0@6 (query 13) | 0.47 ± 0.12 | partial | 0.00 / 0.00 / 1.00 |
| K of L3H0@6 (query 13) | 0 | initial | 0.46 ± 0.14 | partial | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 3 | the shared verb (position 8) | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.04 |
| 3 | the swapped word (position 6) | 0.46 ± 0.14 | 0.00 ± 0.00 | 0.46 ± 0.14 | 0.52 ± 0.20 | 0.00 ± 0.00 | 0.52 ± 0.20 | 0.46 ± 0.14 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.03 ± 0.06 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.46 ± 0.12 | partial | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 13) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 13) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 13) | 0.00 ± 0.00 | +0.05 | +0.43 | +0.38 | +0.00 | -0.00 | -0.00 | +0.39 | – | – | – | – | – | – |
| K of L1H1@8 (query 13) | 0.00 ± 0.00 | +0.11 | +0.30 | +0.19 | -0.00 | +0.00 | +0.01 | +0.18 | – | – | – | – | – | – |
| K of L2H0@8 (query 13) | 0.00 ± 0.00 | +1.70 | +1.07 | -0.62 | +0.00 | +0.01 | +0.02 | +0.86 | +0.10 | +0.77 | -2.04 | – | – | – |
| K of L2H1@8 (query 13) | 0.00 ± 0.00 | +3.58 | +13.38 | +9.80 | +0.00 | +0.01 | +0.02 | +1.18 | +0.07 | +3.52 | +5.07 | – | – | – |
| K of L3H0@8 (query 13) | 0.02 ± 0.03 | +20.03 | +71.50 | +51.47 | -0.00 | +0.00 | -0.01 | -3.67 | -0.39 | +10.93 | +10.49 | +18.44 | +6.92 | +7.75 |
| K of L3H1@8 (query 13) | 0.00 ± 0.00 | -23.35 | +2.35 | +25.70 | +0.00 | +0.00 | +0.00 | +3.55 | +0.09 | +2.45 | +5.75 | +2.85 | +3.64 | +2.07 |
| K of L0H0@6 (query 13) | 0.00 ± 0.00 | +0.10 | -0.36 | -0.46 | -0.46 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 13) | 0.00 ± 0.00 | +0.10 | -0.13 | -0.22 | -0.22 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 13) | 0.00 ± 0.00 | +0.21 | -1.40 | -1.62 | +0.00 | -0.01 | -0.01 | -1.60 | – | – | – | – | – | – |
| K of L1H1@6 (query 13) | 0.00 ± 0.00 | +0.44 | -0.27 | -0.72 | +0.00 | +0.00 | +0.01 | -0.73 | – | – | – | – | – | – |
| K of L2H0@6 (query 13) | 0.00 ± 0.00 | -0.11 | -3.70 | -3.59 | +0.05 | -0.01 | +0.03 | -1.39 | +1.23 | -0.08 | -3.46 | – | – | – |
| K of L2H1@6 (query 13) | 0.00 ± 0.00 | +14.67 | +13.83 | -0.84 | -0.02 | +0.01 | +0.03 | -1.04 | +0.32 | -0.26 | +0.45 | – | – | – |
| K of L3H0@6 (query 13) | 0.46 ± 0.14 | +76.07 | +30.72 | -45.35 | +0.04 | +0.03 | -0.04 | +0.27 | -0.56 | -1.90 | -5.07 | -5.50 | +1.91 | -24.99 |
| K of L3H1@6 (query 13) | 0.00 ± 0.00 | -7.61 | +15.98 | +23.59 | -0.09 | -0.00 | +0.03 | +6.72 | +2.61 | -0.88 | +4.63 | +0.12 | +0.91 | +8.26 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@6 (query 13)**: node patch 0.46 ± 0.14; attention score +76.07 in the original, +30.72 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.06 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.27 ± 1.51 | -1% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.56 ± 0.12 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.90 ± 0.31 | +4% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -5.07 ± 0.81 | +11% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -5.50 ± 1.22 | +12% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.91 ± 0.31 | -4% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -24.99 ± 0.90 | +55% |

**V of L3H0@6 (query 13)**: node patch 0.52 ± 0.20.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.50 ± 0.21 | carries | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.04 ± 0.05 | none | 1.00 / 0.00 / 0.00 |

**MLP3@13**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@6**: node patch 0.47 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.51 ± 0.21 | carries | 0.00 / 0.02 / 0.98 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 13 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@6 (query 13): 0.46 ± 0.14
- V of L3H0@6 (query 13): 0.52 ± 0.20
  - edge from MLP0: 0.50 ± 0.21; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@6: 0.47 ± 0.12
      - edge from emb: 0.51 ± 0.21; a path ends here
- MLP3@13: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.01; it becomes 23 receivers (12 new, 11 already in the exploration), 21 below 0.2
    - K of L3H0@6 (query 13): 0.46 ± 0.14 (already in the exploration: an initial receiver)
    - V of L3H0@6 (query 13): 0.52 ± 0.20 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_bare_adj_into_verb_offset0_m2](paths_C3-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C3-trained_bare_adj_into_verb_offset0_m2_edges](paths_C3-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.50 ± 0.02 in the original, +8.42 ± 0.04 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.81 ± 0.23 | carries | – |
| Q of L3H1@8 | 0 | initial | 0.39 ± 0.03 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.12 ± 0.06 | 0.78 ± 0.25 | 0.82 ± 0.23 |
| 1 | the swapped word (position 6) | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.00 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.02 ± 0.01 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.58 ± 0.04 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.12 ± 0.06 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.39 ± 0.03 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | +0.14 | -0.28 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | +0.11 | -0.13 | -0.23 | -0.23 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.02 ± 0.00 | +0.76 | -1.62 | -2.38 | +0.00 | -0.01 | -0.01 | -2.36 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | +0.11 | -1.64 | -1.75 | -0.01 | +0.00 | -0.00 | -1.74 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -7.40 | -20.41 | -13.01 | +0.05 | -0.07 | -0.10 | -9.02 | -2.42 | +0.20 | -1.27 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | +0.60 | -1.73 | -2.33 | +0.01 | +0.00 | +0.03 | -1.95 | +0.05 | +0.58 | -0.99 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | -9.80 | -64.98 | -55.18 | -0.00 | +0.01 | -0.07 | -23.93 | -5.24 | +2.16 | -2.37 | -4.33 | -0.17 | -17.83 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | +24.76 | -11.48 | -36.24 | +0.11 | -0.03 | -0.22 | -8.28 | -9.34 | +0.26 | -4.81 | +0.92 | -7.84 | -2.28 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@8**: node patch 0.39 ± 0.03.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.00 ± 0.00 | none | – |

**MLP0@8**: node patch 0.81 ± 0.23.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.02 ± 0.00 | none | – |
| L0H1 | 0.12 ± 0.06 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.03 ± 0.00 | none | – |
| L3H0 | 0.01 ± 0.00 | none | – |
| L3H1 | 0.38 ± 0.03 | partial | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@8: 0.39 ± 0.03
- MLP0@8: 0.81 ± 0.23
- MLP3@8: 0.99 ± 0.00
  - edge from L3H1: 0.38 ± 0.03; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - Q of L3H1@8: 0.39 ± 0.03 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.3e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9.3e-08 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C3-trained_bare_adj_into_verb_offset0_m1](paths_C3-trained_bare_adj_into_verb_offset0_m1.png)

![paths_C3-trained_bare_adj_into_verb_offset0_m1_edges](paths_C3-trained_bare_adj_into_verb_offset0_m1_edges.png)

### C3-trained, det, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `this iguana who lifts the dog which zany tiger touches watches the jaguar who waits` -> `this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar who waits` -> `this the tiger kicks which dog lifts who iguana the waits who jaguar touches`.
- Swapped word at position 8, shared verb at position 10, `<sep>` at position 16 of the original (15 of the counterfactual), M2 reading position 20 of the original (18 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 16 → 15, 17 → 16, 18 → 17, 20 → 18.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 11 (`watches`), 12 (`the`), 13 (`jaguar`), 14 (`who`), 15 (`waits`), 19 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 20 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 18)

Unpatched value of the measurement before it is normalized: -16.83 ± 3.13 in the original, +16.88 ± 3.26 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 16 (`<sep>`), 17 (head-final word), 18 (head-final word), 20 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@20 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@10 (query 20) | 0 | initial | 0.52 ± 0.11 | carries | 0.00 / 0.00 / 1.00 |
| K of L3H0@8 (query 20) | 0 | initial | 0.48 ± 0.21 | partial | 0.02 / 0.00 / 0.98 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 10) | 0.52 ± 0.11 | 0.00 ± 0.00 | 0.52 ± 0.11 | 0.05 ± 0.03 | 0.00 ± 0.00 | 0.05 ± 0.03 | 0.52 ± 0.11 |
| 3 | the swapped word (position 8) | 0.48 ± 0.21 | 0.00 ± 0.00 | 0.48 ± 0.21 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.52 ± 0.11 | carries | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 20) | 0.00 ± 0.00 | +0.05 | +0.05 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 20) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 20) | 0.00 ± 0.00 | +0.02 | -0.31 | -0.33 | +0.00 | +0.00 | +0.01 | -0.34 | – | – | – | – | – | – |
| K of L1H1@10 (query 20) | 0.00 ± 0.00 | +0.22 | +0.16 | -0.06 | +0.00 | -0.00 | -0.00 | -0.05 | – | – | – | – | – | – |
| K of L2H0@10 (query 20) | 0.00 ± 0.00 | +1.26 | +1.98 | +0.72 | +0.00 | -0.00 | -0.01 | -0.77 | +0.22 | -1.24 | +3.13 | – | – | – |
| K of L2H1@10 (query 20) | 0.00 ± 0.00 | +13.63 | +3.07 | -10.56 | +0.00 | -0.01 | -0.02 | -1.31 | -0.01 | -4.08 | -4.76 | – | – | – |
| K of L3H0@10 (query 20) | 0.52 ± 0.11 | +78.03 | +17.43 | -60.60 | -0.00 | -0.01 | -0.00 | +4.03 | +1.01 | -13.20 | -10.21 | -23.21 | -9.32 | -3.77 |
| K of L3H1@10 (query 20) | 0.00 ± 0.00 | +4.08 | -28.22 | -32.30 | -0.00 | -0.01 | -0.02 | -6.32 | +0.15 | -4.01 | -8.17 | -6.02 | -6.11 | -5.56 |
| K of L0H0@8 (query 20) | 0.00 ± 0.00 | -0.39 | +0.06 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 20) | 0.00 ± 0.00 | -0.16 | +0.09 | +0.25 | +0.25 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 20) | 0.00 ± 0.00 | -1.99 | +0.01 | +1.99 | +0.00 | +0.01 | +0.01 | +1.98 | – | – | – | – | – | – |
| K of L1H1@8 (query 20) | 0.00 ± 0.00 | -0.73 | +0.34 | +1.06 | +0.00 | -0.00 | -0.00 | +1.07 | – | – | – | – | – | – |
| K of L2H0@8 (query 20) | 0.00 ± 0.00 | -2.28 | +1.01 | +3.30 | -0.05 | +0.01 | -0.02 | +0.50 | -1.29 | +0.20 | +3.80 | – | – | – |
| K of L2H1@8 (query 20) | 0.00 ± 0.00 | +12.73 | +14.33 | +1.59 | +0.03 | -0.00 | -0.01 | +1.85 | -0.68 | +0.35 | +0.11 | – | – | – |
| K of L3H0@8 (query 20) | 0.48 ± 0.21 | +34.37 | +84.61 | +50.24 | -0.02 | +0.01 | +0.05 | +6.72 | +0.37 | +2.85 | +10.12 | +4.59 | -0.45 | +31.75 |
| K of L3H1@8 (query 20) | 0.00 ± 0.00 | +17.68 | -8.29 | -25.97 | +0.08 | +0.00 | -0.03 | -6.31 | -3.09 | +0.52 | -4.79 | -0.90 | -1.56 | -9.26 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@8 (query 20)**: node patch 0.48 ± 0.21; attention score +34.37 in the original, +84.61 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.09 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.72 ± 1.51 | +13% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.37 ± 0.17 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.85 ± 0.42 | +6% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.12 ± 0.59 | +20% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.59 ± 1.33 | +9% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.45 ± 0.31 | -1% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +31.75 ± 1.16 | +63% |

**K of L3H0@10 (query 20)**: node patch 0.52 ± 0.11; attention score +78.03 in the original, +17.43 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.03 ± 0.40 | -7% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.01 ± 0.14 | -2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -13.20 ± 1.16 | +22% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -10.21 ± 0.78 | +17% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -23.21 ± 1.36 | +38% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -9.32 ± 0.90 | +15% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.77 ± 1.05 | +6% |

**MLP3@20**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@8 (query 20): 0.48 ± 0.21
- K of L3H0@10 (query 20): 0.52 ± 0.11
- MLP3@20: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.00; it becomes 31 receivers (16 new, 15 already in the exploration), 29 below 0.2
    - K of L3H0@8 (query 20): 0.48 ± 0.21 (already in the exploration: an initial receiver)
    - K of L3H0@10 (query 20): 0.52 ± 0.11 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.1e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_det_verb_into_adj_offset0_m2](paths_C3-trained_det_verb_into_adj_offset0_m2.png)

![paths_C3-trained_det_verb_into_adj_offset0_m2_edges](paths_C3-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: +8.37 ± 0.04 in the original, -8.45 ± 0.03 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@10 | 0 | initial | 0.96 ± 0.03 | carries | – |
| Q of L3H1@10 | 0 | initial | 0.36 ± 0.01 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.49 ± 0.35 | 0.96 ± 0.03 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.01 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.71 ± 0.06 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.06 ± 0.15 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.12 ± 0.04 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.03 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.36 ± 0.01 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | -0.33 | +0.10 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | -0.13 | +0.10 | +0.24 | +0.24 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.00 ± 0.00 | -1.16 | +1.32 | +2.49 | -0.00 | +0.01 | +0.00 | +2.49 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | -1.74 | +0.15 | +1.89 | +0.01 | +0.00 | +0.01 | +1.87 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -4.31 | +9.08 | +13.39 | -0.07 | +0.04 | +0.03 | +9.92 | +2.31 | +0.47 | +1.00 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | +6.40 | +7.95 | +1.55 | +0.01 | -0.00 | -0.03 | +2.19 | -0.82 | -0.22 | +0.48 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | +1.78 | +25.32 | +23.54 | -0.14 | -0.01 | -0.03 | +9.36 | -1.11 | +0.16 | +1.14 | +0.87 | -0.16 | +14.95 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | +0.92 | +3.03 | +2.11 | +0.14 | -0.04 | -0.11 | +8.33 | -5.87 | -0.53 | -0.34 | +0.13 | -4.54 | +6.59 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@10**: node patch 0.36 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.00 ± 0.01 | none | – |

**MLP0@10**: node patch 0.96 ± 0.03.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.06 ± 0.14 | none | – |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.05 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.04 ± 0.00 | none | – |
| MLP2 | 0.06 ± 0.01 | none | – |
| L3H0 | 0.03 ± 0.00 | none | – |
| L3H1 | 0.35 ± 0.01 | partial | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@10: 0.36 ± 0.01
- MLP0@10: 0.96 ± 0.03
- MLP3@10: 0.99 ± 0.00
  - edge from L3H1: 0.35 ± 0.01; it becomes 23 receivers (16 new, 7 already in the exploration), 22 below 0.2
    - Q of L3H1@10: 0.36 ± 0.01 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C3-trained_det_verb_into_adj_offset0_m1](paths_C3-trained_det_verb_into_adj_offset0_m1.png)

![paths_C3-trained_det_verb_into_adj_offset0_m1_edges](paths_C3-trained_det_verb_into_adj_offset0_m1_edges.png)

### C3-trained, det, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar who waits` -> `this the tiger kicks which dog lifts who iguana the waits who jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who lifts the dog which zany tiger touches watches the jaguar who waits` -> `this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`.
- Swapped word at position 8, shared verb at position 10, `<sep>` at position 15 of the original (16 of the counterfactual), M2 reading position 18 of the original (20 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 15 → 16, 16 → 17, 17 → 18, 18 → 20.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 11 (`the`), 12 (`jaguar`), 13 (`who`), 14 (`waits`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 18 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 20)

Unpatched value of the measurement before it is normalized: +16.88 ± 3.26 in the original, -16.83 ± 3.13 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 15 (`<sep>`), 16 (head-final word), 17 (head-final word), 18 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@18 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| V of L3H0@8 (query 18) | 0 | initial | 0.52 ± 0.20 | carries | 0.00 / 0.02 / 0.98 |
| MLP0@8 | 1 | MLP0 → V of L3H0@8 (query 18) | 0.48 ± 0.10 | partial | 0.02 / 0.00 / 0.98 |
| K of L3H0@8 (query 18) | 0 | initial | 0.48 ± 0.11 | partial | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 3 | the shared verb (position 10) | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 3 | the swapped word (position 8) | 0.48 ± 0.11 | 0.00 ± 0.00 | 0.48 ± 0.11 | 0.52 ± 0.20 | 0.00 ± 0.00 | 0.52 ± 0.20 | 0.48 ± 0.11 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.48 ± 0.11 | partial | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 18) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 18) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 18) | 0.00 ± 0.00 | -0.31 | +0.02 | +0.33 | -0.00 | -0.00 | -0.00 | +0.34 | – | – | – | – | – | – |
| K of L1H1@10 (query 18) | 0.00 ± 0.00 | +0.20 | +0.23 | +0.04 | -0.00 | +0.00 | +0.00 | +0.03 | – | – | – | – | – | – |
| K of L2H0@10 (query 18) | 0.00 ± 0.00 | +1.95 | +1.24 | -0.71 | +0.00 | +0.00 | +0.01 | +1.05 | -0.12 | +1.31 | -2.47 | – | – | – |
| K of L2H1@10 (query 18) | 0.00 ± 0.00 | +3.08 | +13.71 | +10.63 | +0.00 | +0.01 | +0.02 | +1.14 | +0.20 | +4.19 | +5.23 | – | – | – |
| K of L3H0@10 (query 18) | 0.00 ± 0.01 | +16.68 | +76.86 | +60.18 | -0.00 | +0.00 | -0.01 | -3.71 | -0.25 | +13.58 | +12.74 | +21.05 | +7.25 | +6.92 |
| K of L3H1@10 (query 18) | 0.00 ± 0.00 | -25.03 | +4.83 | +29.86 | -0.00 | +0.00 | +0.00 | +3.59 | +0.09 | +2.35 | +5.75 | +2.75 | +5.61 | +3.32 |
| K of L0H0@8 (query 18) | 0.00 ± 0.00 | +0.06 | -0.39 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 18) | 0.00 ± 0.00 | +0.08 | -0.16 | -0.23 | -0.23 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 18) | 0.00 ± 0.00 | +0.01 | -2.01 | -2.02 | +0.00 | -0.01 | -0.01 | -2.00 | – | – | – | – | – | – |
| K of L1H1@8 (query 18) | 0.00 ± 0.00 | +0.34 | -0.74 | -1.08 | +0.00 | +0.00 | +0.01 | -1.08 | – | – | – | – | – | – |
| K of L2H0@8 (query 18) | 0.00 ± 0.00 | +1.04 | -2.37 | -3.41 | +0.05 | -0.01 | +0.02 | -0.67 | +1.11 | -0.14 | -3.97 | – | – | – |
| K of L2H1@8 (query 18) | 0.00 ± 0.00 | +14.46 | +12.87 | -1.59 | -0.02 | +0.01 | +0.02 | -1.71 | +0.43 | -0.35 | +0.07 | – | – | – |
| K of L3H0@8 (query 18) | 0.48 ± 0.11 | +83.09 | +34.91 | -48.18 | +0.04 | +0.01 | -0.02 | -3.90 | -0.86 | -2.33 | -5.15 | -3.62 | +1.06 | -25.72 |
| K of L3H1@8 (query 18) | 0.00 ± 0.00 | -7.07 | +15.98 | +23.04 | -0.10 | -0.01 | +0.03 | +5.46 | +3.09 | -0.84 | +4.04 | +0.63 | +1.66 | +8.55 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@8 (query 18)**: node patch 0.48 ± 0.11; attention score +83.09 in the original, +34.91 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.07 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.90 ± 1.61 | +8% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.86 ± 0.20 | +2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.33 ± 0.37 | +5% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -5.15 ± 0.81 | +11% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.62 ± 1.11 | +8% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.06 ± 0.23 | -2% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -25.72 ± 0.95 | +53% |

**V of L3H0@8 (query 18)**: node patch 0.52 ± 0.20.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.50 ± 0.21 | carries | 0.00 / 0.03 / 0.97 |
| L1H0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.03 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

**MLP3@18**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@8**: node patch 0.48 ± 0.10.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.50 ± 0.17 | carries | 0.02 / 0.02 / 0.97 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 17 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@8 (query 18): 0.48 ± 0.11
- V of L3H0@8 (query 18): 0.52 ± 0.20
  - edge from MLP0: 0.50 ± 0.21; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@8: 0.48 ± 0.10
      - edge from emb: 0.50 ± 0.17; a path ends here
- MLP3@18: 0.99 ± 0.00
  - edge from L3H0: 0.99 ± 0.00; it becomes 31 receivers (16 new, 15 already in the exploration), 29 below 0.2
    - K of L3H0@8 (query 18): 0.48 ± 0.11 (already in the exploration: an initial receiver)
    - V of L3H0@8 (query 18): 0.52 ± 0.20 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.2e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_det_adj_into_verb_offset0_m2](paths_C3-trained_det_adj_into_verb_offset0_m2.png)

![paths_C3-trained_det_adj_into_verb_offset0_m2_edges](paths_C3-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: -8.45 ± 0.03 in the original, +8.37 ± 0.04 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@10 | 0 | initial | 0.48 ± 0.27 | partial | – |
| Q of L3H1@10 | 0 | initial | 0.33 ± 0.02 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.08 ± 0.05 | 0.51 ± 0.28 | 0.49 ± 0.27 |
| 1 | the swapped word (position 8) | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.00 | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.04 ± 0.02 | 0.02 ± 0.01 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.47 ± 0.03 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.08 ± 0.05 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.33 ± 0.02 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | +0.10 | -0.33 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | +0.10 | -0.13 | -0.24 | -0.24 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.02 ± 0.00 | +0.91 | -1.90 | -2.81 | +0.00 | -0.01 | -0.01 | -2.80 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | -0.05 | -2.16 | -2.11 | -0.01 | -0.00 | -0.00 | -2.09 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -9.47 | -22.84 | -13.37 | +0.05 | -0.05 | -0.08 | -9.73 | -2.95 | +0.15 | -0.42 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | -0.61 | -2.51 | -1.90 | +0.01 | +0.00 | +0.02 | -1.98 | +0.04 | +0.62 | -0.57 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | -18.34 | -77.06 | -58.72 | -0.01 | -0.00 | -0.07 | -25.82 | -6.65 | +2.70 | -2.30 | -5.08 | +0.16 | -20.47 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | +23.42 | -13.34 | -36.76 | +0.12 | -0.04 | -0.17 | -7.97 | -10.88 | +0.27 | -4.56 | +0.88 | -7.63 | -3.45 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@10**: node patch 0.33 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | -0.01 ± 0.00 | none | – |

**MLP0@10**: node patch 0.48 ± 0.27.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.01 ± 0.00 | none | – |
| L0H1 | 0.08 ± 0.05 | none | – |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.03 ± 0.00 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.32 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@10: 0.33 ± 0.02
- MLP0@10: 0.48 ± 0.27
- MLP3@10: 0.99 ± 0.00
  - edge from L3H1: 0.32 ± 0.02; it becomes 23 receivers (16 new, 7 already in the exploration), 22 below 0.2
    - Q of L3H1@10: 0.33 ± 0.02 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9.5e-08 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C3-trained_det_adj_into_verb_offset0_m1](paths_C3-trained_det_adj_into_verb_offset0_m1.png)

![paths_C3-trained_det_adj_into_verb_offset0_m1_edges](paths_C3-trained_det_adj_into_verb_offset0_m1_edges.png)

## Other offsets against offset 0

Node and joint patches only. One row per patch of an initial receiver or joint set whose mean reaches 0.2 at some offset of the grid; a dash where the grid is not reported or was not run at that offset.

| Grid | Exploration | Patch | Offset 0 | Offset 50 | Offset 99 |
|---|---|---|---|---|---|
| C1 bare verb_into_adj | P-M2 | MLP3@9 | 0.99 | 0.99 | 0.99 |
| C1 bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.08 | 0.23 | 0.05 |
| C1 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.50 | 0.73 | 0.31 |
| C1 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1 bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | MLP0@5 | 0.27 | 0.53 | 0.59 |
| C1 bare verb_into_adj | P-M1 | MLP3@5 | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.30 | 0.58 | 0.64 |
| C1 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.30 | 0.39 | 0.37 |
| C1 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.40 | 0.39 | 0.39 |
| C1 bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M2 | K of L3H0@3 (query 8) | 1.00 | 0.99 | 1.00 |
| C1 bare adj_into_verb | P-M2 | K of L3H0@5 (query 8) | 0.82 | 0.63 | 0.81 |
| C1 bare adj_into_verb | P-M2 | V of L3H0@3 (query 8) | 0.51 | 0.52 | 0.51 |
| C1 bare adj_into_verb | P-M2 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C1 bare adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.82 | 0.63 | 0.81 |
| C1 bare adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.85 | 0.67 | 0.84 |
| C1 bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 1.00 | 0.99 | 1.00 |
| C1 bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.51 | 0.52 | 0.51 |
| C1 bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 1.00 | 0.99 | 1.00 |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.85 | 0.66 | 0.83 |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.99 | 0.98 | 0.99 |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1 bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M1 | Q of L3H1@5 | 0.27 | 0.27 | 0.27 |
| C1 bare adj_into_verb | P-M1 | MLP3@5 | 0.99 | 0.99 | 0.99 |
| C1 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C1 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.27 | 0.27 | 0.26 |
| C1 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.27 | 0.27 | 0.27 |
| C1 bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M2 | MLP3@11 | 0.99 | 0.99 | 0.99 |
| C1 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.18 | 0.25 | 0.30 |
| C1 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1 det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | MLP0@6 | 0.81 | 0.23 | 0.77 |
| C1 det verb_into_adj | P-M1 | MLP1@6 | 0.24 | 0.20 | 0.24 |
| C1 det verb_into_adj | P-M1 | MLP2@6 | 0.21 | 0.20 | 0.20 |
| C1 det verb_into_adj | P-M1 | MLP3@6 | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.84 | 0.25 | 0.81 |
| C1 det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.52 | 0.36 | 0.55 |
| C1 det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.40 | 0.41 | 0.40 |
| C1 det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M2 | K of L3H0@4 (query 11) | 0.85 | 0.85 | 0.64 |
| C1 det adj_into_verb | P-M2 | K of L3H0@6 (query 11) | 0.86 | 0.84 | 0.81 |
| C1 det adj_into_verb | P-M2 | V of L3H0@4 (query 11) | 0.51 | 0.51 | 0.51 |
| C1 det adj_into_verb | P-M2 | MLP3@11 | 0.99 | 0.99 | 0.99 |
| C1 det adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.86 | 0.84 | 0.81 |
| C1 det adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.91 | 0.88 | 0.87 |
| C1 det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.85 | 0.85 | 0.64 |
| C1 det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.51 | 0.51 | 0.51 |
| C1 det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.85 | 0.85 | 0.64 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.91 | 0.89 | 0.88 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.96 | 0.96 | 0.96 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1 det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | Q of L3H1@6 | 0.23 | 0.26 | 0.25 |
| C1 det adj_into_verb | P-M1 | MLP3@6 | 0.99 | 0.99 | 0.99 |
| C1 det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C1 det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.23 | 0.24 | 0.23 |
| C1 det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.23 | 0.26 | 0.25 |
| C1 det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M2 | K of L3H0@7 (query 13) | 0.51 | 0.40 | 0.30 |
| C2 bare verb_into_adj | P-M2 | MLP3@13 | 0.99 | 0.99 | 0.99 |
| C2 bare verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.51 | 0.40 | 0.30 |
| C2 bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.51 | 0.42 | 0.35 |
| C2 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.51 | 0.45 | 0.42 |
| C2 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C2 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.43 | 0.42 | 0.42 |
| C2 bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M2 | K of L3H0@3 (query 12) | 0.48 | 0.58 | 0.48 |
| C2 bare adj_into_verb | P-M2 | K of L3H0@7 (query 12) | 0.71 | 0.78 | 0.72 |
| C2 bare adj_into_verb | P-M2 | V of L3H0@3 (query 12) | 0.51 | 0.51 | 0.51 |
| C2 bare adj_into_verb | P-M2 | MLP3@12 | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.71 | 0.78 | 0.72 |
| C2 bare adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.85 | 0.90 | 0.85 |
| C2 bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.48 | 0.58 | 0.48 |
| C2 bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.51 | 0.51 | 0.51 |
| C2 bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.48 | 0.58 | 0.48 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.87 | 0.92 | 0.87 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.48 | 0.59 | 0.50 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | V of L0H1@3 (query 7) | 0.10 | 0.67 | 0.39 |
| C2 bare adj_into_verb | P-M1 | Q of L3H1@7 | 0.18 | 0.32 | 0.30 |
| C2 bare adj_into_verb | P-M1 | MLP0@7 | 0.89 | 0.93 | 0.92 |
| C2 bare adj_into_verb | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.88 | 0.93 | 0.92 |
| C2 bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.89 | 0.93 | 0.92 |
| C2 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.96 | 0.94 | 0.95 |
| C2 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.40 | 0.68 | 0.64 |
| C2 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.10 | 0.67 | 0.40 |
| C2 bare adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.31 | 0.37 | 0.36 |
| C2 bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M2 | K of L3H0@8 (query 15) | 0.49 | 0.42 | 0.50 |
| C2 det verb_into_adj | P-M2 | MLP3@15 | 0.99 | 0.99 | 0.99 |
| C2 det verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.49 | 0.42 | 0.50 |
| C2 det verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.50 | 0.44 | 0.51 |
| C2 det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.26 | 0.25 | 0.25 |
| C2 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.51 | 0.48 | 0.51 |
| C2 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.26 | 0.26 | 0.25 |
| C2 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C2 det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C2 det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.42 | 0.42 | 0.42 |
| C2 det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M2 | K of L3H0@4 (query 15) | 0.48 | 0.48 | 0.48 |
| C2 det adj_into_verb | P-M2 | K of L3H0@8 (query 15) | 0.48 | 0.44 | 0.48 |
| C2 det adj_into_verb | P-M2 | V of L3H0@4 (query 15) | 0.52 | 0.52 | 0.52 |
| C2 det adj_into_verb | P-M2 | MLP3@15 | 0.99 | 0.99 | 0.99 |
| C2 det adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.48 | 0.44 | 0.48 |
| C2 det adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.56 | 0.50 | 0.56 |
| C2 det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.48 | 0.48 | 0.48 |
| C2 det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.52 | 0.52 | 0.52 |
| C2 det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.48 | 0.48 | 0.48 |
| C2 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.59 | 0.54 | 0.60 |
| C2 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.48 | 0.48 | 0.48 |
| C2 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M1 | V of L0H1@4 (query 8) | 0.20 | 0.26 | 0.09 |
| C2 det adj_into_verb | P-M1 | Q of L3H1@8 | 0.28 | 0.33 | 0.27 |
| C2 det adj_into_verb | P-M1 | MLP0@8 | 0.89 | 0.90 | 0.84 |
| C2 det adj_into_verb | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C2 det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.90 | 0.90 | 0.83 |
| C2 det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.90 | 0.90 | 0.85 |
| C2 det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.95 | 0.95 | 0.95 |
| C2 det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.60 | 0.63 | 0.54 |
| C2 det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.19 | 0.26 | 0.09 |
| C2 det adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.32 | 0.34 | 0.30 |
| C2 det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M2 | K of L3H0@6 (query 12) | 0.47 | 0.48 | 0.49 |
| C3 bare verb_into_adj | P-M2 | K of L3H0@8 (query 12) | 0.54 | 0.53 | 0.54 |
| C3 bare verb_into_adj | P-M2 | MLP3@12 | 0.99 | 0.99 | 0.99 |
| C3 bare verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.54 | 0.53 | 0.54 |
| C3 bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.54 | 0.53 | 0.54 |
| C3 bare verb_into_adj | P-M2 | L3: K of both heads at the swapped word | 0.47 | 0.48 | 0.49 |
| C3 bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.98 | 0.99 | 1.00 |
| C3 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.54 | 0.53 | 0.54 |
| C3 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.97 | 0.99 | 1.00 |
| C3 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | Q of L3H1@8 | 0.35 | 0.35 | 0.35 |
| C3 bare verb_into_adj | P-M1 | MLP0@8 | 0.92 | 0.90 | 0.96 |
| C3 bare verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3 bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.19 | 0.21 | 0.56 |
| C3 bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.93 | 0.91 | 0.96 |
| C3 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.68 | 0.63 | 0.74 |
| C3 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.35 | 0.35 | 0.35 |
| C3 bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M2 | K of L3H0@6 (query 11) | 0.46 | 0.46 | 0.45 |
| C3 bare adj_into_verb | P-M2 | V of L3H0@6 (query 11) | 0.52 | 0.51 | 0.51 |
| C3 bare adj_into_verb | P-M2 | MLP3@11 | 0.99 | 0.99 | 0.99 |
| C3 bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.46 | 0.46 | 0.45 |
| C3 bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.52 | 0.51 | 0.51 |
| C3 bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.46 | 0.46 | 0.45 |
| C3 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.46 | 0.46 | 0.46 |
| C3 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M1 | Q of L3H1@8 | 0.39 | 0.38 | 0.36 |
| C3 bare adj_into_verb | P-M1 | MLP0@8 | 0.81 | 0.69 | 0.54 |
| C3 bare adj_into_verb | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3 bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.78 | 0.74 | 0.61 |
| C3 bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.82 | 0.71 | 0.57 |
| C3 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 0.99 | 1.00 |
| C3 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.58 | 0.55 | 0.53 |
| C3 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.39 | 0.38 | 0.36 |
| C3 bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M2 | K of L3H0@8 (query 16) | 0.48 | 0.48 | 0.48 |
| C3 det verb_into_adj | P-M2 | K of L3H0@10 (query 16) | 0.52 | 0.52 | 0.52 |
| C3 det verb_into_adj | P-M2 | MLP3@16 | 0.99 | 0.99 | 0.99 |
| C3 det verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.52 | 0.52 | 0.52 |
| C3 det verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.52 | 0.52 | 0.52 |
| C3 det verb_into_adj | P-M2 | L3: K of both heads at the swapped word | 0.48 | 0.48 | 0.48 |
| C3 det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 1.00 | 1.00 | 0.99 |
| C3 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.52 | 0.52 | 0.52 |
| C3 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 0.99 |
| C3 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | Q of L3H1@10 | 0.36 | 0.36 | 0.35 |
| C3 det verb_into_adj | P-M1 | MLP0@10 | 0.96 | 0.98 | 0.96 |
| C3 det verb_into_adj | P-M1 | MLP1@10 | 0.17 | 0.36 | 0.14 |
| C3 det verb_into_adj | P-M1 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C3 det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.49 | 0.78 | 0.47 |
| C3 det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.96 | 0.98 | 0.97 |
| C3 det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.71 | 0.74 | 0.71 |
| C3 det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.06 | 0.35 | 0.09 |
| C3 det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.36 | 0.36 | 0.35 |
| C3 det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M2 | K of L3H0@8 (query 16) | 0.48 | 0.47 | 0.47 |
| C3 det adj_into_verb | P-M2 | V of L3H0@8 (query 16) | 0.52 | 0.52 | 0.52 |
| C3 det adj_into_verb | P-M2 | MLP3@16 | 0.99 | 0.99 | 0.99 |
| C3 det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.48 | 0.47 | 0.47 |
| C3 det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.52 | 0.52 | 0.52 |
| C3 det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.48 | 0.47 | 0.47 |
| C3 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.48 | 0.47 | 0.47 |
| C3 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M1 | Q of L3H1@10 | 0.33 | 0.33 | 0.35 |
| C3 det adj_into_verb | P-M1 | MLP0@10 | 0.48 | 0.38 | 0.65 |
| C3 det adj_into_verb | P-M1 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C3 det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.51 | 0.37 | 0.65 |
| C3 det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.49 | 0.39 | 0.67 |
| C3 det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C3 det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.47 | 0.46 | 0.50 |
| C3 det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.33 | 0.33 | 0.35 |
| C3 det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 bare verb_into_adj | P-M2 | K of L3H0@5 (query 12) | 0.49 | 0.48 | 0.47 |
| C4 bare verb_into_adj | P-M2 | K of L3H0@7 (query 12) | 0.51 | 0.51 | 0.51 |
| C4 bare verb_into_adj | P-M2 | MLP3@12 | 0.99 | 0.99 | 0.99 |
| C4 bare verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.51 | 0.51 | 0.51 |
| C4 bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.51 | 0.51 | 0.51 |
| C4 bare verb_into_adj | P-M2 | L3: K of both heads at the swapped word | 0.49 | 0.48 | 0.47 |
| C4 bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 1.00 | 0.99 | 0.97 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.51 | 0.51 | 0.49 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.99 | 0.98 | 0.96 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C4 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 bare adj_into_verb | P-M2 | K of L3H0@5 (query 10) | 0.50 | 0.49 | 0.49 |
| C4 bare adj_into_verb | P-M2 | V of L3H0@5 (query 10) | 0.51 | 0.51 | 0.51 |
| C4 bare adj_into_verb | P-M2 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C4 bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.50 | 0.49 | 0.49 |
| C4 bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.51 | 0.51 | 0.51 |
| C4 bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.50 | 0.49 | 0.49 |
| C4 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.54 | 0.68 | 0.68 |
| C4 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C4 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 det verb_into_adj | P-M2 | K of L3H0@7 (query 16) | 0.46 | 0.49 | 0.48 |
| C4 det verb_into_adj | P-M2 | K of L3H0@9 (query 16) | 0.52 | 0.51 | 0.52 |
| C4 det verb_into_adj | P-M2 | MLP3@16 | 0.99 | 0.99 | 0.99 |
| C4 det verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.52 | 0.51 | 0.52 |
| C4 det verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.52 | 0.51 | 0.52 |
| C4 det verb_into_adj | P-M2 | L3: K of both heads at the swapped word | 0.46 | 0.49 | 0.48 |
| C4 det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.96 | 0.99 | 0.99 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.48 | 0.52 | 0.47 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.96 | 0.99 | 0.98 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C4 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 det adj_into_verb | P-M2 | K of L3H0@7 (query 14) | 0.50 | 0.50 | 0.49 |
| C4 det adj_into_verb | P-M2 | V of L3H0@7 (query 14) | 0.51 | 0.51 | 0.51 |
| C4 det adj_into_verb | P-M2 | MLP3@14 | 0.99 | 0.99 | 0.99 |
| C4 det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.50 | 0.50 | 0.49 |
| C4 det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.51 | 0.51 | 0.51 |
| C4 det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.50 | 0.50 | 0.49 |
| C4 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.59 | 0.52 | 0.63 |
| C4 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C4 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 bare verb_into_adj | P-M2 | K of L3H0@7 (query 14) | 0.36 | 0.40 | 0.43 |
| C5 bare verb_into_adj | P-M2 | K of L3H0@9 (query 14) | 0.50 | 0.50 | 0.50 |
| C5 bare verb_into_adj | P-M2 | MLP3@14 | 0.99 | 0.99 | 0.99 |
| C5 bare verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.50 | 0.50 | 0.50 |
| C5 bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.50 | 0.50 | 0.50 |
| C5 bare verb_into_adj | P-M2 | L3: K of both heads at the swapped word | 0.36 | 0.40 | 0.43 |
| C5 bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.82 | 0.88 | 0.92 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.50 | 0.50 | 0.50 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.68 | 0.71 | 0.81 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.01 | 1.01 | 1.00 |
| C5 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.01 | 1.01 | 1.00 |
| C5 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 bare adj_into_verb | P-M2 | K of L3H0@7 (query 12) | 0.50 | 0.50 | 0.50 |
| C5 bare adj_into_verb | P-M2 | V of L3H0@7 (query 12) | 0.52 | 0.51 | 0.52 |
| C5 bare adj_into_verb | P-M2 | MLP3@12 | 0.99 | 0.99 | 0.99 |
| C5 bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.50 | 0.50 | 0.50 |
| C5 bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.52 | 0.51 | 0.52 |
| C5 bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.50 | 0.50 | 0.50 |
| C5 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.50 | 0.50 | 0.53 |
| C5 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 0.99 | 1.00 |
| C5 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C5 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 det verb_into_adj | P-M2 | K of L3H0@10 (query 20) | 0.22 | 0.11 | 0.16 |
| C5 det verb_into_adj | P-M2 | K of L3H0@12 (query 20) | 0.51 | 0.50 | 0.51 |
| C5 det verb_into_adj | P-M2 | MLP3@20 | 0.99 | 0.99 | 0.99 |
| C5 det verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.51 | 0.50 | 0.51 |
| C5 det verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.51 | 0.50 | 0.51 |
| C5 det verb_into_adj | P-M2 | L3: K of both heads at the swapped word | 0.22 | 0.11 | 0.16 |
| C5 det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.55 | 0.32 | 0.43 |
| C5 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.51 | 0.50 | 0.51 |
| C5 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.43 | 0.22 | 0.34 |
| C5 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 0.99 | 0.99 |
| C5 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C5 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 det adj_into_verb | P-M2 | K of L3H0@10 (query 18) | 0.49 | 0.50 | 0.49 |
| C5 det adj_into_verb | P-M2 | K of L3H0@12 (query 18) | 0.32 | 0.53 | 0.39 |
| C5 det adj_into_verb | P-M2 | V of L3H0@10 (query 18) | 0.51 | 0.52 | 0.51 |
| C5 det adj_into_verb | P-M2 | MLP3@18 | 0.99 | 0.99 | 0.99 |
| C5 det adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.32 | 0.53 | 0.39 |
| C5 det adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.35 | 0.56 | 0.42 |
| C5 det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.49 | 0.50 | 0.49 |
| C5 det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.51 | 0.52 | 0.51 |
| C5 det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.49 | 0.50 | 0.49 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.46 | 0.68 | 0.54 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.49 | 0.50 | 0.49 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C5 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C5 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M2 | MLP3@15 | 0.99 | 0.99 | 0.99 |
| C1-trained bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.06 | 0.22 | 0.13 |
| C1-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | MLP0@5 | 0.27 | 0.53 | 0.60 |
| C1-trained bare verb_into_adj | P-M1 | MLP3@5 | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.30 | 0.58 | 0.65 |
| C1-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.30 | 0.39 | 0.38 |
| C1-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.40 | 0.39 | 0.39 |
| C1-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M2 | K of L3H0@3 (query 13) | 0.54 | 0.49 | 0.52 |
| C1-trained bare adj_into_verb | P-M2 | K of L3H0@5 (query 13) | 0.98 | 0.97 | 0.98 |
| C1-trained bare adj_into_verb | P-M2 | V of L3H0@3 (query 13) | 0.51 | 0.51 | 0.51 |
| C1-trained bare adj_into_verb | P-M2 | MLP3@13 | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.98 | 0.97 | 0.98 |
| C1-trained bare adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.98 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.54 | 0.49 | 0.52 |
| C1-trained bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.51 | 0.51 | 0.51 |
| C1-trained bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.54 | 0.49 | 0.52 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.98 | 0.98 | 0.98 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.91 | 0.60 | 0.83 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | Q of L3H1@5 | 0.27 | 0.27 | 0.26 |
| C1-trained bare adj_into_verb | P-M1 | MLP3@5 | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.27 | 0.27 | 0.26 |
| C1-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.27 | 0.27 | 0.27 |
| C1-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M2 | K of L3H0@6 (query 19) | 0.47 | 0.43 | 0.49 |
| C1-trained det verb_into_adj | P-M2 | MLP3@19 | 0.99 | 0.99 | 0.99 |
| C1-trained det verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.47 | 0.43 | 0.49 |
| C1-trained det verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.48 | 0.45 | 0.50 |
| C1-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.31 | 0.22 | 0.31 |
| C1-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | MLP0@6 | 0.81 | 0.23 | 0.77 |
| C1-trained det verb_into_adj | P-M1 | MLP1@6 | 0.24 | 0.20 | 0.24 |
| C1-trained det verb_into_adj | P-M1 | MLP2@6 | 0.21 | 0.20 | 0.20 |
| C1-trained det verb_into_adj | P-M1 | MLP3@6 | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.84 | 0.25 | 0.81 |
| C1-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.52 | 0.36 | 0.55 |
| C1-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.40 | 0.41 | 0.40 |
| C1-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M2 | K of L3H0@4 (query 17) | 0.49 | 0.50 | 0.49 |
| C1-trained det adj_into_verb | P-M2 | K of L3H0@6 (query 17) | 0.94 | 0.95 | 0.92 |
| C1-trained det adj_into_verb | P-M2 | V of L3H0@4 (query 17) | 0.51 | 0.51 | 0.51 |
| C1-trained det adj_into_verb | P-M2 | MLP3@17 | 0.99 | 0.99 | 0.99 |
| C1-trained det adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.94 | 0.95 | 0.92 |
| C1-trained det adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.98 | 0.98 | 0.97 |
| C1-trained det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.49 | 0.50 | 0.49 |
| C1-trained det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.51 | 0.51 | 0.51 |
| C1-trained det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.49 | 0.50 | 0.49 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.98 | 0.98 | 0.97 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.77 | 0.75 | 0.66 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | Q of L3H1@6 | 0.23 | 0.26 | 0.25 |
| C1-trained det adj_into_verb | P-M1 | MLP3@6 | 0.99 | 0.99 | 0.99 |
| C1-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C1-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.23 | 0.24 | 0.23 |
| C1-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.23 | 0.26 | 0.25 |
| C1-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M2 | K of L3H0@7 (query 16) | 0.52 | 0.46 | 0.42 |
| C2-trained bare verb_into_adj | P-M2 | MLP3@16 | 0.99 | 0.99 | 0.99 |
| C2-trained bare verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.52 | 0.46 | 0.42 |
| C2-trained bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.52 | 0.47 | 0.43 |
| C2-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.52 | 0.49 | 0.49 |
| C2-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C2-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.43 | 0.42 | 0.42 |
| C2-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M2 | K of L3H0@3 (query 14) | 0.48 | 0.49 | 0.48 |
| C2-trained bare adj_into_verb | P-M2 | K of L3H0@7 (query 14) | 0.68 | 0.80 | 0.73 |
| C2-trained bare adj_into_verb | P-M2 | V of L3H0@3 (query 14) | 0.51 | 0.51 | 0.51 |
| C2-trained bare adj_into_verb | P-M2 | MLP3@14 | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.68 | 0.80 | 0.73 |
| C2-trained bare adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.85 | 0.93 | 0.85 |
| C2-trained bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.48 | 0.49 | 0.48 |
| C2-trained bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.51 | 0.51 | 0.51 |
| C2-trained bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.48 | 0.49 | 0.48 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.87 | 0.95 | 0.87 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.47 | 0.49 | 0.48 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | V of L0H1@3 (query 7) | 0.10 | 0.67 | 0.38 |
| C2-trained bare adj_into_verb | P-M1 | Q of L3H1@7 | 0.18 | 0.32 | 0.30 |
| C2-trained bare adj_into_verb | P-M1 | MLP0@7 | 0.89 | 0.93 | 0.92 |
| C2-trained bare adj_into_verb | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.88 | 0.93 | 0.92 |
| C2-trained bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.89 | 0.93 | 0.92 |
| C2-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.96 | 0.94 | 0.95 |
| C2-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.40 | 0.68 | 0.64 |
| C2-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.10 | 0.67 | 0.40 |
| C2-trained bare adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.31 | 0.37 | 0.36 |
| C2-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M2 | K of L3H0@8 (query 19) | 0.51 | 0.49 | 0.52 |
| C2-trained det verb_into_adj | P-M2 | MLP3@19 | 0.99 | 0.99 | 0.99 |
| C2-trained det verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.51 | 0.49 | 0.52 |
| C2-trained det verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.51 | 0.49 | 0.52 |
| C2-trained det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.21 | 0.21 | 0.16 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.51 | 0.51 | 0.51 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.22 | 0.21 | 0.14 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C2-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C2-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.42 | 0.42 | 0.42 |
| C2-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M2 | K of L3H0@4 (query 17) | 0.48 | 0.48 | 0.48 |
| C2-trained det adj_into_verb | P-M2 | K of L3H0@8 (query 17) | 0.51 | 0.55 | 0.53 |
| C2-trained det adj_into_verb | P-M2 | V of L3H0@4 (query 17) | 0.52 | 0.51 | 0.52 |
| C2-trained det adj_into_verb | P-M2 | MLP3@17 | 0.99 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.51 | 0.55 | 0.53 |
| C2-trained det adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.59 | 0.62 | 0.61 |
| C2-trained det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.48 | 0.48 | 0.48 |
| C2-trained det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.52 | 0.51 | 0.52 |
| C2-trained det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.48 | 0.48 | 0.48 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.63 | 0.66 | 0.65 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.48 | 0.48 | 0.47 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 0.99 |
| C2-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M1 | V of L0H1@4 (query 8) | 0.20 | 0.26 | 0.09 |
| C2-trained det adj_into_verb | P-M1 | Q of L3H1@8 | 0.28 | 0.33 | 0.27 |
| C2-trained det adj_into_verb | P-M1 | MLP0@8 | 0.89 | 0.90 | 0.84 |
| C2-trained det adj_into_verb | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.90 | 0.90 | 0.83 |
| C2-trained det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.90 | 0.90 | 0.85 |
| C2-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.95 | 0.95 | 0.95 |
| C2-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.60 | 0.63 | 0.54 |
| C2-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.19 | 0.26 | 0.09 |
| C2-trained det adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.32 | 0.34 | 0.30 |
| C2-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M2 | K of L3H0@6 (query 15) | 0.47 | 0.48 | 0.48 |
| C3-trained bare verb_into_adj | P-M2 | K of L3H0@8 (query 15) | 0.54 | 0.53 | 0.54 |
| C3-trained bare verb_into_adj | P-M2 | MLP3@15 | 0.99 | 0.99 | 0.99 |
| C3-trained bare verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.54 | 0.53 | 0.54 |
| C3-trained bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.54 | 0.53 | 0.54 |
| C3-trained bare verb_into_adj | P-M2 | L3: K of both heads at the swapped word | 0.47 | 0.48 | 0.48 |
| C3-trained bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.98 | 0.99 | 1.00 |
| C3-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.54 | 0.53 | 0.54 |
| C3-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.97 | 0.99 | 1.00 |
| C3-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | Q of L3H1@8 | 0.35 | 0.35 | 0.35 |
| C3-trained bare verb_into_adj | P-M1 | MLP0@8 | 0.92 | 0.90 | 0.96 |
| C3-trained bare verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3-trained bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.19 | 0.21 | 0.56 |
| C3-trained bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.93 | 0.91 | 0.96 |
| C3-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.68 | 0.63 | 0.74 |
| C3-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.35 | 0.35 | 0.35 |
| C3-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M2 | K of L3H0@6 (query 13) | 0.46 | 0.46 | 0.46 |
| C3-trained bare adj_into_verb | P-M2 | V of L3H0@6 (query 13) | 0.52 | 0.52 | 0.52 |
| C3-trained bare adj_into_verb | P-M2 | MLP3@13 | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.46 | 0.46 | 0.46 |
| C3-trained bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.52 | 0.52 | 0.52 |
| C3-trained bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.46 | 0.46 | 0.46 |
| C3-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.46 | 0.46 | 0.46 |
| C3-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | Q of L3H1@8 | 0.39 | 0.38 | 0.36 |
| C3-trained bare adj_into_verb | P-M1 | MLP0@8 | 0.81 | 0.69 | 0.53 |
| C3-trained bare adj_into_verb | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.78 | 0.74 | 0.59 |
| C3-trained bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.82 | 0.71 | 0.56 |
| C3-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 0.99 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.58 | 0.55 | 0.53 |
| C3-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.39 | 0.38 | 0.36 |
| C3-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M2 | K of L3H0@8 (query 20) | 0.48 | 0.48 | 0.48 |
| C3-trained det verb_into_adj | P-M2 | K of L3H0@10 (query 20) | 0.52 | 0.52 | 0.52 |
| C3-trained det verb_into_adj | P-M2 | MLP3@20 | 0.99 | 0.99 | 0.99 |
| C3-trained det verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.52 | 0.52 | 0.52 |
| C3-trained det verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.52 | 0.52 | 0.52 |
| C3-trained det verb_into_adj | P-M2 | L3: K of both heads at the swapped word | 0.48 | 0.48 | 0.48 |
| C3-trained det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 1.00 | 1.00 | 0.99 |
| C3-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.52 | 0.52 | 0.52 |
| C3-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 0.99 |
| C3-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | Q of L3H1@10 | 0.36 | 0.36 | 0.35 |
| C3-trained det verb_into_adj | P-M1 | MLP0@10 | 0.96 | 0.98 | 0.96 |
| C3-trained det verb_into_adj | P-M1 | MLP1@10 | 0.17 | 0.36 | 0.14 |
| C3-trained det verb_into_adj | P-M1 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C3-trained det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.49 | 0.78 | 0.47 |
| C3-trained det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.96 | 0.98 | 0.97 |
| C3-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.71 | 0.74 | 0.71 |
| C3-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.06 | 0.35 | 0.09 |
| C3-trained det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.36 | 0.36 | 0.35 |
| C3-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M2 | K of L3H0@8 (query 18) | 0.48 | 0.47 | 0.47 |
| C3-trained det adj_into_verb | P-M2 | V of L3H0@8 (query 18) | 0.52 | 0.52 | 0.52 |
| C3-trained det adj_into_verb | P-M2 | MLP3@18 | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.48 | 0.47 | 0.47 |
| C3-trained det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.52 | 0.52 | 0.52 |
| C3-trained det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.48 | 0.47 | 0.47 |
| C3-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.48 | 0.47 | 0.47 |
| C3-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | Q of L3H1@10 | 0.33 | 0.33 | 0.35 |
| C3-trained det adj_into_verb | P-M1 | MLP0@10 | 0.48 | 0.38 | 0.65 |
| C3-trained det adj_into_verb | P-M1 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.51 | 0.37 | 0.65 |
| C3-trained det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.49 | 0.39 | 0.67 |
| C3-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.47 | 0.46 | 0.50 |
| C3-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.33 | 0.33 | 0.35 |
| C3-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |

## Construction checks

All reported grids pass within 0.001.

| Grid | P-M2: own input (0) | P-M2: layer 0 K, V at the shared verb (0) | P-M1: own input (0) | P-M1: layer 0 K, V at the shared verb (0) | P-M1: everything together (1) |
|---|---|---|---|---|---|
| C1_bare_verb_into_adj_offset0 | 1.9e-07 | 1.9e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C1_bare_verb_into_adj_offset50 | 2.5e-07 | 2.5e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1_bare_verb_into_adj_offset99 | 2.3e-07 | 1.8e-07 | 9.5e-08 | 1.1e-07 | 1.0000 to 1.0000 |
| C1_bare_adj_into_verb_offset0 | 1.9e-07 | 1.9e-07 | 9.7e-08 | 9.7e-08 | 1.0000 to 1.0000 |
| C1_bare_adj_into_verb_offset50 | 2.7e-07 | 2.7e-07 | 1.1e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C1_bare_adj_into_verb_offset99 | 1.9e-07 | 1.8e-07 | 9.3e-08 | 9.3e-08 | 1.0000 to 1.0000 |
| C1_det_verb_into_adj_offset0 | 3.1e-07 | 2.8e-07 | 7.9e-08 | 7.8e-08 | 1.0000 to 1.0000 |
| C1_det_verb_into_adj_offset50 | 3.7e-07 | 3.4e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C1_det_verb_into_adj_offset99 | 2.3e-07 | 2.2e-07 | 8.8e-08 | 8.8e-08 | 1.0000 to 1.0000 |
| C1_det_adj_into_verb_offset0 | 3.3e-07 | 3.3e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C1_det_adj_into_verb_offset50 | 2e-07 | 2.2e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C1_det_adj_into_verb_offset99 | 2.9e-07 | 2.9e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C2_bare_verb_into_adj_offset0 | 2.3e-07 | 2.3e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C2_bare_verb_into_adj_offset50 | 3.4e-07 | 3.4e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2_bare_verb_into_adj_offset99 | 3.4e-07 | 3.1e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2_bare_adj_into_verb_offset0 | 2.9e-07 | 2.9e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2_bare_adj_into_verb_offset50 | 2.5e-07 | 2.5e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C2_bare_adj_into_verb_offset99 | 2.3e-07 | 2.4e-07 | 1.3e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2_det_verb_into_adj_offset0 | 1.5e-07 | 1.5e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2_det_verb_into_adj_offset50 | 1.7e-07 | 1.9e-07 | 9.8e-08 | 9.6e-08 | 1.0000 to 1.0000 |
| C2_det_verb_into_adj_offset99 | 1.4e-07 | 1.7e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C2_det_adj_into_verb_offset0 | 2e-07 | 2.6e-07 | 1.1e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2_det_adj_into_verb_offset50 | 1.1e-07 | 2.8e-07 | 8.3e-08 | 8.6e-08 | 1.0000 to 1.0000 |
| C2_det_adj_into_verb_offset99 | 1.3e-07 | 2.2e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C3_bare_verb_into_adj_offset0 | 2.8e-07 | 2.8e-07 | 8.9e-08 | 8.4e-08 | 1.0000 to 1.0000 |
| C3_bare_verb_into_adj_offset50 | 3e-07 | 3.6e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3_bare_verb_into_adj_offset99 | 2.4e-07 | 2.4e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C3_bare_adj_into_verb_offset0 | 3.7e-07 | 3.6e-07 | 9.3e-08 | 9.3e-08 | 1.0000 to 1.0000 |
| C3_bare_adj_into_verb_offset50 | 2.9e-07 | 2.7e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3_bare_adj_into_verb_offset99 | 2.2e-07 | 2.3e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3_det_verb_into_adj_offset0 | 2.7e-07 | 6.7e-08 | 1.1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C3_det_verb_into_adj_offset50 | 1.5e-07 | 1.7e-07 | 8.1e-08 | 8e-08 | 1.0000 to 1.0000 |
| C3_det_verb_into_adj_offset99 | 1.6e-07 | 1.9e-07 | 8.9e-08 | 8.9e-08 | 1.0000 to 1.0000 |
| C3_det_adj_into_verb_offset0 | 1.9e-07 | 1.2e-07 | 1e-07 | 9.5e-08 | 1.0000 to 1.0000 |
| C3_det_adj_into_verb_offset50 | 1.7e-07 | 1.4e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C3_det_adj_into_verb_offset99 | 2e-07 | 1.3e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C4_bare_verb_into_adj_offset0 | 4.3e-07 | 3.5e-07 | – | – | – |
| C4_bare_verb_into_adj_offset50 | 3.1e-07 | 3.1e-07 | – | – | – |
| C4_bare_verb_into_adj_offset99 | 2.8e-07 | 2.8e-07 | – | – | – |
| C4_bare_adj_into_verb_offset0 | 2.3e-07 | 2.4e-07 | – | – | – |
| C4_bare_adj_into_verb_offset50 | 2.8e-07 | 2.8e-07 | – | – | – |
| C4_bare_adj_into_verb_offset99 | 2.8e-07 | 2.8e-07 | – | – | – |
| C4_det_verb_into_adj_offset0 | 1.4e-07 | 2.4e-07 | – | – | – |
| C4_det_verb_into_adj_offset50 | 2.9e-07 | 2.5e-07 | – | – | – |
| C4_det_verb_into_adj_offset99 | 1.3e-07 | 1e-07 | – | – | – |
| C4_det_adj_into_verb_offset0 | 1.8e-07 | 8.9e-08 | – | – | – |
| C4_det_adj_into_verb_offset50 | 1.7e-07 | 2.6e-07 | – | – | – |
| C4_det_adj_into_verb_offset99 | 1.4e-07 | 2.2e-07 | – | – | – |
| C5_bare_verb_into_adj_offset0 | 2.4e-07 | 1.9e-07 | – | – | – |
| C5_bare_verb_into_adj_offset50 | 1.8e-07 | 1.8e-07 | – | – | – |
| C5_bare_verb_into_adj_offset99 | 1.6e-07 | 2.9e-07 | – | – | – |
| C5_bare_adj_into_verb_offset0 | 3.4e-07 | 3.4e-07 | – | – | – |
| C5_bare_adj_into_verb_offset50 | 3.5e-07 | 3.5e-07 | – | – | – |
| C5_bare_adj_into_verb_offset99 | 3.1e-07 | 3.1e-07 | – | – | – |
| C5_det_verb_into_adj_offset0 | 2e-07 | 9.6e-08 | – | – | – |
| C5_det_verb_into_adj_offset50 | 1.9e-07 | 2.6e-07 | – | – | – |
| C5_det_verb_into_adj_offset99 | 1.8e-07 | 2.1e-07 | – | – | – |
| C5_det_adj_into_verb_offset0 | 1.7e-07 | 1.1e-07 | – | – | – |
| C5_det_adj_into_verb_offset50 | 1.7e-07 | 2.5e-07 | – | – | – |
| C5_det_adj_into_verb_offset99 | 1.7e-07 | 1.7e-07 | – | – | – |
| C1-trained_bare_verb_into_adj_offset0 | 1.7e-07 | 2.1e-07 | 7.5e-08 | 1e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_verb_into_adj_offset50 | 2.1e-07 | 9.6e-08 | 9e-08 | 9e-08 | 1.0000 to 1.0000 |
| C1-trained_bare_verb_into_adj_offset99 | 1.4e-07 | 1.8e-07 | 9e-08 | 8.4e-08 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset0 | 2.2e-07 | 2.2e-07 | 9.9e-08 | 9.5e-08 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset50 | 3.5e-07 | 3.4e-07 | 9.3e-08 | 1.1e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset99 | 4.2e-07 | 3.5e-07 | 8.1e-08 | 8e-08 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset0 | 2.1e-07 | 1.5e-07 | 7.9e-08 | 7.8e-08 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset50 | 1.5e-07 | 1.6e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset99 | 2.8e-07 | 1.2e-07 | 8.8e-08 | 8.8e-08 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset0 | 9.3e-08 | 1.3e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset50 | 1.3e-07 | 6.5e-08 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset99 | 2.1e-07 | 2.4e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset0 | 1.9e-07 | 2.2e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset50 | 1.3e-07 | 1.6e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset99 | 2.3e-07 | 1e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset0 | 1.6e-07 | 1.6e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset50 | 1.5e-07 | 1.3e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset99 | 1.5e-07 | 1.4e-07 | 1.3e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset0 | 2.8e-07 | 1.8e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset50 | 2.4e-07 | 1.8e-07 | 9.8e-08 | 9.6e-08 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset99 | 1.3e-07 | 2.1e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset0 | 8.3e-08 | 1.6e-07 | 1.1e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset50 | 1e-07 | 1.6e-07 | 8.3e-08 | 8.6e-08 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset99 | 1.3e-07 | 1.8e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset0 | 2.4e-07 | 2.3e-07 | 8.9e-08 | 8.4e-08 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset50 | 2.3e-07 | 1.4e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset99 | 1.4e-07 | 2e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset0 | 3.5e-07 | 3e-07 | 9.3e-08 | 9.3e-08 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset50 | 2.7e-07 | 2.4e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset99 | 2.6e-07 | 2.6e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset0 | 2e-07 | 2.1e-07 | 1.1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset50 | 2.1e-07 | 2.7e-07 | 8.1e-08 | 8e-08 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset99 | 1.4e-07 | 1.3e-07 | 8.9e-08 | 8.9e-08 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset0 | 1.7e-07 | 1.2e-07 | 1e-07 | 9.5e-08 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset50 | 3.1e-07 | 1e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset99 | 1.4e-07 | 8.1e-08 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
