# Experiment 5, seed 45: path patching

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

28 of 32 grids are reported. Not reported: C1 bare verb_into_adj (5 of 64 pairs translated); C1 bare adj_into_verb (5 of 64 pairs translated); C1 det verb_into_adj (9 of 64 pairs translated); C1 det adj_into_verb (9 of 64 pairs translated).

### C1, bare, verb_into_adj (verb sentence copied into adjective sentence)

Not reported: 5 of 64 pairs translated, fewer than 16.

### C1, bare, adj_into_verb (adjective sentence copied into verb sentence)

Not reported: 5 of 64 pairs translated, fewer than 16.

### C1, det, verb_into_adj (verb sentence copied into adjective sentence)

Not reported: 9 of 64 pairs translated, fewer than 16.

### C1, det, adj_into_verb (adjective sentence copied into verb sentence)

Not reported: 9 of 64 pairs translated, fewer than 16.

### C2, bare, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `iguana who zany dog which pauses touches waits` -> `pauses which zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog which pauses touches tiger` -> `pauses which dog kicks who iguana tiger touches`.
- Swapped word at position 3, shared verb at position 7, `<sep>` at position 9 of the original (9 of the counterfactual), M2 reading position 13 of the original (12 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 13 → 12.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 8 (`waits`), 12 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 13 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 12)

Unpatched value of the measurement before it is normalized: -15.56 ± 2.01 in the original, +15.30 ± 2.03 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 9 (`<sep>`), 10 (head-final word), 11 (head-final word), 13 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@13 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@3 (query 13) | 0 | initial | 0.26 ± 0.15 | partial | 0.69 / 0.03 / 0.28 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.01 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.13 ± 0.02 |
| 3 | the shared verb (position 7) | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.07 ± 0.04 |
| 3 | the swapped word (position 3) | 0.26 ± 0.15 | 0.00 ± 0.00 | 0.26 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.57 ± 0.14 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.14 ± 0.08 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.75 ± 0.10 | carries | 0.02 / 0.98 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.18 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 0.80 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 13) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 13) | 0.00 ± 0.00 | +0.03 | +0.03 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 13) | 0.00 ± 0.00 | +2.73 | +4.62 | +1.89 | -0.00 | +0.02 | -0.01 | +1.88 | – | – | – | – | – | – |
| K of L1H1@7 (query 13) | 0.00 ± 0.00 | +2.26 | +2.13 | -0.14 | +0.00 | +0.00 | -0.00 | -0.13 | – | – | – | – | – | – |
| K of L2H0@7 (query 13) | 0.00 ± 0.00 | +1.27 | -0.46 | -1.73 | +0.00 | -0.00 | -0.01 | -1.11 | -1.08 | +0.28 | +0.03 | – | – | – |
| K of L2H1@7 (query 13) | 0.01 ± 0.01 | +4.31 | +0.12 | -4.19 | -0.00 | +0.00 | +0.01 | -1.68 | +0.25 | -0.58 | -2.42 | – | – | – |
| K of L3H0@7 (query 13) | 0.03 ± 0.03 | +12.41 | +4.79 | -7.62 | +0.00 | +0.01 | +0.02 | -1.60 | -1.16 | -0.63 | -0.46 | -2.63 | -1.45 | -0.44 |
| K of L3H1@7 (query 13) | 0.00 ± 0.00 | -5.25 | -5.80 | -0.55 | +0.00 | -0.01 | -0.00 | -2.44 | +0.40 | +2.03 | +0.11 | -2.57 | +0.04 | +1.90 |
| K of L0H0@3 (query 13) | 0.00 ± 0.00 | -0.37 | +0.08 | +0.46 | +0.46 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 13) | 0.00 ± 0.00 | -0.32 | +0.03 | +0.35 | +0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 13) | 0.00 ± 0.00 | -2.79 | +1.23 | +4.02 | +0.00 | +0.01 | -0.02 | +4.02 | – | – | – | – | – | – |
| K of L1H1@3 (query 13) | 0.00 ± 0.00 | +0.23 | +1.14 | +0.91 | +0.02 | -0.00 | +0.00 | +0.91 | – | – | – | – | – | – |
| K of L2H0@3 (query 13) | 0.00 ± 0.00 | +0.55 | +0.94 | +0.39 | +0.02 | -0.02 | -0.00 | +1.58 | -0.00 | -0.12 | -0.95 | – | – | – |
| K of L2H1@3 (query 13) | 0.02 ± 0.03 | +1.85 | +5.71 | +3.86 | +0.04 | -0.00 | +0.04 | +3.35 | -0.00 | -0.19 | +0.69 | – | – | – |
| K of L3H0@3 (query 13) | 0.26 ± 0.15 | +1.23 | +13.83 | +12.59 | +0.02 | -0.01 | +0.10 | +4.23 | -0.01 | -0.22 | +1.50 | -0.50 | -0.01 | +7.71 |
| K of L3H1@3 (query 13) | 0.00 ± 0.00 | -3.99 | -1.61 | +2.38 | +0.03 | -0.03 | +0.04 | -0.25 | +0.01 | -0.56 | +0.60 | -1.06 | +0.00 | +3.89 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@3 (query 13)**: node patch 0.26 ± 0.15; attention score +1.23 in the original, +13.83 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.02 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.10 ± 0.01 | +1% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.23 ± 0.42 | +34% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.22 ± 0.09 | -2% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.50 ± 0.15 | +12% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.50 ± 0.13 | -4% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.01 | -0% |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 | +7.71 ± 0.49 | +61% |

**MLP3@13**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.37 ± 0.06 | partial | 0.95 / 0.05 / 0.00 |
| MLP2 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.79 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@3 (query 13): 0.26 ± 0.15
- MLP3@13: 0.99 ± 0.00
  - edge from L2H1: 0.37 ± 0.06; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2
  - edge from L3H0: 0.79 ± 0.04; it becomes 25 receivers (6 new, 19 already in the exploration), 24 below 0.2
    - K of L3H0@3 (query 13): 0.26 ± 0.15 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.6e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_bare_verb_into_adj_offset0_m2](paths_C2_bare_verb_into_adj_offset0_m2.png)

![paths_C2_bare_verb_into_adj_offset0_m2_edges](paths_C2_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: +8.52 ± 0.11 in the original, -8.86 ± 0.05 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@7 | 0 | initial | 0.98 ± 0.10 | carries | – |
| Q of L3H1@7 | 0 | initial | 0.89 ± 0.01 | carries | – |
| K of L3H1@4 (query 7) | 0 | initial | 0.44 ± 0.15 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.01 ± 0.13 | 0.40 ± 0.43 | 0.98 ± 0.09 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.01 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 1.01 ± 0.01 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.06 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.25 ± 0.38 | partial | – |
| L1H0: Q, and K and V at every source position | 11 | 0.07 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 11 | -0.05 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.02 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | -0.01 ± 0.04 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.71 ± 0.04 | carries | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | -0.35 | +0.10 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.00 | -0.33 | +0.01 | +0.34 | +0.34 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | -10.23 | -4.93 | +5.30 | +0.01 | +0.07 | +0.03 | +5.16 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | -0.00 | +1.50 | +1.50 | +0.02 | -0.02 | +0.01 | +1.50 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | -2.44 | +2.99 | +5.43 | +0.03 | +0.08 | +0.18 | +3.83 | +0.00 | +1.06 | +0.34 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -2.60 | -5.12 | -2.53 | -0.03 | +0.01 | -0.03 | -1.26 | -0.00 | +1.21 | -2.34 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | -1.09 | +1.54 | +2.63 | +0.03 | -0.04 | -0.15 | +2.27 | +0.00 | -0.39 | -0.19 | +0.10 | +0.01 | +1.71 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | +6.73 | +12.32 | +5.60 | +0.09 | -0.12 | -0.19 | -0.81 | -0.01 | -0.90 | +1.14 | -1.20 | +0.07 | +8.84 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@7**: node patch 0.89 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.38 ± 0.27 | partial | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.01 ± 0.01 | none | – |

**K of L3H1@4 (query 7)**: node patch 0.44 ± 0.15; attention score +18.69 in the original, +6.30 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – | +0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | – | -0.06 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | – | -0.17 ± 0.01 | +1% |
| MLP0 | 0.00 ± 0.00 | none | – | -5.20 ± 0.89 | +42% |
| L1H0 | 0.00 ± 0.00 | none | – | +0.01 ± 0.01 | -0% |
| L1H1 | 0.00 ± 0.00 | none | – | +0.14 ± 0.11 | -1% |
| MLP1 | 0.00 ± 0.00 | none | – | +0.39 ± 0.23 | -3% |
| L2H0 | 0.00 ± 0.00 | none | – | -0.74 ± 0.11 | +6% |
| L2H1 | 0.00 ± 0.00 | none | – | -0.02 ± 0.01 | +0% |
| MLP2 | 0.00 ± 0.00 | none | – | -6.70 ± 0.48 | +54% |

**MLP0@7**: node patch 0.98 ± 0.10.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.06 | none | – |
| L0H1 | 0.23 ± 0.37 | partial | – |

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.05 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.04 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.03 ± 0.00 | none | – |
| L3H0 | -0.01 ± 0.04 | none | – |
| L3H1 | 0.71 ± 0.04 | carries | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@7: 0.89 ± 0.01
  - edge from MLP0: 0.38 ± 0.27; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP0@7: 0.98 ± 0.10 (already in the exploration: an initial receiver)
- K of L3H1@4 (query 7): 0.44 ± 0.15
- MLP0@7: 0.98 ± 0.10
  - edge from L0H1: 0.23 ± 0.37; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2
- MLP3@7: 0.99 ± 0.00
  - edge from L3H1: 0.71 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 15 below 0.2
    - Q of L3H1@7: 0.89 ± 0.01 (already in the exploration: an initial receiver)
    - K of L3H1@4 (query 7): 0.44 ± 0.15 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.30 ± 2.03 in the original, -15.56 ± 2.01 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 9 (`<sep>`), 10 (head-final word), 11 (head-final word), 12 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@3 | 1 | MLP0 → V of L3H0@3 (query 12) | 0.51 ± 0.14 | carries | 0.02 / 0.05 / 0.94 |
| K of L3H0@3 (query 12) | 0 | initial | 0.39 ± 0.13 | partial | 0.42 / 0.09 / 0.48 |
| V of L3H0@3 (query 12) | 0 | initial | 0.34 ± 0.13 | partial | 0.27 / 0.03 / 0.70 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.04 ± 0.01 | 0.04 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.02 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.05 ± 0.08 | 0.05 ± 0.08 | 0.02 ± 0.02 |
| 3 | the shared verb (position 7) | 0.14 ± 0.09 | 0.00 ± 0.00 | 0.14 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.09 |
| 3 | the swapped word (position 3) | 0.39 ± 0.13 | 0.00 ± 0.00 | 0.39 ± 0.13 | 0.34 ± 0.13 | 0.00 ± 0.00 | 0.34 ± 0.13 | 0.39 ± 0.13 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.20 ± 0.11 | none | 0.98 / 0.02 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.64 ± 0.16 | carries | 0.03 / 0.53 / 0.44 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 0.98 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.21 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 0.83 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | -0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 12) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 12) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 12) | 0.00 ± 0.00 | +4.71 | +2.63 | -2.08 | -0.00 | -0.02 | +0.01 | -2.06 | – | – | – | – | – | – |
| K of L1H1@7 (query 12) | 0.00 ± 0.00 | +2.15 | +2.26 | +0.11 | -0.00 | +0.00 | +0.01 | +0.11 | – | – | – | – | – | – |
| K of L2H0@7 (query 12) | 0.00 ± 0.00 | -0.58 | +1.18 | +1.76 | +0.00 | +0.00 | +0.01 | +1.08 | +1.06 | -0.34 | -0.20 | – | – | – |
| K of L2H1@7 (query 12) | 0.04 ± 0.01 | +0.03 | +4.48 | +4.45 | -0.00 | -0.00 | -0.01 | +1.60 | -0.39 | +0.63 | +2.47 | – | – | – |
| K of L3H0@7 (query 12) | 0.14 ± 0.09 | +5.24 | +13.33 | +8.10 | -0.00 | -0.01 | -0.02 | +0.94 | +0.96 | +0.79 | +0.38 | +2.65 | +1.65 | +0.18 |
| K of L3H1@7 (query 12) | 0.00 ± 0.00 | -6.03 | -5.15 | +0.88 | +0.00 | +0.01 | +0.01 | +2.95 | -0.54 | -2.12 | -0.32 | +2.86 | +0.01 | -1.99 |
| K of L0H0@3 (query 12) | 0.00 ± 0.00 | +0.09 | -0.37 | -0.46 | -0.46 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 12) | 0.00 ± 0.00 | +0.03 | -0.32 | -0.35 | -0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 12) | 0.00 ± 0.00 | +1.15 | -2.95 | -4.10 | +0.00 | -0.02 | +0.01 | -4.10 | – | – | – | – | – | – |
| K of L1H1@3 (query 12) | 0.00 ± 0.00 | +1.16 | +0.26 | -0.90 | -0.01 | +0.01 | +0.00 | -0.89 | – | – | – | – | – | – |
| K of L2H0@3 (query 12) | 0.00 ± 0.00 | +0.92 | +0.56 | -0.36 | -0.01 | +0.02 | +0.01 | -1.40 | +0.00 | +0.08 | +1.07 | – | – | – |
| K of L2H1@3 (query 12) | 0.01 ± 0.02 | +6.10 | +1.90 | -4.20 | -0.04 | +0.00 | -0.04 | -3.70 | +0.00 | +0.25 | -0.61 | – | – | – |
| K of L3H0@3 (query 12) | 0.39 ± 0.13 | +14.71 | +2.56 | -12.16 | +0.01 | +0.02 | -0.09 | -4.18 | +0.00 | -0.20 | -1.00 | +0.52 | +0.01 | -6.86 |
| K of L3H1@3 (query 12) | 0.00 ± 0.00 | -0.72 | -3.76 | -3.03 | -0.04 | +0.04 | -0.03 | -0.05 | -0.01 | +0.69 | -0.90 | +1.46 | -0.01 | -3.95 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@3 (query 12)**: node patch 0.39 ± 0.13; attention score +14.71 in the original, +2.56 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.02 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.09 ± 0.01 | +1% |
| MLP0 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 | -4.18 ± 0.40 | +34% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.20 ± 0.09 | +2% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.00 ± 0.14 | +8% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.52 ± 0.12 | -4% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.01 | -0% |
| MLP2 | 0.17 ± 0.11 | none | 0.98 / 0.02 / 0.00 | -6.86 ± 0.39 | +56% |

**V of L3H0@3 (query 12)**: node patch 0.34 ± 0.13.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.31 ± 0.16 | partial | 0.12 / 0.03 / 0.84 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.05 ± 0.03 | none | 1.00 / 0.00 / 0.00 |

**MLP3@12**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.45 ± 0.08 | partial | 0.64 / 0.36 / 0.00 |
| MLP2 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.82 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

**MLP0@3**: node patch 0.51 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.47 ± 0.18 | partial | 0.05 / 0.06 / 0.89 |
| L0H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 13 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@3 (query 12): 0.39 ± 0.13
- V of L3H0@3 (query 12): 0.34 ± 0.13
  - edge from MLP0: 0.31 ± 0.16; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@3: 0.51 ± 0.14
      - edge from emb: 0.47 ± 0.18; a path ends here
- MLP3@12: 0.99 ± 0.00
  - edge from L2H1: 0.45 ± 0.08; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2
  - edge from L3H0: 0.82 ± 0.02; it becomes 25 receivers (6 new, 19 already in the exploration), 23 below 0.2
    - K of L3H0@3 (query 12): 0.39 ± 0.13 (already in the exploration: an initial receiver)
    - V of L3H0@3 (query 12): 0.34 ± 0.13 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_bare_adj_into_verb_offset0_m2](paths_C2_bare_adj_into_verb_offset0_m2.png)

![paths_C2_bare_adj_into_verb_offset0_m2_edges](paths_C2_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: -8.86 ± 0.05 in the original, +8.52 ± 0.11 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@7 | 0 | initial | 0.99 ± 0.01 | carries | – |
| MLP3@7 | 0 | initial | 0.98 ± 0.00 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | -0.01 ± 0.00 | 0.19 ± 0.26 | 0.99 ± 0.01 | 0.99 ± 0.01 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.12 | 0.04 ± 0.12 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.05 ± 0.01 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | -0.01 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.18 ± 0.25 | none | – |
| L1H0: Q, and K and V at every source position | 11 | -0.02 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.07 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.81 ± 0.09 | carries | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | +0.10 | -0.35 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.00 | +0.01 | -0.33 | -0.34 | -0.34 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | -6.57 | -12.70 | -6.14 | -0.00 | -0.10 | -0.08 | -6.00 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | +0.76 | -0.78 | -1.54 | -0.02 | +0.01 | -0.02 | -1.50 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | -0.76 | -3.74 | -2.97 | -0.02 | -0.05 | -0.08 | -1.74 | -0.00 | -0.82 | -0.22 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -6.02 | -4.43 | +1.59 | +0.02 | -0.01 | +0.05 | +0.88 | +0.00 | -0.83 | +1.55 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | -6.13 | -7.57 | -1.44 | +0.01 | -0.14 | -0.04 | -3.60 | -0.00 | +0.30 | +0.31 | -0.45 | +0.02 | +1.45 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | +5.63 | -6.79 | -12.42 | -0.04 | +0.05 | +0.14 | -3.76 | -0.00 | -0.10 | -1.05 | +0.81 | -0.07 | -8.72 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@7**: node patch 0.99 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | -0.01 ± 0.00 | none | – |
| L0H1 | 0.15 ± 0.23 | none | – |

**MLP3@7**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.01 ± 0.01 | none | – |
| L3H0 | 0.07 ± 0.01 | none | – |
| L3H1 | 0.80 ± 0.09 | carries | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@7: 0.99 ± 0.01
- MLP3@7: 0.98 ± 0.00
  - edge from L3H1: 0.80 ± 0.09; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.64 ± 1.96 in the original, +15.65 ± 2.08 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 10 (`<sep>`), 11 (head-final word), 12 (head-final word), 13 (head-final word), 15 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.01 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.15 ± 0.02 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.03 ± 0.03 |
| 3 | the swapped word (position 4) | 0.18 ± 0.14 | 0.00 ± 0.00 | 0.18 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.47 ± 0.15 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.05 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.67 ± 0.12 | carries | 0.11 / 0.89 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.20 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | 0.79 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 15) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 15) | 0.00 ± 0.00 | +0.02 | +0.02 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 15) | 0.00 ± 0.00 | +2.33 | +4.38 | +2.05 | -0.00 | +0.02 | -0.01 | +2.04 | – | – | – | – | – | – |
| K of L1H1@8 (query 15) | 0.00 ± 0.00 | +2.28 | +2.15 | -0.13 | -0.00 | +0.00 | -0.00 | -0.13 | – | – | – | – | – | – |
| K of L2H0@8 (query 15) | 0.00 ± 0.00 | +1.43 | -0.39 | -1.82 | +0.00 | -0.00 | -0.01 | -1.23 | -1.43 | +0.31 | +0.33 | – | – | – |
| K of L2H1@8 (query 15) | 0.01 ± 0.01 | +4.96 | +0.43 | -4.54 | -0.00 | +0.01 | +0.01 | -1.59 | +0.23 | -0.73 | -2.76 | – | – | – |
| K of L3H0@8 (query 15) | 0.00 ± 0.00 | +16.27 | +7.22 | -9.05 | +0.00 | +0.01 | +0.02 | -1.34 | -0.73 | -0.60 | -1.14 | -3.91 | -1.48 | -0.76 |
| K of L3H1@8 (query 15) | 0.00 ± 0.00 | -6.26 | -5.97 | +0.29 | +0.00 | -0.00 | +0.00 | -2.84 | +0.67 | +2.37 | +0.61 | -3.35 | +0.03 | +2.80 |
| K of L0H0@4 (query 15) | 0.00 ± 0.00 | -0.41 | +0.03 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 15) | 0.00 ± 0.00 | -0.36 | -0.01 | +0.36 | +0.36 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 15) | 0.00 ± 0.00 | -2.04 | +1.58 | +3.62 | +0.01 | -0.01 | +0.00 | +3.62 | – | – | – | – | – | – |
| K of L1H1@4 (query 15) | 0.00 ± 0.00 | +0.01 | +1.10 | +1.09 | +0.02 | -0.01 | -0.00 | +1.09 | – | – | – | – | – | – |
| K of L2H0@4 (query 15) | 0.00 ± 0.00 | +0.45 | +0.97 | +0.52 | +0.02 | -0.02 | -0.00 | +1.66 | -0.00 | -0.12 | -0.92 | – | – | – |
| K of L2H1@4 (query 15) | 0.03 ± 0.03 | +1.96 | +6.63 | +4.67 | +0.05 | +0.00 | +0.05 | +4.43 | -0.00 | -0.36 | +0.57 | – | – | – |
| K of L3H0@4 (query 15) | 0.18 ± 0.14 | +1.12 | +17.17 | +16.05 | +0.03 | -0.01 | +0.11 | +6.03 | -0.01 | -0.29 | +1.72 | -0.81 | +0.04 | +9.28 |
| K of L3H1@4 (query 15) | 0.00 ± 0.00 | -3.62 | -1.30 | +2.32 | +0.03 | -0.03 | +0.05 | +0.40 | +0.01 | -0.73 | +0.42 | -1.11 | -0.05 | +3.71 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@15**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.42 ± 0.06 | partial | 0.89 / 0.11 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.78 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@15: 0.99 ± 0.00
  - edge from L2H1: 0.42 ± 0.06; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2
  - edge from L3H0: 0.78 ± 0.03; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.6e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_det_verb_into_adj_offset0_m2](paths_C2_det_verb_into_adj_offset0_m2.png)

![paths_C2_det_verb_into_adj_offset0_m2_edges](paths_C2_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.61 ± 0.07 in the original, -8.85 ± 0.05 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| Q of L3H1@8 | 0 | initial | 0.89 ± 0.01 | carries | – |
| MLP0@8 | 0 | initial | 0.88 ± 0.25 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | -0.01 ± 0.04 | 0.06 ± 0.26 | 0.89 ± 0.24 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 1.00 ± 0.01 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.03 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.17 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.06 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 11 | -0.05 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.02 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.05 ± 0.02 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.73 ± 0.04 | carries | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | -0.38 | +0.04 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | -0.35 | -0.02 | +0.33 | +0.33 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -9.56 | -5.35 | +4.21 | +0.01 | +0.04 | +0.03 | +4.08 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | -0.27 | +1.56 | +1.83 | +0.02 | -0.02 | -0.00 | +1.83 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | -2.62 | +2.77 | +5.39 | +0.02 | +0.06 | +0.17 | +3.59 | +0.00 | +1.18 | +0.39 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -2.92 | -5.60 | -2.68 | -0.03 | +0.02 | -0.04 | -1.31 | -0.00 | +0.87 | -2.11 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | -2.36 | +1.79 | +4.16 | +0.04 | -0.03 | -0.13 | +3.27 | +0.00 | -0.56 | +0.02 | -0.06 | +0.01 | +2.29 |
| K of L3H1@4 (query 8) | 0.00 ± 0.00 | +6.23 | +13.17 | +6.94 | +0.10 | -0.11 | -0.17 | +0.69 | -0.00 | -1.21 | +1.31 | -1.41 | +0.15 | +8.98 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@8**: node patch 0.89 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.36 ± 0.22 | partial | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.01 ± 0.01 | none | – |

**MLP0@8**: node patch 0.88 ± 0.25.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.03 | none | – |
| L0H1 | -0.01 ± 0.16 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.04 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.03 ± 0.00 | none | – |
| L3H0 | 0.05 ± 0.02 | none | – |
| L3H1 | 0.73 ± 0.04 | carries | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@8: 0.89 ± 0.01
  - edge from MLP0: 0.36 ± 0.22; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP0@8: 0.88 ± 0.25 (already in the exploration: an initial receiver)
- MLP0@8: 0.88 ± 0.25
- MLP3@8: 0.99 ± 0.00
  - edge from L3H1: 0.73 ± 0.04; it becomes 19 receivers (8 new, 11 already in the exploration), 18 below 0.2
    - Q of L3H1@8: 0.89 ± 0.01 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.65 ± 2.08 in the original, -15.64 ± 1.96 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 11 (`<sep>`), 12 (head-final word), 13 (head-final word), 14 (head-final word), 15 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@4 | 1 | MLP0 → V of L3H0@4 (query 15) | 0.61 ± 0.16 | carries | 0.02 / 0.27 / 0.72 |
| K of L3H0@4 (query 15) | 0 | initial | 0.44 ± 0.14 | partial | 0.50 / 0.23 / 0.27 |
| V of L3H0@4 (query 15) | 0 | initial | 0.32 ± 0.13 | partial | 0.28 / 0.02 / 0.70 |
| K of L3H0@8 (query 15) | 0 | initial | 0.21 ± 0.12 | partial | 0.98 / 0.02 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.05 ± 0.07 | 0.04 ± 0.07 | 0.01 ± 0.02 |
| 3 | the shared verb (position 8) | 0.21 ± 0.12 | 0.00 ± 0.00 | 0.21 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.22 ± 0.11 |
| 3 | the swapped word (position 4) | 0.44 ± 0.14 | 0.00 ± 0.00 | 0.44 ± 0.14 | 0.32 ± 0.13 | 0.00 ± 0.00 | 0.32 ± 0.13 | 0.44 ± 0.14 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.27 ± 0.12 | partial | 0.95 / 0.05 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.69 ± 0.16 | carries | 0.03 / 0.64 / 0.33 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.22 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | 0.80 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 15) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 15) | 0.00 ± 0.00 | +0.02 | +0.02 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 15) | 0.00 ± 0.00 | +4.35 | +2.20 | -2.15 | +0.00 | -0.02 | +0.01 | -2.14 | – | – | – | – | – | – |
| K of L1H1@8 (query 15) | 0.00 ± 0.00 | +2.20 | +2.32 | +0.12 | -0.00 | +0.00 | +0.01 | +0.12 | – | – | – | – | – | – |
| K of L2H0@8 (query 15) | 0.00 ± 0.00 | -0.45 | +1.49 | +1.94 | +0.00 | +0.00 | +0.01 | +1.17 | +1.37 | -0.28 | -0.54 | – | – | – |
| K of L2H1@8 (query 15) | 0.03 ± 0.01 | +0.38 | +5.67 | +5.29 | -0.00 | -0.01 | -0.02 | +1.32 | +0.24 | +0.93 | +2.59 | – | – | – |
| K of L3H0@8 (query 15) | 0.21 ± 0.12 | +7.53 | +16.43 | +8.90 | +0.00 | -0.01 | -0.02 | +0.59 | +0.46 | +0.70 | +1.03 | +3.53 | +1.57 | +0.41 |
| K of L3H1@8 (query 15) | 0.00 ± 0.00 | -6.11 | -5.48 | +0.63 | +0.00 | +0.01 | +0.00 | +3.24 | -0.74 | -2.32 | -0.64 | +3.44 | -0.01 | -2.40 |
| K of L0H0@4 (query 15) | 0.00 ± 0.00 | +0.03 | -0.41 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 15) | 0.00 ± 0.00 | -0.01 | -0.36 | -0.36 | -0.36 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 15) | 0.00 ± 0.00 | +1.47 | -2.16 | -3.63 | -0.00 | +0.01 | -0.01 | -3.62 | – | – | – | – | – | – |
| K of L1H1@4 (query 15) | 0.00 ± 0.00 | +1.14 | +0.04 | -1.10 | -0.01 | +0.01 | +0.00 | -1.08 | – | – | – | – | – | – |
| K of L2H0@4 (query 15) | 0.00 ± 0.00 | +1.22 | +0.63 | -0.59 | -0.01 | +0.02 | +0.01 | -1.57 | +0.00 | +0.09 | +0.97 | – | – | – |
| K of L2H1@4 (query 15) | 0.01 ± 0.02 | +7.44 | +2.08 | -5.35 | -0.05 | -0.00 | -0.06 | -5.30 | +0.00 | +0.44 | -0.30 | – | – | – |
| K of L3H0@4 (query 15) | 0.44 ± 0.14 | +17.15 | +2.99 | -14.16 | +0.01 | +0.02 | -0.09 | -5.36 | +0.00 | -0.27 | -1.11 | +0.70 | -0.04 | -7.75 |
| K of L3H1@4 (query 15) | 0.00 ± 0.00 | -0.14 | -2.86 | -2.72 | -0.04 | +0.04 | -0.04 | -0.57 | -0.01 | +0.82 | -0.47 | +1.43 | +0.03 | -3.57 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@4 (query 15)**: node patch 0.44 ± 0.14; attention score +17.15 in the original, +2.99 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.03 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.09 ± 0.01 | +1% |
| MLP0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 | -5.36 ± 0.42 | +38% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.27 ± 0.09 | +2% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.11 ± 0.15 | +8% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.70 ± 0.14 | -5% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.02 | +0% |
| MLP2 | 0.13 ± 0.09 | none | 1.00 / 0.00 / 0.00 | -7.75 ± 0.46 | +55% |

**K of L3H0@8 (query 15)**: node patch 0.21 ± 0.12; attention score +7.53 in the original, +16.43 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.00 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.59 ± 0.22 | +7% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.46 ± 0.34 | +5% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.70 ± 0.15 | +8% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.03 ± 0.28 | +12% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.53 ± 0.38 | +40% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.57 ± 0.09 | +18% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.41 ± 0.23 | +5% |

**V of L3H0@4 (query 15)**: node patch 0.32 ± 0.13.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.30 ± 0.15 | partial | 0.11 / 0.00 / 0.89 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.04 ± 0.03 | none | 1.00 / 0.00 / 0.00 |

**MLP3@15**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.49 ± 0.06 | partial | 0.67 / 0.33 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.80 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP0@4**: node patch 0.61 ± 0.16.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.53 ± 0.19 | carries | 0.00 / 0.11 / 0.89 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 17 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@4 (query 15): 0.44 ± 0.14
- K of L3H0@8 (query 15): 0.21 ± 0.12
- V of L3H0@4 (query 15): 0.32 ± 0.13
  - edge from MLP0: 0.30 ± 0.15; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@4: 0.61 ± 0.16
      - edge from emb: 0.53 ± 0.19; a path ends here
- MLP3@15: 0.99 ± 0.00
  - edge from L2H1: 0.49 ± 0.06; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2
  - edge from L3H0: 0.80 ± 0.03; it becomes 29 receivers (8 new, 21 already in the exploration), 26 below 0.2
    - K of L3H0@4 (query 15): 0.44 ± 0.14 (already in the exploration: an initial receiver)
    - K of L3H0@8 (query 15): 0.21 ± 0.12 (already in the exploration: an initial receiver)
    - V of L3H0@4 (query 15): 0.32 ± 0.13 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.5e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_det_adj_into_verb_offset0_m2](paths_C2_det_adj_into_verb_offset0_m2.png)

![paths_C2_det_adj_into_verb_offset0_m2_edges](paths_C2_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.85 ± 0.05 in the original, +8.61 ± 0.07 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 1.00 ± 0.01 | carries | – |
| MLP3@8 | 0 | initial | 0.98 ± 0.00 | carries | – |
| V of L0H1@4 (query 8) | 0 | initial | 0.56 ± 0.38 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | -0.01 ± 0.01 | 0.56 ± 0.38 | 1.00 ± 0.01 | 1.00 ± 0.01 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.19 ± 0.21 | 0.19 ± 0.21 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.05 ± 0.01 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.02 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.54 ± 0.38 | carries | – |
| L1H0: Q, and K and V at every source position | 11 | -0.02 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.06 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.89 ± 0.08 | carries | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | +0.04 | -0.38 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | -0.02 | -0.35 | -0.33 | -0.33 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -7.54 | -12.42 | -4.87 | -0.00 | -0.08 | -0.08 | -4.75 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | +0.67 | -1.15 | -1.81 | -0.02 | +0.01 | -0.01 | -1.78 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | -1.15 | -3.92 | -2.78 | -0.02 | -0.04 | -0.08 | -1.58 | -0.00 | -0.90 | -0.15 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -6.30 | -4.37 | +1.93 | +0.02 | -0.02 | +0.06 | +1.05 | +0.00 | -0.67 | +1.54 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | -6.57 | -7.14 | -0.56 | +0.01 | -0.12 | -0.01 | -2.85 | -0.00 | +0.21 | +0.48 | -0.40 | +0.03 | +1.47 |
| K of L3H1@4 (query 8) | 0.00 ± 0.00 | +6.97 | -7.26 | -14.23 | -0.05 | +0.04 | +0.14 | -4.56 | +0.00 | +0.02 | -1.33 | +1.16 | -0.16 | -9.98 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@4 (query 8)**: node patch 0.56 ± 0.38.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.56 ± 0.38 | carries | – |

**MLP0@8**: node patch 1.00 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.02 | none | – |
| L0H1 | 0.51 ± 0.38 | carries | – |

**MLP3@8**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.01 ± 0.01 | none | – |
| L3H0 | 0.06 ± 0.01 | none | – |
| L3H1 | 0.88 ± 0.08 | carries | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@4 (query 8): 0.56 ± 0.38
  - edge from emb: 0.56 ± 0.38; a path ends here
- MLP0@8: 1.00 ± 0.01
  - edge from L0H1: 0.51 ± 0.38; it becomes 19 receivers (8 new, 11 already in the exploration), 18 below 0.2
    - V of L0H1@4 (query 8): 0.56 ± 0.38 (already in the exploration: an initial receiver)
- MLP3@8: 0.98 ± 0.00
  - edge from L3H1: 0.88 ± 0.08; it becomes 19 receivers (8 new, 11 already in the exploration), 19 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): V of L3H1@4 (query 8) 0.193 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.2e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9.2e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.56 ± 2.03 in the original, +15.68 ± 1.96 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 10 (`<sep>`), 12 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.03 ± 0.02 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.03 |
| 3 | the shared verb (position 8) | 0.13 ± 0.08 | 0.00 ± 0.00 | 0.13 ± 0.08 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.13 ± 0.08 |
| 3 | the swapped word (position 6) | 0.11 ± 0.09 | 0.00 ± 0.00 | 0.11 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.33 ± 0.09 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.26 ± 0.12 | partial | 0.44 / 0.00 / 0.56 |
| All layers: K and V of all heads at the swapped word | 16 | 0.76 ± 0.08 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.26 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.71 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 12) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 12) | 0.00 ± 0.00 | +0.03 | +0.03 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 12) | 0.00 ± 0.00 | +1.91 | +3.38 | +1.47 | -0.00 | +0.02 | -0.01 | +1.47 | – | – | – | – | – | – |
| K of L1H1@8 (query 12) | 0.00 ± 0.00 | +2.34 | +2.21 | -0.13 | -0.00 | +0.00 | -0.00 | -0.12 | – | – | – | – | – | – |
| K of L2H0@8 (query 12) | 0.00 ± 0.00 | +0.31 | -0.84 | -1.14 | -0.00 | -0.02 | -0.03 | -0.86 | -0.39 | -0.00 | +0.06 | – | – | – |
| K of L2H1@8 (query 12) | 0.03 ± 0.02 | +9.02 | +3.04 | -5.97 | -0.00 | +0.00 | +0.05 | -1.11 | -3.74 | -0.38 | -1.22 | – | – | – |
| K of L3H0@8 (query 12) | 0.13 ± 0.08 | +14.67 | +4.91 | -9.76 | +0.00 | -0.02 | -0.00 | -1.86 | -3.00 | +0.06 | -0.56 | -4.02 | -0.07 | -0.28 |
| K of L3H1@8 (query 12) | 0.00 ± 0.00 | -1.40 | -6.19 | -4.79 | +0.00 | -0.01 | -0.01 | -1.02 | -0.87 | -0.12 | -1.58 | -0.34 | -0.07 | -0.98 |
| K of L0H0@6 (query 12) | 0.00 ± 0.00 | -0.40 | +0.05 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 12) | 0.00 ± 0.00 | -0.34 | -0.00 | +0.34 | +0.34 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 12) | 0.00 ± 0.00 | -3.86 | -0.59 | +3.26 | +0.00 | -0.00 | -0.02 | +3.29 | – | – | – | – | – | – |
| K of L1H1@6 (query 12) | 0.00 ± 0.00 | +0.67 | +1.82 | +1.15 | +0.02 | -0.00 | -0.00 | +1.15 | – | – | – | – | – | – |
| K of L2H0@6 (query 12) | 0.00 ± 0.00 | +0.31 | +0.87 | +0.55 | +0.00 | -0.01 | -0.05 | +1.22 | -0.03 | -0.08 | -0.46 | – | – | – |
| K of L2H1@6 (query 12) | 0.03 ± 0.04 | +3.92 | +9.70 | +5.78 | +0.04 | +0.01 | +0.07 | +6.64 | -0.17 | -0.71 | +0.02 | – | – | – |
| K of L3H0@6 (query 12) | 0.11 ± 0.09 | +4.92 | +15.06 | +10.14 | -0.03 | -0.01 | -0.02 | +4.44 | -0.10 | -0.47 | -0.33 | -0.55 | +0.04 | +7.45 |
| K of L3H1@6 (query 12) | 0.00 ± 0.00 | -0.12 | -1.43 | -1.32 | -0.01 | -0.00 | +0.01 | -1.13 | +0.06 | -0.26 | +0.43 | +0.02 | +0.00 | -0.30 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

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
| L2H1 | 0.48 ± 0.05 | partial | 0.62 / 0.38 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.70 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 24 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@12: 0.99 ± 0.00
  - edge from L2H1: 0.48 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2
  - edge from L3H0: 0.70 ± 0.04; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.9e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_bare_verb_into_adj_offset0_m2](paths_C3_bare_verb_into_adj_offset0_m2.png)

![paths_C3_bare_verb_into_adj_offset0_m2_edges](paths_C3_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.54 ± 0.10 in the original, -8.87 ± 0.04 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| V of L0H1@6 (query 8) | 0 | initial | 0.80 ± 0.35 | carries | – |
| Q of L3H1@8 | 0 | initial | 0.69 ± 0.02 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.13 | 0.80 ± 0.35 | 1.01 ± 0.00 | 1.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.05 ± 0.03 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.92 ± 0.03 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.31 ± 0.36 | partial | – |
| L0H1: Q, and K and V at every source position | 7 | 1.00 ± 0.00 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.07 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.03 ± 0.02 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.06 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.60 ± 0.03 | carries | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | -0.36 | +0.06 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | -0.34 | -0.02 | +0.32 | +0.32 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | -10.70 | -4.94 | +5.75 | +0.01 | +0.04 | +0.02 | +5.66 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.01 ± 0.00 | +1.49 | +2.93 | +1.44 | +0.03 | -0.01 | +0.01 | +1.43 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -1.66 | +1.50 | +3.15 | +0.02 | +0.03 | +0.07 | +2.96 | -0.04 | +0.53 | -0.35 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | +1.29 | -1.47 | -2.76 | -0.06 | +0.01 | -0.02 | -1.71 | -0.11 | +1.53 | -2.37 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | -6.81 | +1.36 | +8.18 | +0.08 | -0.06 | -0.16 | +2.94 | +0.11 | -1.05 | +1.62 | -0.25 | +0.02 | +4.98 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | +6.02 | +11.67 | +5.64 | +0.04 | -0.07 | -0.08 | -2.52 | -0.08 | -1.17 | +2.24 | -0.31 | +0.05 | +8.33 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@6 (query 8)**: node patch 0.80 ± 0.35.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.80 ± 0.35 | carries | – |

**Q of L3H1@8**: node patch 0.69 ± 0.02.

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

**MLP0@8**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.28 ± 0.36 | partial | – |
| L0H1 | 1.01 ± 0.00 | carries | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.04 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.09 ± 0.01 | none | – |
| L3H0 | 0.06 ± 0.01 | none | – |
| L3H1 | 0.60 ± 0.03 | carries | – |

The recursion (depth at most 4) reached 36 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@6 (query 8): 0.80 ± 0.35
  - edge from emb: 0.80 ± 0.35; a path ends here
- Q of L3H1@8: 0.69 ± 0.02
- MLP0@8: 1.00 ± 0.00
  - edge from L0H0: 0.28 ± 0.36; it becomes 19 receivers (12 new, 7 already in the exploration), 19 below 0.2
  - edge from L0H1: 1.01 ± 0.00; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - V of L0H1@6 (query 8): 0.80 ± 0.35 (already in the exploration: an initial receiver)
- MLP3@8: 0.99 ± 0.00
  - edge from L3H1: 0.60 ± 0.03; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - Q of L3H1@8: 0.69 ± 0.02 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.8e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9.8e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.68 ± 1.96 in the original, -15.56 ± 2.03 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 10 (`<sep>`), 11 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@11 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@6 | 1 | MLP0 → V of L3H0@6 (query 11) | 0.83 ± 0.10 | carries | 0.00 / 0.91 / 0.09 |
| K of L3H0@6 (query 11) | 0 | initial | 0.33 ± 0.11 | partial | 0.91 / 0.08 / 0.02 |
| V of L3H0@6 (query 11) | 0 | initial | 0.30 ± 0.14 | partial | 0.31 / 0.00 / 0.69 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.07 ± 0.02 | 0.07 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.02 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.08 ± 0.09 | 0.08 ± 0.09 | 0.02 ± 0.03 |
| 3 | the shared verb (position 8) | 0.15 ± 0.07 | 0.00 ± 0.00 | 0.15 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.07 |
| 3 | the swapped word (position 6) | 0.33 ± 0.11 | 0.00 ± 0.00 | 0.33 ± 0.11 | 0.30 ± 0.14 | 0.00 ± 0.00 | 0.30 ± 0.14 | 0.36 ± 0.11 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.30 ± 0.11 | partial | 0.94 / 0.06 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.62 ± 0.13 | carries | 0.00 / 0.16 / 0.84 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.30 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.75 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 11) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 11) | 0.00 ± 0.00 | +0.02 | +0.02 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 11) | 0.00 ± 0.00 | +3.46 | +1.86 | -1.60 | -0.00 | -0.02 | +0.01 | -1.59 | – | – | – | – | – | – |
| K of L1H1@8 (query 11) | 0.00 ± 0.00 | +2.21 | +2.32 | +0.11 | -0.00 | +0.00 | +0.01 | +0.11 | – | – | – | – | – | – |
| K of L2H0@8 (query 11) | 0.00 ± 0.00 | -0.93 | -0.03 | +0.89 | +0.00 | +0.02 | +0.03 | +0.72 | +0.26 | +0.01 | -0.23 | – | – | – |
| K of L2H1@8 (query 11) | 0.07 ± 0.02 | +3.40 | +9.32 | +5.92 | -0.00 | -0.00 | -0.04 | +0.91 | +3.45 | +0.36 | +0.78 | – | – | – |
| K of L3H0@8 (query 11) | 0.15 ± 0.07 | +5.70 | +14.63 | +8.93 | -0.00 | +0.02 | +0.01 | +1.53 | +2.72 | -0.07 | +0.21 | +4.11 | +0.09 | +0.16 |
| K of L3H1@8 (query 11) | 0.00 ± 0.00 | -6.81 | -2.26 | +4.54 | +0.00 | +0.01 | +0.01 | +0.88 | +0.86 | +0.12 | +1.75 | -0.38 | +0.07 | +0.99 |
| K of L0H0@6 (query 11) | 0.00 ± 0.00 | +0.04 | -0.39 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 11) | 0.00 ± 0.00 | -0.01 | -0.36 | -0.35 | -0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 11) | 0.00 ± 0.00 | -0.62 | -3.92 | -3.31 | +0.00 | +0.00 | +0.02 | -3.32 | – | – | – | – | – | – |
| K of L1H1@6 (query 11) | 0.00 ± 0.00 | +1.82 | +0.68 | -1.13 | -0.01 | +0.01 | +0.01 | -1.12 | – | – | – | – | – | – |
| K of L2H0@6 (query 11) | 0.00 ± 0.00 | +0.46 | -0.08 | -0.54 | -0.00 | +0.01 | +0.05 | -1.13 | +0.02 | +0.06 | +0.50 | – | – | – |
| K of L2H1@6 (query 11) | 0.02 ± 0.02 | +10.03 | +4.15 | -5.88 | -0.03 | -0.01 | -0.07 | -6.64 | +0.16 | +0.69 | +0.13 | – | – | – |
| K of L3H0@6 (query 11) | 0.33 ± 0.11 | +15.46 | +4.26 | -11.20 | +0.04 | +0.02 | +0.04 | -5.27 | +0.06 | +0.46 | +0.91 | +0.70 | -0.04 | -7.98 |
| K of L3H1@6 (query 11) | 0.00 ± 0.00 | -2.46 | -0.20 | +2.26 | +0.01 | -0.00 | -0.01 | +2.11 | -0.06 | +0.20 | -0.40 | -0.15 | +0.00 | +0.74 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@6 (query 11)**: node patch 0.33 ± 0.11; attention score +15.46 in the original, +4.26 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.03 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.00 | -0% |
| MLP0 | 0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -5.27 ± 0.54 | +47% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.06 ± 0.04 | -1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.46 ± 0.13 | -4% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.91 ± 0.18 | -8% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.70 ± 0.17 | -6% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.02 | +0% |
| MLP2 | 0.07 ± 0.04 | none | 1.00 / 0.00 / 0.00 | -7.98 ± 0.51 | +71% |

**V of L3H0@6 (query 11)**: node patch 0.30 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.30 ± 0.15 | partial | 0.19 / 0.02 / 0.80 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

**MLP3@11**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.54 ± 0.06 | carries | 0.25 / 0.75 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.74 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP0@6**: node patch 0.83 ± 0.10.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.79 ± 0.14 | carries | 0.00 / 0.88 / 0.12 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 25 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@6 (query 11): 0.33 ± 0.11
- V of L3H0@6 (query 11): 0.30 ± 0.14
  - edge from MLP0: 0.30 ± 0.15; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@6: 0.83 ± 0.10
      - edge from emb: 0.79 ± 0.14; a path ends here
- MLP3@11: 0.99 ± 0.00
  - edge from L2H1: 0.54 ± 0.06; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2
  - edge from L3H0: 0.74 ± 0.03; it becomes 23 receivers (12 new, 11 already in the exploration), 21 below 0.2
    - K of L3H0@6 (query 11): 0.33 ± 0.11 (already in the exploration: an initial receiver)
    - V of L3H0@6 (query 11): 0.30 ± 0.14 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.7e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_bare_adj_into_verb_offset0_m2](paths_C3_bare_adj_into_verb_offset0_m2.png)

![paths_C3_bare_adj_into_verb_offset0_m2_edges](paths_C3_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.87 ± 0.04 in the original, +8.54 ± 0.10 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.46 ± 0.12 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.07 | 0.47 ± 0.12 | 0.46 ± 0.12 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.95 ± 0.03 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.09 ± 0.05 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.04 ± 0.07 | none | – |
| L1H0: Q, and K and V at every source position | 7 | -0.02 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.07 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.66 ± 0.10 | carries | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | +0.06 | -0.36 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | -0.02 | -0.34 | -0.32 | -0.32 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | -5.86 | -12.11 | -6.24 | +0.00 | -0.06 | -0.05 | -6.16 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | +2.40 | +0.75 | -1.65 | -0.02 | +0.01 | -0.01 | -1.61 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -1.90 | -4.22 | -2.32 | -0.02 | -0.03 | -0.05 | -1.96 | +0.00 | -0.67 | +0.46 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | -2.69 | -1.62 | +1.06 | +0.02 | -0.01 | +0.04 | +0.38 | +0.05 | -0.69 | +1.31 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | -4.27 | -7.69 | -3.42 | +0.01 | -0.10 | -0.02 | -3.54 | +0.04 | +0.10 | -0.06 | -0.07 | -0.00 | -0.49 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | -0.37 | -11.01 | -10.64 | -0.05 | +0.02 | +0.09 | -1.20 | -0.03 | -0.12 | -2.73 | +0.05 | +0.02 | -7.54 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@8**: node patch 0.46 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.03 ± 0.06 | none | – |

**MLP3@8**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.01 ± 0.00 | none | – |
| L2H0 | -0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.12 ± 0.02 | none | – |
| L3H0 | 0.07 ± 0.00 | none | – |
| L3H1 | 0.65 ± 0.09 | carries | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@8: 0.46 ± 0.12
- MLP3@8: 0.98 ± 0.00
  - edge from L3H1: 0.65 ± 0.09; it becomes 19 receivers (12 new, 7 already in the exploration), 19 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 8e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 8e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.72 ± 1.96 in the original, +15.49 ± 1.99 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 12 (`<sep>`), 13 (head-final word), 14 (head-final word), 16 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.03 ± 0.03 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.04 ± 0.04 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.17 ± 0.03 |
| 3 | the shared verb (position 10) | 0.05 ± 0.04 | 0.00 ± 0.00 | 0.05 ± 0.04 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.05 ± 0.04 |
| 3 | the swapped word (position 8) | 0.10 ± 0.09 | 0.00 ± 0.00 | 0.10 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.32 ± 0.08 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.09 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.75 ± 0.08 | carries | 0.02 / 0.98 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.29 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 0.66 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 16) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 16) | 0.00 ± 0.00 | +0.02 | +0.02 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 16) | 0.00 ± 0.00 | +2.00 | +3.30 | +1.30 | -0.00 | +0.02 | -0.02 | +1.30 | – | – | – | – | – | – |
| K of L1H1@10 (query 16) | 0.00 ± 0.00 | +2.16 | +2.03 | -0.13 | +0.00 | +0.00 | -0.00 | -0.12 | – | – | – | – | – | – |
| K of L2H0@10 (query 16) | 0.00 ± 0.00 | +0.10 | -1.01 | -1.11 | +0.00 | -0.02 | -0.03 | -1.00 | -0.45 | +0.00 | +0.28 | – | – | – |
| K of L2H1@10 (query 16) | 0.03 ± 0.03 | +11.04 | +3.26 | -7.78 | +0.00 | -0.00 | +0.04 | -1.28 | -5.01 | -0.33 | -1.68 | – | – | – |
| K of L3H0@10 (query 16) | 0.05 ± 0.04 | +18.16 | +6.71 | -11.46 | +0.00 | -0.02 | -0.01 | -1.71 | -3.25 | -0.03 | -0.98 | -4.95 | -0.07 | -0.31 |
| K of L3H1@10 (query 16) | 0.00 ± 0.00 | -0.77 | -5.90 | -5.13 | +0.00 | -0.00 | +0.01 | -0.95 | -1.40 | -0.21 | -1.43 | -1.02 | -0.06 | -0.18 |
| K of L0H0@8 (query 16) | 0.00 ± 0.00 | -0.36 | +0.08 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 16) | 0.00 ± 0.00 | -0.32 | +0.02 | +0.34 | +0.34 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 16) | 0.00 ± 0.00 | -2.81 | -0.14 | +2.66 | +0.01 | -0.01 | -0.00 | +2.67 | – | – | – | – | – | – |
| K of L1H1@8 (query 16) | 0.00 ± 0.00 | +0.48 | +1.72 | +1.23 | +0.02 | -0.00 | -0.00 | +1.23 | – | – | – | – | – | – |
| K of L2H0@8 (query 16) | 0.00 ± 0.00 | -0.01 | +0.56 | +0.58 | +0.00 | -0.01 | -0.04 | +1.09 | -0.01 | -0.09 | -0.33 | – | – | – |
| K of L2H1@8 (query 16) | 0.04 ± 0.04 | +4.84 | +11.89 | +7.06 | +0.04 | +0.01 | +0.07 | +7.31 | -0.05 | -0.93 | +0.70 | – | – | – |
| K of L3H0@8 (query 16) | 0.10 ± 0.09 | +4.46 | +18.65 | +14.19 | -0.02 | -0.01 | -0.03 | +5.59 | -0.03 | -0.75 | +0.17 | -0.47 | +0.05 | +9.90 |
| K of L3H1@8 (query 16) | 0.00 ± 0.00 | +1.03 | -0.35 | -1.38 | -0.01 | +0.01 | +0.02 | -0.38 | +0.02 | -0.42 | +0.42 | -0.10 | +0.01 | -0.79 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@16**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.53 ± 0.05 | carries | 0.36 / 0.64 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.65 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 32 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@16: 0.99 ± 0.00
  - edge from L2H1: 0.53 ± 0.05; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2
  - edge from L3H0: 0.65 ± 0.04; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.5e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_det_verb_into_adj_offset0_m2](paths_C3_det_verb_into_adj_offset0_m2.png)

![paths_C3_det_verb_into_adj_offset0_m2_edges](paths_C3_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: +8.58 ± 0.06 in the original, -8.88 ± 0.06 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@10 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| Q of L3H1@10 | 0 | initial | 0.70 ± 0.01 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.20 | 0.96 ± 0.16 | 1.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.04 ± 0.02 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.89 ± 0.02 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.03 ± 0.13 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.69 ± 0.39 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | -0.03 ± 0.02 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.08 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.68 ± 0.03 | carries | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | -0.34 | +0.10 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | -0.33 | +0.00 | +0.33 | +0.33 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.00 ± 0.00 | -10.13 | -5.80 | +4.33 | +0.01 | +0.02 | +0.03 | +4.25 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.01 ± 0.00 | +1.20 | +3.01 | +1.81 | +0.03 | -0.01 | -0.00 | +1.81 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -1.56 | +1.38 | +2.94 | +0.02 | +0.02 | +0.06 | +2.46 | -0.01 | +0.76 | -0.34 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | +2.33 | -1.13 | -3.46 | -0.06 | +0.01 | -0.01 | -2.49 | -0.02 | +1.40 | -2.29 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | -7.85 | +1.00 | +8.84 | +0.08 | -0.05 | -0.14 | +3.68 | +0.02 | -1.29 | +1.84 | -0.26 | +0.01 | +5.08 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | +4.93 | +12.54 | +7.61 | +0.03 | -0.05 | -0.07 | -1.10 | -0.04 | -1.28 | +2.22 | -0.19 | +0.05 | +8.85 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@10**: node patch 0.70 ± 0.01.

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

**MLP0@10**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.02 ± 0.12 | none | – |
| L0H1 | 0.65 ± 0.42 | carries | – |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.04 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.07 ± 0.00 | none | – |
| L3H0 | 0.08 ± 0.01 | none | – |
| L3H1 | 0.68 ± 0.03 | carries | – |

The recursion (depth at most 4) reached 32 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@10: 0.70 ± 0.01
- MLP0@10: 1.00 ± 0.00
  - edge from L0H1: 0.65 ± 0.42; it becomes 23 receivers (16 new, 7 already in the exploration), 23 below 0.2
- MLP3@10: 0.99 ± 0.00
  - edge from L3H1: 0.68 ± 0.03; it becomes 23 receivers (16 new, 7 already in the exploration), 22 below 0.2
    - Q of L3H1@10: 0.70 ± 0.01 (already in the exploration: an initial receiver)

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

Unpatched value of the measurement before it is normalized: +15.49 ± 1.99 in the original, -15.72 ± 1.96 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 13 (`<sep>`), 14 (head-final word), 15 (head-final word), 16 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@8 | 1 | MLP0 → V of L3H0@8 (query 16) | 0.93 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@8 (query 16) | 0 | initial | 0.47 ± 0.11 | partial | 0.58 / 0.42 / 0.00 |
| V of L3H0@8 (query 16) | 0 | initial | 0.27 ± 0.14 | partial | 0.50 / 0.00 / 0.50 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.00 ± 0.00 | 0.07 ± 0.02 | 0.07 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.02 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.09 ± 0.10 | 0.09 ± 0.10 | 0.02 ± 0.03 |
| 3 | the shared verb (position 10) | 0.16 ± 0.07 | 0.00 ± 0.00 | 0.16 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.07 |
| 3 | the swapped word (position 8) | 0.47 ± 0.11 | 0.00 ± 0.00 | 0.47 ± 0.11 | 0.27 ± 0.14 | 0.00 ± 0.00 | 0.27 ± 0.14 | 0.48 ± 0.11 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.30 ± 0.11 | partial | 0.94 / 0.06 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.67 ± 0.12 | carries | 0.00 / 0.53 / 0.47 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.34 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 0.71 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 16) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 16) | 0.00 ± 0.00 | +0.02 | +0.02 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 16) | 0.00 ± 0.00 | +3.27 | +1.98 | -1.29 | -0.00 | -0.01 | +0.02 | -1.29 | – | – | – | – | – | – |
| K of L1H1@10 (query 16) | 0.00 ± 0.00 | +2.00 | +2.12 | +0.12 | +0.00 | -0.00 | +0.01 | +0.12 | – | – | – | – | – | – |
| K of L2H0@10 (query 16) | 0.00 ± 0.00 | -1.07 | +0.03 | +1.10 | +0.00 | +0.02 | +0.03 | +0.94 | +0.43 | +0.00 | -0.43 | – | – | – |
| K of L2H1@10 (query 16) | 0.07 ± 0.02 | +3.50 | +11.34 | +7.84 | -0.00 | +0.00 | -0.04 | +1.10 | +4.76 | +0.32 | +1.20 | – | – | – |
| K of L3H0@10 (query 16) | 0.16 ± 0.07 | +7.18 | +17.88 | +10.70 | -0.00 | +0.02 | +0.01 | +1.60 | +3.04 | +0.01 | +0.71 | +4.50 | +0.08 | +0.68 |
| K of L3H1@10 (query 16) | 0.00 ± 0.00 | -6.41 | -1.40 | +5.01 | +0.00 | +0.00 | -0.01 | +0.88 | +1.43 | +0.21 | +1.42 | +0.70 | +0.06 | +0.12 |
| K of L0H0@8 (query 16) | 0.00 ± 0.00 | +0.08 | -0.36 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 16) | 0.00 ± 0.00 | +0.02 | -0.32 | -0.34 | -0.34 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 16) | 0.00 ± 0.00 | -0.02 | -2.60 | -2.58 | -0.01 | +0.02 | -0.00 | -2.59 | – | – | – | – | – | – |
| K of L1H1@8 (query 16) | 0.00 ± 0.00 | +1.72 | +0.53 | -1.19 | -0.01 | +0.00 | +0.00 | -1.18 | – | – | – | – | – | – |
| K of L2H0@8 (query 16) | 0.00 ± 0.00 | +0.46 | -0.06 | -0.52 | -0.00 | +0.01 | +0.04 | -1.02 | +0.01 | +0.09 | +0.38 | – | – | – |
| K of L2H1@8 (query 16) | 0.02 ± 0.03 | +12.17 | +5.33 | -6.84 | -0.02 | -0.01 | -0.07 | -7.03 | +0.05 | +0.77 | -0.48 | – | – | – |
| K of L3H0@8 (query 16) | 0.47 ± 0.11 | +18.59 | +3.88 | -14.71 | +0.04 | +0.02 | +0.05 | -6.09 | +0.02 | +0.66 | +0.12 | +0.53 | -0.05 | -9.91 |
| K of L3H1@8 (query 16) | 0.00 ± 0.00 | -1.23 | +0.80 | +2.03 | +0.01 | -0.01 | -0.02 | +0.95 | -0.02 | +0.44 | -0.46 | +0.10 | -0.01 | +1.22 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@8 (query 16)**: node patch 0.47 ± 0.11; attention score +18.59 in the original, +3.88 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.03 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -6.09 ± 0.57 | +41% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.02 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.66 ± 0.09 | -4% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.12 ± 0.22 | -1% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.53 ± 0.19 | -4% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.05 ± 0.02 | +0% |
| MLP2 | 0.08 ± 0.03 | none | 1.00 / 0.00 / 0.00 | -9.91 ± 0.41 | +67% |

**V of L3H0@8 (query 16)**: node patch 0.27 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.28 ± 0.15 | partial | 0.16 / 0.02 / 0.83 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

**MLP3@16**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.59 ± 0.05 | carries | 0.03 / 0.97 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.71 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP0@8**: node patch 0.93 ± 0.04.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.92 ± 0.06 | carries | 0.00 / 0.98 / 0.02 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 33 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@8 (query 16): 0.47 ± 0.11
- V of L3H0@8 (query 16): 0.27 ± 0.14
  - edge from MLP0: 0.28 ± 0.15; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@8: 0.93 ± 0.04
      - edge from emb: 0.92 ± 0.06; a path ends here
- MLP3@16: 0.99 ± 0.00
  - edge from L2H1: 0.59 ± 0.05; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2
  - edge from L3H0: 0.71 ± 0.03; it becomes 31 receivers (16 new, 15 already in the exploration), 29 below 0.2
    - K of L3H0@8 (query 16): 0.47 ± 0.11 (already in the exploration: an initial receiver)
    - V of L3H0@8 (query 16): 0.27 ± 0.14 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_det_adj_into_verb_offset0_m2](paths_C3_det_adj_into_verb_offset0_m2.png)

![paths_C3_det_adj_into_verb_offset0_m2_edges](paths_C3_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: -8.88 ± 0.06 in the original, +8.58 ± 0.06 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@10 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@10 | 0 | initial | 0.41 ± 0.12 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.02 | 0.17 ± 0.09 | 0.43 ± 0.13 | 0.41 ± 0.12 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.96 ± 0.02 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.09 ± 0.06 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.02 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.17 ± 0.08 | none | – |
| L1H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.06 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.83 ± 0.09 | carries | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | +0.10 | -0.34 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | +0.00 | -0.33 | -0.33 | -0.33 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.00 ± 0.00 | -7.37 | -12.08 | -4.72 | -0.00 | -0.04 | -0.05 | -4.65 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | +2.26 | +0.27 | -1.99 | -0.02 | +0.01 | -0.01 | -1.96 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -1.94 | -3.68 | -1.74 | -0.01 | -0.03 | -0.04 | -1.48 | -0.00 | -0.85 | +0.72 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | -2.48 | -0.83 | +1.65 | +0.02 | -0.02 | +0.04 | +0.91 | +0.01 | -0.66 | +1.37 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | -5.05 | -7.21 | -2.16 | +0.01 | -0.07 | -0.01 | -2.60 | +0.00 | -0.02 | +0.10 | -0.10 | -0.00 | -0.06 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | +0.06 | -12.01 | -12.07 | -0.05 | +0.02 | +0.09 | -2.23 | +0.01 | +0.10 | -2.83 | +0.16 | +0.04 | -8.20 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@10**: node patch 0.41 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.02 | none | – |
| L0H1 | 0.17 ± 0.08 | none | – |

**MLP3@10**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | -0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.09 ± 0.01 | none | – |
| L3H0 | 0.05 ± 0.01 | none | – |
| L3H1 | 0.82 ± 0.09 | carries | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@10: 0.41 ± 0.12
- MLP3@10: 0.98 ± 0.00
  - edge from L3H1: 0.82 ± 0.09; it becomes 23 receivers (16 new, 7 already in the exploration), 23 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 7.9e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 8.1e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.88 ± 2.03 in the original, +15.60 ± 2.01 in the counterfactual. Source positions: 5 (swapped word), 6, 7 (shared verb), 10 (`<sep>`), 12 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.02 |
| 2 | the swapped word (position 5) | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.03 |
| 3 | the shared verb (position 7) | 0.17 ± 0.09 | 0.00 ± 0.00 | 0.17 ± 0.09 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.17 ± 0.09 |
| 3 | the swapped word (position 5) | 0.09 ± 0.08 | 0.00 ± 0.00 | 0.09 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.28 ± 0.08 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.22 ± 0.10 | partial | 0.77 / 0.00 / 0.23 |
| All layers: K and V of all heads at the swapped word | 16 | 0.69 ± 0.11 | carries | 0.05 / 0.95 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.25 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.65 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 5), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 12) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 12) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 12) | 0.00 ± 0.00 | -0.34 | +1.25 | +1.59 | -0.00 | +0.02 | -0.01 | +1.58 | – | – | – | – | – | – |
| K of L1H1@7 (query 12) | 0.00 ± 0.00 | +1.74 | +2.32 | +0.58 | -0.00 | +0.00 | -0.00 | +0.58 | – | – | – | – | – | – |
| K of L2H0@7 (query 12) | 0.00 ± 0.00 | +0.57 | -0.56 | -1.13 | -0.00 | -0.02 | -0.03 | -0.67 | -0.03 | +0.05 | -0.46 | – | – | – |
| K of L2H1@7 (query 12) | 0.01 ± 0.02 | +10.23 | +7.18 | -3.05 | -0.00 | +0.01 | +0.05 | -0.15 | -0.16 | -0.30 | -2.38 | – | – | – |
| K of L3H0@7 (query 12) | 0.17 ± 0.09 | +13.25 | +1.70 | -11.55 | -0.00 | -0.02 | -0.01 | -1.21 | -0.12 | +0.37 | -2.42 | -6.25 | -0.01 | -1.90 |
| K of L3H1@7 (query 12) | 0.00 ± 0.00 | -0.61 | -2.11 | -1.50 | +0.00 | -0.01 | -0.01 | -0.84 | +0.05 | -0.26 | -0.20 | +0.70 | -0.04 | -1.03 |
| K of L0H0@5 (query 12) | 0.00 ± 0.00 | -0.42 | +0.01 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 12) | 0.00 ± 0.00 | -0.35 | -0.02 | +0.33 | +0.33 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 12) | 0.00 ± 0.00 | -4.45 | -2.37 | +2.08 | +0.00 | +0.00 | -0.02 | +2.10 | – | – | – | – | – | – |
| K of L1H1@5 (query 12) | 0.00 ± 0.00 | -0.17 | +1.36 | +1.53 | +0.02 | -0.00 | -0.00 | +1.52 | – | – | – | – | – | – |
| K of L2H0@5 (query 12) | 0.00 ± 0.00 | +0.12 | +1.18 | +1.06 | +0.00 | -0.01 | -0.05 | +1.47 | -0.00 | -0.23 | -0.10 | – | – | – |
| K of L2H1@5 (query 12) | 0.03 ± 0.04 | +3.19 | +10.94 | +7.75 | +0.03 | +0.01 | +0.08 | +7.25 | -0.00 | -0.64 | +1.12 | – | – | – |
| K of L3H0@5 (query 12) | 0.09 ± 0.08 | +3.18 | +13.56 | +10.38 | -0.03 | -0.02 | -0.03 | +3.32 | -0.00 | -0.34 | +0.78 | +0.40 | +0.01 | +6.37 |
| K of L3H1@5 (query 12) | 0.00 ± 0.00 | +1.21 | -1.53 | -2.75 | -0.01 | -0.01 | +0.00 | -1.07 | -0.01 | -0.73 | -0.12 | +0.12 | +0.00 | -0.60 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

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
| L2H1 | 0.48 ± 0.05 | partial | 0.64 / 0.36 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.65 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 20 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@12: 0.99 ± 0.00
  - edge from L2H1: 0.48 ± 0.05; it becomes 21 receivers (10 new, 11 already in the exploration), 21 below 0.2
  - edge from L3H0: 0.65 ± 0.04; it becomes 21 receivers (10 new, 11 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.8e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.60 ± 2.01 in the original, -15.88 ± 2.03 in the counterfactual. Source positions: 5 (swapped word), 6, 7 (shared verb), 9 (`<sep>`), 10 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@5 | 1 | MLP0 → K of L2H1@5 (query 10) | 0.91 ± 0.09 | carries | 0.00 / 1.00 / 0.00 |
| V of L3H0@5 (query 10) | 0 | initial | 0.28 ± 0.14 | partial | 0.34 / 0.00 / 0.66 |
| K of L3H0@7 (query 10) | 0 | initial | 0.28 ± 0.11 | partial | 0.95 / 0.05 / 0.00 |
| K of L2H1@5 (query 10) | 0 | initial | 0.22 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| K of L3H0@5 (query 10) | 0 | initial | 0.22 ± 0.11 | partial | 0.91 / 0.02 / 0.08 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.08 ± 0.02 | 0.08 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.02 |
| 2 | the swapped word (position 5) | 0.00 ± 0.00 | 0.22 ± 0.05 | 0.22 ± 0.05 | 0.00 ± 0.00 | 0.09 ± 0.10 | 0.09 ± 0.10 | 0.22 ± 0.05 |
| 3 | the shared verb (position 7) | 0.28 ± 0.11 | 0.00 ± 0.00 | 0.28 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.27 ± 0.10 |
| 3 | the swapped word (position 5) | 0.22 ± 0.11 | 0.00 ± 0.00 | 0.22 ± 0.11 | 0.28 ± 0.14 | 0.00 ± 0.00 | 0.28 ± 0.14 | 0.26 ± 0.12 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.44 ± 0.12 | partial | 0.66 / 0.34 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.68 ± 0.12 | carries | 0.03 / 0.69 / 0.28 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.08 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.36 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.75 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | -0.08 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 5), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 10) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 10) | 0.00 ± 0.00 | +0.03 | +0.03 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 10) | 0.00 ± 0.00 | +1.42 | -0.00 | -1.42 | -0.00 | -0.02 | +0.02 | -1.41 | – | – | – | – | – | – |
| K of L1H1@7 (query 10) | 0.00 ± 0.00 | +2.21 | +1.68 | -0.53 | +0.00 | -0.00 | +0.00 | -0.53 | – | – | – | – | – | – |
| K of L2H0@7 (query 10) | 0.00 ± 0.00 | -0.66 | +0.51 | +1.17 | -0.00 | +0.02 | +0.03 | +0.67 | +0.02 | -0.04 | +0.44 | – | – | – |
| K of L2H1@7 (query 10) | 0.08 ± 0.02 | +7.16 | +10.75 | +3.59 | -0.00 | -0.00 | -0.05 | +0.48 | +0.19 | +0.12 | +2.97 | – | – | – |
| K of L3H0@7 (query 10) | 0.28 ± 0.11 | +1.63 | +13.33 | +11.70 | -0.00 | +0.02 | +0.01 | +1.51 | +0.13 | -0.35 | +2.04 | +6.11 | +0.01 | +2.03 |
| K of L3H1@7 (query 10) | 0.00 ± 0.00 | -2.43 | -1.18 | +1.25 | +0.00 | +0.01 | +0.01 | +1.18 | -0.05 | +0.19 | +0.24 | -1.60 | +0.04 | +1.07 |
| K of L0H0@5 (query 10) | 0.00 ± 0.00 | +0.01 | -0.43 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 10) | 0.00 ± 0.00 | -0.03 | -0.37 | -0.34 | -0.34 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 10) | 0.00 ± 0.00 | -2.00 | -4.07 | -2.07 | -0.00 | +0.00 | +0.02 | -2.09 | – | – | – | – | – | – |
| K of L1H1@5 (query 10) | 0.00 ± 0.00 | +1.33 | -0.17 | -1.50 | -0.01 | +0.00 | +0.00 | -1.49 | – | – | – | – | – | – |
| K of L2H0@5 (query 10) | 0.00 ± 0.00 | +1.08 | +0.15 | -0.92 | -0.00 | +0.01 | +0.05 | -1.34 | +0.00 | +0.20 | +0.17 | – | – | – |
| K of L2H1@5 (query 10) | 0.22 ± 0.05 | +11.48 | +4.20 | -7.27 | -0.01 | -0.00 | -0.08 | -6.57 | +0.00 | +0.13 | -0.68 | – | – | – |
| K of L3H0@5 (query 10) | 0.22 ± 0.11 | +13.55 | +4.27 | -9.28 | +0.05 | +0.02 | +0.04 | -2.91 | +0.00 | +0.04 | -0.17 | -0.48 | -0.01 | -5.65 |
| K of L3H1@5 (query 10) | 0.00 ± 0.00 | -2.49 | +0.70 | +3.19 | +0.02 | +0.00 | -0.00 | +1.92 | +0.01 | +0.74 | +0.22 | -0.07 | +0.00 | +0.67 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H1@5 (query 10)**: node patch 0.22 ± 0.05; attention score +11.48 in the original, +4.20 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.02 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.08 ± 0.00 | +1% |
| MLP0 | 0.21 ± 0.05 | partial | 1.00 / 0.00 / 0.00 | -6.57 ± 0.53 | +90% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.13 ± 0.15 | -2% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.68 ± 0.22 | +9% |

**K of L3H0@5 (query 10)**: node patch 0.22 ± 0.11; attention score +13.55 in the original, +4.27 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.03 | -1% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.91 ± 0.52 | +31% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.13 | -0% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.17 ± 0.20 | +2% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.48 ± 0.10 | +5% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | +0% |
| MLP2 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 | -5.65 ± 0.51 | +61% |

**K of L3H0@7 (query 10)**: node patch 0.28 ± 0.11; attention score +1.63 in the original, +13.33 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.51 ± 0.17 | +13% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.13 ± 0.13 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.35 ± 0.07 | -3% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.04 ± 0.20 | +17% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.11 ± 0.32 | +52% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.01 | +0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.03 ± 0.35 | +17% |

**V of L3H0@5 (query 10)**: node patch 0.28 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.29 ± 0.16 | partial | 0.17 / 0.00 / 0.83 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.03 ± 0.03 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.60 ± 0.05 | carries | 0.05 / 0.95 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.74 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.08 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP0@5**: node patch 0.91 ± 0.09.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.90 ± 0.10 | carries | 0.00 / 0.97 / 0.03 |
| L0H0 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 21 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H1@5 (query 10): 0.22 ± 0.05
  - edge from MLP0: 0.21 ± 0.05; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@5: 0.91 ± 0.09
      - edge from emb: 0.90 ± 0.10; a path ends here
- K of L3H0@5 (query 10): 0.22 ± 0.11
- K of L3H0@7 (query 10): 0.28 ± 0.11
- V of L3H0@5 (query 10): 0.28 ± 0.14
  - edge from MLP0: 0.29 ± 0.16; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP0@5: 0.91 ± 0.09 (already in the exploration: reached through another edge)
- MLP3@10: 0.99 ± 0.00
  - edge from L2H1: 0.60 ± 0.05; it becomes 21 receivers (10 new, 11 already in the exploration), 20 below 0.2
    - K of L2H1@5 (query 10): 0.22 ± 0.05 (already in the exploration: an initial receiver)
  - edge from L3H0: 0.74 ± 0.03; it becomes 21 receivers (10 new, 11 already in the exploration), 18 below 0.2
    - K of L3H0@5 (query 10): 0.22 ± 0.11 (already in the exploration: an initial receiver)
    - K of L3H0@7 (query 10): 0.28 ± 0.11 (already in the exploration: an initial receiver)
    - V of L3H0@5 (query 10): 0.28 ± 0.14 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): MLP0 → K of L2H1@5 (query 10) 0.206 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.8e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.88 ± 2.02 in the original, +15.78 ± 2.00 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 12 (`<sep>`), 13 (head-final word), 14 (head-final word), 16 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.02 | 0.01 ± 0.03 |
| 2 | the swapped word (position 7) | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.03 |
| 3 | the shared verb (position 9) | 0.09 ± 0.06 | 0.00 ± 0.00 | 0.09 ± 0.06 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.09 ± 0.06 |
| 3 | the swapped word (position 7) | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.18 ± 0.09 | none | 0.83 / 0.00 / 0.17 |
| All layers: K and V of all heads at the swapped word | 16 | 0.54 ± 0.12 | carries | 0.36 / 0.64 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.27 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 0.64 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 16) | 0.00 ± 0.00 | +0.11 | +0.11 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 16) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 16) | 0.00 ± 0.00 | +1.18 | +2.51 | +1.32 | -0.00 | +0.02 | -0.01 | +1.32 | – | – | – | – | – | – |
| K of L1H1@9 (query 16) | 0.00 ± 0.00 | +1.74 | +2.18 | +0.44 | -0.00 | +0.00 | -0.00 | +0.44 | – | – | – | – | – | – |
| K of L2H0@9 (query 16) | 0.00 ± 0.00 | +0.58 | -0.82 | -1.40 | +0.00 | -0.02 | -0.03 | -0.91 | -0.03 | +0.09 | -0.52 | – | – | – |
| K of L2H1@9 (query 16) | 0.01 ± 0.02 | +11.71 | +6.61 | -5.10 | -0.00 | +0.00 | +0.05 | -0.87 | -0.20 | -0.30 | -3.63 | – | – | – |
| K of L3H0@9 (query 16) | 0.09 ± 0.06 | +16.09 | +2.78 | -13.32 | +0.00 | -0.02 | -0.01 | -1.41 | -0.13 | +0.26 | -3.12 | -6.72 | -0.01 | -2.12 |
| K of L3H1@9 (query 16) | 0.00 ± 0.00 | +0.09 | -2.18 | -2.26 | +0.00 | -0.01 | -0.00 | -0.47 | +0.01 | -0.28 | -0.30 | -0.22 | -0.03 | -1.10 |
| K of L0H0@7 (query 16) | 0.00 ± 0.00 | -0.38 | +0.07 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 16) | 0.00 ± 0.00 | -0.31 | +0.03 | +0.34 | +0.34 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 16) | 0.00 ± 0.00 | -2.49 | -0.34 | +2.15 | +0.01 | -0.01 | +0.00 | +2.15 | – | – | – | – | – | – |
| K of L1H1@7 (query 16) | 0.00 ± 0.00 | -0.14 | +1.42 | +1.55 | +0.02 | -0.00 | -0.00 | +1.55 | – | – | – | – | – | – |
| K of L2H0@7 (query 16) | 0.00 ± 0.00 | -0.03 | +1.04 | +1.07 | +0.00 | -0.01 | -0.05 | +1.48 | -0.00 | -0.23 | -0.10 | – | – | – |
| K of L2H1@7 (query 16) | 0.03 ± 0.04 | +3.67 | +12.37 | +8.69 | +0.04 | +0.01 | +0.07 | +8.29 | -0.00 | -0.76 | +1.13 | – | – | – |
| K of L3H0@7 (query 16) | 0.03 ± 0.04 | +2.67 | +15.66 | +12.99 | -0.03 | -0.01 | -0.04 | +4.47 | -0.00 | -0.55 | +0.96 | +0.73 | +0.03 | +7.34 |
| K of L3H1@7 (query 16) | 0.00 ± 0.00 | +2.28 | -0.08 | -2.36 | -0.00 | +0.00 | +0.02 | -0.54 | -0.00 | -0.61 | -0.13 | +0.15 | +0.01 | -0.97 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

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
| L2H1 | 0.50 ± 0.05 | partial | 0.50 / 0.50 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.64 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 28 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@16: 0.99 ± 0.00
  - edge from L2H1: 0.50 ± 0.05; it becomes 29 receivers (14 new, 15 already in the exploration), 29 below 0.2
  - edge from L3H0: 0.64 ± 0.04; it becomes 29 receivers (14 new, 15 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.7e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.78 ± 2.00 in the original, -15.88 ± 2.02 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 11 (`<sep>`), 12 (head-final word), 13 (head-final word), 14 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@14 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@7 | 1 | MLP0 → V of L3H0@7 (query 14) | 0.99 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@9 (query 14) | 0 | initial | 0.37 ± 0.11 | partial | 0.84 / 0.16 / 0.00 |
| V of L3H0@7 (query 14) | 0 | initial | 0.26 ± 0.14 | partial | 0.41 / 0.00 / 0.59 |
| K of L3H0@7 (query 14) | 0 | initial | 0.21 ± 0.10 | partial | 1.00 / 0.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.00 ± 0.00 | 0.09 ± 0.03 | 0.09 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.02 |
| 2 | the swapped word (position 7) | 0.00 ± 0.00 | 0.13 ± 0.05 | 0.13 ± 0.05 | 0.00 ± 0.00 | 0.08 ± 0.09 | 0.09 ± 0.09 | 0.14 ± 0.05 |
| 3 | the shared verb (position 9) | 0.37 ± 0.11 | 0.00 ± 0.00 | 0.37 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.36 ± 0.10 |
| 3 | the swapped word (position 7) | 0.21 ± 0.10 | 0.00 ± 0.00 | 0.21 ± 0.10 | 0.26 ± 0.14 | 0.00 ± 0.00 | 0.26 ± 0.14 | 0.23 ± 0.10 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.54 ± 0.12 | carries | 0.34 / 0.66 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.64 ± 0.14 | carries | 0.02 / 0.38 / 0.61 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.36 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 0.73 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | -0.08 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 14) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 14) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 14) | 0.00 ± 0.00 | +2.56 | +1.26 | -1.30 | -0.00 | -0.02 | +0.01 | -1.29 | – | – | – | – | – | – |
| K of L1H1@9 (query 14) | 0.00 ± 0.00 | +2.20 | +1.77 | -0.43 | -0.00 | -0.00 | +0.00 | -0.43 | – | – | – | – | – | – |
| K of L2H0@9 (query 14) | 0.00 ± 0.00 | -1.06 | +0.32 | +1.38 | -0.00 | +0.02 | +0.03 | +0.87 | +0.03 | -0.09 | +0.50 | – | – | – |
| K of L2H1@9 (query 14) | 0.09 ± 0.03 | +6.56 | +12.45 | +5.89 | -0.00 | +0.00 | -0.04 | +1.17 | +0.23 | +0.35 | +4.33 | – | – | – |
| K of L3H0@9 (query 14) | 0.37 ± 0.11 | +3.46 | +16.84 | +13.38 | +0.00 | +0.02 | +0.01 | +1.56 | +0.14 | -0.21 | +2.89 | +6.39 | +0.02 | +2.41 |
| K of L3H1@9 (query 14) | 0.00 ± 0.00 | -2.79 | -0.47 | +2.32 | +0.00 | +0.00 | -0.00 | +0.53 | -0.01 | +0.27 | +0.21 | +0.04 | +0.02 | +1.10 |
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | +0.07 | -0.37 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | +0.03 | -0.32 | -0.35 | -0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | -0.28 | -2.43 | -2.15 | -0.01 | +0.01 | -0.00 | -2.16 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | +1.45 | -0.14 | -1.58 | -0.01 | +0.00 | +0.00 | -1.57 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.00 ± 0.00 | +0.82 | -0.26 | -1.08 | -0.00 | +0.01 | +0.05 | -1.41 | +0.00 | +0.20 | +0.09 | – | – | – |
| K of L2H1@7 (query 14) | 0.13 ± 0.05 | +13.15 | +3.79 | -9.36 | -0.03 | -0.01 | -0.07 | -8.78 | -0.00 | +0.63 | -1.06 | – | – | – |
| K of L3H0@7 (query 14) | 0.21 ± 0.10 | +16.54 | +2.62 | -13.92 | +0.04 | +0.02 | +0.05 | -5.24 | +0.00 | +0.54 | -0.75 | -0.81 | -0.03 | -7.83 |
| K of L3H1@7 (query 14) | 0.00 ± 0.00 | -0.98 | +1.60 | +2.58 | +0.00 | -0.01 | -0.02 | +0.92 | +0.00 | +0.75 | +0.09 | -0.15 | -0.01 | +1.24 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@7 (query 14)**: node patch 0.21 ± 0.10; attention score +16.54 in the original, +2.62 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.03 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -5.24 ± 0.47 | +38% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.54 ± 0.10 | -4% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.75 ± 0.18 | +5% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.81 ± 0.13 | +6% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.02 | +0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -7.83 ± 0.38 | +56% |

**K of L3H0@9 (query 14)**: node patch 0.37 ± 0.11; attention score +3.46 in the original, +16.84 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.56 ± 0.19 | +12% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.14 ± 0.13 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.21 ± 0.10 | -2% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.89 ± 0.22 | +22% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.39 ± 0.30 | +48% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | +0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.41 ± 0.32 | +18% |

**V of L3H0@7 (query 14)**: node patch 0.26 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.27 ± 0.15 | partial | 0.12 / 0.00 / 0.88 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.61 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.73 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP0@7**: node patch 0.99 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.99 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L0H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 29 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@7 (query 14): 0.21 ± 0.10
- K of L3H0@9 (query 14): 0.37 ± 0.11
- V of L3H0@7 (query 14): 0.26 ± 0.14
  - edge from MLP0: 0.27 ± 0.15; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@7: 0.99 ± 0.02
      - edge from emb: 0.99 ± 0.03; a path ends here
- MLP3@14: 0.99 ± 0.00
  - edge from L2H1: 0.61 ± 0.05; it becomes 29 receivers (14 new, 15 already in the exploration), 29 below 0.2
  - edge from L3H0: 0.73 ± 0.03; it becomes 29 receivers (14 new, 15 already in the exploration), 26 below 0.2
    - K of L3H0@7 (query 14): 0.21 ± 0.10 (already in the exploration: an initial receiver)
    - K of L3H0@9 (query 14): 0.37 ± 0.11 (already in the exploration: an initial receiver)
    - V of L3H0@7 (query 14): 0.26 ± 0.14 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.5e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.80 ± 2.17 in the original, +15.72 ± 1.98 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 11 (`<sep>`), 12 (head-final word), 14 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@14 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.03 ± 0.04 |
| 2 | the swapped word (position 7) | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.11 ± 0.03 |
| 3 | the shared verb (position 9) | 0.06 ± 0.05 | 0.00 ± 0.00 | 0.06 ± 0.05 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.06 ± 0.05 |
| 3 | the swapped word (position 7) | 0.13 ± 0.12 | 0.00 ± 0.00 | 0.13 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.39 ± 0.16 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.22 ± 0.12 | partial | 0.69 / 0.00 / 0.31 |
| All layers: K and V of all heads at the swapped word | 16 | 0.61 ± 0.15 | carries | 0.27 / 0.73 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.25 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 0.75 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 14) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 14) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 14) | 0.00 ± 0.00 | +2.93 | +3.73 | +0.79 | +0.00 | +0.02 | -0.01 | +0.79 | – | – | – | – | – | – |
| K of L1H1@9 (query 14) | 0.00 ± 0.00 | +2.60 | +2.47 | -0.12 | -0.00 | +0.00 | -0.00 | -0.12 | – | – | – | – | – | – |
| K of L2H0@9 (query 14) | 0.00 ± 0.00 | +1.21 | -0.07 | -1.29 | -0.00 | +0.00 | -0.01 | -0.23 | -0.01 | +0.11 | -1.13 | – | – | – |
| K of L2H1@9 (query 14) | 0.03 ± 0.03 | +9.04 | +3.73 | -5.31 | +0.00 | -0.04 | -0.01 | -3.63 | +0.04 | -0.10 | -1.57 | – | – | – |
| K of L3H0@9 (query 14) | 0.06 ± 0.05 | +15.35 | +4.44 | -10.91 | +0.00 | -0.04 | -0.02 | -1.23 | +0.00 | +0.18 | -1.19 | -7.41 | -0.02 | -0.92 |
| K of L3H1@9 (query 14) | 0.00 ± 0.00 | -1.28 | -2.37 | -1.09 | +0.00 | -0.00 | -0.00 | +0.78 | +0.01 | -0.18 | -0.25 | +1.79 | -0.09 | -3.36 |
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | -0.37 | +0.07 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | -0.32 | +0.03 | +0.35 | +0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | -2.74 | +1.79 | +4.52 | +0.00 | -0.01 | -0.01 | +4.55 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | +0.83 | +2.49 | +1.66 | +0.02 | -0.00 | +0.00 | +1.65 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.00 ± 0.00 | -0.65 | +1.78 | +2.43 | +0.01 | -0.01 | -0.00 | +2.36 | -0.08 | -0.05 | +0.21 | – | – | – |
| K of L2H1@7 (query 14) | 0.02 ± 0.02 | +6.68 | +9.12 | +2.45 | +0.05 | -0.01 | -0.01 | +0.95 | +0.28 | -0.72 | +1.74 | – | – | – |
| K of L3H0@7 (query 14) | 0.13 ± 0.12 | +1.06 | +15.85 | +14.78 | -0.01 | -0.01 | -0.04 | +4.64 | +0.05 | -0.54 | +0.74 | -0.07 | +0.25 | +9.91 |
| K of L3H1@7 (query 14) | 0.00 ± 0.00 | -3.73 | -3.21 | +0.52 | -0.02 | +0.01 | +0.02 | -0.75 | +0.09 | -0.28 | -0.25 | +0.20 | -0.19 | +1.88 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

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
| L2H1 | 0.48 ± 0.05 | partial | 0.59 / 0.41 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.74 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 28 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@14: 0.99 ± 0.00
  - edge from L2H1: 0.48 ± 0.05; it becomes 27 receivers (14 new, 13 already in the exploration), 27 below 0.2
  - edge from L3H0: 0.74 ± 0.04; it becomes 27 receivers (14 new, 13 already in the exploration), 27 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.9e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.7e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.72 ± 1.98 in the original, -15.80 ± 2.17 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 10 (`<sep>`), 11 (head-final word), 12 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@7 | 1 | MLP0 → V of L3H0@7 (query 12) | 0.95 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@7 (query 12) | 0 | initial | 0.36 ± 0.11 | partial | 0.92 / 0.08 / 0.00 |
| V of L3H0@7 (query 12) | 0 | initial | 0.28 ± 0.13 | partial | 0.38 / 0.00 / 0.62 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.00 ± 0.00 | 0.10 ± 0.03 | 0.10 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.11 ± 0.03 |
| 2 | the swapped word (position 7) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.06 ± 0.08 | 0.06 ± 0.08 | 0.04 ± 0.06 |
| 3 | the shared verb (position 9) | 0.19 ± 0.12 | 0.00 ± 0.00 | 0.19 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.19 ± 0.12 |
| 3 | the swapped word (position 7) | 0.36 ± 0.11 | 0.00 ± 0.00 | 0.36 ± 0.11 | 0.28 ± 0.13 | 0.00 ± 0.00 | 0.28 ± 0.13 | 0.36 ± 0.11 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.40 ± 0.18 | partial | 0.72 / 0.28 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.83 ± 0.11 | carries | 0.00 / 0.81 / 0.19 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.25 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 0.75 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 12) | 0.00 ± 0.00 | +0.11 | +0.11 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 12) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 12) | 0.00 ± 0.00 | +3.68 | +3.00 | -0.68 | -0.00 | -0.02 | +0.01 | -0.68 | – | – | – | – | – | – |
| K of L1H1@9 (query 12) | 0.00 ± 0.00 | +2.40 | +2.51 | +0.11 | +0.00 | +0.00 | +0.00 | +0.11 | – | – | – | – | – | – |
| K of L2H0@9 (query 12) | 0.00 ± 0.00 | +0.15 | +1.41 | +1.26 | +0.00 | -0.00 | +0.01 | +0.23 | +0.01 | -0.13 | +1.16 | – | – | – |
| K of L2H1@9 (query 12) | 0.10 ± 0.03 | +4.11 | +9.01 | +4.91 | +0.00 | +0.04 | +0.02 | +3.45 | -0.05 | +0.05 | +1.42 | – | – | – |
| K of L3H0@9 (query 12) | 0.19 ± 0.12 | +4.54 | +14.81 | +10.27 | -0.00 | +0.04 | +0.02 | +0.81 | -0.01 | -0.17 | +1.06 | +7.46 | +0.03 | +1.15 |
| K of L3H1@9 (query 12) | 0.00 ± 0.00 | -1.98 | -1.51 | +0.47 | +0.00 | +0.00 | +0.01 | -0.84 | -0.01 | +0.11 | +0.39 | -2.40 | +0.08 | +2.95 |
| K of L0H0@7 (query 12) | 0.00 ± 0.00 | +0.07 | -0.39 | -0.46 | -0.46 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 12) | 0.00 ± 0.00 | +0.03 | -0.32 | -0.35 | -0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 12) | 0.00 ± 0.00 | +1.85 | -2.47 | -4.32 | +0.01 | +0.01 | +0.01 | -4.34 | – | – | – | – | – | – |
| K of L1H1@7 (query 12) | 0.00 ± 0.00 | +2.41 | +0.76 | -1.65 | -0.01 | +0.00 | +0.00 | -1.64 | – | – | – | – | – | – |
| K of L2H0@7 (query 12) | 0.00 ± 0.00 | +1.77 | -0.34 | -2.11 | +0.00 | +0.01 | +0.00 | -2.15 | +0.05 | -0.04 | +0.01 | – | – | – |
| K of L2H1@7 (query 12) | 0.01 ± 0.02 | +9.10 | +6.74 | -2.37 | -0.04 | +0.01 | +0.01 | -0.88 | -0.30 | +0.53 | -1.87 | – | – | – |
| K of L3H0@7 (query 12) | 0.36 ± 0.11 | +15.45 | +1.38 | -14.08 | +0.04 | +0.02 | +0.05 | -4.68 | -0.05 | +0.29 | -0.10 | -0.02 | -0.22 | -9.38 |
| K of L3H1@7 (query 12) | 0.00 ± 0.00 | -3.94 | -4.48 | -0.54 | +0.02 | -0.01 | -0.02 | +1.09 | -0.10 | +0.19 | +0.38 | -0.23 | +0.26 | -2.01 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@7 (query 12)**: node patch 0.36 ± 0.11; attention score +15.45 in the original, +1.38 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.04 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.68 ± 0.57 | +33% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.05 ± 0.01 | +0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.29 ± 0.14 | -2% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.10 ± 0.23 | +1% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.25 | +0% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.22 ± 0.13 | +2% |
| MLP2 | 0.08 ± 0.05 | none | 1.00 / 0.00 / 0.00 | -9.38 ± 0.54 | +67% |

**V of L3H0@7 (query 12)**: node patch 0.28 ± 0.13.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.31 ± 0.15 | partial | 0.14 / 0.03 / 0.83 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.50 ± 0.07 | partial | 0.50 / 0.50 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.74 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP0@7**: node patch 0.95 ± 0.04.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.96 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 29 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@7 (query 12): 0.36 ± 0.11
- V of L3H0@7 (query 12): 0.28 ± 0.13
  - edge from MLP0: 0.31 ± 0.15; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@7: 0.95 ± 0.04
      - edge from emb: 0.96 ± 0.04; a path ends here
- MLP3@12: 0.99 ± 0.00
  - edge from L2H1: 0.50 ± 0.07; it becomes 27 receivers (14 new, 13 already in the exploration), 27 below 0.2
  - edge from L3H0: 0.74 ± 0.03; it becomes 27 receivers (14 new, 13 already in the exploration), 25 below 0.2
    - K of L3H0@7 (query 12): 0.36 ± 0.11 (already in the exploration: an initial receiver)
    - V of L3H0@7 (query 12): 0.28 ± 0.13 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.5e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.78 ± 1.99 in the original, +15.70 ± 2.00 in the counterfactual. Source positions: 10 (swapped word), 11, 12 (shared verb), 14 (`<sep>`), 15 (head-final word), 16 (head-final word), 17 (head-final word), 18 (head-final word), 20 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@20 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 12) | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.03 ± 0.04 |
| 2 | the swapped word (position 10) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.12 ± 0.03 |
| 3 | the shared verb (position 12) | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.02 ± 0.02 |
| 3 | the swapped word (position 10) | 0.11 ± 0.10 | 0.00 ± 0.00 | 0.11 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.37 ± 0.12 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.07 ± 0.06 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.61 ± 0.13 | carries | 0.23 / 0.77 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 64 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.27 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 0.71 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 12) and to the swapped word (position 10), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@12 (query 20) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@12 (query 20) | 0.00 ± 0.00 | +0.03 | +0.03 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@12 (query 20) | 0.00 ± 0.00 | +3.83 | +4.67 | +0.84 | -0.00 | +0.01 | -0.01 | +0.84 | – | – | – | – | – | – |
| K of L1H1@12 (query 20) | 0.00 ± 0.00 | +2.41 | +2.21 | -0.20 | +0.00 | +0.00 | -0.00 | -0.20 | – | – | – | – | – | – |
| K of L2H0@12 (query 20) | 0.00 ± 0.00 | +1.44 | +0.11 | -1.34 | -0.00 | -0.00 | -0.01 | -0.54 | -0.02 | +0.20 | -0.97 | – | – | – |
| K of L2H1@12 (query 20) | 0.03 ± 0.04 | +8.67 | +3.74 | -4.93 | -0.00 | -0.02 | +0.00 | -3.65 | +0.04 | +0.04 | -1.34 | – | – | – |
| K of L3H0@12 (query 20) | 0.02 ± 0.02 | +15.53 | +5.43 | -10.11 | +0.00 | -0.03 | -0.02 | -1.47 | -0.00 | +0.30 | -1.24 | -6.19 | -0.01 | -1.23 |
| K of L3H1@12 (query 20) | 0.00 ± 0.00 | -1.11 | -1.71 | -0.60 | +0.00 | -0.00 | -0.00 | +0.23 | +0.01 | -0.04 | -0.08 | +0.79 | -0.05 | -1.53 |
| K of L0H0@10 (query 20) | 0.00 ± 0.00 | -0.36 | +0.08 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 20) | 0.00 ± 0.00 | -0.33 | +0.02 | +0.35 | +0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 20) | 0.00 ± 0.00 | -0.44 | +3.27 | +3.71 | +0.01 | -0.02 | +0.00 | +3.73 | – | – | – | – | – | – |
| K of L1H1@10 (query 20) | 0.00 ± 0.00 | +0.66 | +2.05 | +1.40 | +0.02 | -0.00 | -0.00 | +1.39 | – | – | – | – | – | – |
| K of L2H0@10 (query 20) | 0.00 ± 0.00 | -0.10 | +1.91 | +2.00 | +0.01 | -0.01 | -0.01 | +1.70 | -0.08 | -0.05 | +0.44 | – | – | – |
| K of L2H1@10 (query 20) | 0.02 ± 0.03 | +5.28 | +8.84 | +3.56 | +0.05 | +0.00 | +0.00 | +1.66 | +0.22 | -0.49 | +2.06 | – | – | – |
| K of L3H0@10 (query 20) | 0.11 ± 0.10 | +0.94 | +16.10 | +15.16 | -0.01 | -0.01 | -0.04 | +4.55 | +0.04 | -0.21 | +0.88 | +0.23 | +0.25 | +9.78 |
| K of L3H1@10 (query 20) | 0.00 ± 0.00 | -4.08 | -2.73 | +1.34 | -0.01 | +0.01 | +0.01 | +0.39 | +0.06 | -0.19 | +0.04 | -0.05 | -0.12 | +1.22 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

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
| L2H1 | 0.52 ± 0.05 | carries | 0.42 / 0.58 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.71 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 40 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@20: 0.99 ± 0.00
  - edge from L2H1: 0.52 ± 0.05; it becomes 39 receivers (20 new, 19 already in the exploration), 39 below 0.2
  - edge from L3H0: 0.71 ± 0.03; it becomes 39 receivers (20 new, 19 already in the exploration), 39 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.6e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.8e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.70 ± 2.00 in the original, -15.78 ± 1.99 in the counterfactual. Source positions: 10 (swapped word), 11, 12 (shared verb), 13 (`<sep>`), 14 (head-final word), 15 (head-final word), 16 (head-final word), 17 (head-final word), 18 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@18 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@10 | 1 | MLP0 → V of L3H0@10 (query 18) | 0.98 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@10 (query 18) | 0 | initial | 0.57 ± 0.10 | carries | 0.28 / 0.72 / 0.00 |
| V of L3H0@10 (query 18) | 0 | initial | 0.27 ± 0.13 | partial | 0.48 / 0.00 / 0.52 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 12) | 0.00 ± 0.00 | 0.10 ± 0.03 | 0.10 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.03 |
| 2 | the swapped word (position 10) | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.08 ± 0.08 | 0.08 ± 0.09 | 0.06 ± 0.06 |
| 3 | the shared verb (position 12) | 0.18 ± 0.10 | 0.00 ± 0.00 | 0.18 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.18 ± 0.10 |
| 3 | the swapped word (position 10) | 0.57 ± 0.10 | 0.00 ± 0.00 | 0.57 ± 0.10 | 0.27 ± 0.13 | 0.00 ± 0.00 | 0.27 ± 0.13 | 0.58 ± 0.10 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.39 ± 0.16 | partial | 0.75 / 0.25 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.95 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 64 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.29 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 0.72 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 12) and to the swapped word (position 10), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@12 (query 18) | 0.00 ± 0.00 | +0.07 | +0.07 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@12 (query 18) | 0.00 ± 0.00 | +0.02 | +0.02 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@12 (query 18) | 0.00 ± 0.00 | +4.58 | +3.80 | -0.79 | -0.00 | -0.01 | +0.01 | -0.78 | – | – | – | – | – | – |
| K of L1H1@12 (query 18) | 0.00 ± 0.00 | +2.13 | +2.36 | +0.23 | -0.00 | -0.00 | +0.00 | +0.23 | – | – | – | – | – | – |
| K of L2H0@12 (query 18) | 0.00 ± 0.00 | +0.10 | +1.46 | +1.36 | +0.00 | +0.00 | +0.02 | +0.59 | +0.02 | -0.22 | +0.97 | – | – | – |
| K of L2H1@12 (query 18) | 0.10 ± 0.03 | +3.61 | +8.73 | +5.12 | -0.00 | +0.02 | +0.00 | +3.73 | -0.04 | -0.07 | +1.49 | – | – | – |
| K of L3H0@12 (query 18) | 0.18 ± 0.10 | +5.18 | +15.19 | +10.01 | -0.00 | +0.03 | +0.02 | +1.59 | -0.00 | -0.36 | +1.21 | +6.21 | +0.02 | +1.44 |
| K of L3H1@12 (query 18) | 0.00 ± 0.00 | -2.20 | -1.88 | +0.32 | -0.00 | +0.00 | +0.00 | -0.06 | -0.01 | -0.01 | +0.14 | -1.07 | +0.04 | +1.21 |
| K of L0H0@10 (query 18) | 0.00 ± 0.00 | +0.08 | -0.36 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 18) | 0.00 ± 0.00 | +0.01 | -0.32 | -0.34 | -0.34 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 18) | 0.00 ± 0.00 | +3.27 | -0.44 | -3.70 | -0.00 | +0.02 | -0.00 | -3.71 | – | – | – | – | – | – |
| K of L1H1@10 (query 18) | 0.00 ± 0.00 | +2.03 | +0.68 | -1.35 | -0.01 | +0.00 | +0.00 | -1.33 | – | – | – | – | – | – |
| K of L2H0@10 (query 18) | 0.00 ± 0.00 | +1.93 | -0.09 | -2.02 | +0.00 | +0.01 | +0.01 | -1.64 | +0.07 | +0.01 | -0.49 | – | – | – |
| K of L2H1@10 (query 18) | 0.03 ± 0.02 | +8.96 | +5.36 | -3.60 | -0.03 | +0.00 | -0.00 | -1.67 | -0.22 | +0.41 | -2.17 | – | – | – |
| K of L3H0@10 (query 18) | 0.57 ± 0.10 | +15.77 | +1.27 | -14.51 | +0.03 | +0.02 | +0.05 | -4.16 | -0.02 | +0.08 | -0.52 | -0.34 | -0.22 | -9.18 |
| K of L3H1@10 (query 18) | 0.00 ± 0.00 | -3.81 | -5.54 | -1.73 | +0.01 | -0.01 | -0.01 | -0.26 | -0.04 | +0.17 | -0.12 | +0.07 | +0.18 | -1.78 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@10 (query 18)**: node patch 0.57 ± 0.10; attention score +15.77 in the original, +1.27 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.03 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.16 ± 0.52 | +29% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.01 | +0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.08 ± 0.12 | -1% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.52 ± 0.22 | +4% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.34 ± 0.23 | +2% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.22 ± 0.11 | +2% |
| MLP2 | 0.08 ± 0.05 | none | 1.00 / 0.00 / 0.00 | -9.18 ± 0.47 | +63% |

**V of L3H0@10 (query 18)**: node patch 0.27 ± 0.13.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.30 ± 0.14 | partial | 0.11 / 0.02 / 0.88 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.54 ± 0.05 | carries | 0.19 / 0.81 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.72 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP0@10**: node patch 0.98 ± 0.03.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.98 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 41 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@10 (query 18): 0.57 ± 0.10
- V of L3H0@10 (query 18): 0.27 ± 0.13
  - edge from MLP0: 0.30 ± 0.14; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@10: 0.98 ± 0.03
      - edge from emb: 0.98 ± 0.03; a path ends here
- MLP3@18: 0.99 ± 0.00
  - edge from L2H1: 0.54 ± 0.05; it becomes 39 receivers (20 new, 19 already in the exploration), 39 below 0.2
  - edge from L3H0: 0.72 ± 0.03; it becomes 39 receivers (20 new, 19 already in the exploration), 37 below 0.2
    - K of L3H0@10 (query 18): 0.57 ± 0.10 (already in the exploration: an initial receiver)
    - V of L3H0@10 (query 18): 0.27 ± 0.13 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.67 ± 2.09 in the original, +15.48 ± 2.04 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 13 (`<sep>`), 15 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 5) | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.02 | 0.01 ± 0.03 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.11 ± 0.02 |
| 3 | the shared verb (position 5) | 0.18 ± 0.11 | 0.00 ± 0.00 | 0.18 ± 0.11 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.18 ± 0.11 |
| 3 | the swapped word (position 3) | 0.09 ± 0.08 | 0.00 ± 0.00 | 0.09 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.29 ± 0.09 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.51 ± 0.15 | carries | 0.05 / 0.02 / 0.94 |
| All layers: K and V of all heads at the swapped word | 16 | 0.73 ± 0.07 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.23 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.64 ± 0.05 | carries | 0.02 / 0.98 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 15) | 0.00 ± 0.00 | +0.02 | +0.02 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 15) | 0.00 ± 0.00 | -0.03 | -0.03 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 15) | 0.00 ± 0.01 | +5.06 | +9.66 | +4.60 | +0.00 | +0.03 | -0.01 | +4.59 | – | – | – | – | – | – |
| K of L1H1@5 (query 15) | 0.00 ± 0.00 | +1.51 | +1.19 | -0.32 | +0.00 | +0.00 | -0.00 | -0.31 | – | – | – | – | – | – |
| K of L2H0@5 (query 15) | 0.00 ± 0.00 | +1.67 | +0.29 | -1.38 | +0.00 | -0.02 | -0.04 | -0.97 | -1.68 | +0.09 | +1.06 | – | – | – |
| K of L2H1@5 (query 15) | 0.01 ± 0.03 | +7.26 | +1.10 | -6.16 | -0.00 | +0.02 | +0.05 | -1.73 | -2.59 | -0.36 | -1.95 | – | – | – |
| K of L3H0@5 (query 15) | 0.18 ± 0.11 | +12.88 | +1.12 | -11.76 | +0.00 | +0.02 | +0.03 | -4.24 | -5.02 | -0.29 | -0.68 | -0.60 | -0.02 | -1.50 |
| K of L3H1@5 (query 15) | 0.00 ± 0.00 | -1.73 | -8.19 | -6.46 | +0.00 | -0.02 | -0.01 | -3.86 | -0.63 | -0.23 | -0.12 | -1.89 | +0.06 | -0.04 |
| K of L0H0@3 (query 15) | 0.00 ± 0.00 | -0.37 | +0.09 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 15) | 0.00 ± 0.00 | -0.34 | +0.03 | +0.37 | +0.37 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 15) | 0.00 ± 0.00 | -3.17 | +1.03 | +4.21 | +0.00 | +0.02 | -0.01 | +4.19 | – | – | – | – | – | – |
| K of L1H1@3 (query 15) | 0.00 ± 0.00 | +0.30 | +1.20 | +0.90 | +0.02 | -0.00 | +0.00 | +0.90 | – | – | – | – | – | – |
| K of L2H0@3 (query 15) | 0.00 ± 0.00 | +2.65 | +2.37 | -0.28 | +0.01 | -0.03 | -0.05 | +1.04 | -0.01 | -0.28 | -0.85 | – | – | – |
| K of L2H1@3 (query 15) | 0.01 ± 0.03 | +2.48 | +7.59 | +5.11 | +0.01 | -0.01 | +0.09 | +4.13 | -0.00 | +0.20 | +0.78 | – | – | – |
| K of L3H0@3 (query 15) | 0.09 ± 0.08 | +5.03 | +13.27 | +8.24 | -0.01 | -0.02 | +0.09 | +2.43 | -0.01 | +0.10 | +0.83 | +0.04 | -0.02 | +5.19 |
| K of L3H1@3 (query 15) | 0.00 ± 0.00 | -1.10 | -0.19 | +0.91 | +0.01 | -0.04 | +0.02 | -0.25 | +0.01 | -0.81 | +0.80 | -0.70 | -0.00 | +2.15 |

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
| L2H1 | 0.47 ± 0.06 | partial | 0.62 / 0.38 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.63 ± 0.04 | carries | 0.02 / 0.98 / 0.00 |
| L3H1 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@15: 0.99 ± 0.00
  - edge from L2H1: 0.47 ± 0.06; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2
  - edge from L3H0: 0.63 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.9e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.6e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_bare_verb_into_adj_offset0_m2](paths_C1-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C1-trained_bare_verb_into_adj_offset0_m2_edges](paths_C1-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: +9.85 ± 0.06 in the original, -8.91 ± 0.03 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@5 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@5 | 0 | initial | 1.00 ± 0.00 | carries | – |
| Q of L3H1@5 | 0 | initial | 0.79 ± 0.02 | carries | – |
| V of L0H1@3 (query 5) | 0 | initial | 0.38 ± 0.39 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.38 ± 0.39 | 1.01 ± 0.00 | 1.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | -0.01 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.05 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.87 ± 0.01 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.04 ± 0.03 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.99 ± 0.03 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.11 ± 0.12 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.06 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.45 ± 0.01 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | -0.32 | +0.10 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | -0.33 | +0.01 | +0.34 | +0.34 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | 0.00 ± 0.00 | -9.44 | -4.78 | +4.65 | +0.03 | +0.06 | +0.01 | +4.52 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | +0.62 | +2.07 | +1.45 | +0.02 | -0.02 | +0.01 | +1.45 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | -0.01 ± 0.00 | -1.27 | +2.86 | +4.13 | +0.02 | +0.06 | +0.09 | +2.62 | +0.00 | +0.87 | +0.52 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | -0.40 | -1.79 | -1.39 | -0.05 | -0.00 | -0.00 | -0.44 | -0.01 | +1.53 | -2.32 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | -3.09 | +4.23 | +7.32 | +0.10 | -0.10 | -0.24 | +3.00 | +0.00 | -1.23 | +0.82 | -0.93 | +0.04 | +6.62 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | -4.45 | +2.61 | +7.06 | +0.02 | -0.08 | -0.12 | -2.09 | -0.01 | -0.68 | +2.23 | -0.33 | +0.02 | +8.10 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@3 (query 5)**: node patch 0.38 ± 0.39.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.38 ± 0.39 | partial | – |

**Q of L3H1@5**: node patch 0.79 ± 0.02.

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

**MLP0@5**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.04 ± 0.03 | none | – |
| L0H1 | 0.99 ± 0.04 | carries | – |

**MLP3@5**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.03 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.14 ± 0.00 | none | – |
| L3H0 | 0.06 ± 0.01 | none | – |
| L3H1 | 0.45 ± 0.01 | partial | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@3 (query 5): 0.38 ± 0.39
  - edge from emb: 0.38 ± 0.39; a path ends here
- Q of L3H1@5: 0.79 ± 0.02
- MLP0@5: 1.00 ± 0.00
  - edge from L0H1: 0.99 ± 0.04; it becomes 13 receivers (6 new, 7 already in the exploration), 12 below 0.2
    - V of L0H1@3 (query 5): 0.38 ± 0.39 (already in the exploration: an initial receiver)
- MLP3@5: 1.00 ± 0.00
  - edge from L3H1: 0.45 ± 0.01; it becomes 13 receivers (6 new, 7 already in the exploration), 12 below 0.2
    - Q of L3H1@5: 0.79 ± 0.02 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.48 ± 2.04 in the original, -15.67 ± 2.09 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 12 (`<sep>`), 13 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@13 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@3 | 1 | MLP0 → V of L3H0@3 (query 13) | 0.48 ± 0.18 | partial | 0.00 / 0.02 / 0.98 |
| V of L3H0@3 (query 13) | 0 | initial | 0.34 ± 0.12 | partial | 0.39 / 0.03 / 0.58 |
| K of L3H0@3 (query 13) | 0 | initial | 0.34 ± 0.13 | partial | 0.53 / 0.05 / 0.42 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| 1 | the shared verb (position 5) | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.01 ± 0.01 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.00 ± 0.00 | 0.11 ± 0.03 | 0.11 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.12 ± 0.03 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.07 ± 0.09 | 0.07 ± 0.09 | 0.02 ± 0.04 |
| 3 | the shared verb (position 5) | 0.14 ± 0.06 | 0.00 ± 0.00 | 0.14 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.06 |
| 3 | the swapped word (position 3) | 0.34 ± 0.13 | 0.00 ± 0.00 | 0.34 ± 0.13 | 0.34 ± 0.12 | 0.00 ± 0.00 | 0.34 ± 0.12 | 0.35 ± 0.14 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.45 ± 0.13 | partial | 0.61 / 0.39 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.48 ± 0.15 | partial | 0.03 / 0.00 / 0.97 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.09 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.36 ± 0.04 | partial | 0.98 / 0.02 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.77 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | -0.09 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 13) | 0.00 ± 0.00 | +0.01 | +0.01 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 13) | 0.00 ± 0.00 | -0.03 | -0.03 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 13) | 0.01 ± 0.01 | +9.62 | +5.13 | -4.48 | -0.00 | -0.03 | +0.02 | -4.46 | – | – | – | – | – | – |
| K of L1H1@5 (query 13) | 0.00 ± 0.00 | +1.19 | +1.51 | +0.32 | -0.00 | +0.00 | +0.01 | +0.32 | – | – | – | – | – | – |
| K of L2H0@5 (query 13) | 0.00 ± 0.00 | +0.17 | +1.60 | +1.43 | +0.00 | +0.02 | +0.04 | +0.96 | +1.47 | -0.07 | -1.19 | – | – | – |
| K of L2H1@5 (query 13) | 0.11 ± 0.03 | +1.19 | +7.58 | +6.39 | -0.00 | -0.01 | -0.03 | +1.56 | +2.36 | +0.52 | +1.61 | – | – | – |
| K of L3H0@5 (query 13) | 0.14 ± 0.06 | +1.69 | +12.40 | +10.71 | -0.00 | -0.02 | -0.02 | +3.78 | +4.18 | +0.38 | +0.52 | -0.12 | +0.01 | +1.39 |
| K of L3H1@5 (query 13) | 0.00 ± 0.00 | -7.72 | -1.04 | +6.68 | +0.00 | +0.02 | +0.02 | +3.80 | +0.60 | +0.27 | +0.11 | +1.19 | -0.02 | +0.40 |
| K of L0H0@3 (query 13) | 0.00 ± 0.00 | +0.08 | -0.37 | -0.46 | -0.46 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 13) | 0.00 ± 0.00 | +0.03 | -0.32 | -0.35 | -0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 13) | 0.00 ± 0.00 | +1.08 | -3.03 | -4.11 | +0.00 | -0.02 | +0.01 | -4.11 | – | – | – | – | – | – |
| K of L1H1@3 (query 13) | 0.00 ± 0.00 | +1.19 | +0.30 | -0.90 | -0.01 | +0.01 | +0.00 | -0.88 | – | – | – | – | – | – |
| K of L2H0@3 (query 13) | 0.00 ± 0.00 | +2.30 | +2.61 | +0.30 | -0.00 | +0.04 | +0.06 | -0.90 | +0.01 | +0.22 | +0.99 | – | – | – |
| K of L2H1@3 (query 13) | 0.02 ± 0.03 | +7.86 | +2.83 | -5.03 | -0.01 | +0.01 | -0.08 | -4.32 | +0.00 | -0.13 | -0.41 | – | – | – |
| K of L3H0@3 (query 13) | 0.34 ± 0.13 | +13.49 | +5.54 | -7.95 | +0.03 | +0.04 | -0.08 | -2.19 | +0.01 | -0.43 | -0.31 | -0.03 | +0.02 | -4.46 |
| K of L3H1@3 (query 13) | 0.00 ± 0.00 | +0.30 | -1.02 | -1.32 | -0.02 | +0.04 | -0.00 | +0.48 | -0.01 | +0.67 | -0.75 | +0.94 | +0.01 | -2.45 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@3 (query 13)**: node patch 0.34 ± 0.13; attention score +13.49 in the original, +5.54 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.03 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.08 ± 0.01 | +1% |
| MLP0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 | -2.19 ± 0.37 | +28% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.43 ± 0.11 | +5% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.31 ± 0.11 | +4% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.07 | +0% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | -0% |
| MLP2 | 0.06 ± 0.08 | none | 1.00 / 0.00 / 0.00 | -4.46 ± 0.34 | +56% |

**V of L3H0@3 (query 13)**: node patch 0.34 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.30 ± 0.15 | partial | 0.22 / 0.03 / 0.75 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.05 ± 0.03 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.63 ± 0.06 | carries | 0.02 / 0.98 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.77 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.09 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

**MLP0@3**: node patch 0.48 ± 0.18.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.46 ± 0.18 | partial | 0.00 / 0.00 / 1.00 |
| L0H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 13 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@3 (query 13): 0.34 ± 0.13
- V of L3H0@3 (query 13): 0.34 ± 0.12
  - edge from MLP0: 0.30 ± 0.15; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@3: 0.48 ± 0.18
      - edge from emb: 0.46 ± 0.18; a path ends here
- MLP3@13: 0.99 ± 0.00
  - edge from L2H1: 0.63 ± 0.06; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2
  - edge from L3H0: 0.77 ± 0.03; it becomes 17 receivers (6 new, 11 already in the exploration), 15 below 0.2
    - K of L3H0@3 (query 13): 0.34 ± 0.13 (already in the exploration: an initial receiver)
    - V of L3H0@3 (query 13): 0.34 ± 0.12 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_bare_adj_into_verb_offset0_m2](paths_C1-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C1-trained_bare_adj_into_verb_offset0_m2_edges](paths_C1-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: -8.91 ± 0.03 in the original, +9.85 ± 0.06 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@5 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@5 | 0 | initial | 0.90 ± 0.07 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | -0.01 ± 0.00 | 0.19 ± 0.13 | 0.92 ± 0.06 | 0.91 ± 0.06 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.95 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.11 ± 0.05 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.19 ± 0.13 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.07 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.57 ± 0.06 | carries | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | +0.10 | -0.32 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | +0.01 | -0.33 | -0.34 | -0.34 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | 0.00 ± 0.00 | -6.12 | -11.82 | -5.70 | -0.02 | -0.10 | -0.07 | -5.58 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | +1.34 | -0.16 | -1.51 | -0.02 | +0.01 | -0.02 | -1.47 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | -0.87 | -3.49 | -2.62 | -0.01 | -0.05 | -0.06 | -1.50 | -0.00 | -0.77 | -0.20 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | -5.49 | -3.21 | +2.27 | +0.05 | -0.00 | +0.05 | +1.90 | +0.00 | -1.51 | +1.82 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | -7.07 | -4.23 | +2.84 | +0.01 | -0.11 | -0.01 | -1.35 | -0.00 | -0.72 | +0.89 | -0.30 | +0.03 | +4.04 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | +4.40 | -8.75 | -13.16 | -0.04 | +0.02 | +0.12 | -5.28 | -0.01 | -0.03 | -0.50 | +0.89 | -0.08 | -8.71 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@5**: node patch 0.90 ± 0.07.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.18 ± 0.13 | none | – |

**MLP3@5**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.01 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.24 ± 0.01 | partial | – |
| L3H0 | 0.06 ± 0.00 | none | – |
| L3H1 | 0.56 ± 0.06 | carries | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@5: 0.90 ± 0.07
- MLP3@5: 0.98 ± 0.00
  - edge from MLP2: 0.24 ± 0.01; it becomes 1 receiver (0 new, 1 already in the exploration), 1 below 0.2
  - edge from L3H1: 0.56 ± 0.06; it becomes 13 receivers (6 new, 7 already in the exploration), 13 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.73 ± 1.99 in the original, +15.81 ± 2.09 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 16 (`<sep>`), 17 (head-final word), 19 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@19 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 6) | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.02 | 0.01 ± 0.03 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.12 ± 0.02 |
| 3 | the shared verb (position 6) | 0.14 ± 0.10 | 0.00 ± 0.00 | 0.14 ± 0.10 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.14 ± 0.10 |
| 3 | the swapped word (position 4) | 0.14 ± 0.09 | 0.00 ± 0.00 | 0.14 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.40 ± 0.08 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.39 ± 0.16 | partial | 0.33 / 0.03 / 0.64 |
| All layers: K and V of all heads at the swapped word | 16 | 0.77 ± 0.06 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.25 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 0.65 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 19) | 0.00 ± 0.00 | +0.05 | +0.05 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 19) | 0.00 ± 0.00 | -0.00 | -0.00 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 19) | 0.00 ± 0.01 | +5.50 | +9.82 | +4.32 | -0.00 | +0.03 | -0.01 | +4.31 | – | – | – | – | – | – |
| K of L1H1@6 (query 19) | 0.00 ± 0.00 | +1.58 | +1.19 | -0.39 | +0.00 | +0.00 | -0.00 | -0.38 | – | – | – | – | – | – |
| K of L2H0@6 (query 19) | 0.00 ± 0.00 | +1.43 | -0.05 | -1.47 | -0.00 | -0.02 | -0.04 | -1.32 | -1.74 | +0.14 | +1.32 | – | – | – |
| K of L2H1@6 (query 19) | 0.01 ± 0.03 | +9.05 | +2.01 | -7.04 | -0.00 | +0.02 | +0.04 | -1.65 | -3.06 | -0.81 | -2.11 | – | – | – |
| K of L3H0@6 (query 19) | 0.14 ± 0.10 | +14.79 | +3.58 | -11.21 | +0.00 | +0.02 | +0.03 | -3.42 | -5.88 | -0.42 | -0.38 | -0.63 | -0.02 | -1.19 |
| K of L3H1@6 (query 19) | 0.00 ± 0.00 | -1.48 | -8.30 | -6.82 | -0.00 | -0.02 | -0.00 | -3.86 | -0.92 | -0.14 | -0.08 | -2.21 | +0.04 | +0.01 |
| K of L0H0@4 (query 19) | 0.00 ± 0.00 | -0.42 | +0.03 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 19) | 0.00 ± 0.00 | -0.33 | -0.00 | +0.33 | +0.33 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 19) | 0.00 ± 0.00 | -2.24 | +1.42 | +3.66 | +0.01 | -0.00 | +0.01 | +3.64 | – | – | – | – | – | – |
| K of L1H1@4 (query 19) | 0.00 ± 0.00 | +0.02 | +1.14 | +1.12 | +0.02 | -0.00 | +0.00 | +1.11 | – | – | – | – | – | – |
| K of L2H0@4 (query 19) | 0.00 ± 0.00 | +2.50 | +2.33 | -0.16 | +0.01 | -0.03 | -0.05 | +1.03 | -0.00 | -0.27 | -0.77 | – | – | – |
| K of L2H1@4 (query 19) | 0.02 ± 0.03 | +2.75 | +9.41 | +6.66 | +0.04 | -0.01 | +0.09 | +6.58 | -0.00 | -0.44 | +0.53 | – | – | – |
| K of L3H0@4 (query 19) | 0.14 ± 0.09 | +4.70 | +15.80 | +11.11 | -0.01 | -0.02 | +0.09 | +4.33 | -0.01 | -0.00 | +0.85 | -0.01 | -0.01 | +6.11 |
| K of L3H1@4 (query 19) | 0.00 ± 0.00 | -0.64 | +0.10 | +0.74 | +0.02 | -0.03 | +0.03 | +0.31 | +0.01 | -0.84 | +0.60 | -0.72 | -0.05 | +1.77 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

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
| L2H1 | 0.50 ± 0.06 | carries | 0.44 / 0.56 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.64 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@19: 0.99 ± 0.00
  - edge from L2H1: 0.50 ± 0.06; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2
  - edge from L3H0: 0.64 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.7e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_det_verb_into_adj_offset0_m2](paths_C1-trained_det_verb_into_adj_offset0_m2.png)

![paths_C1-trained_det_verb_into_adj_offset0_m2_edges](paths_C1-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: +9.79 ± 0.06 in the original, -8.93 ± 0.03 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| Q of L3H1@6 | 0 | initial | 0.81 ± 0.01 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.23 | 0.99 ± 0.10 | 1.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | -0.01 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.04 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.88 ± 0.01 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.02 ± 0.02 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.89 ± 0.25 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.12 ± 0.12 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.05 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.47 ± 0.02 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | -0.37 | +0.05 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | -0.36 | -0.02 | +0.35 | +0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | 0.00 ± 0.00 | -8.71 | -5.14 | +3.57 | +0.03 | +0.04 | +0.02 | +3.45 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | +0.42 | +2.17 | +1.76 | +0.02 | -0.02 | +0.00 | +1.76 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | -0.01 ± 0.00 | -1.21 | +2.54 | +3.75 | +0.01 | +0.04 | +0.07 | +2.18 | +0.00 | +0.95 | +0.48 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | +0.54 | -1.10 | -1.63 | -0.05 | -0.00 | +0.01 | -0.36 | -0.00 | +1.30 | -2.44 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | -3.22 | +3.91 | +7.13 | +0.10 | -0.07 | -0.18 | +3.57 | -0.00 | -1.07 | +0.75 | -1.09 | +0.06 | +5.72 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | -4.91 | +3.41 | +8.32 | +0.02 | -0.06 | -0.12 | -0.88 | -0.01 | -0.68 | +1.97 | -0.47 | +0.03 | +8.48 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@6**: node patch 0.81 ± 0.01.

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

**MLP0@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.02 ± 0.02 | none | – |
| L0H1 | 0.86 ± 0.27 | carries | – |

**MLP3@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.03 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.14 ± 0.00 | none | – |
| L3H0 | 0.05 ± 0.01 | none | – |
| L3H1 | 0.46 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@6: 0.81 ± 0.01
- MLP0@6: 1.00 ± 0.00
  - edge from L0H1: 0.86 ± 0.27; it becomes 15 receivers (8 new, 7 already in the exploration), 15 below 0.2
- MLP3@6: 1.00 ± 0.00
  - edge from L3H1: 0.46 ± 0.02; it becomes 15 receivers (8 new, 7 already in the exploration), 14 below 0.2
    - Q of L3H1@6: 0.81 ± 0.01 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.81 ± 2.09 in the original, -15.73 ± 1.99 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 15 (`<sep>`), 16 (head-final word), 17 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@17 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@4 | 1 | MLP0 → V of L3H0@4 (query 17) | 0.49 ± 0.17 | partial | 0.00 / 0.02 / 0.98 |
| K of L3H0@4 (query 17) | 0 | initial | 0.35 ± 0.13 | partial | 0.55 / 0.03 / 0.42 |
| V of L3H0@4 (query 17) | 0 | initial | 0.33 ± 0.11 | partial | 0.41 / 0.03 / 0.56 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| 1 | the shared verb (position 6) | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.01 ± 0.01 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.00 ± 0.00 | 0.10 ± 0.03 | 0.10 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.11 ± 0.02 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.06 ± 0.08 | 0.06 ± 0.08 | 0.02 ± 0.03 |
| 3 | the shared verb (position 6) | 0.09 ± 0.04 | 0.00 ± 0.00 | 0.09 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.04 |
| 3 | the swapped word (position 4) | 0.35 ± 0.13 | 0.00 ± 0.00 | 0.35 ± 0.13 | 0.33 ± 0.11 | 0.00 ± 0.00 | 0.33 ± 0.11 | 0.36 ± 0.13 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.35 ± 0.10 | partial | 0.94 / 0.06 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.48 ± 0.14 | partial | 0.03 / 0.02 / 0.95 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.35 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 0.75 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | -0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 17) | 0.00 ± 0.00 | +0.05 | +0.05 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 17) | 0.00 ± 0.00 | -0.00 | -0.00 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 17) | 0.01 ± 0.01 | +9.83 | +5.58 | -4.25 | -0.00 | -0.02 | +0.02 | -4.23 | – | – | – | – | – | – |
| K of L1H1@6 (query 17) | 0.00 ± 0.00 | +1.12 | +1.54 | +0.43 | -0.00 | +0.00 | +0.01 | +0.43 | – | – | – | – | – | – |
| K of L2H0@6 (query 17) | 0.00 ± 0.00 | -0.01 | +1.52 | +1.53 | +0.00 | +0.02 | +0.03 | +1.23 | +1.56 | -0.10 | -1.44 | – | – | – |
| K of L2H1@6 (query 17) | 0.10 ± 0.03 | +1.42 | +8.64 | +7.22 | -0.00 | -0.01 | -0.03 | +1.65 | +2.82 | +0.71 | +1.60 | – | – | – |
| K of L3H0@6 (query 17) | 0.09 ± 0.04 | +3.23 | +13.88 | +10.65 | -0.00 | -0.02 | -0.02 | +3.13 | +4.53 | +0.38 | +0.55 | -0.08 | +0.01 | +1.41 |
| K of L3H1@6 (query 17) | 0.00 ± 0.00 | -7.35 | -0.70 | +6.65 | +0.00 | +0.02 | +0.01 | +3.58 | +0.66 | +0.20 | +0.04 | +1.60 | -0.01 | +0.20 |
| K of L0H0@4 (query 17) | 0.00 ± 0.00 | +0.03 | -0.42 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 17) | 0.00 ± 0.00 | -0.01 | -0.37 | -0.37 | -0.37 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 17) | 0.00 ± 0.00 | +1.54 | -2.13 | -3.67 | -0.00 | +0.00 | -0.01 | -3.66 | – | – | – | – | – | – |
| K of L1H1@4 (query 17) | 0.00 ± 0.00 | +1.16 | +0.07 | -1.09 | -0.01 | +0.01 | +0.00 | -1.08 | – | – | – | – | – | – |
| K of L2H0@4 (query 17) | 0.00 ± 0.00 | +2.35 | +2.52 | +0.17 | -0.00 | +0.04 | +0.05 | -0.97 | +0.00 | +0.24 | +0.89 | – | – | – |
| K of L2H1@4 (query 17) | 0.02 ± 0.03 | +9.03 | +2.68 | -6.35 | -0.02 | +0.01 | -0.08 | -6.09 | +0.00 | +0.28 | -0.35 | – | – | – |
| K of L3H0@4 (query 17) | 0.35 ± 0.13 | +15.29 | +4.97 | -10.32 | +0.03 | +0.04 | -0.07 | -3.67 | +0.00 | -0.35 | -0.42 | -0.04 | +0.02 | -5.49 |
| K of L3H1@4 (query 17) | 0.00 ± 0.00 | +0.68 | -0.96 | -1.64 | -0.02 | +0.04 | -0.01 | -0.30 | -0.01 | +0.81 | -0.47 | +0.90 | +0.05 | -2.39 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@4 (query 17)**: node patch 0.35 ± 0.13; attention score +15.29 in the original, +4.97 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.03 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.07 ± 0.01 | +1% |
| MLP0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 | -3.67 ± 0.37 | +36% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.35 ± 0.07 | +3% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.42 ± 0.12 | +4% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.07 | +0% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | -0% |
| MLP2 | 0.03 ± 0.04 | none | 1.00 / 0.00 / 0.00 | -5.49 ± 0.34 | +53% |

**V of L3H0@4 (query 17)**: node patch 0.33 ± 0.11.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.29 ± 0.14 | partial | 0.23 / 0.00 / 0.77 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.04 ± 0.03 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.62 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.75 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

**MLP0@4**: node patch 0.49 ± 0.17.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.46 ± 0.17 | partial | 0.00 / 0.00 / 1.00 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 17 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@4 (query 17): 0.35 ± 0.13
- V of L3H0@4 (query 17): 0.33 ± 0.11
  - edge from MLP0: 0.29 ± 0.14; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@4: 0.49 ± 0.17
      - edge from emb: 0.46 ± 0.17; a path ends here
- MLP3@17: 0.99 ± 0.00
  - edge from L2H1: 0.62 ± 0.05; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2
  - edge from L3H0: 0.75 ± 0.03; it becomes 21 receivers (8 new, 13 already in the exploration), 19 below 0.2
    - K of L3H0@4 (query 17): 0.35 ± 0.13 (already in the exploration: an initial receiver)
    - V of L3H0@4 (query 17): 0.33 ± 0.11 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_det_adj_into_verb_offset0_m2](paths_C1-trained_det_adj_into_verb_offset0_m2.png)

![paths_C1-trained_det_adj_into_verb_offset0_m2_edges](paths_C1-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: -8.93 ± 0.03 in the original, +9.79 ± 0.06 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@6 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@6 | 0 | initial | 0.85 ± 0.12 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | -0.01 ± 0.00 | 0.18 ± 0.09 | 0.88 ± 0.11 | 0.86 ± 0.11 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.96 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.07 ± 0.04 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.18 ± 0.09 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.07 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.64 ± 0.07 | carries | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | +0.05 | -0.37 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | -0.02 | -0.36 | -0.35 | -0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | 0.00 ± 0.00 | -6.96 | -11.41 | -4.46 | -0.02 | -0.07 | -0.07 | -4.34 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | +1.28 | -0.45 | -1.73 | -0.02 | +0.01 | -0.01 | -1.70 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | -1.26 | -3.45 | -2.19 | -0.01 | -0.04 | -0.05 | -1.15 | -0.00 | -0.85 | -0.08 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | -5.26 | -2.69 | +2.57 | +0.05 | -0.01 | +0.05 | +2.03 | +0.00 | -1.34 | +1.81 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | -7.71 | -4.01 | +3.69 | +0.01 | -0.10 | +0.00 | -0.64 | -0.00 | -0.71 | +0.96 | -0.32 | +0.03 | +4.14 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | +4.55 | -9.78 | -14.32 | -0.04 | +0.01 | +0.10 | -5.80 | -0.00 | -0.01 | -0.76 | +1.15 | -0.17 | -9.55 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@6**: node patch 0.85 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.01 | none | – |
| L0H1 | 0.17 ± 0.08 | none | – |

**MLP3@6**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.01 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.23 ± 0.01 | partial | – |
| L3H0 | 0.07 ± 0.00 | none | – |
| L3H1 | 0.64 ± 0.07 | carries | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@6: 0.85 ± 0.12
- MLP3@6: 0.98 ± 0.00
  - edge from MLP2: 0.23 ± 0.01; it becomes 1 receiver (0 new, 1 already in the exploration), 1 below 0.2
  - edge from L3H1: 0.64 ± 0.07; it becomes 15 receivers (8 new, 7 already in the exploration), 15 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.77 ± 1.99 in the original, +15.40 ± 2.04 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 12 (`<sep>`), 13 (head-final word), 14 (head-final word), 16 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H0@3 (query 16) | 0 | initial | 0.25 ± 0.15 | partial | 0.69 / 0.02 / 0.30 |
| K of L3H0@7 (query 16) | 0 | initial | 0.20 ± 0.14 | partial | 0.42 / 0.00 / 0.58 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.01 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.15 ± 0.02 |
| 3 | the shared verb (position 7) | 0.20 ± 0.14 | 0.00 ± 0.00 | 0.20 ± 0.14 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.21 ± 0.14 |
| 3 | the swapped word (position 3) | 0.25 ± 0.15 | 0.00 ± 0.00 | 0.25 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.57 ± 0.14 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.41 ± 0.15 | partial | 0.02 / 0.00 / 0.98 |
| All layers: K and V of all heads at the swapped word | 16 | 0.80 ± 0.10 | carries | 0.02 / 0.98 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.18 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 0.75 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 16) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 16) | 0.00 ± 0.00 | +0.03 | +0.03 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 16) | 0.00 ± 0.00 | +2.38 | +5.03 | +2.66 | -0.00 | +0.03 | -0.00 | +2.64 | – | – | – | – | – | – |
| K of L1H1@7 (query 16) | 0.00 ± 0.00 | +2.31 | +2.17 | -0.14 | +0.00 | +0.00 | -0.00 | -0.14 | – | – | – | – | – | – |
| K of L2H0@7 (query 16) | 0.00 ± 0.00 | +1.36 | -0.28 | -1.64 | +0.00 | -0.00 | -0.01 | -1.08 | -1.30 | +0.42 | +0.17 | – | – | – |
| K of L2H1@7 (query 16) | 0.01 ± 0.01 | +5.56 | -0.31 | -5.87 | -0.00 | +0.01 | +0.02 | -1.97 | -0.19 | -0.93 | -3.11 | – | – | – |
| K of L3H0@7 (query 16) | 0.20 ± 0.14 | +15.34 | +5.33 | -10.00 | +0.00 | +0.02 | +0.03 | -2.03 | -2.12 | -1.17 | -0.58 | -2.93 | -1.75 | -0.32 |
| K of L3H1@7 (query 16) | 0.00 ± 0.00 | -4.73 | -6.23 | -1.50 | +0.00 | -0.01 | -0.01 | -3.56 | +0.71 | +2.37 | +0.31 | -3.13 | +0.09 | +1.70 |
| K of L0H0@3 (query 16) | 0.00 ± 0.00 | -0.36 | +0.09 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 16) | 0.00 ± 0.00 | -0.31 | +0.03 | +0.34 | +0.34 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 16) | 0.00 ± 0.00 | -3.86 | +0.53 | +4.39 | -0.00 | +0.02 | +0.00 | +4.36 | – | – | – | – | – | – |
| K of L1H1@3 (query 16) | 0.00 ± 0.00 | +0.06 | +1.01 | +0.95 | +0.02 | -0.00 | +0.00 | +0.94 | – | – | – | – | – | – |
| K of L2H0@3 (query 16) | 0.00 ± 0.00 | +1.02 | +1.40 | +0.37 | +0.02 | -0.02 | -0.00 | +1.68 | -0.00 | -0.20 | -0.95 | – | – | – |
| K of L2H1@3 (query 16) | 0.03 ± 0.04 | +2.59 | +7.28 | +4.70 | +0.04 | -0.00 | +0.06 | +4.07 | -0.00 | -0.20 | +0.81 | – | – | – |
| K of L3H0@3 (query 16) | 0.25 ± 0.15 | +2.16 | +17.07 | +14.90 | +0.02 | -0.01 | +0.12 | +5.17 | -0.01 | -0.35 | +1.73 | -0.45 | -0.01 | +8.93 |
| K of L3H1@3 (query 16) | 0.00 ± 0.00 | -3.68 | -0.50 | +3.18 | +0.04 | -0.04 | +0.03 | -0.01 | +0.01 | -0.67 | +1.15 | -1.21 | +0.01 | +4.16 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@3 (query 16)**: node patch 0.25 ± 0.15; attention score +2.16 in the original, +17.07 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.03 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.12 ± 0.01 | +1% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.17 ± 0.44 | +35% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.35 ± 0.09 | -2% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.73 ± 0.17 | +12% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.45 ± 0.13 | -3% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.01 | -0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +8.93 ± 0.41 | +60% |

**K of L3H0@7 (query 16)**: node patch 0.20 ± 0.14; attention score +15.34 in the original, +5.33 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.00 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.03 ± 0.28 | +20% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.12 ± 0.35 | +21% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.17 ± 0.15 | +12% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.58 ± 0.29 | +6% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.93 ± 0.57 | +29% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.75 ± 0.09 | +18% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.32 ± 0.24 | +3% |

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
| L2H1 | 0.40 ± 0.05 | partial | 0.94 / 0.06 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.75 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@3 (query 16): 0.25 ± 0.15
- K of L3H0@7 (query 16): 0.20 ± 0.14
- MLP3@16: 0.99 ± 0.00
  - edge from L2H1: 0.40 ± 0.05; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2
  - edge from L3H0: 0.75 ± 0.05; it becomes 25 receivers (6 new, 19 already in the exploration), 23 below 0.2
    - K of L3H0@3 (query 16): 0.25 ± 0.15 (already in the exploration: an initial receiver)
    - K of L3H0@7 (query 16): 0.20 ± 0.14 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): K of L3H0@7 (query 16) 0.201 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.1e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_bare_verb_into_adj_offset0_m2](paths_C2-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C2-trained_bare_verb_into_adj_offset0_m2_edges](paths_C2-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: +8.52 ± 0.11 in the original, -8.86 ± 0.05 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@7 | 0 | initial | 0.98 ± 0.10 | carries | – |
| Q of L3H1@7 | 0 | initial | 0.89 ± 0.01 | carries | – |
| K of L3H1@4 (query 7) | 0 | initial | 0.44 ± 0.15 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.01 ± 0.13 | 0.40 ± 0.43 | 0.98 ± 0.09 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.01 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 1.01 ± 0.01 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.06 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.25 ± 0.38 | partial | – |
| L1H0: Q, and K and V at every source position | 11 | 0.07 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 11 | -0.05 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.02 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | -0.01 ± 0.04 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.71 ± 0.04 | carries | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | -0.35 | +0.10 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.00 | -0.33 | +0.01 | +0.34 | +0.34 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | -10.23 | -4.93 | +5.30 | +0.01 | +0.07 | +0.03 | +5.16 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | -0.00 | +1.50 | +1.50 | +0.02 | -0.02 | +0.01 | +1.50 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | -2.44 | +2.99 | +5.43 | +0.03 | +0.08 | +0.18 | +3.83 | +0.00 | +1.06 | +0.34 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -2.60 | -5.12 | -2.53 | -0.03 | +0.01 | -0.03 | -1.26 | -0.00 | +1.21 | -2.34 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | -1.09 | +1.54 | +2.63 | +0.03 | -0.04 | -0.15 | +2.27 | +0.00 | -0.39 | -0.19 | +0.10 | +0.01 | +1.71 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | +6.73 | +12.32 | +5.60 | +0.09 | -0.12 | -0.19 | -0.81 | -0.01 | -0.90 | +1.14 | -1.20 | +0.07 | +8.84 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@7**: node patch 0.89 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.38 ± 0.27 | partial | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.01 ± 0.01 | none | – |

**K of L3H1@4 (query 7)**: node patch 0.44 ± 0.15; attention score +18.69 in the original, +6.30 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – | +0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | – | -0.06 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | – | -0.17 ± 0.01 | +1% |
| MLP0 | 0.00 ± 0.00 | none | – | -5.20 ± 0.89 | +42% |
| L1H0 | 0.00 ± 0.00 | none | – | +0.01 ± 0.01 | -0% |
| L1H1 | 0.00 ± 0.00 | none | – | +0.14 ± 0.11 | -1% |
| MLP1 | 0.00 ± 0.00 | none | – | +0.39 ± 0.23 | -3% |
| L2H0 | 0.00 ± 0.00 | none | – | -0.74 ± 0.11 | +6% |
| L2H1 | 0.00 ± 0.00 | none | – | -0.02 ± 0.01 | +0% |
| MLP2 | 0.00 ± 0.00 | none | – | -6.70 ± 0.48 | +54% |

**MLP0@7**: node patch 0.98 ± 0.10.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.06 | none | – |
| L0H1 | 0.23 ± 0.37 | partial | – |

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.05 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.04 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.03 ± 0.00 | none | – |
| L3H0 | -0.01 ± 0.04 | none | – |
| L3H1 | 0.71 ± 0.04 | carries | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@7: 0.89 ± 0.01
  - edge from MLP0: 0.38 ± 0.27; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP0@7: 0.98 ± 0.10 (already in the exploration: an initial receiver)
- K of L3H1@4 (query 7): 0.44 ± 0.15
- MLP0@7: 0.98 ± 0.10
  - edge from L0H1: 0.23 ± 0.37; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2
- MLP3@7: 0.99 ± 0.00
  - edge from L3H1: 0.71 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 15 below 0.2
    - Q of L3H1@7: 0.89 ± 0.01 (already in the exploration: an initial receiver)
    - K of L3H1@4 (query 7): 0.44 ± 0.15 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.40 ± 2.04 in the original, -15.77 ± 1.99 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 11 (`<sep>`), 12 (head-final word), 13 (head-final word), 14 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@14 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@3 | 1 | MLP0 → V of L3H0@3 (query 14) | 0.48 ± 0.13 | partial | 0.02 / 0.05 / 0.94 |
| K of L3H0@3 (query 14) | 0 | initial | 0.38 ± 0.12 | partial | 0.47 / 0.06 / 0.47 |
| V of L3H0@3 (query 14) | 0 | initial | 0.33 ± 0.13 | partial | 0.27 / 0.03 / 0.70 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.04 ± 0.02 | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.02 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.06 ± 0.08 | 0.06 ± 0.08 | 0.01 ± 0.02 |
| 3 | the shared verb (position 7) | 0.12 ± 0.09 | 0.00 ± 0.00 | 0.12 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.12 ± 0.09 |
| 3 | the swapped word (position 3) | 0.38 ± 0.12 | 0.00 ± 0.00 | 0.38 ± 0.12 | 0.33 ± 0.13 | 0.00 ± 0.00 | 0.33 ± 0.13 | 0.38 ± 0.12 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.19 ± 0.11 | none | 0.98 / 0.02 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.50 ± 0.14 | partial | 0.09 / 0.05 / 0.86 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 0.98 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.25 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 0.82 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | -0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | +0.03 | +0.03 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | +5.15 | +2.37 | -2.77 | +0.00 | -0.03 | +0.01 | -2.75 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | +2.08 | +2.27 | +0.19 | -0.00 | -0.00 | +0.01 | +0.19 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.00 ± 0.00 | -0.20 | +1.53 | +1.73 | +0.00 | +0.00 | +0.01 | +0.93 | +1.20 | -0.38 | -0.19 | – | – | – |
| K of L2H1@7 (query 14) | 0.04 ± 0.02 | -0.54 | +5.34 | +5.88 | -0.00 | -0.01 | -0.01 | +1.78 | +0.38 | +0.83 | +2.73 | – | – | – |
| K of L3H0@7 (query 14) | 0.12 ± 0.09 | +4.88 | +15.21 | +10.33 | -0.00 | -0.02 | -0.01 | +1.73 | +1.70 | +1.04 | +0.57 | +2.73 | +1.79 | +0.14 |
| K of L3H1@7 (query 14) | 0.00 ± 0.00 | -6.50 | -4.61 | +1.89 | +0.00 | +0.01 | +0.01 | +3.85 | -0.84 | -2.25 | -0.44 | +3.12 | -0.00 | -1.60 |
| K of L0H0@3 (query 14) | 0.00 ± 0.00 | +0.09 | -0.36 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 14) | 0.00 ± 0.00 | +0.03 | -0.32 | -0.35 | -0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 14) | 0.00 ± 0.00 | +0.52 | -3.95 | -4.48 | +0.00 | -0.02 | -0.01 | -4.45 | – | – | – | – | – | – |
| K of L1H1@3 (query 14) | 0.00 ± 0.00 | +0.98 | +0.03 | -0.95 | -0.01 | +0.01 | -0.00 | -0.94 | – | – | – | – | – | – |
| K of L2H0@3 (query 14) | 0.00 ± 0.00 | +1.48 | +1.07 | -0.42 | -0.01 | +0.02 | +0.01 | -1.59 | +0.00 | +0.15 | +1.13 | – | – | – |
| K of L2H1@3 (query 14) | 0.01 ± 0.02 | +6.97 | +2.53 | -4.44 | -0.04 | +0.01 | -0.06 | -3.90 | +0.00 | +0.15 | -0.53 | – | – | – |
| K of L3H0@3 (query 14) | 0.38 ± 0.12 | +16.79 | +3.79 | -13.00 | +0.01 | +0.03 | -0.10 | -4.33 | +0.00 | -0.15 | -1.00 | +0.45 | +0.02 | -7.44 |
| K of L3H1@3 (query 14) | 0.00 ± 0.00 | +0.28 | -3.66 | -3.94 | -0.04 | +0.05 | -0.02 | -0.22 | -0.01 | +0.71 | -1.24 | +1.51 | -0.01 | -4.46 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@3 (query 14)**: node patch 0.38 ± 0.12; attention score +16.79 in the original, +3.79 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.03 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.10 ± 0.01 | +1% |
| MLP0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 | -4.33 ± 0.44 | +33% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.15 ± 0.09 | +1% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.00 ± 0.16 | +8% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.45 ± 0.12 | -3% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | -0% |
| MLP2 | 0.13 ± 0.11 | none | 1.00 / 0.00 / 0.00 | -7.44 ± 0.39 | +57% |

**V of L3H0@3 (query 14)**: node patch 0.33 ± 0.13.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.31 ± 0.16 | partial | 0.12 / 0.02 / 0.86 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.05 ± 0.03 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.53 ± 0.07 | carries | 0.25 / 0.75 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.82 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

**MLP0@3**: node patch 0.48 ± 0.13.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.46 ± 0.19 | partial | 0.05 / 0.03 / 0.92 |
| L0H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 13 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@3 (query 14): 0.38 ± 0.12
- V of L3H0@3 (query 14): 0.33 ± 0.13
  - edge from MLP0: 0.31 ± 0.16; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@3: 0.48 ± 0.13
      - edge from emb: 0.46 ± 0.19; a path ends here
- MLP3@14: 0.99 ± 0.00
  - edge from L2H1: 0.53 ± 0.07; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2
  - edge from L3H0: 0.82 ± 0.02; it becomes 25 receivers (6 new, 19 already in the exploration), 23 below 0.2
    - K of L3H0@3 (query 14): 0.38 ± 0.12 (already in the exploration: an initial receiver)
    - V of L3H0@3 (query 14): 0.33 ± 0.13 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.3e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_bare_adj_into_verb_offset0_m2](paths_C2-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C2-trained_bare_adj_into_verb_offset0_m2_edges](paths_C2-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: -8.86 ± 0.05 in the original, +8.52 ± 0.11 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@7 | 0 | initial | 0.99 ± 0.01 | carries | – |
| MLP3@7 | 0 | initial | 0.98 ± 0.00 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | -0.01 ± 0.00 | 0.19 ± 0.26 | 0.99 ± 0.01 | 0.99 ± 0.01 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.12 | 0.04 ± 0.12 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.05 ± 0.01 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | -0.01 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.18 ± 0.25 | none | – |
| L1H0: Q, and K and V at every source position | 11 | -0.02 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.07 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.81 ± 0.09 | carries | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | +0.10 | -0.35 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.00 | +0.01 | -0.33 | -0.34 | -0.34 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | -6.57 | -12.70 | -6.14 | -0.00 | -0.10 | -0.08 | -6.00 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | +0.76 | -0.78 | -1.54 | -0.02 | +0.01 | -0.02 | -1.50 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | -0.76 | -3.74 | -2.97 | -0.02 | -0.05 | -0.08 | -1.74 | -0.00 | -0.82 | -0.22 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -6.02 | -4.43 | +1.59 | +0.02 | -0.01 | +0.05 | +0.88 | +0.00 | -0.83 | +1.55 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | -6.13 | -7.57 | -1.44 | +0.01 | -0.14 | -0.04 | -3.60 | -0.00 | +0.30 | +0.31 | -0.45 | +0.02 | +1.45 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | +5.63 | -6.79 | -12.42 | -0.04 | +0.05 | +0.14 | -3.76 | -0.00 | -0.10 | -1.05 | +0.81 | -0.07 | -8.72 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@7**: node patch 0.99 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | -0.01 ± 0.00 | none | – |
| L0H1 | 0.15 ± 0.23 | none | – |

**MLP3@7**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.01 ± 0.01 | none | – |
| L3H0 | 0.07 ± 0.01 | none | – |
| L3H1 | 0.80 ± 0.09 | carries | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@7: 0.99 ± 0.01
- MLP3@7: 0.98 ± 0.00
  - edge from L3H1: 0.80 ± 0.09; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.75 ± 1.98 in the original, +15.73 ± 2.10 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 14 (`<sep>`), 15 (head-final word), 16 (head-final word), 17 (head-final word), 19 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@19 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.01 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.02 |
| 3 | the shared verb (position 8) | 0.13 ± 0.11 | 0.00 ± 0.00 | 0.13 ± 0.11 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.14 ± 0.11 |
| 3 | the swapped word (position 4) | 0.17 ± 0.14 | 0.00 ± 0.00 | 0.17 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.45 ± 0.14 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.32 ± 0.16 | partial | 0.12 / 0.00 / 0.88 |
| All layers: K and V of all heads at the swapped word | 16 | 0.70 ± 0.12 | carries | 0.05 / 0.95 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.20 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | 0.75 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 19) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 19) | 0.00 ± 0.00 | +0.02 | +0.02 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 19) | 0.00 ± 0.00 | +2.15 | +4.76 | +2.61 | -0.00 | +0.02 | -0.00 | +2.59 | – | – | – | – | – | – |
| K of L1H1@8 (query 19) | 0.00 ± 0.00 | +2.24 | +2.07 | -0.17 | -0.00 | +0.00 | -0.00 | -0.16 | – | – | – | – | – | – |
| K of L2H0@8 (query 19) | 0.00 ± 0.00 | +1.68 | -0.25 | -1.93 | +0.00 | -0.00 | -0.01 | -1.24 | -1.60 | +0.42 | +0.28 | – | – | – |
| K of L2H1@8 (query 19) | 0.01 ± 0.01 | +6.04 | +0.19 | -5.85 | -0.00 | +0.01 | +0.02 | -1.79 | -0.29 | -0.94 | -3.22 | – | – | – |
| K of L3H0@8 (query 19) | 0.13 ± 0.11 | +17.78 | +6.77 | -11.01 | +0.00 | +0.02 | +0.03 | -1.93 | -1.61 | -1.03 | -1.27 | -3.85 | -1.64 | -0.69 |
| K of L3H1@8 (query 19) | 0.00 ± 0.00 | -4.83 | -5.99 | -1.17 | +0.00 | -0.01 | -0.01 | -3.77 | +0.98 | +2.38 | +0.52 | -3.57 | +0.02 | +2.24 |
| K of L0H0@4 (query 19) | 0.00 ± 0.00 | -0.42 | +0.03 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 19) | 0.00 ± 0.00 | -0.33 | -0.00 | +0.33 | +0.33 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 19) | 0.00 ± 0.00 | -2.70 | +1.12 | +3.82 | +0.00 | +0.00 | +0.02 | +3.80 | – | – | – | – | – | – |
| K of L1H1@4 (query 19) | 0.00 ± 0.00 | -0.21 | +0.92 | +1.13 | +0.02 | -0.00 | +0.00 | +1.13 | – | – | – | – | – | – |
| K of L2H0@4 (query 19) | 0.00 ± 0.00 | +1.13 | +1.52 | +0.39 | +0.02 | -0.02 | -0.00 | +1.75 | -0.00 | -0.22 | -1.02 | – | – | – |
| K of L2H1@4 (query 19) | 0.03 ± 0.04 | +2.92 | +7.66 | +4.74 | +0.05 | -0.01 | +0.06 | +4.27 | -0.00 | -0.14 | +0.57 | – | – | – |
| K of L3H0@4 (query 19) | 0.17 ± 0.14 | +2.88 | +18.78 | +15.89 | +0.02 | -0.01 | +0.12 | +5.90 | -0.01 | -0.20 | +1.67 | -0.66 | +0.03 | +9.21 |
| K of L3H1@4 (query 19) | 0.00 ± 0.00 | -2.90 | +0.17 | +3.07 | +0.04 | -0.04 | +0.03 | +0.68 | +0.01 | -0.74 | +0.70 | -1.12 | -0.04 | +3.94 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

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
| L2H1 | 0.43 ± 0.06 | partial | 0.89 / 0.11 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.74 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@19: 0.99 ± 0.00
  - edge from L2H1: 0.43 ± 0.06; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2
  - edge from L3H0: 0.74 ± 0.03; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.6e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.5e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_det_verb_into_adj_offset0_m2](paths_C2-trained_det_verb_into_adj_offset0_m2.png)

![paths_C2-trained_det_verb_into_adj_offset0_m2_edges](paths_C2-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.61 ± 0.07 in the original, -8.85 ± 0.05 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| Q of L3H1@8 | 0 | initial | 0.89 ± 0.01 | carries | – |
| MLP0@8 | 0 | initial | 0.88 ± 0.25 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | -0.01 ± 0.04 | 0.06 ± 0.26 | 0.89 ± 0.24 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 1.00 ± 0.01 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.03 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.17 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.06 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 11 | -0.05 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.02 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.05 ± 0.02 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.73 ± 0.04 | carries | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | -0.38 | +0.04 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | -0.35 | -0.02 | +0.33 | +0.33 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -9.56 | -5.35 | +4.21 | +0.01 | +0.04 | +0.03 | +4.08 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | -0.27 | +1.56 | +1.83 | +0.02 | -0.02 | -0.00 | +1.83 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | -2.62 | +2.77 | +5.39 | +0.02 | +0.06 | +0.17 | +3.59 | +0.00 | +1.18 | +0.39 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -2.92 | -5.60 | -2.68 | -0.03 | +0.02 | -0.04 | -1.31 | -0.00 | +0.87 | -2.11 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | -2.36 | +1.79 | +4.16 | +0.04 | -0.03 | -0.13 | +3.27 | +0.00 | -0.56 | +0.02 | -0.06 | +0.01 | +2.29 |
| K of L3H1@4 (query 8) | 0.00 ± 0.00 | +6.23 | +13.17 | +6.94 | +0.10 | -0.11 | -0.17 | +0.69 | -0.00 | -1.21 | +1.31 | -1.41 | +0.15 | +8.98 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@8**: node patch 0.89 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.36 ± 0.22 | partial | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.01 ± 0.01 | none | – |

**MLP0@8**: node patch 0.88 ± 0.25.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.03 | none | – |
| L0H1 | -0.01 ± 0.16 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.04 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.03 ± 0.00 | none | – |
| L3H0 | 0.05 ± 0.02 | none | – |
| L3H1 | 0.73 ± 0.04 | carries | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@8: 0.89 ± 0.01
  - edge from MLP0: 0.36 ± 0.22; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP0@8: 0.88 ± 0.25 (already in the exploration: an initial receiver)
- MLP0@8: 0.88 ± 0.25
- MLP3@8: 0.99 ± 0.00
  - edge from L3H1: 0.73 ± 0.04; it becomes 19 receivers (8 new, 11 already in the exploration), 18 below 0.2
    - Q of L3H1@8: 0.89 ± 0.01 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.73 ± 2.10 in the original, -15.75 ± 1.98 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 13 (`<sep>`), 14 (head-final word), 15 (head-final word), 16 (head-final word), 17 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@17 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@4 | 1 | MLP0 → V of L3H0@4 (query 17) | 0.50 ± 0.15 | carries | 0.00 / 0.05 / 0.95 |
| K of L3H0@4 (query 17) | 0 | initial | 0.38 ± 0.13 | partial | 0.48 / 0.09 / 0.42 |
| V of L3H0@4 (query 17) | 0 | initial | 0.32 ± 0.13 | partial | 0.25 / 0.02 / 0.73 |
| K of L3H0@8 (query 17) | 0 | initial | 0.20 ± 0.12 | partial | 0.98 / 0.02 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.01 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.04 ± 0.07 | 0.04 ± 0.07 | 0.01 ± 0.02 |
| 3 | the shared verb (position 8) | 0.20 ± 0.12 | 0.00 ± 0.00 | 0.20 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.20 ± 0.12 |
| 3 | the swapped word (position 4) | 0.38 ± 0.13 | 0.00 ± 0.00 | 0.38 ± 0.13 | 0.32 ± 0.13 | 0.00 ± 0.00 | 0.32 ± 0.13 | 0.38 ± 0.13 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.27 ± 0.13 | partial | 0.97 / 0.03 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.52 ± 0.15 | carries | 0.09 / 0.03 / 0.88 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.26 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | 0.80 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | -0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 17) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 17) | 0.00 ± 0.00 | +0.03 | +0.03 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 17) | 0.00 ± 0.00 | +4.74 | +2.30 | -2.44 | +0.00 | -0.02 | +0.01 | -2.42 | – | – | – | – | – | – |
| K of L1H1@8 (query 17) | 0.00 ± 0.00 | +2.02 | +2.22 | +0.20 | -0.00 | +0.00 | +0.01 | +0.20 | – | – | – | – | – | – |
| K of L2H0@8 (query 17) | 0.00 ± 0.00 | -0.35 | +1.68 | +2.03 | +0.00 | +0.00 | +0.01 | +1.20 | +1.48 | -0.41 | -0.45 | – | – | – |
| K of L2H1@8 (query 17) | 0.03 ± 0.01 | -0.06 | +5.97 | +6.03 | -0.00 | -0.01 | -0.01 | +1.62 | +0.61 | +0.85 | +2.73 | – | – | – |
| K of L3H0@8 (query 17) | 0.20 ± 0.12 | +6.57 | +17.18 | +10.61 | +0.00 | -0.02 | -0.02 | +1.38 | +1.07 | +0.79 | +1.12 | +3.47 | +1.63 | +0.50 |
| K of L3H1@8 (query 17) | 0.00 ± 0.00 | -6.21 | -4.85 | +1.36 | +0.00 | +0.01 | +0.01 | +3.80 | -0.96 | -2.25 | -0.66 | +3.47 | +0.01 | -2.13 |
| K of L0H0@4 (query 17) | 0.00 ± 0.00 | +0.03 | -0.42 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 17) | 0.00 ± 0.00 | -0.01 | -0.37 | -0.37 | -0.37 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 17) | 0.00 ± 0.00 | +1.35 | -2.44 | -3.80 | +0.00 | +0.00 | -0.02 | -3.78 | – | – | – | – | – | – |
| K of L1H1@4 (query 17) | 0.00 ± 0.00 | +0.97 | -0.14 | -1.11 | -0.01 | +0.01 | +0.00 | -1.10 | – | – | – | – | – | – |
| K of L2H0@4 (query 17) | 0.00 ± 0.00 | +1.51 | +1.06 | -0.44 | -0.01 | +0.02 | +0.01 | -1.62 | +0.00 | +0.17 | +1.10 | – | – | – |
| K of L2H1@4 (query 17) | 0.01 ± 0.02 | +7.67 | +2.90 | -4.77 | -0.04 | +0.01 | -0.06 | -4.59 | +0.00 | +0.24 | -0.27 | – | – | – |
| K of L3H0@4 (query 17) | 0.38 ± 0.13 | +18.01 | +4.16 | -13.85 | +0.01 | +0.03 | -0.09 | -4.97 | +0.00 | -0.26 | -1.09 | +0.62 | -0.03 | -7.67 |
| K of L3H1@4 (query 17) | 0.00 ± 0.00 | +0.70 | -3.03 | -3.73 | -0.04 | +0.05 | -0.03 | -0.95 | -0.01 | +0.86 | -0.68 | +1.40 | +0.02 | -4.09 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@4 (query 17)**: node patch 0.38 ± 0.13; attention score +18.01 in the original, +4.16 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.03 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.09 ± 0.01 | +1% |
| MLP0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 | -4.97 ± 0.43 | +36% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.26 ± 0.08 | +2% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.09 ± 0.15 | +8% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.62 ± 0.14 | -5% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.02 | +0% |
| MLP2 | 0.08 ± 0.08 | none | 1.00 / 0.00 / 0.00 | -7.67 ± 0.44 | +55% |

**K of L3H0@8 (query 17)**: node patch 0.20 ± 0.12; attention score +6.57 in the original, +17.18 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.00 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.38 ± 0.21 | +13% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.07 ± 0.34 | +10% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.79 ± 0.17 | +7% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.12 ± 0.25 | +11% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.47 ± 0.38 | +33% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.63 ± 0.10 | +15% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.50 ± 0.24 | +5% |

**V of L3H0@4 (query 17)**: node patch 0.32 ± 0.13.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.30 ± 0.15 | partial | 0.12 / 0.00 / 0.88 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.04 ± 0.03 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.53 ± 0.05 | carries | 0.25 / 0.75 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.79 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP0@4**: node patch 0.50 ± 0.15.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.47 ± 0.18 | partial | 0.03 / 0.02 / 0.95 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 17 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@4 (query 17): 0.38 ± 0.13
- K of L3H0@8 (query 17): 0.20 ± 0.12
- V of L3H0@4 (query 17): 0.32 ± 0.13
  - edge from MLP0: 0.30 ± 0.15; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@4: 0.50 ± 0.15
      - edge from emb: 0.47 ± 0.18; a path ends here
- MLP3@17: 0.99 ± 0.00
  - edge from L2H1: 0.53 ± 0.05; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2
  - edge from L3H0: 0.79 ± 0.03; it becomes 29 receivers (8 new, 21 already in the exploration), 26 below 0.2
    - K of L3H0@4 (query 17): 0.38 ± 0.13 (already in the exploration: an initial receiver)
    - K of L3H0@8 (query 17): 0.20 ± 0.12 (already in the exploration: an initial receiver)
    - V of L3H0@4 (query 17): 0.32 ± 0.13 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): K of L3H0@8 (query 17) 0.200 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_det_adj_into_verb_offset0_m2](paths_C2-trained_det_adj_into_verb_offset0_m2.png)

![paths_C2-trained_det_adj_into_verb_offset0_m2_edges](paths_C2-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.85 ± 0.05 in the original, +8.61 ± 0.07 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 1.00 ± 0.01 | carries | – |
| MLP3@8 | 0 | initial | 0.98 ± 0.00 | carries | – |
| V of L0H1@4 (query 8) | 0 | initial | 0.56 ± 0.38 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | -0.01 ± 0.01 | 0.56 ± 0.38 | 1.00 ± 0.01 | 1.00 ± 0.01 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.19 ± 0.21 | 0.19 ± 0.21 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.05 ± 0.01 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.02 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.54 ± 0.38 | carries | – |
| L1H0: Q, and K and V at every source position | 11 | -0.02 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.06 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.89 ± 0.08 | carries | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | +0.04 | -0.38 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | -0.02 | -0.35 | -0.33 | -0.33 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -7.54 | -12.42 | -4.87 | -0.00 | -0.08 | -0.08 | -4.75 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | +0.67 | -1.15 | -1.81 | -0.02 | +0.01 | -0.01 | -1.78 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | -1.15 | -3.92 | -2.78 | -0.02 | -0.04 | -0.08 | -1.58 | -0.00 | -0.90 | -0.15 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -6.30 | -4.37 | +1.93 | +0.02 | -0.02 | +0.06 | +1.05 | +0.00 | -0.67 | +1.54 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | -6.57 | -7.14 | -0.56 | +0.01 | -0.12 | -0.01 | -2.85 | -0.00 | +0.21 | +0.48 | -0.40 | +0.03 | +1.47 |
| K of L3H1@4 (query 8) | 0.00 ± 0.00 | +6.97 | -7.26 | -14.23 | -0.05 | +0.04 | +0.14 | -4.56 | +0.00 | +0.02 | -1.33 | +1.16 | -0.16 | -9.98 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@4 (query 8)**: node patch 0.56 ± 0.38.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.56 ± 0.38 | carries | – |

**MLP0@8**: node patch 1.00 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.02 | none | – |
| L0H1 | 0.51 ± 0.38 | carries | – |

**MLP3@8**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.01 ± 0.01 | none | – |
| L3H0 | 0.06 ± 0.01 | none | – |
| L3H1 | 0.88 ± 0.08 | carries | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@4 (query 8): 0.56 ± 0.38
  - edge from emb: 0.56 ± 0.38; a path ends here
- MLP0@8: 1.00 ± 0.01
  - edge from L0H1: 0.51 ± 0.38; it becomes 19 receivers (8 new, 11 already in the exploration), 18 below 0.2
    - V of L0H1@4 (query 8): 0.56 ± 0.38 (already in the exploration: an initial receiver)
- MLP3@8: 0.98 ± 0.00
  - edge from L3H1: 0.88 ± 0.08; it becomes 19 receivers (8 new, 11 already in the exploration), 19 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): V of L3H1@4 (query 8) 0.193 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.2e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9.2e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.60 ± 2.00 in the original, +15.68 ± 2.01 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 13 (`<sep>`), 15 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.02 ± 0.02 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.04 ± 0.04 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.03 |
| 3 | the shared verb (position 8) | 0.10 ± 0.06 | 0.00 ± 0.00 | 0.10 ± 0.06 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.10 ± 0.06 |
| 3 | the swapped word (position 6) | 0.12 ± 0.10 | 0.00 ± 0.00 | 0.12 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.36 ± 0.11 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.34 ± 0.13 | partial | 0.48 / 0.02 / 0.50 |
| All layers: K and V of all heads at the swapped word | 16 | 0.79 ± 0.09 | carries | 0.02 / 0.98 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.27 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.67 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 15) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 15) | 0.00 ± 0.00 | +0.02 | +0.02 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 15) | 0.00 ± 0.00 | +1.71 | +3.58 | +1.88 | +0.00 | +0.02 | -0.01 | +1.86 | – | – | – | – | – | – |
| K of L1H1@8 (query 15) | 0.00 ± 0.00 | +2.50 | +2.35 | -0.16 | -0.00 | +0.00 | -0.00 | -0.15 | – | – | – | – | – | – |
| K of L2H0@8 (query 15) | 0.00 ± 0.00 | -1.01 | -1.03 | -0.02 | -0.00 | -0.02 | -0.04 | -0.63 | +0.10 | +0.02 | +0.52 | – | – | – |
| K of L2H1@8 (query 15) | 0.02 ± 0.02 | +11.99 | +5.14 | -6.84 | +0.00 | +0.01 | +0.06 | -0.51 | -5.12 | -0.36 | -1.44 | – | – | – |
| K of L3H0@8 (query 15) | 0.10 ± 0.06 | +19.02 | +6.90 | -12.13 | -0.00 | -0.02 | -0.01 | -2.17 | -3.97 | -0.02 | -0.79 | -5.26 | -0.11 | +0.25 |
| K of L3H1@8 (query 15) | 0.00 ± 0.00 | -0.96 | -7.54 | -6.57 | +0.00 | -0.00 | +0.01 | -1.43 | -1.95 | -0.14 | -1.67 | -0.51 | -0.08 | -1.10 |
| K of L0H0@6 (query 15) | 0.00 ± 0.00 | -0.39 | +0.04 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 15) | 0.00 ± 0.00 | -0.36 | -0.01 | +0.35 | +0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 15) | 0.00 ± 0.00 | -4.20 | -0.80 | +3.41 | +0.00 | +0.00 | -0.01 | +3.41 | – | – | – | – | – | – |
| K of L1H1@6 (query 15) | 0.00 ± 0.00 | +0.80 | +1.98 | +1.18 | +0.02 | -0.00 | -0.00 | +1.18 | – | – | – | – | – | – |
| K of L2H0@6 (query 15) | 0.00 ± 0.00 | -1.05 | -0.29 | +0.76 | -0.00 | -0.00 | -0.07 | +1.05 | +0.01 | -0.03 | -0.16 | – | – | – |
| K of L2H1@6 (query 15) | 0.04 ± 0.04 | +6.87 | +12.94 | +6.07 | +0.04 | +0.01 | +0.10 | +7.26 | -0.24 | -0.72 | -0.25 | – | – | – |
| K of L3H0@6 (query 15) | 0.12 ± 0.10 | +7.03 | +19.71 | +12.69 | -0.04 | -0.01 | -0.03 | +5.81 | -0.11 | -0.85 | -0.45 | -0.74 | +0.05 | +9.47 |
| K of L3H1@6 (query 15) | 0.00 ± 0.00 | +1.80 | -0.46 | -2.26 | -0.01 | +0.01 | +0.02 | -1.53 | +0.03 | -0.24 | +0.59 | -0.04 | +0.00 | -0.84 |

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
| L2H1 | 0.48 ± 0.05 | partial | 0.62 / 0.38 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.66 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 24 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@15: 0.99 ± 0.00
  - edge from L2H1: 0.48 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2
  - edge from L3H0: 0.66 ± 0.04; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.5e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_bare_verb_into_adj_offset0_m2](paths_C3-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C3-trained_bare_verb_into_adj_offset0_m2_edges](paths_C3-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.54 ± 0.10 in the original, -8.87 ± 0.04 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| V of L0H1@6 (query 8) | 0 | initial | 0.80 ± 0.35 | carries | – |
| Q of L3H1@8 | 0 | initial | 0.69 ± 0.02 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.13 | 0.80 ± 0.35 | 1.01 ± 0.00 | 1.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.05 ± 0.03 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.92 ± 0.03 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.31 ± 0.36 | partial | – |
| L0H1: Q, and K and V at every source position | 7 | 1.00 ± 0.00 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.07 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.03 ± 0.02 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.06 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.60 ± 0.03 | carries | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | -0.36 | +0.06 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | -0.34 | -0.02 | +0.32 | +0.32 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | -10.70 | -4.94 | +5.75 | +0.01 | +0.04 | +0.02 | +5.66 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.01 ± 0.00 | +1.49 | +2.93 | +1.44 | +0.03 | -0.01 | +0.01 | +1.43 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -1.66 | +1.50 | +3.15 | +0.02 | +0.03 | +0.07 | +2.96 | -0.04 | +0.53 | -0.35 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | +1.29 | -1.47 | -2.76 | -0.06 | +0.01 | -0.02 | -1.71 | -0.11 | +1.53 | -2.37 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | -6.81 | +1.36 | +8.18 | +0.08 | -0.06 | -0.16 | +2.94 | +0.11 | -1.05 | +1.62 | -0.25 | +0.02 | +4.98 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | +6.02 | +11.67 | +5.64 | +0.04 | -0.07 | -0.08 | -2.52 | -0.08 | -1.17 | +2.24 | -0.31 | +0.05 | +8.33 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@6 (query 8)**: node patch 0.80 ± 0.35.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.80 ± 0.35 | carries | – |

**Q of L3H1@8**: node patch 0.69 ± 0.02.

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

**MLP0@8**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.28 ± 0.36 | partial | – |
| L0H1 | 1.01 ± 0.00 | carries | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.04 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.09 ± 0.01 | none | – |
| L3H0 | 0.06 ± 0.01 | none | – |
| L3H1 | 0.60 ± 0.03 | carries | – |

The recursion (depth at most 4) reached 36 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@6 (query 8): 0.80 ± 0.35
  - edge from emb: 0.80 ± 0.35; a path ends here
- Q of L3H1@8: 0.69 ± 0.02
- MLP0@8: 1.00 ± 0.00
  - edge from L0H0: 0.28 ± 0.36; it becomes 19 receivers (12 new, 7 already in the exploration), 19 below 0.2
  - edge from L0H1: 1.01 ± 0.00; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - V of L0H1@6 (query 8): 0.80 ± 0.35 (already in the exploration: an initial receiver)
- MLP3@8: 0.99 ± 0.00
  - edge from L3H1: 0.60 ± 0.03; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - Q of L3H1@8: 0.69 ± 0.02 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.8e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9.8e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.68 ± 2.01 in the original, -15.60 ± 2.00 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 12 (`<sep>`), 13 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@13 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@6 | 1 | MLP0 → V of L3H0@6 (query 13) | 0.55 ± 0.14 | carries | 0.03 / 0.11 / 0.86 |
| V of L3H0@6 (query 13) | 0 | initial | 0.28 ± 0.14 | partial | 0.34 / 0.00 / 0.66 |
| K of L3H0@6 (query 13) | 0 | initial | 0.22 ± 0.11 | partial | 0.94 / 0.00 / 0.06 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.07 ± 0.02 | 0.07 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.02 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.09 ± 0.09 | 0.09 ± 0.09 | 0.02 ± 0.03 |
| 3 | the shared verb (position 8) | 0.15 ± 0.08 | 0.00 ± 0.00 | 0.15 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.08 |
| 3 | the swapped word (position 6) | 0.22 ± 0.11 | 0.00 ± 0.00 | 0.22 ± 0.11 | 0.28 ± 0.14 | 0.00 ± 0.00 | 0.28 ± 0.14 | 0.25 ± 0.11 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.29 ± 0.13 | partial | 0.94 / 0.06 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.49 ± 0.13 | partial | 0.02 / 0.00 / 0.98 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.33 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.73 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 13) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 13) | 0.00 ± 0.00 | +0.02 | +0.02 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 13) | 0.00 ± 0.00 | +3.54 | +1.76 | -1.78 | -0.00 | -0.02 | +0.01 | -1.76 | – | – | – | – | – | – |
| K of L1H1@8 (query 13) | 0.00 ± 0.00 | +2.33 | +2.49 | +0.16 | -0.00 | +0.00 | +0.01 | +0.16 | – | – | – | – | – | – |
| K of L2H0@8 (query 13) | 0.00 ± 0.00 | -1.06 | -1.02 | +0.03 | +0.00 | +0.02 | +0.03 | +0.58 | -0.09 | -0.01 | -0.53 | – | – | – |
| K of L2H1@8 (query 13) | 0.07 ± 0.02 | +5.13 | +12.02 | +6.90 | +0.00 | -0.01 | -0.05 | +0.44 | +4.59 | +0.33 | +1.08 | – | – | – |
| K of L3H0@8 (query 13) | 0.15 ± 0.08 | +6.61 | +17.89 | +11.28 | -0.00 | +0.02 | +0.01 | +1.89 | +3.84 | -0.00 | +0.29 | +5.02 | +0.12 | -0.12 |
| K of L3H1@8 (query 13) | 0.00 ± 0.00 | -7.97 | -1.94 | +6.03 | +0.00 | +0.00 | -0.00 | +1.54 | +1.51 | +0.13 | +1.69 | -0.26 | +0.06 | +0.99 |
| K of L0H0@6 (query 13) | 0.00 ± 0.00 | +0.04 | -0.40 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 13) | 0.00 ± 0.00 | -0.01 | -0.34 | -0.33 | -0.33 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 13) | 0.00 ± 0.00 | -0.77 | -4.07 | -3.30 | +0.00 | -0.00 | +0.01 | -3.31 | – | – | – | – | – | – |
| K of L1H1@6 (query 13) | 0.00 ± 0.00 | +1.96 | +0.77 | -1.18 | -0.01 | +0.01 | +0.00 | -1.17 | – | – | – | – | – | – |
| K of L2H0@6 (query 13) | 0.00 ± 0.00 | -0.33 | -1.03 | -0.70 | -0.00 | +0.00 | +0.07 | -1.02 | -0.02 | +0.04 | +0.27 | – | – | – |
| K of L2H1@6 (query 13) | 0.01 ± 0.02 | +12.91 | +7.27 | -5.64 | -0.01 | -0.01 | -0.10 | -6.69 | +0.21 | +0.49 | +0.58 | – | – | – |
| K of L3H0@6 (query 13) | 0.22 ± 0.11 | +18.73 | +7.37 | -11.35 | +0.06 | +0.02 | +0.05 | -5.40 | +0.07 | +0.59 | +1.30 | +0.84 | -0.05 | -8.41 |
| K of L3H1@6 (query 13) | 0.00 ± 0.00 | -1.68 | +0.79 | +2.47 | +0.02 | -0.01 | -0.01 | +2.67 | -0.01 | +0.11 | -0.67 | -0.10 | +0.00 | +0.71 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@6 (query 13)**: node patch 0.22 ± 0.11; attention score +18.73 in the original, +7.37 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.06 ± 0.03 | -1% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -5.40 ± 0.60 | +48% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.07 ± 0.05 | -1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.59 ± 0.13 | -5% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.30 ± 0.23 | -11% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.84 ± 0.21 | -7% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.05 ± 0.02 | +0% |
| MLP2 | 0.04 ± 0.04 | none | 1.00 / 0.00 / 0.00 | -8.41 ± 0.46 | +74% |

**V of L3H0@6 (query 13)**: node patch 0.28 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.29 ± 0.15 | partial | 0.19 / 0.02 / 0.80 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.57 ± 0.06 | carries | 0.14 / 0.86 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.73 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP0@6**: node patch 0.55 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.51 ± 0.16 | carries | 0.02 / 0.09 / 0.89 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 25 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@6 (query 13): 0.22 ± 0.11
- V of L3H0@6 (query 13): 0.28 ± 0.14
  - edge from MLP0: 0.29 ± 0.15; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@6: 0.55 ± 0.14
      - edge from emb: 0.51 ± 0.16; a path ends here
- MLP3@13: 0.99 ± 0.00
  - edge from L2H1: 0.57 ± 0.06; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2
  - edge from L3H0: 0.73 ± 0.03; it becomes 23 receivers (12 new, 11 already in the exploration), 21 below 0.2
    - K of L3H0@6 (query 13): 0.22 ± 0.11 (already in the exploration: an initial receiver)
    - V of L3H0@6 (query 13): 0.28 ± 0.14 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.3e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_bare_adj_into_verb_offset0_m2](paths_C3-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C3-trained_bare_adj_into_verb_offset0_m2_edges](paths_C3-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.87 ± 0.04 in the original, +8.54 ± 0.10 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.46 ± 0.12 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.07 | 0.47 ± 0.12 | 0.46 ± 0.12 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.95 ± 0.03 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.09 ± 0.05 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.04 ± 0.07 | none | – |
| L1H0: Q, and K and V at every source position | 7 | -0.02 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.07 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.66 ± 0.10 | carries | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | +0.06 | -0.36 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | -0.02 | -0.34 | -0.32 | -0.32 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | -5.86 | -12.11 | -6.24 | +0.00 | -0.06 | -0.05 | -6.16 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | +2.40 | +0.75 | -1.65 | -0.02 | +0.01 | -0.01 | -1.61 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -1.90 | -4.22 | -2.32 | -0.02 | -0.03 | -0.05 | -1.96 | +0.00 | -0.67 | +0.46 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | -2.69 | -1.62 | +1.06 | +0.02 | -0.01 | +0.04 | +0.38 | +0.05 | -0.69 | +1.31 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | -4.27 | -7.69 | -3.42 | +0.01 | -0.10 | -0.02 | -3.54 | +0.04 | +0.10 | -0.06 | -0.07 | -0.00 | -0.49 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | -0.37 | -11.01 | -10.64 | -0.05 | +0.02 | +0.09 | -1.20 | -0.03 | -0.12 | -2.73 | +0.05 | +0.02 | -7.54 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@8**: node patch 0.46 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.03 ± 0.06 | none | – |

**MLP3@8**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.01 ± 0.00 | none | – |
| L2H0 | -0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.12 ± 0.02 | none | – |
| L3H0 | 0.07 ± 0.00 | none | – |
| L3H1 | 0.65 ± 0.09 | carries | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@8: 0.46 ± 0.12
- MLP3@8: 0.98 ± 0.00
  - edge from L3H1: 0.65 ± 0.09; it becomes 19 receivers (12 new, 7 already in the exploration), 19 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 8e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 8e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.71 ± 1.95 in the original, +15.47 ± 2.01 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 16 (`<sep>`), 17 (head-final word), 18 (head-final word), 20 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@20 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.02 ± 0.03 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.05 ± 0.05 | 0.05 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.18 ± 0.03 |
| 3 | the shared verb (position 10) | 0.06 ± 0.05 | 0.00 ± 0.00 | 0.06 ± 0.05 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.07 ± 0.05 |
| 3 | the swapped word (position 8) | 0.10 ± 0.09 | 0.00 ± 0.00 | 0.10 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.32 ± 0.09 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.21 ± 0.11 | partial | 0.81 / 0.00 / 0.19 |
| All layers: K and V of all heads at the swapped word | 16 | 0.76 ± 0.09 | carries | 0.02 / 0.98 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.30 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 0.65 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 20) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 20) | 0.00 ± 0.00 | +0.02 | +0.02 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 20) | 0.00 ± 0.00 | +1.75 | +3.42 | +1.67 | -0.00 | +0.02 | -0.01 | +1.66 | – | – | – | – | – | – |
| K of L1H1@10 (query 20) | 0.00 ± 0.00 | +2.35 | +2.21 | -0.13 | +0.00 | +0.00 | -0.00 | -0.13 | – | – | – | – | – | – |
| K of L2H0@10 (query 20) | 0.00 ± 0.00 | -0.68 | -1.22 | -0.53 | -0.00 | -0.02 | -0.03 | -0.95 | -0.01 | +0.02 | +0.40 | – | – | – |
| K of L2H1@10 (query 20) | 0.02 ± 0.03 | +13.50 | +4.98 | -8.52 | +0.00 | +0.01 | +0.05 | -0.37 | -6.40 | -0.35 | -1.97 | – | – | – |
| K of L3H0@10 (query 20) | 0.06 ± 0.05 | +21.18 | +7.93 | -13.25 | +0.00 | -0.02 | -0.01 | -1.77 | -4.24 | -0.11 | -1.28 | -5.56 | -0.08 | -0.01 |
| K of L3H1@10 (query 20) | 0.00 ± 0.00 | -0.00 | -6.88 | -6.88 | +0.00 | -0.00 | +0.01 | -1.48 | -2.23 | -0.21 | -1.56 | -1.28 | -0.06 | -0.24 |
| K of L0H0@8 (query 20) | 0.00 ± 0.00 | -0.37 | +0.08 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 20) | 0.00 ± 0.00 | -0.34 | +0.02 | +0.36 | +0.36 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 20) | 0.00 ± 0.00 | -3.17 | -0.50 | +2.67 | +0.01 | -0.01 | +0.01 | +2.67 | – | – | – | – | – | – |
| K of L1H1@8 (query 20) | 0.00 ± 0.00 | +0.52 | +1.85 | +1.33 | +0.02 | -0.00 | -0.00 | +1.32 | – | – | – | – | – | – |
| K of L2H0@8 (query 20) | 0.00 ± 0.00 | -0.80 | -0.09 | +0.71 | +0.00 | -0.00 | -0.06 | +1.01 | -0.00 | -0.07 | -0.14 | – | – | – |
| K of L2H1@8 (query 20) | 0.05 ± 0.05 | +7.23 | +14.47 | +7.24 | +0.04 | +0.01 | +0.09 | +7.81 | -0.06 | -0.90 | +0.34 | – | – | – |
| K of L3H0@8 (query 20) | 0.10 ± 0.09 | +6.79 | +21.66 | +14.87 | -0.03 | -0.01 | -0.03 | +6.08 | -0.03 | -0.89 | +0.10 | -0.51 | +0.06 | +10.54 |
| K of L3H1@8 (query 20) | 0.00 ± 0.00 | +2.89 | +0.63 | -2.26 | -0.01 | +0.01 | +0.02 | -0.74 | +0.01 | -0.40 | +0.59 | -0.15 | +0.01 | -1.33 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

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
| L2H1 | 0.52 ± 0.05 | carries | 0.38 / 0.62 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.64 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 32 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@20: 0.99 ± 0.00
  - edge from L2H1: 0.52 ± 0.05; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2
  - edge from L3H0: 0.64 ± 0.04; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.6e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_det_verb_into_adj_offset0_m2](paths_C3-trained_det_verb_into_adj_offset0_m2.png)

![paths_C3-trained_det_verb_into_adj_offset0_m2_edges](paths_C3-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: +8.58 ± 0.06 in the original, -8.88 ± 0.06 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@10 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| Q of L3H1@10 | 0 | initial | 0.70 ± 0.01 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.20 | 0.96 ± 0.16 | 1.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.04 ± 0.02 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.89 ± 0.02 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.03 ± 0.13 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.69 ± 0.39 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | -0.03 ± 0.02 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.08 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.68 ± 0.03 | carries | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | -0.34 | +0.10 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | -0.33 | +0.00 | +0.33 | +0.33 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.00 ± 0.00 | -10.13 | -5.80 | +4.33 | +0.01 | +0.02 | +0.03 | +4.25 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.01 ± 0.00 | +1.20 | +3.01 | +1.81 | +0.03 | -0.01 | -0.00 | +1.81 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -1.56 | +1.38 | +2.94 | +0.02 | +0.02 | +0.06 | +2.46 | -0.01 | +0.76 | -0.34 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | +2.33 | -1.13 | -3.46 | -0.06 | +0.01 | -0.01 | -2.49 | -0.02 | +1.40 | -2.29 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | -7.85 | +1.00 | +8.84 | +0.08 | -0.05 | -0.14 | +3.68 | +0.02 | -1.29 | +1.84 | -0.26 | +0.01 | +5.08 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | +4.93 | +12.54 | +7.61 | +0.03 | -0.05 | -0.07 | -1.10 | -0.04 | -1.28 | +2.22 | -0.19 | +0.05 | +8.85 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L3H1@10**: node patch 0.70 ± 0.01.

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

**MLP0@10**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.02 ± 0.12 | none | – |
| L0H1 | 0.65 ± 0.42 | carries | – |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.04 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.07 ± 0.00 | none | – |
| L3H0 | 0.08 ± 0.01 | none | – |
| L3H1 | 0.68 ± 0.03 | carries | – |

The recursion (depth at most 4) reached 32 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L3H1@10: 0.70 ± 0.01
- MLP0@10: 1.00 ± 0.00
  - edge from L0H1: 0.65 ± 0.42; it becomes 23 receivers (16 new, 7 already in the exploration), 23 below 0.2
- MLP3@10: 0.99 ± 0.00
  - edge from L3H1: 0.68 ± 0.03; it becomes 23 receivers (16 new, 7 already in the exploration), 22 below 0.2
    - Q of L3H1@10: 0.70 ± 0.01 (already in the exploration: an initial receiver)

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

Unpatched value of the measurement before it is normalized: +15.47 ± 2.01 in the original, -15.71 ± 1.95 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 15 (`<sep>`), 16 (head-final word), 17 (head-final word), 18 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@18 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@8 | 1 | MLP0 → V of L3H0@8 (query 18) | 0.75 ± 0.12 | carries | 0.00 / 0.73 / 0.27 |
| K of L3H0@8 (query 18) | 0 | initial | 0.32 ± 0.12 | partial | 0.86 / 0.09 / 0.05 |
| V of L3H0@8 (query 18) | 0 | initial | 0.27 ± 0.14 | partial | 0.55 / 0.00 / 0.45 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.00 ± 0.00 | 0.06 ± 0.02 | 0.06 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.02 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.10 ± 0.10 | 0.10 ± 0.10 | 0.02 ± 0.03 |
| 3 | the shared verb (position 10) | 0.18 ± 0.09 | 0.00 ± 0.00 | 0.18 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.18 ± 0.08 |
| 3 | the swapped word (position 8) | 0.32 ± 0.12 | 0.00 ± 0.00 | 0.32 ± 0.12 | 0.27 ± 0.14 | 0.00 ± 0.00 | 0.27 ± 0.14 | 0.33 ± 0.12 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.32 ± 0.12 | partial | 0.92 / 0.08 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.52 ± 0.12 | carries | 0.03 / 0.06 / 0.91 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.35 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 0.70 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 18) | 0.00 ± 0.00 | +0.08 | +0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 18) | 0.00 ± 0.00 | +0.02 | +0.02 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 18) | 0.00 ± 0.00 | +3.43 | +1.71 | -1.72 | -0.00 | -0.02 | +0.01 | -1.71 | – | – | – | – | – | – |
| K of L1H1@10 (query 18) | 0.00 ± 0.00 | +2.18 | +2.34 | +0.16 | +0.00 | -0.00 | +0.00 | +0.16 | – | – | – | – | – | – |
| K of L2H0@10 (query 18) | 0.00 ± 0.00 | -1.18 | -0.62 | +0.56 | +0.00 | +0.02 | +0.03 | +0.88 | +0.07 | -0.01 | -0.50 | – | – | – |
| K of L2H1@10 (query 18) | 0.06 ± 0.02 | +4.80 | +13.55 | +8.75 | -0.00 | -0.01 | -0.04 | +0.46 | +5.92 | +0.37 | +1.49 | – | – | – |
| K of L3H0@10 (query 18) | 0.18 ± 0.09 | +8.11 | +20.94 | +12.83 | -0.00 | +0.02 | +0.01 | +1.82 | +4.08 | +0.08 | +0.86 | +5.24 | +0.09 | +0.53 |
| K of L3H1@10 (query 18) | 0.00 ± 0.00 | -7.22 | -0.49 | +6.73 | +0.00 | +0.00 | -0.01 | +1.60 | +2.14 | +0.23 | +1.37 | +0.96 | +0.05 | +0.10 |
| K of L0H0@8 (query 18) | 0.00 ± 0.00 | +0.08 | -0.36 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 18) | 0.00 ± 0.00 | +0.01 | -0.34 | -0.35 | -0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 18) | 0.00 ± 0.00 | -0.52 | -3.22 | -2.70 | -0.01 | +0.01 | -0.01 | -2.70 | – | – | – | – | – | – |
| K of L1H1@8 (query 18) | 0.00 ± 0.00 | +1.88 | +0.58 | -1.30 | -0.01 | +0.00 | +0.00 | -1.29 | – | – | – | – | – | – |
| K of L2H0@8 (query 18) | 0.00 ± 0.00 | -0.03 | -0.77 | -0.73 | -0.00 | +0.01 | +0.05 | -0.99 | +0.00 | +0.07 | +0.15 | – | – | – |
| K of L2H1@8 (query 18) | 0.01 ± 0.03 | +14.52 | +7.32 | -7.20 | -0.02 | -0.01 | -0.08 | -7.68 | +0.05 | +0.75 | -0.16 | – | – | – |
| K of L3H0@8 (query 18) | 0.32 ± 0.12 | +21.49 | +6.74 | -14.75 | +0.05 | +0.02 | +0.05 | -6.14 | +0.01 | +0.76 | +0.35 | +0.58 | -0.06 | -10.05 |
| K of L3H1@8 (query 18) | 0.00 ± 0.00 | +0.00 | +2.31 | +2.31 | +0.01 | -0.01 | -0.02 | +1.22 | -0.01 | +0.45 | -0.75 | +0.17 | -0.01 | +1.52 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H0@8 (query 18)**: node patch 0.32 ± 0.12; attention score +21.49 in the original, +6.74 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.03 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -6.14 ± 0.63 | +42% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.02 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.76 ± 0.09 | -5% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.35 ± 0.24 | -2% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.58 ± 0.22 | -4% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.06 ± 0.02 | +0% |
| MLP2 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 | -10.05 ± 0.39 | +68% |

**V of L3H0@8 (query 18)**: node patch 0.27 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.28 ± 0.15 | partial | 0.17 / 0.02 / 0.81 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.58 ± 0.05 | carries | 0.05 / 0.95 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.70 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| L3H1 | -0.07 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP0@8**: node patch 0.75 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.70 ± 0.15 | carries | 0.02 / 0.66 / 0.33 |
| L0H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 33 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H0@8 (query 18): 0.32 ± 0.12
- V of L3H0@8 (query 18): 0.27 ± 0.14
  - edge from MLP0: 0.28 ± 0.15; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@8: 0.75 ± 0.12
      - edge from emb: 0.70 ± 0.15; a path ends here
- MLP3@18: 0.99 ± 0.00
  - edge from L2H1: 0.58 ± 0.05; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2
  - edge from L3H0: 0.70 ± 0.03; it becomes 31 receivers (16 new, 15 already in the exploration), 29 below 0.2
    - K of L3H0@8 (query 18): 0.32 ± 0.12 (already in the exploration: an initial receiver)
    - V of L3H0@8 (query 18): 0.27 ± 0.14 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_det_adj_into_verb_offset0_m2](paths_C3-trained_det_adj_into_verb_offset0_m2.png)

![paths_C3-trained_det_adj_into_verb_offset0_m2_edges](paths_C3-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: -8.88 ± 0.06 in the original, +8.58 ± 0.06 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@10 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@10 | 0 | initial | 0.41 ± 0.12 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.02 | 0.17 ± 0.09 | 0.43 ± 0.13 | 0.41 ± 0.12 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.96 ± 0.02 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.09 ± 0.06 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.02 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.17 ± 0.08 | none | – |
| L1H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.06 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.83 ± 0.09 | carries | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | +0.10 | -0.34 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | +0.00 | -0.33 | -0.33 | -0.33 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.00 ± 0.00 | -7.37 | -12.08 | -4.72 | -0.00 | -0.04 | -0.05 | -4.65 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | +2.26 | +0.27 | -1.99 | -0.02 | +0.01 | -0.01 | -1.96 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -1.94 | -3.68 | -1.74 | -0.01 | -0.03 | -0.04 | -1.48 | -0.00 | -0.85 | +0.72 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | -2.48 | -0.83 | +1.65 | +0.02 | -0.02 | +0.04 | +0.91 | +0.01 | -0.66 | +1.37 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | -5.05 | -7.21 | -2.16 | +0.01 | -0.07 | -0.01 | -2.60 | +0.00 | -0.02 | +0.10 | -0.10 | -0.00 | -0.06 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | +0.06 | -12.01 | -12.07 | -0.05 | +0.02 | +0.09 | -2.23 | +0.01 | +0.10 | -2.83 | +0.16 | +0.04 | -8.20 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@10**: node patch 0.41 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.02 | none | – |
| L0H1 | 0.17 ± 0.08 | none | – |

**MLP3@10**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | -0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.09 ± 0.01 | none | – |
| L3H0 | 0.05 ± 0.01 | none | – |
| L3H1 | 0.82 ± 0.09 | carries | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@10: 0.41 ± 0.12
- MLP3@10: 0.98 ± 0.00
  - edge from L3H1: 0.82 ± 0.09; it becomes 23 receivers (16 new, 7 already in the exploration), 23 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 7.9e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 8.1e-08 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C3-trained_det_adj_into_verb_offset0_m1](paths_C3-trained_det_adj_into_verb_offset0_m1.png)

![paths_C3-trained_det_adj_into_verb_offset0_m1_edges](paths_C3-trained_det_adj_into_verb_offset0_m1_edges.png)

## Other offsets against offset 0

Node and joint patches only. One row per patch of an initial receiver or joint set whose mean reaches 0.2 at some offset of the grid; a dash where the grid is not reported or was not run at that offset.

| Grid | Exploration | Patch | Offset 0 | Offset 50 | Offset 99 |
|---|---|---|---|---|---|
| C1 bare verb_into_adj | P-M2 | K of L2H1@5 (query 9) | – | 0.25 | 0.25 |
| C1 bare verb_into_adj | P-M2 | K of L3H0@5 (query 9) | – | 0.21 | 0.21 |
| C1 bare verb_into_adj | P-M2 | MLP3@9 | – | 0.99 | 0.99 |
| C1 bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | – | 0.24 | 0.23 |
| C1 bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | – | 0.27 | 0.26 |
| C1 bare verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | – | 0.30 | 0.27 |
| C1 bare verb_into_adj | P-M2 | L3: K of both heads at the shared verb | – | 0.21 | 0.21 |
| C1 bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | – | 0.22 | 0.21 |
| C1 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | – | 0.46 | 0.46 |
| C1 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | – | 0.49 | 0.41 |
| C1 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | – | 0.89 | 0.86 |
| C1 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | – | 0.99 | 0.99 |
| C1 bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | – | 0.24 | 0.21 |
| C1 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | – | 0.49 | 0.45 |
| C1 bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | – | 0.46 | 0.44 |
| C1 bare verb_into_adj | P-M2 | Everything together | – | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | V of L0H1@3 (query 5) | – | 0.87 | 0.47 |
| C1 bare verb_into_adj | P-M1 | Q of L3H1@5 | – | 0.82 | 0.82 |
| C1 bare verb_into_adj | P-M1 | MLP0@5 | – | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | MLP3@5 | – | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | – | 1.00 | 1.01 |
| C1 bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | – | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | – | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | – | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | – | 0.90 | 0.90 |
| C1 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | – | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | – | 0.25 | 0.09 |
| C1 bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | – | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | L1H0: Q, and K and V at every source position | – | 0.29 | 0.10 |
| C1 bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | – | 0.49 | 0.47 |
| C1 bare verb_into_adj | P-M1 | Everything together | – | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M2 | K of L2H1@3 (query 8) | – | 0.23 | 0.21 |
| C1 bare adj_into_verb | P-M2 | V of L2H1@3 (query 8) | – | 0.24 | 0.24 |
| C1 bare adj_into_verb | P-M2 | K of L3H0@5 (query 8) | – | 0.27 | 0.33 |
| C1 bare adj_into_verb | P-M2 | V of L3H0@3 (query 8) | – | 0.27 | 0.24 |
| C1 bare adj_into_verb | P-M2 | MLP3@8 | – | 0.99 | 0.99 |
| C1 bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | – | 0.19 | 0.21 |
| C1 bare adj_into_verb | P-M2 | L2: K of both heads at the swapped word | – | 0.22 | 0.21 |
| C1 bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | – | 0.21 | 0.21 |
| C1 bare adj_into_verb | P-M2 | L3: K of both heads at the shared verb | – | 0.27 | 0.33 |
| C1 bare adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | – | 0.30 | 0.35 |
| C1 bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | – | 0.27 | 0.24 |
| C1 bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | – | 0.29 | 0.25 |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | – | 0.61 | 0.67 |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | – | 0.62 | 0.60 |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads at `<sep>` | – | 0.19 | 0.21 |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | – | 1.09 | 1.05 |
| C1 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | – | 0.99 | 0.99 |
| C1 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | – | 0.49 | 0.49 |
| C1 bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | – | 0.67 | 0.67 |
| C1 bare adj_into_verb | P-M2 | Everything together | – | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M1 | MLP0@5 | – | 0.74 | 0.84 |
| C1 bare adj_into_verb | P-M1 | MLP3@5 | – | 0.98 | 0.98 |
| C1 bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | – | 0.79 | 0.86 |
| C1 bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | – | 0.77 | 0.86 |
| C1 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | – | 0.95 | 0.96 |
| C1 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | – | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | – | 0.99 | 0.99 |
| C1 bare adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | – | 0.52 | 0.61 |
| C1 bare adj_into_verb | P-M1 | Everything together | – | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M2 | K of L3H0@6 (query 11) | – | 0.21 | 0.21 |
| C1 det verb_into_adj | P-M2 | MLP3@11 | – | 0.99 | 0.99 |
| C1 det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | – | 0.19 | 0.21 |
| C1 det verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | – | 0.20 | 0.20 |
| C1 det verb_into_adj | P-M2 | L3: K of both heads at the shared verb | – | 0.21 | 0.21 |
| C1 det verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | – | 0.21 | 0.21 |
| C1 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | – | 0.45 | 0.46 |
| C1 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | – | 0.42 | 0.39 |
| C1 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | – | 0.86 | 0.85 |
| C1 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | – | 0.99 | 0.99 |
| C1 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | – | 0.33 | 0.35 |
| C1 det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | – | 0.60 | 0.59 |
| C1 det verb_into_adj | P-M2 | Everything together | – | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | V of L0H1@4 (query 6) | – | 0.12 | 0.33 |
| C1 det verb_into_adj | P-M1 | Q of L3H1@6 | – | 0.82 | 0.80 |
| C1 det verb_into_adj | P-M1 | MLP0@6 | – | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | MLP3@6 | – | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | – | 0.98 | 1.00 |
| C1 det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | – | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | – | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | – | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | – | 0.90 | 0.89 |
| C1 det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | – | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | – | 0.85 | 0.99 |
| C1 det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | – | 0.48 | 0.47 |
| C1 det verb_into_adj | P-M1 | Everything together | – | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M2 | K of L2H1@4 (query 11) | – | 0.31 | 0.29 |
| C1 det adj_into_verb | P-M2 | V of L2H1@4 (query 11) | – | 0.38 | 0.39 |
| C1 det adj_into_verb | P-M2 | K of L3H0@6 (query 11) | – | 0.28 | 0.32 |
| C1 det adj_into_verb | P-M2 | V of L3H0@4 (query 11) | – | 0.20 | 0.19 |
| C1 det adj_into_verb | P-M2 | MLP1@11 | – | 0.12 | 0.20 |
| C1 det adj_into_verb | P-M2 | MLP3@11 | – | 0.99 | 0.99 |
| C1 det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | – | 0.20 | 0.20 |
| C1 det adj_into_verb | P-M2 | L2: K of both heads at the swapped word | – | 0.30 | 0.28 |
| C1 det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | – | 0.23 | 0.26 |
| C1 det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | – | 0.20 | 0.20 |
| C1 det adj_into_verb | P-M2 | L3: K of both heads at the shared verb | – | 0.28 | 0.32 |
| C1 det adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | – | 0.29 | 0.34 |
| C1 det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | – | 0.20 | 0.19 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | – | 0.60 | 0.67 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | – | 0.51 | 0.52 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | – | 1.03 | 1.02 |
| C1 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | – | 0.99 | 0.99 |
| C1 det adj_into_verb | P-M2 | L1H1: Q, and K and V at every source position | – | 0.24 | 0.15 |
| C1 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | – | 0.54 | 0.56 |
| C1 det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | – | 0.59 | 0.51 |
| C1 det adj_into_verb | P-M2 | Everything together | – | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | MLP0@6 | – | 0.78 | 0.87 |
| C1 det adj_into_verb | P-M1 | MLP3@6 | – | 0.98 | 0.98 |
| C1 det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | – | 0.80 | 0.89 |
| C1 det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | – | 0.81 | 0.88 |
| C1 det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | – | 0.96 | 0.95 |
| C1 det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | – | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | – | 0.99 | 0.99 |
| C1 det adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | – | 0.68 | 0.65 |
| C1 det adj_into_verb | P-M1 | Everything together | – | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M2 | K of L3H0@3 (query 13) | 0.26 | 0.21 | 0.17 |
| C2 bare verb_into_adj | P-M2 | MLP3@13 | 0.99 | 0.99 | 0.99 |
| C2 bare verb_into_adj | P-M2 | L3: K of both heads at the swapped word | 0.26 | 0.21 | 0.17 |
| C2 bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.57 | 0.49 | 0.43 |
| C2 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.75 | 0.70 | 0.71 |
| C2 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 0.99 | 0.99 |
| C2 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 0.80 | 0.81 | 0.81 |
| C2 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | Q of L3H1@7 | 0.89 | 0.90 | 0.89 |
| C2 bare verb_into_adj | P-M1 | K of L3H1@4 (query 7) | 0.44 | 0.36 | 0.26 |
| C2 bare verb_into_adj | P-M1 | MLP0@7 | 0.98 | 0.92 | 0.34 |
| C2 bare verb_into_adj | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2 bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.40 | 0.16 | -0.02 |
| C2 bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.98 | 0.93 | 0.37 |
| C2 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 1.01 | 1.01 | 1.00 |
| C2 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.25 | 0.07 | 0.01 |
| C2 bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.71 | 0.71 | 0.74 |
| C2 bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M2 | K of L3H0@3 (query 12) | 0.39 | 0.42 | 0.42 |
| C2 bare adj_into_verb | P-M2 | K of L3H0@7 (query 12) | 0.14 | 0.19 | 0.23 |
| C2 bare adj_into_verb | P-M2 | V of L3H0@3 (query 12) | 0.34 | 0.35 | 0.34 |
| C2 bare adj_into_verb | P-M2 | MLP3@12 | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.14 | 0.19 | 0.23 |
| C2 bare adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.14 | 0.20 | 0.23 |
| C2 bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.39 | 0.42 | 0.42 |
| C2 bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.34 | 0.35 | 0.34 |
| C2 bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.39 | 0.42 | 0.42 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.20 | 0.27 | 0.29 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.64 | 0.71 | 0.79 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.98 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 1.00 | 0.99 |
| C2 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.21 | 0.20 | 0.21 |
| C2 bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 0.83 | 0.83 | 0.81 |
| C2 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | V of L0H1@3 (query 7) | 0.19 | 0.39 | 0.60 |
| C2 bare adj_into_verb | P-M1 | V of L3H1@3 (query 7) | 0.04 | 0.07 | 0.50 |
| C2 bare adj_into_verb | P-M1 | MLP0@7 | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M1 | MLP3@7 | 0.98 | 0.98 | 0.98 |
| C2 bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M1 | L3: V of both heads at the swapped word | 0.04 | 0.07 | 0.50 |
| C2 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.18 | 0.36 | 0.60 |
| C2 bare adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.81 | 0.83 | 0.97 |
| C2 bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M2 | MLP3@15 | 0.99 | 0.99 | 0.99 |
| C2 det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.47 | 0.35 | 0.46 |
| C2 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.67 | 0.58 | 0.68 |
| C2 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 0.99 | 0.99 |
| C2 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 0.79 | 0.81 | 0.79 |
| C2 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | Q of L3H1@8 | 0.89 | 0.90 | 0.89 |
| C2 det verb_into_adj | P-M1 | K of L3H1@5 (query 8) | 0.18 | 0.18 | 0.25 |
| C2 det verb_into_adj | P-M1 | MLP0@8 | 0.88 | 0.38 | 0.58 |
| C2 det verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C2 det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.89 | 0.41 | 0.61 |
| C2 det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.73 | 0.75 | 0.74 |
| C2 det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M2 | K of L3H0@4 (query 15) | 0.44 | 0.41 | 0.39 |
| C2 det adj_into_verb | P-M2 | K of L3H0@8 (query 15) | 0.21 | 0.31 | 0.21 |
| C2 det adj_into_verb | P-M2 | V of L3H0@4 (query 15) | 0.32 | 0.33 | 0.33 |
| C2 det adj_into_verb | P-M2 | MLP3@15 | 0.99 | 0.99 | 0.99 |
| C2 det adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.21 | 0.31 | 0.21 |
| C2 det adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.22 | 0.31 | 0.21 |
| C2 det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.44 | 0.41 | 0.39 |
| C2 det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.32 | 0.33 | 0.33 |
| C2 det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.44 | 0.41 | 0.39 |
| C2 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.27 | 0.40 | 0.30 |
| C2 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.69 | 0.62 | 0.56 |
| C2 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 0.99 | 1.00 |
| C2 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.22 | 0.20 | 0.23 |
| C2 det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 0.80 | 0.82 | 0.80 |
| C2 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M1 | V of L0H1@4 (query 8) | 0.56 | 0.60 | 0.54 |
| C2 det adj_into_verb | P-M1 | V of L3H1@4 (query 8) | 0.19 | 0.45 | 0.35 |
| C2 det adj_into_verb | P-M1 | MLP0@8 | 1.00 | 0.99 | 0.99 |
| C2 det adj_into_verb | P-M1 | MLP3@8 | 0.98 | 0.98 | 0.98 |
| C2 det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 1.00 | 0.99 | 0.99 |
| C2 det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 0.99 | 0.99 |
| C2 det adj_into_verb | P-M1 | L3: V of both heads at the swapped word | 0.19 | 0.45 | 0.35 |
| C2 det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 0.99 | 0.99 |
| C2 det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 det adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.54 | 0.62 | 0.53 |
| C2 det adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.89 | 0.95 | 0.94 |
| C2 det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M2 | MLP3@12 | 0.99 | 0.99 | 0.99 |
| C3 bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.33 | 0.28 | 0.34 |
| C3 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.26 | 0.31 | 0.37 |
| C3 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.76 | 0.69 | 0.77 |
| C3 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 0.99 |
| C3 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.26 | 0.26 | 0.27 |
| C3 bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 0.71 | 0.69 | 0.65 |
| C3 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | V of L0H1@6 (query 8) | 0.80 | 0.74 | 0.19 |
| C3 bare verb_into_adj | P-M1 | Q of L3H1@8 | 0.69 | 0.67 | 0.68 |
| C3 bare verb_into_adj | P-M1 | MLP0@8 | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3 bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 1.01 | 1.00 | 1.01 |
| C3 bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.92 | 0.89 | 0.88 |
| C3 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.31 | 0.30 | 0.06 |
| C3 bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.60 | 0.60 | 0.65 |
| C3 bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M2 | K of L3H0@6 (query 11) | 0.33 | 0.32 | 0.24 |
| C3 bare adj_into_verb | P-M2 | V of L3H0@6 (query 11) | 0.30 | 0.29 | 0.28 |
| C3 bare adj_into_verb | P-M2 | MLP3@11 | 0.99 | 0.99 | 0.99 |
| C3 bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.33 | 0.32 | 0.24 |
| C3 bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.30 | 0.29 | 0.28 |
| C3 bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.36 | 0.34 | 0.26 |
| C3 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.30 | 0.39 | 0.30 |
| C3 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.62 | 0.58 | 0.52 |
| C3 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.30 | 0.31 | 0.35 |
| C3 bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 0.75 | 0.75 | 0.73 |
| C3 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M1 | MLP0@8 | 0.46 | 0.46 | 0.44 |
| C3 bare adj_into_verb | P-M1 | MLP3@8 | 0.98 | 0.98 | 0.98 |
| C3 bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.47 | 0.47 | 0.45 |
| C3 bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.46 | 0.46 | 0.44 |
| C3 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.95 | 0.96 | 0.98 |
| C3 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 bare adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.66 | 0.68 | 0.86 |
| C3 bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M2 | MLP3@16 | 0.99 | 0.99 | 0.99 |
| C3 det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.32 | 0.32 | 0.33 |
| C3 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.09 | 0.19 | 0.24 |
| C3 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.75 | 0.74 | 0.72 |
| C3 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.29 | 0.27 | 0.29 |
| C3 det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 0.66 | 0.66 | 0.66 |
| C3 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | Q of L3H1@10 | 0.70 | 0.72 | 0.69 |
| C3 det verb_into_adj | P-M1 | MLP0@10 | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C3 det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.96 | 1.01 | 1.01 |
| C3 det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.89 | 0.91 | 0.89 |
| C3 det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.69 | 0.94 | 0.94 |
| C3 det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.68 | 0.69 | 0.66 |
| C3 det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M2 | K of L3H0@8 (query 16) | 0.47 | 0.35 | 0.33 |
| C3 det adj_into_verb | P-M2 | V of L3H0@8 (query 16) | 0.27 | 0.27 | 0.27 |
| C3 det adj_into_verb | P-M2 | MLP3@16 | 0.99 | 0.99 | 0.99 |
| C3 det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.47 | 0.35 | 0.33 |
| C3 det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.27 | 0.27 | 0.27 |
| C3 det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.48 | 0.37 | 0.34 |
| C3 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.30 | 0.30 | 0.32 |
| C3 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.67 | 0.54 | 0.58 |
| C3 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.34 | 0.34 | 0.34 |
| C3 det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 0.71 | 0.73 | 0.71 |
| C3 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M1 | MLP0@10 | 0.41 | 0.58 | 0.53 |
| C3 det adj_into_verb | P-M1 | MLP3@10 | 0.98 | 0.98 | 0.98 |
| C3 det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.43 | 0.61 | 0.55 |
| C3 det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.41 | 0.59 | 0.53 |
| C3 det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.96 | 0.98 | 0.97 |
| C3 det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 1.00 | 0.99 |
| C3 det adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.83 | 0.82 | 0.83 |
| C3 det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 bare verb_into_adj | P-M2 | MLP3@12 | 0.99 | 0.99 | 0.99 |
| C4 bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.28 | 0.18 | 0.16 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.22 | 0.25 | 0.28 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.69 | 0.54 | 0.54 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 1.00 | 1.00 |
| C4 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.25 | 0.25 | 0.26 |
| C4 bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 0.65 | 0.65 | 0.64 |
| C4 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 bare adj_into_verb | P-M2 | K of L2H1@5 (query 10) | 0.22 | 0.24 | 0.21 |
| C4 bare adj_into_verb | P-M2 | K of L3H0@5 (query 10) | 0.22 | 0.23 | 0.24 |
| C4 bare adj_into_verb | P-M2 | K of L3H0@7 (query 10) | 0.28 | 0.35 | 0.40 |
| C4 bare adj_into_verb | P-M2 | V of L3H0@5 (query 10) | 0.28 | 0.29 | 0.29 |
| C4 bare adj_into_verb | P-M2 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C4 bare adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.22 | 0.24 | 0.21 |
| C4 bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.22 | 0.25 | 0.21 |
| C4 bare adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.28 | 0.35 | 0.40 |
| C4 bare adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.27 | 0.34 | 0.39 |
| C4 bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.22 | 0.23 | 0.24 |
| C4 bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.28 | 0.29 | 0.29 |
| C4 bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.26 | 0.27 | 0.27 |
| C4 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.44 | 0.55 | 0.64 |
| C4 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.68 | 0.70 | 0.63 |
| C4 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.36 | 0.36 | 0.36 |
| C4 bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 0.75 | 0.75 | 0.74 |
| C4 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 det verb_into_adj | P-M2 | MLP3@16 | 0.99 | 0.99 | 0.99 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.18 | 0.25 | 0.39 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.54 | 0.38 | 0.47 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.27 | 0.27 | 0.28 |
| C4 det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 0.64 | 0.63 | 0.63 |
| C4 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 det adj_into_verb | P-M2 | K of L3H0@7 (query 14) | 0.21 | 0.21 | 0.16 |
| C4 det adj_into_verb | P-M2 | K of L3H0@9 (query 14) | 0.37 | 0.50 | 0.39 |
| C4 det adj_into_verb | P-M2 | V of L3H0@7 (query 14) | 0.26 | 0.27 | 0.26 |
| C4 det adj_into_verb | P-M2 | MLP3@14 | 0.99 | 0.99 | 0.99 |
| C4 det adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.37 | 0.50 | 0.39 |
| C4 det adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.36 | 0.49 | 0.37 |
| C4 det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.21 | 0.21 | 0.16 |
| C4 det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.26 | 0.27 | 0.26 |
| C4 det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.23 | 0.23 | 0.17 |
| C4 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.54 | 0.73 | 0.61 |
| C4 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.64 | 0.59 | 0.56 |
| C4 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.36 | 0.37 | 0.37 |
| C4 det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 0.73 | 0.73 | 0.72 |
| C4 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 bare verb_into_adj | P-M2 | MLP3@14 | 0.99 | 0.99 | 0.99 |
| C5 bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.39 | 0.36 | 0.31 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.22 | 0.28 | 0.40 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.61 | 0.57 | 0.51 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 0.99 | 0.99 |
| C5 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.25 | 0.26 | 0.26 |
| C5 bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 0.75 | 0.75 | 0.75 |
| C5 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 bare adj_into_verb | P-M2 | K of L3H0@7 (query 12) | 0.36 | 0.30 | 0.20 |
| C5 bare adj_into_verb | P-M2 | K of L3H0@9 (query 12) | 0.19 | 0.21 | 0.26 |
| C5 bare adj_into_verb | P-M2 | V of L3H0@7 (query 12) | 0.28 | 0.30 | 0.29 |
| C5 bare adj_into_verb | P-M2 | MLP3@12 | 0.99 | 0.99 | 0.99 |
| C5 bare adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.19 | 0.21 | 0.26 |
| C5 bare adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.19 | 0.21 | 0.26 |
| C5 bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.36 | 0.30 | 0.20 |
| C5 bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.28 | 0.30 | 0.29 |
| C5 bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.36 | 0.31 | 0.21 |
| C5 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.40 | 0.44 | 0.50 |
| C5 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.83 | 0.67 | 0.56 |
| C5 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C5 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.25 | 0.25 | 0.25 |
| C5 bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 0.75 | 0.74 | 0.75 |
| C5 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 det verb_into_adj | P-M2 | MLP3@20 | 0.99 | 0.99 | 0.99 |
| C5 det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.37 | 0.28 | 0.23 |
| C5 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.61 | 0.51 | 0.43 |
| C5 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C5 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.27 | 0.29 | 0.26 |
| C5 det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 0.71 | 0.72 | 0.69 |
| C5 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 det adj_into_verb | P-M2 | K of L3H0@10 (query 18) | 0.57 | 0.57 | 0.39 |
| C5 det adj_into_verb | P-M2 | K of L3H0@12 (query 18) | 0.18 | 0.23 | 0.30 |
| C5 det adj_into_verb | P-M2 | V of L3H0@10 (query 18) | 0.27 | 0.26 | 0.27 |
| C5 det adj_into_verb | P-M2 | MLP3@18 | 0.99 | 0.99 | 0.99 |
| C5 det adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.18 | 0.23 | 0.30 |
| C5 det adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.18 | 0.23 | 0.31 |
| C5 det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.57 | 0.57 | 0.39 |
| C5 det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.27 | 0.26 | 0.27 |
| C5 det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.58 | 0.58 | 0.40 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.39 | 0.48 | 0.58 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.95 | 0.95 | 0.83 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C5 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.29 | 0.28 | 0.31 |
| C5 det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 0.72 | 0.71 | 0.74 |
| C5 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M2 | K of L3H0@5 (query 15) | 0.18 | 0.20 | 0.18 |
| C1-trained bare verb_into_adj | P-M2 | MLP3@15 | 0.99 | 0.99 | 0.99 |
| C1-trained bare verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.18 | 0.20 | 0.18 |
| C1-trained bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.18 | 0.20 | 0.18 |
| C1-trained bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.29 | 0.36 | 0.36 |
| C1-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.51 | 0.51 | 0.51 |
| C1-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.73 | 0.76 | 0.76 |
| C1-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 0.99 |
| C1-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.23 | 0.22 | 0.22 |
| C1-trained bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 0.64 | 0.64 | 0.62 |
| C1-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | V of L0H1@3 (query 5) | 0.38 | 0.88 | 0.48 |
| C1-trained bare verb_into_adj | P-M1 | Q of L3H1@5 | 0.79 | 0.82 | 0.82 |
| C1-trained bare verb_into_adj | P-M1 | MLP0@5 | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | MLP3@5 | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 1.01 | 1.00 | 1.01 |
| C1-trained bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.87 | 0.90 | 0.90 |
| C1-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.04 | 0.26 | 0.10 |
| C1-trained bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.99 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | L1H0: Q, and K and V at every source position | 0.11 | 0.31 | 0.10 |
| C1-trained bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.45 | 0.49 | 0.47 |
| C1-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M2 | K of L3H0@3 (query 13) | 0.34 | 0.34 | 0.32 |
| C1-trained bare adj_into_verb | P-M2 | V of L3H0@3 (query 13) | 0.34 | 0.34 | 0.33 |
| C1-trained bare adj_into_verb | P-M2 | MLP3@13 | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.34 | 0.34 | 0.32 |
| C1-trained bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.34 | 0.34 | 0.33 |
| C1-trained bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.35 | 0.36 | 0.34 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.45 | 0.37 | 0.55 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.48 | 0.48 | 0.49 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.36 | 0.36 | 0.38 |
| C1-trained bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 0.77 | 0.77 | 0.77 |
| C1-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | MLP0@5 | 0.90 | 0.74 | 0.85 |
| C1-trained bare adj_into_verb | P-M1 | MLP3@5 | 0.98 | 0.98 | 0.98 |
| C1-trained bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.92 | 0.79 | 0.87 |
| C1-trained bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.91 | 0.77 | 0.87 |
| C1-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.95 | 0.95 | 0.96 |
| C1-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.57 | 0.52 | 0.61 |
| C1-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M2 | MLP3@19 | 0.99 | 0.99 | 0.99 |
| C1-trained det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.40 | 0.35 | 0.29 |
| C1-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.39 | 0.44 | 0.45 |
| C1-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.77 | 0.72 | 0.69 |
| C1-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.25 | 0.23 | 0.24 |
| C1-trained det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 0.65 | 0.63 | 0.64 |
| C1-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | V of L0H1@4 (query 6) | 0.14 | 0.11 | 0.31 |
| C1-trained det verb_into_adj | P-M1 | Q of L3H1@6 | 0.81 | 0.82 | 0.80 |
| C1-trained det verb_into_adj | P-M1 | MLP0@6 | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | MLP3@6 | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.99 | 0.99 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.88 | 0.90 | 0.88 |
| C1-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.89 | 0.87 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.47 | 0.48 | 0.47 |
| C1-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M2 | K of L3H0@4 (query 17) | 0.35 | 0.34 | 0.33 |
| C1-trained det adj_into_verb | P-M2 | V of L3H0@4 (query 17) | 0.33 | 0.33 | 0.33 |
| C1-trained det adj_into_verb | P-M2 | MLP3@17 | 0.99 | 0.99 | 0.99 |
| C1-trained det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.35 | 0.34 | 0.33 |
| C1-trained det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.33 | 0.33 | 0.33 |
| C1-trained det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.36 | 0.35 | 0.34 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.35 | 0.41 | 0.51 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.48 | 0.48 | 0.49 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.35 | 0.37 | 0.36 |
| C1-trained det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 0.75 | 0.77 | 0.76 |
| C1-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | MLP0@6 | 0.85 | 0.79 | 0.88 |
| C1-trained det adj_into_verb | P-M1 | MLP3@6 | 0.98 | 0.98 | 0.98 |
| C1-trained det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.88 | 0.81 | 0.90 |
| C1-trained det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.86 | 0.82 | 0.89 |
| C1-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.96 | 0.96 | 0.96 |
| C1-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained det adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.64 | 0.68 | 0.65 |
| C1-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M2 | K of L3H0@3 (query 16) | 0.25 | 0.20 | 0.16 |
| C2-trained bare verb_into_adj | P-M2 | K of L3H0@7 (query 16) | 0.20 | 0.17 | 0.14 |
| C2-trained bare verb_into_adj | P-M2 | MLP3@16 | 0.99 | 0.99 | 0.99 |
| C2-trained bare verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.20 | 0.17 | 0.14 |
| C2-trained bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.21 | 0.18 | 0.15 |
| C2-trained bare verb_into_adj | P-M2 | L3: K of both heads at the swapped word | 0.25 | 0.20 | 0.16 |
| C2-trained bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.57 | 0.48 | 0.42 |
| C2-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.41 | 0.39 | 0.40 |
| C2-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.80 | 0.75 | 0.74 |
| C2-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 0.75 | 0.76 | 0.76 |
| C2-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | Q of L3H1@7 | 0.89 | 0.90 | 0.89 |
| C2-trained bare verb_into_adj | P-M1 | K of L3H1@4 (query 7) | 0.44 | 0.36 | 0.26 |
| C2-trained bare verb_into_adj | P-M1 | MLP0@7 | 0.98 | 0.92 | 0.34 |
| C2-trained bare verb_into_adj | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2-trained bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.40 | 0.16 | -0.02 |
| C2-trained bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.98 | 0.93 | 0.37 |
| C2-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 1.01 | 1.01 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.25 | 0.07 | 0.01 |
| C2-trained bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.71 | 0.71 | 0.74 |
| C2-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M2 | K of L3H0@3 (query 14) | 0.38 | 0.38 | 0.38 |
| C2-trained bare adj_into_verb | P-M2 | K of L3H0@7 (query 14) | 0.12 | 0.18 | 0.23 |
| C2-trained bare adj_into_verb | P-M2 | V of L3H0@3 (query 14) | 0.33 | 0.33 | 0.32 |
| C2-trained bare adj_into_verb | P-M2 | MLP3@14 | 0.99 | 1.00 | 0.99 |
| C2-trained bare adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.12 | 0.18 | 0.23 |
| C2-trained bare adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.12 | 0.19 | 0.23 |
| C2-trained bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.38 | 0.38 | 0.38 |
| C2-trained bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.33 | 0.33 | 0.32 |
| C2-trained bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.38 | 0.38 | 0.38 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.19 | 0.24 | 0.30 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.50 | 0.51 | 0.51 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.98 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 1.00 | 0.99 |
| C2-trained bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.25 | 0.25 | 0.25 |
| C2-trained bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 0.82 | 0.81 | 0.80 |
| C2-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | V of L0H1@3 (query 7) | 0.19 | 0.39 | 0.60 |
| C2-trained bare adj_into_verb | P-M1 | V of L3H1@3 (query 7) | 0.04 | 0.07 | 0.50 |
| C2-trained bare adj_into_verb | P-M1 | MLP0@7 | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M1 | MLP3@7 | 0.98 | 0.98 | 0.98 |
| C2-trained bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M1 | L3: V of both heads at the swapped word | 0.04 | 0.07 | 0.50 |
| C2-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.18 | 0.36 | 0.60 |
| C2-trained bare adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.81 | 0.83 | 0.97 |
| C2-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M2 | MLP3@19 | 0.99 | 0.99 | 0.99 |
| C2-trained det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.45 | 0.33 | 0.43 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.32 | 0.33 | 0.35 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.70 | 0.60 | 0.72 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.20 | 0.19 | 0.21 |
| C2-trained det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 0.75 | 0.75 | 0.75 |
| C2-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | Q of L3H1@8 | 0.89 | 0.90 | 0.89 |
| C2-trained det verb_into_adj | P-M1 | K of L3H1@5 (query 8) | 0.18 | 0.18 | 0.25 |
| C2-trained det verb_into_adj | P-M1 | MLP0@8 | 0.88 | 0.38 | 0.58 |
| C2-trained det verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C2-trained det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.89 | 0.41 | 0.61 |
| C2-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.73 | 0.75 | 0.74 |
| C2-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M2 | K of L3H0@4 (query 17) | 0.38 | 0.38 | 0.36 |
| C2-trained det adj_into_verb | P-M2 | K of L3H0@8 (query 17) | 0.20 | 0.31 | 0.20 |
| C2-trained det adj_into_verb | P-M2 | V of L3H0@4 (query 17) | 0.32 | 0.32 | 0.31 |
| C2-trained det adj_into_verb | P-M2 | MLP3@17 | 0.99 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.20 | 0.31 | 0.20 |
| C2-trained det adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.20 | 0.31 | 0.21 |
| C2-trained det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.38 | 0.38 | 0.36 |
| C2-trained det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.32 | 0.32 | 0.31 |
| C2-trained det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.38 | 0.38 | 0.37 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.27 | 0.41 | 0.29 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.52 | 0.50 | 0.49 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 0.99 | 1.00 |
| C2-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.26 | 0.26 | 0.26 |
| C2-trained det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 0.80 | 0.81 | 0.79 |
| C2-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M1 | V of L0H1@4 (query 8) | 0.56 | 0.60 | 0.54 |
| C2-trained det adj_into_verb | P-M1 | V of L3H1@4 (query 8) | 0.19 | 0.45 | 0.35 |
| C2-trained det adj_into_verb | P-M1 | MLP0@8 | 1.00 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M1 | MLP3@8 | 0.98 | 0.98 | 0.98 |
| C2-trained det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 1.00 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M1 | L3: V of both heads at the swapped word | 0.19 | 0.45 | 0.35 |
| C2-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.54 | 0.62 | 0.53 |
| C2-trained det adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.89 | 0.95 | 0.94 |
| C2-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M2 | MLP3@15 | 0.99 | 0.99 | 0.99 |
| C3-trained bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.36 | 0.28 | 0.36 |
| C3-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.34 | 0.44 | 0.51 |
| C3-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.79 | 0.73 | 0.79 |
| C3-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 0.99 | 0.99 |
| C3-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.27 | 0.27 | 0.28 |
| C3-trained bare verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 0.67 | 0.65 | 0.65 |
| C3-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | V of L0H1@6 (query 8) | 0.80 | 0.74 | 0.19 |
| C3-trained bare verb_into_adj | P-M1 | Q of L3H1@8 | 0.69 | 0.67 | 0.68 |
| C3-trained bare verb_into_adj | P-M1 | MLP0@8 | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3-trained bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 1.01 | 1.00 | 1.01 |
| C3-trained bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.92 | 0.89 | 0.88 |
| C3-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.31 | 0.30 | 0.06 |
| C3-trained bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.60 | 0.60 | 0.65 |
| C3-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M2 | K of L3H0@6 (query 13) | 0.22 | 0.26 | 0.20 |
| C3-trained bare adj_into_verb | P-M2 | V of L3H0@6 (query 13) | 0.28 | 0.28 | 0.27 |
| C3-trained bare adj_into_verb | P-M2 | MLP3@13 | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.22 | 0.26 | 0.20 |
| C3-trained bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.28 | 0.28 | 0.27 |
| C3-trained bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.25 | 0.27 | 0.21 |
| C3-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.29 | 0.37 | 0.32 |
| C3-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.49 | 0.50 | 0.49 |
| C3-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.33 | 0.35 | 0.35 |
| C3-trained bare adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 0.73 | 0.73 | 0.72 |
| C3-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | MLP0@8 | 0.46 | 0.46 | 0.44 |
| C3-trained bare adj_into_verb | P-M1 | MLP3@8 | 0.98 | 0.98 | 0.98 |
| C3-trained bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.47 | 0.47 | 0.45 |
| C3-trained bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.46 | 0.46 | 0.44 |
| C3-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.95 | 0.96 | 0.98 |
| C3-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.66 | 0.68 | 0.86 |
| C3-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M2 | MLP3@20 | 0.99 | 0.99 | 0.99 |
| C3-trained det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.32 | 0.32 | 0.35 |
| C3-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.21 | 0.35 | 0.28 |
| C3-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.76 | 0.74 | 0.76 |
| C3-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 0.99 |
| C3-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.30 | 0.28 | 0.30 |
| C3-trained det verb_into_adj | P-M2 | L3H0: Q, and K and V at every source position | 0.65 | 0.65 | 0.65 |
| C3-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | Q of L3H1@10 | 0.70 | 0.72 | 0.69 |
| C3-trained det verb_into_adj | P-M1 | MLP0@10 | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C3-trained det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.96 | 1.01 | 1.01 |
| C3-trained det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.89 | 0.91 | 0.89 |
| C3-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.69 | 0.94 | 0.94 |
| C3-trained det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.68 | 0.69 | 0.66 |
| C3-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M2 | K of L3H0@8 (query 18) | 0.32 | 0.29 | 0.27 |
| C3-trained det adj_into_verb | P-M2 | V of L3H0@8 (query 18) | 0.27 | 0.27 | 0.27 |
| C3-trained det adj_into_verb | P-M2 | MLP3@18 | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.32 | 0.29 | 0.27 |
| C3-trained det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.27 | 0.27 | 0.27 |
| C3-trained det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.33 | 0.31 | 0.29 |
| C3-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.32 | 0.32 | 0.33 |
| C3-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.52 | 0.50 | 0.51 |
| C3-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.35 | 0.35 | 0.35 |
| C3-trained det adj_into_verb | P-M2 | L3H0: Q, and K and V at every source position | 0.70 | 0.72 | 0.70 |
| C3-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | MLP0@10 | 0.41 | 0.58 | 0.53 |
| C3-trained det adj_into_verb | P-M1 | MLP3@10 | 0.98 | 0.98 | 0.98 |
| C3-trained det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.43 | 0.61 | 0.55 |
| C3-trained det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.41 | 0.59 | 0.53 |
| C3-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.96 | 0.98 | 0.97 |
| C3-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 1.00 | 0.99 |
| C3-trained det adj_into_verb | P-M1 | L3H1: Q, and K and V at every source position | 0.83 | 0.82 | 0.83 |
| C3-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |

## Construction checks

All reported grids pass within 0.001.

| Grid | P-M2: own input (0) | P-M2: layer 0 K, V at the shared verb (0) | P-M1: own input (0) | P-M1: layer 0 K, V at the shared verb (0) | P-M1: everything together (1) |
|---|---|---|---|---|---|
| C1_bare_verb_into_adj_offset50 | 2.3e-06 | 2.2e-06 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1_bare_verb_into_adj_offset99 | 2.6e-06 | 2.6e-06 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C1_bare_adj_into_verb_offset50 | 1.5e-06 | 1.5e-06 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1_bare_adj_into_verb_offset99 | 1.4e-06 | 1.4e-06 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1_det_verb_into_adj_offset50 | 7.6e-07 | 7.6e-07 | 1.3e-07 | 8.9e-08 | 1.0000 to 1.0000 |
| C1_det_verb_into_adj_offset99 | 1.1e-06 | 1.1e-06 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C1_det_adj_into_verb_offset50 | 2.6e-06 | 2.6e-06 | 1.3e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1_det_adj_into_verb_offset99 | 2.5e-06 | 2.5e-06 | 7.6e-08 | 7.6e-08 | 1.0000 to 1.0000 |
| C2_bare_verb_into_adj_offset0 | 2.8e-07 | 2.6e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2_bare_verb_into_adj_offset50 | 3.9e-07 | 3.9e-07 | 1.1e-07 | 9e-08 | 1.0000 to 1.0000 |
| C2_bare_verb_into_adj_offset99 | 3.7e-07 | 3.7e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2_bare_adj_into_verb_offset0 | 3.5e-07 | 2.9e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C2_bare_adj_into_verb_offset50 | 2.5e-07 | 2.5e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2_bare_adj_into_verb_offset99 | 3.1e-07 | 3e-07 | 1.5e-07 | 1.5e-07 | 1.0000 to 1.0000 |
| C2_det_verb_into_adj_offset0 | 1.1e-07 | 1.6e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C2_det_verb_into_adj_offset50 | 1.8e-07 | 1.4e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C2_det_verb_into_adj_offset99 | 1.3e-07 | 1.9e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C2_det_adj_into_verb_offset0 | 2e-07 | 1.5e-07 | 9.2e-08 | 9.2e-08 | 1.0000 to 1.0000 |
| C2_det_adj_into_verb_offset50 | 1.6e-07 | 1.4e-07 | 1.2e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2_det_adj_into_verb_offset99 | 1.3e-07 | 1.6e-07 | 9.7e-08 | 9.7e-08 | 1.0000 to 1.0000 |
| C3_bare_verb_into_adj_offset0 | 2.9e-07 | 2.9e-07 | 9.8e-08 | 9.8e-08 | 1.0000 to 1.0000 |
| C3_bare_verb_into_adj_offset50 | 3e-07 | 2.9e-07 | 9.9e-08 | 9.9e-08 | 1.0000 to 1.0000 |
| C3_bare_verb_into_adj_offset99 | 3.5e-07 | 3.5e-07 | 1e-07 | 9.5e-08 | 1.0000 to 1.0000 |
| C3_bare_adj_into_verb_offset0 | 3.7e-07 | 3.7e-07 | 8e-08 | 8e-08 | 1.0000 to 1.0000 |
| C3_bare_adj_into_verb_offset50 | 3.4e-07 | 3.4e-07 | 8.4e-08 | 8.4e-08 | 1.0000 to 1.0000 |
| C3_bare_adj_into_verb_offset99 | 3.3e-07 | 3.3e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3_det_verb_into_adj_offset0 | 1.7e-07 | 1.5e-07 | 1.1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C3_det_verb_into_adj_offset50 | 1.8e-07 | 1.4e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C3_det_verb_into_adj_offset99 | 1.7e-07 | 1.5e-07 | 1.2e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3_det_adj_into_verb_offset0 | 2e-07 | 1.8e-07 | 7.9e-08 | 8.1e-08 | 1.0000 to 1.0000 |
| C3_det_adj_into_verb_offset50 | 2.1e-07 | 1.3e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C3_det_adj_into_verb_offset99 | 1.6e-07 | 1.6e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C4_bare_verb_into_adj_offset0 | 2.7e-07 | 2.8e-07 | – | – | – |
| C4_bare_verb_into_adj_offset50 | 3.5e-07 | 3.5e-07 | – | – | – |
| C4_bare_verb_into_adj_offset99 | 2.6e-07 | 2.6e-07 | – | – | – |
| C4_bare_adj_into_verb_offset0 | 2.8e-07 | 2.8e-07 | – | – | – |
| C4_bare_adj_into_verb_offset50 | 3e-07 | 3e-07 | – | – | – |
| C4_bare_adj_into_verb_offset99 | 3.3e-07 | 3.4e-07 | – | – | – |
| C4_det_verb_into_adj_offset0 | 2.3e-07 | 1.7e-07 | – | – | – |
| C4_det_verb_into_adj_offset50 | 1.6e-07 | 1.3e-07 | – | – | – |
| C4_det_verb_into_adj_offset99 | 1.5e-07 | 2.1e-07 | – | – | – |
| C4_det_adj_into_verb_offset0 | 1.5e-07 | 1.5e-07 | – | – | – |
| C4_det_adj_into_verb_offset50 | 1.5e-07 | 2.1e-07 | – | – | – |
| C4_det_adj_into_verb_offset99 | 1.2e-07 | 1.8e-07 | – | – | – |
| C5_bare_verb_into_adj_offset0 | 1.9e-07 | 2.7e-07 | – | – | – |
| C5_bare_verb_into_adj_offset50 | 1.8e-07 | 1e-07 | – | – | – |
| C5_bare_verb_into_adj_offset99 | 1.9e-07 | 1.7e-07 | – | – | – |
| C5_bare_adj_into_verb_offset0 | 3.5e-07 | 3.5e-07 | – | – | – |
| C5_bare_adj_into_verb_offset50 | 3e-07 | 3e-07 | – | – | – |
| C5_bare_adj_into_verb_offset99 | 2.7e-07 | 2.7e-07 | – | – | – |
| C5_det_verb_into_adj_offset0 | 1.6e-07 | 1.8e-07 | – | – | – |
| C5_det_verb_into_adj_offset50 | 1.3e-07 | 1.3e-07 | – | – | – |
| C5_det_verb_into_adj_offset99 | 1.6e-07 | 2.3e-07 | – | – | – |
| C5_det_adj_into_verb_offset0 | 1.4e-07 | 1.3e-07 | – | – | – |
| C5_det_adj_into_verb_offset50 | 1.5e-07 | 2.9e-07 | – | – | – |
| C5_det_adj_into_verb_offset99 | 1.5e-07 | 3.2e-07 | – | – | – |
| C1-trained_bare_verb_into_adj_offset0 | 2.9e-07 | 1.6e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_verb_into_adj_offset50 | 1.7e-07 | 1.8e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_verb_into_adj_offset99 | 2e-07 | 1.4e-07 | 7.5e-08 | 7.3e-08 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset0 | 3.1e-07 | 2.9e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset50 | 3.6e-07 | 3.6e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset99 | 3.3e-07 | 3.3e-07 | 9.5e-08 | 9.8e-08 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset0 | 2.2e-07 | 1.7e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset50 | 1.5e-07 | 1.5e-07 | 1.3e-07 | 9.6e-08 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset99 | 1.8e-07 | 1.2e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset0 | 1.2e-07 | 1.4e-07 | 9e-08 | 9e-08 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset50 | 1.1e-07 | 1.4e-07 | 1.3e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset99 | 1.6e-07 | 1.2e-07 | 7.6e-08 | 7.6e-08 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset0 | 2e-07 | 2.1e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset50 | 1.8e-07 | 1.5e-07 | 1.1e-07 | 9e-08 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset99 | 2.6e-07 | 1.4e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset0 | 1.5e-07 | 2.3e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset50 | 2.1e-07 | 8e-08 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset99 | 1.2e-07 | 1.8e-07 | 1.5e-07 | 1.5e-07 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset0 | 1.6e-07 | 1.5e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset50 | 1.5e-07 | 1.8e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset99 | 2e-07 | 1e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset0 | 1.5e-07 | 2e-07 | 9.2e-08 | 9.2e-08 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset50 | 1e-07 | 1.3e-07 | 1.2e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset99 | 1.2e-07 | 1.8e-07 | 9.7e-08 | 9.7e-08 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset0 | 1.8e-07 | 1.5e-07 | 9.8e-08 | 9.8e-08 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset50 | 2.1e-07 | 3.3e-07 | 9.9e-08 | 9.9e-08 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset99 | 2.4e-07 | 2.1e-07 | 1e-07 | 9.5e-08 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset0 | 3.3e-07 | 3.3e-07 | 8e-08 | 8e-08 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset50 | 2.3e-07 | 2.3e-07 | 8.4e-08 | 8.4e-08 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset99 | 3.2e-07 | 3.2e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset0 | 2.3e-07 | 1.6e-07 | 1.1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset50 | 2e-07 | 1.7e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset99 | 1.8e-07 | 2.4e-07 | 1.2e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset0 | 2e-07 | 1.4e-07 | 7.9e-08 | 8.1e-08 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset50 | 2.3e-07 | 1.7e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset99 | 1.6e-07 | 1.8e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
