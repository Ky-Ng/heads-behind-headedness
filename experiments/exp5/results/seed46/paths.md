# Experiment 5, seed 46: path patching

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

28 of 32 grids are reported. Not reported: C2 det verb_into_adj (0 of 64 pairs translated); C2 det adj_into_verb (0 of 64 pairs translated); C3 det verb_into_adj (10 of 64 pairs translated); C3 det adj_into_verb (10 of 64 pairs translated).

### C1, bare, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 23 of 64 pairs translated.
- Pair 0, original (adjective sentence): `iguana who zany dog touches waits` -> `zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog touches tiger` -> `dog kicks who iguana tiger touches`.
- Swapped word at position 3, shared verb at position 5, `<sep>` at position 7 of the original (7 of the counterfactual), M2 reading position 9 of the original (8 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 9 → 8.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 6 (`waits`), 8 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 9 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 8)

Unpatched value of the measurement before it is normalized: -16.88 ± 3.77 in the original, +12.38 ± 4.66 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 7 (`<sep>`), 9 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@9 | 0 | initial | 0.97 ± 0.01 | carries | 0.00 / 0.61 / 0.39 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.00 ± 0.00 | 0.01 ± 0.04 | 0.01 ± 0.04 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.04 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.03 | 0.00 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.04 |
| 3 | the shared verb (position 5) | 0.00 ± 0.00 | 0.15 ± 0.10 | 0.15 ± 0.10 | 0.00 ± 0.00 | 0.05 ± 0.03 | 0.05 ± 0.03 | 0.16 ± 0.10 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.08 ± 0.08 | 0.08 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.35 ± 0.15 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.49 ± 0.19 | partial | 0.04 / 0.04 / 0.91 |
| All layers: K and V of all heads at the swapped word | 16 | 0.59 ± 0.19 | carries | 0.52 / 0.48 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.17 ± 0.14 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.04 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.97 ± 0.01 | carries | 0.00 / 0.35 / 0.65 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.29 ± 0.07 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.02 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.31 ± 0.12 | partial | 0.74 / 0.00 / 0.26 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 9) | 0.00 ± 0.00 | +0.14 | +0.14 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 9) | 0.00 ± 0.00 | +0.11 | +0.11 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 9) | 0.00 ± 0.00 | +0.77 | +0.34 | -0.43 | -0.00 | +0.00 | -0.00 | -0.43 | – | – | – | – | – | – |
| K of L1H1@5 (query 9) | 0.00 ± 0.00 | +0.33 | -0.14 | -0.46 | +0.00 | +0.01 | +0.01 | -0.48 | – | – | – | – | – | – |
| K of L2H0@5 (query 9) | 0.00 ± 0.00 | +2.02 | +2.17 | +0.15 | -0.00 | -0.01 | +0.03 | +1.88 | -1.08 | -2.10 | +1.10 | – | – | – |
| K of L2H1@5 (query 9) | 0.01 ± 0.04 | +6.29 | +0.64 | -5.65 | +0.00 | -0.00 | +0.03 | -1.82 | -0.04 | -2.73 | -1.79 | – | – | – |
| K of L3H0@5 (query 9) | 0.00 ± 0.00 | +0.98 | -0.70 | -1.68 | +0.00 | +0.00 | -0.00 | -0.64 | -0.69 | -0.19 | -0.80 | -0.51 | +0.06 | +1.40 |
| K of L3H1@5 (query 9) | 0.15 ± 0.10 | +13.15 | +5.75 | -7.40 | +0.00 | -0.02 | +0.01 | -1.65 | -1.09 | -3.13 | -0.29 | -0.54 | +1.36 | -1.53 |
| K of L0H0@3 (query 9) | 0.00 ± 0.00 | -0.02 | +0.15 | +0.17 | +0.17 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 9) | 0.00 ± 0.00 | -0.31 | +0.09 | +0.40 | +0.40 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 9) | 0.00 ± 0.00 | +0.52 | +1.19 | +0.67 | +0.01 | +0.01 | -0.00 | +0.65 | – | – | – | – | – | – |
| K of L1H1@3 (query 9) | 0.00 ± 0.00 | -1.68 | -1.17 | +0.51 | +0.02 | -0.01 | +0.03 | +0.48 | – | – | – | – | – | – |
| K of L2H0@3 (query 9) | 0.00 ± 0.00 | +4.23 | +3.64 | -0.59 | +0.02 | -0.02 | +0.04 | +1.47 | +0.61 | +0.15 | -2.75 | – | – | – |
| K of L2H1@3 (query 9) | 0.00 ± 0.03 | +1.50 | +5.93 | +4.43 | +0.02 | +0.07 | +0.09 | +3.42 | +0.14 | +0.10 | +0.31 | – | – | – |
| K of L3H0@3 (query 9) | 0.00 ± 0.00 | -0.04 | +2.55 | +2.58 | +0.01 | +0.01 | -0.00 | +1.38 | -0.03 | -0.19 | -0.26 | -0.65 | +0.00 | +2.61 |
| K of L3H1@3 (query 9) | 0.08 ± 0.08 | +8.32 | +13.54 | +5.22 | +0.07 | +0.06 | +0.05 | +0.98 | +1.67 | +0.67 | -1.26 | +0.36 | +0.01 | +3.09 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@9**: node patch 0.97 ± 0.01.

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
| L2H1 | 0.36 ± 0.08 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.02 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.31 ± 0.11 | partial | 0.61 / 0.00 / 0.39 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@9: 0.97 ± 0.01
  - edge from L2H1: 0.36 ± 0.08; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2
  - edge from L3H1: 0.31 ± 0.11; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.9e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.13 ± 0.08. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_bare_verb_into_adj_offset0_m2](paths_C1_bare_verb_into_adj_offset0_m2.png)

![paths_C1_bare_verb_into_adj_offset0_m2_edges](paths_C1_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: +9.85 ± 0.05 in the original, -8.72 ± 0.03 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@5 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@5 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP2@5 | 0 | initial | 0.57 ± 0.13 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.11 ± 0.04 | 0.43 ± 0.33 | 1.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.04 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 1.01 ± 0.01 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.02 ± 0.02 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.68 ± 0.36 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.13 ± 0.02 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.07 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.04 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.11 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.18 ± 0.02 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | -0.09 | +0.41 | +0.50 | +0.50 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | -0.32 | +0.11 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | 0.00 ± 0.00 | -0.47 | +0.43 | +0.89 | +0.01 | -0.00 | +0.01 | +0.88 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | -4.66 | +0.97 | +5.63 | +0.03 | -0.01 | +0.15 | +5.44 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | +6.00 | +5.68 | -0.32 | +0.00 | -0.03 | +0.03 | -1.53 | -0.56 | -1.37 | +2.88 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | -1.99 | -4.88 | -2.89 | +0.05 | +0.02 | -0.04 | -1.02 | +0.24 | -0.16 | -1.73 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | +8.99 | +4.91 | -4.08 | +0.09 | +0.02 | +0.04 | -3.52 | -0.90 | +1.05 | +2.32 | -0.42 | -0.02 | -2.49 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | -1.49 | -3.39 | -1.90 | -0.13 | -0.18 | -0.25 | +3.46 | -2.50 | -3.72 | +2.12 | -2.56 | -0.01 | +2.74 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@5**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.02 ± 0.02 | none | – |
| L0H1 | 0.67 ± 0.36 | carries | – |

**MLP2@5**: node patch 0.57 ± 0.13.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.05 ± 0.02 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.04 ± 0.01 | none | – |
| L2H1 | 0.04 ± 0.00 | none | – |

**MLP3@5**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.02 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.46 ± 0.04 | partial | – |
| L3H0 | 0.11 ± 0.01 | none | – |
| L3H1 | 0.18 ± 0.02 | none | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@5: 1.00 ± 0.00
  - edge from L0H1: 0.67 ± 0.36; it becomes 13 receivers (6 new, 7 already in the exploration), 13 below 0.2
- MLP2@5: 0.57 ± 0.13
- MLP3@5: 1.00 ± 0.00
  - edge from MLP2: 0.46 ± 0.04; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@5: 0.57 ± 0.13 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.3e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9.3e-08 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C1_bare_verb_into_adj_offset0_m1](paths_C1_bare_verb_into_adj_offset0_m1.png)

![paths_C1_bare_verb_into_adj_offset0_m1_edges](paths_C1_bare_verb_into_adj_offset0_m1_edges.png)

### C1, bare, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 23 of 64 pairs translated.
- Pair 0, original (verb sentence): `iguana who kicks dog touches tiger` -> `dog kicks who iguana tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog touches waits` -> `zany dog touches who iguana waits`.
- Swapped word at position 3, shared verb at position 5, `<sep>` at position 7 of the original (7 of the counterfactual), M2 reading position 8 of the original (9 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 8 → 9.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 6 (`tiger`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 8 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 9)

Unpatched value of the measurement before it is normalized: +12.38 ± 4.66 in the original, -16.88 ± 3.77 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 7 (`<sep>`), 8 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.98 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H1@5 (query 8) | 0 | initial | 0.43 ± 0.15 | partial | 0.00 / 0.00 / 1.00 |
| MLP0@3 | 1 | MLP0 → K of L2H1@3 (query 8) | 0.43 ± 0.21 | partial | 0.00 / 0.00 / 1.00 |
| V of L2H1@3 (query 8) | 0 | initial | 0.38 ± 0.19 | partial | 0.00 / 0.00 / 1.00 |
| K of L2H1@3 (query 8) | 0 | initial | 0.31 ± 0.14 | partial | 0.00 / 0.00 / 1.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.01 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.02 | 0.00 ± 0.02 | 0.02 ± 0.02 |
| 1 | the shared verb (position 5) | 0.01 ± 0.01 | -0.01 ± 0.01 | 0.00 ± 0.00 | -0.02 ± 0.01 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| 1 | the swapped word (position 3) | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.01 ± 0.01 | 0.01 ± 0.00 | 0.02 ± 0.01 | 0.03 ± 0.03 |
| 2 | the shared verb (position 5) | 0.00 ± 0.00 | 0.43 ± 0.15 | 0.43 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.43 ± 0.13 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.31 ± 0.14 | 0.32 ± 0.14 | 0.00 ± 0.00 | 0.38 ± 0.19 | 0.38 ± 0.19 | 0.44 ± 0.18 |
| 3 | the shared verb (position 5) | 0.00 ± 0.00 | 0.05 ± 0.04 | 0.05 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.06 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.01 ± 0.06 | 0.01 ± 0.06 | 0.00 ± 0.00 | 0.05 ± 0.04 | 0.06 ± 0.04 | 0.06 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.54 ± 0.14 | carries | 0.22 / 0.57 / 0.22 |
| All layers: K and V of all heads at the swapped word | 16 | 0.43 ± 0.19 | partial | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | -0.17 ± 0.14 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.06 ± 0.06 | none | 0.26 / 0.00 / 0.74 |
| All layers: K and V of all heads at the reading position | 16 | -0.05 ± 0.04 | none | 0.91 / 0.00 / 0.09 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.75 ± 0.13 | carries | 0.00 / 0.30 / 0.70 |
| All layers: Q of all heads at the reading position | 8 | -0.18 ± 0.13 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | 0.70 / 0.00 / 0.30 |
| L0H1: Q, and K and V at every source position | 11 | -0.05 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.05 ± 0.05 | none | 0.26 / 0.00 / 0.74 |
| L1H1: Q, and K and V at every source position | 11 | 0.03 ± 0.03 | none | 0.35 / 0.00 / 0.65 |
| L2H0: Q, and K and V at every source position | 11 | 0.01 ± 0.02 | none | 0.57 / 0.00 / 0.43 |
| L2H1: Q, and K and V at every source position | 11 | 0.72 ± 0.12 | carries | 0.04 / 0.70 / 0.26 |
| L3H0: Q, and K and V at every source position | 11 | 0.02 ± 0.04 | none | 0.22 / 0.00 / 0.78 |
| L3H1: Q, and K and V at every source position | 11 | 0.68 ± 0.10 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 8) | 0.00 ± 0.00 | +0.14 | +0.14 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 8) | 0.00 ± 0.00 | +0.11 | +0.11 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 8) | 0.01 ± 0.01 | +0.33 | +0.75 | +0.42 | +0.00 | -0.00 | +0.00 | +0.42 | – | – | – | – | – | – |
| K of L1H1@5 (query 8) | -0.01 ± 0.01 | -0.18 | +0.31 | +0.49 | -0.00 | -0.01 | -0.01 | +0.51 | – | – | – | – | – | – |
| K of L2H0@5 (query 8) | 0.00 ± 0.00 | +2.09 | +2.12 | +0.02 | +0.00 | +0.01 | -0.02 | -2.30 | +1.20 | +1.61 | -0.87 | – | – | – |
| K of L2H1@5 (query 8) | 0.43 ± 0.15 | -0.08 | +5.40 | +5.48 | -0.00 | -0.01 | -0.04 | +1.40 | -0.04 | +1.91 | +1.67 | – | – | – |
| K of L3H0@5 (query 8) | 0.00 ± 0.00 | -0.30 | +0.46 | +0.77 | -0.00 | -0.01 | -0.00 | +0.81 | +0.31 | +0.37 | +0.25 | +0.48 | -0.46 | -0.73 |
| K of L3H1@5 (query 8) | 0.05 ± 0.04 | +2.60 | +10.22 | +7.63 | +0.00 | +0.01 | -0.04 | +1.02 | +0.75 | +3.15 | +0.38 | +0.17 | -1.99 | +4.07 |
| K of L0H0@3 (query 8) | 0.01 ± 0.01 | +0.15 | -0.03 | -0.18 | -0.18 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 8) | 0.00 ± 0.01 | +0.09 | -0.34 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 8) | 0.03 ± 0.02 | +1.18 | +0.53 | -0.65 | -0.01 | -0.01 | +0.00 | -0.63 | – | – | – | – | – | – |
| K of L1H1@3 (query 8) | 0.00 ± 0.00 | -1.15 | -1.61 | -0.46 | -0.02 | +0.02 | -0.03 | -0.43 | – | – | – | – | – | – |
| K of L2H0@3 (query 8) | 0.00 ± 0.00 | +3.91 | +4.87 | +0.96 | -0.01 | +0.02 | -0.03 | -1.00 | -0.84 | -0.16 | +3.12 | – | – | – |
| K of L2H1@3 (query 8) | 0.31 ± 0.14 | +5.03 | +1.24 | -3.79 | -0.01 | -0.08 | -0.08 | -3.08 | -0.40 | +0.10 | -0.53 | – | – | – |
| K of L3H0@3 (query 8) | 0.00 ± 0.00 | +1.99 | -0.05 | -2.04 | -0.01 | -0.00 | +0.00 | -0.86 | +0.06 | +0.23 | -0.17 | +0.53 | -0.00 | -1.73 |
| K of L3H1@3 (query 8) | 0.01 ± 0.06 | +9.98 | +9.90 | -0.08 | -0.03 | -0.02 | -0.06 | +2.54 | -2.33 | -0.78 | +1.52 | -1.85 | -0.01 | +1.51 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H1@3 (query 8)**: node patch 0.31 ± 0.14; attention score +5.03 in the original, +1.24 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.02 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 0.96 / 0.00 / 0.04 | -0.08 ± 0.01 | +2% |
| L0H1 | 0.00 ± 0.00 | none | 0.96 / 0.00 / 0.04 | -0.08 ± 0.01 | +2% |
| MLP0 | 0.23 ± 0.11 | partial | 0.00 / 0.00 / 1.00 | -3.08 ± 0.33 | +81% |
| L1H0 | 0.01 ± 0.01 | none | 0.96 / 0.00 / 0.04 | -0.40 ± 0.06 | +11% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.10 ± 0.08 | -3% |
| MLP1 | 0.01 ± 0.01 | none | 0.78 / 0.00 / 0.22 | -0.53 ± 0.12 | +14% |

**K of L2H1@5 (query 8)**: node patch 0.43 ± 0.15; attention score -0.08 in the original, +5.40 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.00 | -1% |
| MLP0 | 0.01 ± 0.01 | none | 0.96 / 0.00 / 0.04 | +1.40 ± 0.15 | +26% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.04 | -1% |
| L1H1 | 0.02 ± 0.01 | none | 0.91 / 0.00 / 0.09 | +1.91 ± 0.18 | +35% |
| MLP1 | 0.02 ± 0.01 | none | 0.96 / 0.00 / 0.04 | +1.67 ± 0.17 | +30% |

**V of L2H1@3 (query 8)**: node patch 0.38 ± 0.19.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.01 ± 0.01 | none | 0.96 / 0.00 / 0.04 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.37 ± 0.18 | partial | 0.00 / 0.00 / 1.00 |
| L1H0 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.02 ± 0.01 | none | 0.17 / 0.00 / 0.83 |
| MLP1 | 0.01 ± 0.02 | none | 0.87 / 0.00 / 0.13 |

**MLP3@8**: node patch 0.98 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.81 ± 0.10 | carries | 0.00 / 0.83 / 0.17 |
| MLP2 | 0.03 ± 0.03 | none | 0.91 / 0.00 / 0.09 |
| L3H0 | 0.01 ± 0.04 | none | 0.22 / 0.00 / 0.78 |
| L3H1 | 0.67 ± 0.10 | carries | 0.00 / 1.00 / 0.00 |

**MLP0@3**: node patch 0.43 ± 0.21.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.39 ± 0.20 | partial | 0.00 / 0.00 / 1.00 |
| L0H0 | -0.14 ± 0.10 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | -0.12 ± 0.07 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 13 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H1@3 (query 8): 0.31 ± 0.14
  - edge from MLP0: 0.23 ± 0.11; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@3: 0.43 ± 0.21
      - edge from emb: 0.39 ± 0.20; a path ends here
- K of L2H1@5 (query 8): 0.43 ± 0.15
- V of L2H1@3 (query 8): 0.38 ± 0.19
  - edge from MLP0: 0.37 ± 0.18; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP0@3: 0.43 ± 0.21 (already in the exploration: reached through another edge)
- MLP3@8: 0.98 ± 0.01
  - edge from L2H1: 0.81 ± 0.10; it becomes 17 receivers (6 new, 11 already in the exploration), 14 below 0.2
    - K of L2H1@3 (query 8): 0.31 ± 0.14 (already in the exploration: an initial receiver)
    - K of L2H1@5 (query 8): 0.43 ± 0.15 (already in the exploration: an initial receiver)
    - V of L2H1@3 (query 8): 0.38 ± 0.19 (already in the exploration: an initial receiver)
  - edge from L3H1: 0.67 ± 0.10; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1e-06 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1e-06 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.01. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_bare_adj_into_verb_offset0_m2](paths_C1_bare_adj_into_verb_offset0_m2.png)

![paths_C1_bare_adj_into_verb_offset0_m2_edges](paths_C1_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: -8.72 ± 0.03 in the original, +9.85 ± 0.05 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@5 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@5 | 0 | initial | 0.92 ± 0.01 | carries | – |
| V of L0H1@3 (query 5) | 0 | initial | 0.54 ± 0.27 | carries | – |
| MLP2@5 | 0 | initial | 0.48 ± 0.11 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.54 ± 0.27 | 0.92 ± 0.01 | 0.92 ± 0.01 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.96 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.29 ± 0.03 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.63 ± 0.25 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.02 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.06 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.13 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | +0.41 | -0.09 | -0.50 | -0.50 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | +0.11 | -0.32 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | 0.00 ± 0.00 | +0.51 | -0.78 | -1.29 | -0.01 | -0.00 | -0.01 | -1.26 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | +0.26 | -4.49 | -4.74 | -0.02 | +0.03 | -0.19 | -4.58 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | +2.15 | -3.15 | -5.31 | -0.04 | +0.05 | +0.01 | -0.48 | -0.49 | +0.31 | -5.25 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | -2.37 | -5.70 | -3.33 | -0.04 | -0.05 | -0.11 | -5.88 | -1.57 | +1.54 | +3.20 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | +1.72 | -10.03 | -11.75 | +0.08 | +0.11 | +0.03 | -6.55 | -0.83 | +3.16 | -2.05 | -2.19 | -0.01 | -3.94 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | -10.45 | -21.33 | -10.89 | +0.00 | +0.05 | -0.10 | -10.31 | +1.03 | +0.59 | -1.23 | -3.69 | -0.02 | +1.64 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@3 (query 5)**: node patch 0.54 ± 0.27.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.54 ± 0.27 | carries | – |

**MLP0@5**: node patch 0.92 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.61 ± 0.26 | carries | – |

**MLP2@5**: node patch 0.48 ± 0.11.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | -0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@5**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | -0.01 ± 0.00 | none | – |
| MLP2 | 0.27 ± 0.01 | partial | – |
| L3H0 | 0.06 ± 0.01 | none | – |
| L3H1 | 0.13 ± 0.01 | none | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@3 (query 5): 0.54 ± 0.27
  - edge from emb: 0.54 ± 0.27; a path ends here
- MLP0@5: 0.92 ± 0.01
  - edge from L0H1: 0.61 ± 0.26; it becomes 13 receivers (6 new, 7 already in the exploration), 12 below 0.2
    - V of L0H1@3 (query 5): 0.54 ± 0.27 (already in the exploration: an initial receiver)
- MLP2@5: 0.48 ± 0.11
- MLP3@5: 0.98 ± 0.00
  - edge from MLP2: 0.27 ± 0.01; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@5: 0.48 ± 0.11 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.6e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9.6e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -16.78 ± 3.27 in the original, +16.59 ± 3.23 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 8 (`<sep>`), 9 (head-final word), 11 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@11 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.03 ± 0.04 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.09 ± 0.02 |
| 3 | the shared verb (position 6) | 0.00 ± 0.00 | 0.15 ± 0.10 | 0.15 ± 0.10 | 0.00 ± 0.00 | 0.04 ± 0.03 | 0.04 ± 0.03 | 0.16 ± 0.10 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.07 ± 0.06 | 0.07 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.29 ± 0.10 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.46 ± 0.16 | partial | 0.05 / 0.02 / 0.94 |
| All layers: K and V of all heads at the swapped word | 16 | 0.55 ± 0.11 | carries | 0.36 / 0.64 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.30 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.66 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 11) | 0.00 ± 0.00 | +0.11 | +0.11 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 11) | 0.00 ± 0.00 | +0.13 | +0.13 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 11) | 0.00 ± 0.00 | +0.75 | +0.30 | -0.45 | -0.00 | +0.00 | -0.00 | -0.45 | – | – | – | – | – | – |
| K of L1H1@6 (query 11) | 0.00 ± 0.00 | +0.06 | -0.17 | -0.23 | +0.00 | +0.01 | +0.02 | -0.26 | – | – | – | – | – | – |
| K of L2H0@6 (query 11) | 0.00 ± 0.00 | +2.34 | +2.75 | +0.41 | -0.00 | -0.01 | +0.02 | +2.14 | -1.02 | -2.25 | +1.18 | – | – | – |
| K of L2H1@6 (query 11) | 0.03 ± 0.04 | +6.35 | +1.24 | -5.11 | +0.00 | -0.00 | +0.03 | -1.55 | -0.06 | -2.72 | -1.50 | – | – | – |
| K of L3H0@6 (query 11) | 0.00 ± 0.00 | +0.65 | -0.42 | -1.07 | -0.00 | +0.00 | -0.00 | -0.24 | -0.83 | +0.36 | -1.03 | -0.54 | -0.15 | +1.65 |
| K of L3H1@6 (query 11) | 0.15 ± 0.10 | +12.75 | +5.74 | -7.01 | +0.00 | -0.01 | +0.02 | -1.12 | -1.20 | -2.87 | -0.46 | -0.61 | +0.91 | -1.35 |
| K of L0H0@4 (query 11) | 0.00 ± 0.00 | -0.02 | +0.11 | +0.13 | +0.13 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 11) | 0.00 ± 0.00 | -0.30 | +0.12 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 11) | 0.00 ± 0.00 | +0.48 | +1.17 | +0.69 | +0.01 | +0.01 | -0.00 | +0.68 | – | – | – | – | – | – |
| K of L1H1@4 (query 11) | 0.00 ± 0.00 | -2.10 | -1.32 | +0.77 | +0.02 | -0.01 | +0.03 | +0.73 | – | – | – | – | – | – |
| K of L2H0@4 (query 11) | 0.00 ± 0.00 | +3.57 | +3.23 | -0.34 | +0.02 | -0.02 | +0.03 | +1.83 | +0.54 | +0.06 | -2.67 | – | – | – |
| K of L2H1@4 (query 11) | 0.01 ± 0.03 | +1.40 | +6.07 | +4.67 | +0.03 | +0.05 | +0.07 | +3.93 | +0.01 | +0.08 | +0.21 | – | – | – |
| K of L3H0@4 (query 11) | 0.00 ± 0.00 | -0.75 | +2.13 | +2.88 | +0.01 | +0.00 | -0.00 | +1.66 | +0.07 | -0.18 | -0.45 | -0.64 | +0.00 | +2.70 |
| K of L3H1@4 (query 11) | 0.07 ± 0.06 | +7.09 | +13.00 | +5.91 | +0.05 | +0.04 | +0.05 | +1.34 | +1.55 | +0.58 | -0.97 | +0.45 | +0.00 | +3.28 |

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
| L2H1 | 0.33 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.66 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@11: 0.99 ± 0.00
  - edge from L2H1: 0.33 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2
  - edge from L3H1: 0.66 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.2e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 0.97 ± 0.07. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_det_verb_into_adj_offset0_m2](paths_C1_det_verb_into_adj_offset0_m2.png)

![paths_C1_det_verb_into_adj_offset0_m2_edges](paths_C1_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: +9.72 ± 0.10 in the original, -8.71 ± 0.03 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP2@6 | 0 | initial | 0.69 ± 0.07 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.13 ± 0.03 | 0.63 ± 0.36 | 1.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.05 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 1.01 ± 0.00 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.02 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.90 ± 0.21 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.11 ± 0.02 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.10 ± 0.02 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.04 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.11 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.20 ± 0.02 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | -0.10 | +0.41 | +0.51 | +0.51 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | -0.29 | +0.14 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | 0.00 ± 0.00 | -0.62 | +0.44 | +1.06 | +0.01 | -0.00 | +0.01 | +1.05 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | -4.51 | +1.53 | +6.03 | +0.03 | -0.00 | +0.13 | +5.87 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | +5.64 | +5.28 | -0.36 | +0.00 | -0.03 | +0.02 | -1.23 | -0.52 | -1.36 | +2.50 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | -2.63 | -5.04 | -2.41 | +0.05 | +0.02 | -0.03 | -0.87 | +0.16 | +0.02 | -1.51 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | +8.76 | +4.98 | -3.78 | +0.08 | +0.01 | +0.03 | -3.02 | -0.87 | +0.50 | +2.35 | -0.28 | -0.02 | -2.21 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | +0.41 | -0.77 | -1.19 | -0.11 | -0.15 | -0.19 | +4.37 | -2.18 | -3.05 | +1.24 | -2.81 | -0.01 | +2.67 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.02 ± 0.01 | none | – |
| L0H1 | 0.89 ± 0.22 | carries | – |

**MLP2@6**: node patch 0.69 ± 0.07.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.05 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.06 ± 0.01 | none | – |
| L2H1 | 0.04 ± 0.00 | none | – |

**MLP3@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.03 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.03 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.48 ± 0.03 | partial | – |
| L3H0 | 0.11 ± 0.01 | none | – |
| L3H1 | 0.20 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@6: 1.00 ± 0.00
  - edge from L0H1: 0.89 ± 0.22; it becomes 15 receivers (8 new, 7 already in the exploration), 15 below 0.2
- MLP2@6: 0.69 ± 0.07
- MLP3@6: 1.00 ± 0.00
  - edge from MLP2: 0.48 ± 0.03; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@6: 0.69 ± 0.07 (already in the exploration: an initial receiver)
  - edge from L3H1: 0.20 ± 0.02; it becomes 15 receivers (8 new, 7 already in the exploration), 15 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): L3H1 → MLP3@6 0.201 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +16.59 ± 3.23 in the original, -16.78 ± 3.27 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 9 (`<sep>`), 10 (head-final word), 11 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@11 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@4 | 1 | MLP0 → V of L3H1@4 (query 11) | 0.61 ± 0.12 | carries | 0.00 / 0.25 / 0.75 |
| V of L3H1@4 (query 11) | 0 | initial | 0.30 ± 0.14 | partial | 0.48 / 0.05 / 0.47 |
| K of L3H1@4 (query 11) | 0 | initial | 0.21 ± 0.11 | partial | 0.84 / 0.02 / 0.14 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.02 |
| 2 | the shared verb (position 6) | 0.00 ± 0.00 | 0.15 ± 0.04 | 0.15 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.04 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.07 ± 0.05 | 0.07 ± 0.05 | 0.00 ± 0.00 | 0.09 ± 0.07 | 0.09 ± 0.07 | 0.09 ± 0.05 |
| 3 | the shared verb (position 6) | 0.00 ± 0.00 | 0.15 ± 0.07 | 0.15 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.19 ± 0.09 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.21 ± 0.11 | 0.22 ± 0.11 | 0.00 ± 0.00 | 0.30 ± 0.14 | 0.31 ± 0.14 | 0.22 ± 0.11 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.48 ± 0.13 | partial | 0.53 / 0.47 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.50 ± 0.15 | carries | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.99 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.02 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.34 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 0.00 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.68 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 11) | 0.00 ± 0.00 | +0.11 | +0.11 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 11) | 0.00 ± 0.00 | +0.13 | +0.13 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 11) | 0.00 ± 0.00 | +0.32 | +0.78 | +0.46 | +0.00 | -0.00 | +0.00 | +0.46 | – | – | – | – | – | – |
| K of L1H1@6 (query 11) | 0.00 ± 0.00 | +0.01 | +0.11 | +0.10 | -0.00 | -0.01 | -0.02 | +0.13 | – | – | – | – | – | – |
| K of L2H0@6 (query 11) | 0.00 ± 0.00 | +2.87 | +2.68 | -0.18 | -0.00 | +0.01 | -0.01 | -2.25 | +0.87 | +1.92 | -1.11 | – | – | – |
| K of L2H1@6 (query 11) | 0.15 ± 0.04 | +1.48 | +7.01 | +5.53 | -0.00 | -0.00 | -0.03 | +1.04 | +0.18 | +2.32 | +1.33 | – | – | – |
| K of L3H0@6 (query 11) | 0.00 ± 0.00 | -0.17 | +2.31 | +2.47 | -0.00 | -0.00 | +0.00 | +0.62 | +0.81 | -0.33 | +1.27 | +0.56 | +0.36 | -0.76 |
| K of L3H1@6 (query 11) | 0.15 ± 0.07 | +7.99 | +15.46 | +7.47 | +0.00 | +0.00 | -0.04 | +0.40 | +1.12 | +3.74 | +0.31 | +0.95 | -0.55 | +1.48 |
| K of L0H0@4 (query 11) | 0.00 ± 0.00 | +0.11 | -0.02 | -0.13 | -0.13 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 11) | 0.00 ± 0.00 | +0.12 | -0.30 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 11) | 0.00 ± 0.02 | +1.18 | +0.45 | -0.72 | -0.01 | -0.01 | +0.00 | -0.71 | – | – | – | – | – | – |
| K of L1H1@4 (query 11) | 0.00 ± 0.00 | -1.31 | -2.20 | -0.89 | -0.02 | +0.01 | -0.03 | -0.84 | – | – | – | – | – | – |
| K of L2H0@4 (query 11) | 0.00 ± 0.00 | +3.68 | +4.08 | +0.39 | -0.02 | +0.02 | -0.02 | -1.56 | -0.62 | -0.15 | +2.87 | – | – | – |
| K of L2H1@4 (query 11) | 0.07 ± 0.05 | +6.66 | +1.81 | -4.86 | -0.01 | -0.04 | -0.07 | -4.54 | -0.42 | -0.10 | +0.05 | – | – | – |
| K of L3H0@4 (query 11) | 0.00 ± 0.00 | +3.46 | -0.56 | -4.02 | -0.00 | -0.00 | +0.01 | -2.09 | -0.23 | +0.25 | +0.58 | +0.71 | -0.00 | -3.26 |
| K of L3H1@4 (query 11) | 0.21 ± 0.11 | +15.95 | +5.49 | -10.46 | -0.03 | -0.04 | -0.05 | -3.40 | -2.06 | -1.06 | +1.36 | -0.47 | -0.00 | -4.62 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@4 (query 11)**: node patch 0.21 ± 0.11; attention score +15.95 in the original, +5.49 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.03 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.05 ± 0.01 | +0% |
| MLP0 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 | -3.40 ± 0.80 | +33% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.06 ± 0.18 | +20% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.06 ± 0.21 | +10% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.36 ± 0.20 | -13% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.47 ± 0.15 | +5% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| MLP2 | 0.04 ± 0.04 | none | 1.00 / 0.00 / 0.00 | -4.62 ± 0.51 | +44% |

**V of L3H1@4 (query 11)**: node patch 0.30 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.27 ± 0.15 | partial | 0.45 / 0.03 / 0.52 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.04 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.34 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.67 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

**MLP0@4**: node patch 0.61 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.52 ± 0.18 | carries | 0.00 / 0.02 / 0.98 |
| L0H0 | 0.02 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 17 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@4 (query 11): 0.21 ± 0.11
- V of L3H1@4 (query 11): 0.30 ± 0.14
  - edge from MLP0: 0.27 ± 0.15; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@4: 0.61 ± 0.12
      - edge from emb: 0.52 ± 0.18; a path ends here
- MLP3@11: 0.99 ± 0.00
  - edge from L2H1: 0.34 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2
  - edge from L3H1: 0.67 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 19 below 0.2
    - K of L3H1@4 (query 11): 0.21 ± 0.11 (already in the exploration: an initial receiver)
    - V of L3H1@4 (query 11): 0.30 ± 0.14 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): K of L3H1@4 (query 11) 0.209 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 4.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 4.5e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_det_adj_into_verb_offset0_m2](paths_C1_det_adj_into_verb_offset0_m2.png)

![paths_C1_det_adj_into_verb_offset0_m2_edges](paths_C1_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: -8.71 ± 0.03 in the original, +9.72 ± 0.10 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@6 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@6 | 0 | initial | 0.89 ± 0.05 | carries | – |
| V of L0H1@4 (query 6) | 0 | initial | 0.34 ± 0.25 | partial | – |
| MLP2@6 | 0 | initial | 0.33 ± 0.12 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.34 ± 0.25 | 0.90 ± 0.04 | 0.90 ± 0.05 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.95 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.27 ± 0.02 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.39 ± 0.25 | partial | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.02 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.06 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.13 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | +0.41 | -0.10 | -0.51 | -0.51 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | +0.14 | -0.29 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | 0.00 ± 0.00 | +0.60 | -0.89 | -1.48 | -0.01 | -0.00 | -0.01 | -1.46 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | +0.80 | -4.24 | -5.05 | -0.01 | +0.02 | -0.17 | -4.90 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | +2.39 | -3.04 | -5.43 | -0.04 | +0.04 | +0.01 | -0.46 | -0.50 | -0.18 | -4.94 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | -1.91 | -6.10 | -4.18 | -0.04 | -0.04 | -0.09 | -6.26 | -1.43 | +0.96 | +3.06 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | +3.11 | -9.82 | -12.93 | +0.07 | +0.07 | +0.02 | -7.03 | -0.87 | +2.48 | -1.81 | -2.09 | -0.01 | -4.27 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | -8.12 | -21.04 | -12.91 | +0.01 | +0.01 | -0.08 | -11.69 | +1.06 | +0.37 | -1.07 | -3.47 | -0.01 | +0.70 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@4 (query 6)**: node patch 0.34 ± 0.25.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.34 ± 0.25 | partial | – |

**MLP0@6**: node patch 0.89 ± 0.05.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.37 ± 0.25 | partial | – |

**MLP2@6**: node patch 0.33 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | -0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@6**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.25 ± 0.01 | partial | – |
| L3H0 | 0.06 ± 0.01 | none | – |
| L3H1 | 0.12 ± 0.01 | none | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@4 (query 6): 0.34 ± 0.25
  - edge from emb: 0.34 ± 0.25; a path ends here
- MLP0@6: 0.89 ± 0.05
  - edge from L0H1: 0.37 ± 0.25; it becomes 15 receivers (8 new, 7 already in the exploration), 14 below 0.2
    - V of L0H1@4 (query 6): 0.34 ± 0.25 (already in the exploration: an initial receiver)
- MLP2@6: 0.33 ± 0.12
- MLP3@6: 0.98 ± 0.00
  - edge from MLP2: 0.25 ± 0.01; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@6: 0.33 ± 0.12 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 6.7e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -16.34 ± 3.27 in the original, +16.47 ± 3.18 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 9 (`<sep>`), 10 (head-final word), 11 (head-final word), 13 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@13 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.02 ± 0.02 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.04 |
| 3 | the shared verb (position 7) | 0.00 ± 0.00 | 0.16 ± 0.08 | 0.18 ± 0.08 | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.04 ± 0.04 | 0.19 ± 0.08 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.11 ± 0.10 | 0.11 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.37 ± 0.15 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.46 ± 0.12 | partial | 0.08 / 0.02 / 0.91 |
| All layers: K and V of all heads at the swapped word | 16 | 0.57 ± 0.18 | carries | 0.31 / 0.69 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.05 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.20 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | -0.03 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.75 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 13) | 0.00 ± 0.00 | +0.13 | +0.13 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 13) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 13) | 0.00 ± 0.00 | +0.74 | +0.36 | -0.37 | +0.00 | +0.00 | +0.00 | -0.37 | – | – | – | – | – | – |
| K of L1H1@7 (query 13) | 0.00 ± 0.00 | +1.09 | +1.61 | +0.52 | +0.00 | +0.01 | +0.03 | +0.49 | – | – | – | – | – | – |
| K of L2H0@7 (query 13) | 0.00 ± 0.00 | +2.41 | +3.80 | +1.39 | -0.00 | -0.01 | +0.03 | +1.24 | +0.42 | -1.98 | +1.56 | – | – | – |
| K of L2H1@7 (query 13) | 0.02 ± 0.02 | +5.75 | +0.51 | -5.25 | +0.00 | -0.01 | -0.00 | -1.57 | +0.25 | -3.15 | -1.31 | – | – | – |
| K of L3H0@7 (query 13) | 0.00 ± 0.00 | +3.14 | -3.38 | -6.52 | -0.00 | -0.01 | +0.01 | -1.44 | -0.21 | -1.22 | -0.73 | -1.04 | +1.28 | -3.32 |
| K of L3H1@7 (query 13) | 0.16 ± 0.08 | +24.42 | +8.24 | -16.18 | -0.00 | -0.02 | +0.02 | -1.11 | -1.62 | -5.73 | -0.49 | -2.06 | +1.60 | -6.07 |
| K of L0H0@3 (query 13) | 0.00 ± 0.00 | -0.04 | +0.15 | +0.19 | +0.19 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 13) | 0.00 ± 0.00 | -0.33 | +0.09 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 13) | 0.00 ± 0.00 | +0.25 | +1.17 | +0.92 | +0.01 | +0.01 | +0.00 | +0.91 | – | – | – | – | – | – |
| K of L1H1@3 (query 13) | 0.00 ± 0.00 | -2.92 | -1.11 | +1.80 | +0.03 | -0.02 | +0.06 | +1.73 | – | – | – | – | – | – |
| K of L2H0@3 (query 13) | 0.00 ± 0.00 | +2.76 | +3.03 | +0.28 | +0.04 | -0.04 | +0.08 | +2.12 | +0.50 | +0.20 | -2.55 | – | – | – |
| K of L2H1@3 (query 13) | 0.02 ± 0.03 | +2.02 | +7.09 | +5.07 | +0.02 | +0.03 | +0.05 | +3.52 | -0.21 | +0.51 | +0.81 | – | – | – |
| K of L3H0@3 (query 13) | 0.00 ± 0.00 | +3.13 | +3.35 | +0.23 | +0.02 | -0.00 | +0.03 | -0.10 | +0.51 | +0.25 | -0.00 | -1.08 | -0.01 | +1.00 |
| K of L3H1@3 (query 13) | 0.11 ± 0.10 | +9.43 | +24.87 | +15.43 | +0.05 | +0.05 | +0.09 | +5.71 | +2.22 | +2.04 | -1.03 | -1.34 | -0.04 | +8.25 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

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
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.32 ± 0.06 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.03 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.75 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@13: 0.99 ± 0.00
  - edge from L2H1: 0.32 ± 0.06; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2
  - edge from L3H1: 0.75 ± 0.05; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.01. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_bare_verb_into_adj_offset0_m2](paths_C2_bare_verb_into_adj_offset0_m2.png)

![paths_C2_bare_verb_into_adj_offset0_m2_edges](paths_C2_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: +8.78 ± 0.05 in the original, -8.65 ± 0.03 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@7 | 0 | initial | 0.77 ± 0.35 | carries | – |
| Q of L3H0@7 | 0 | initial | 0.39 ± 0.07 | partial | – |
| MLP2@7 | 0 | initial | 0.30 ± 0.12 | partial | – |
| Q of L2H0@7 | 0 | initial | 0.28 ± 0.12 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.05 ± 0.03 | 0.78 ± 0.35 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.04 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 1.01 ± 0.01 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.09 ± 0.07 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.03 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.08 ± 0.02 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.16 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.18 ± 0.02 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | -0.04 | +0.40 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.00 | -0.32 | +0.12 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | -0.95 | +0.35 | +1.29 | +0.01 | -0.00 | +0.02 | +1.27 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | -4.81 | +1.12 | +5.93 | +0.03 | -0.01 | +0.16 | +5.74 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | +5.44 | +5.21 | -0.23 | +0.00 | -0.03 | +0.01 | -2.18 | -0.71 | -1.11 | +3.47 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -4.41 | -6.47 | -2.05 | +0.08 | +0.05 | -0.03 | +0.17 | -0.58 | +0.01 | -1.46 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | +9.89 | +9.00 | -0.89 | +0.12 | +0.08 | +0.13 | +0.43 | -1.41 | +0.87 | +1.27 | -1.49 | -0.03 | -0.10 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | +4.40 | -11.84 | -16.24 | -0.07 | -0.19 | -0.22 | -4.06 | -1.83 | -3.80 | +2.19 | -0.31 | +0.03 | -7.11 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L2H0@7**: node patch 0.28 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.09 ± 0.05 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.03 ± 0.01 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |

**Q of L3H0@7**: node patch 0.39 ± 0.07.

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
| MLP2 | 0.10 ± 0.04 | none | – |

**MLP0@7**: node patch 0.77 ± 0.35.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.08 ± 0.07 | none | – |

**MLP2@7**: node patch 0.30 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.01 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.04 ± 0.01 | none | – |
| L2H1 | -0.01 ± 0.00 | none | – |

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.03 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.20 ± 0.04 | none | – |
| L3H0 | 0.16 ± 0.01 | none | – |
| L3H1 | 0.18 ± 0.02 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L2H0@7: 0.28 ± 0.12
- Q of L3H0@7: 0.39 ± 0.07
- MLP0@7: 0.77 ± 0.35
- MLP2@7: 0.30 ± 0.12
- MLP3@7: 0.99 ± 0.00

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): MLP2 → MLP3@7 0.199 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.2e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +16.47 ± 3.18 in the original, -16.34 ± 3.27 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 9 (`<sep>`), 10 (head-final word), 11 (head-final word), 12 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@3 | 1 | MLP0 → V of L3H1@3 (query 12) | 0.63 ± 0.17 | carries | 0.03 / 0.34 / 0.62 |
| V of L3H1@3 (query 12) | 0 | initial | 0.40 ± 0.11 | partial | 0.00 / 0.00 / 1.00 |
| K of L3H1@3 (query 12) | 0 | initial | 0.35 ± 0.11 | partial | 0.58 / 0.00 / 0.42 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.05 ± 0.03 | 0.05 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.03 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.06 ± 0.06 | 0.06 ± 0.06 | 0.04 ± 0.03 |
| 3 | the shared verb (position 7) | 0.00 ± 0.00 | 0.05 ± 0.04 | 0.05 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.05 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.35 ± 0.11 | 0.36 ± 0.11 | 0.00 ± 0.00 | 0.40 ± 0.11 | 0.41 ± 0.10 | 0.37 ± 0.10 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.15 ± 0.10 | none | 0.98 / 0.02 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.53 ± 0.12 | carries | 0.05 / 0.02 / 0.94 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.25 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | -0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.78 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 12) | 0.00 ± 0.00 | +0.14 | +0.14 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 12) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 12) | 0.00 ± 0.00 | +0.35 | +0.71 | +0.36 | -0.00 | -0.00 | -0.00 | +0.36 | – | – | – | – | – | – |
| K of L1H1@7 (query 12) | 0.00 ± 0.00 | +1.53 | +1.01 | -0.52 | -0.00 | -0.01 | -0.02 | -0.48 | – | – | – | – | – | – |
| K of L2H0@7 (query 12) | 0.00 ± 0.00 | +3.80 | +2.23 | -1.57 | -0.00 | +0.01 | -0.03 | -1.54 | -0.28 | +1.68 | -1.57 | – | – | – |
| K of L2H1@7 (query 12) | 0.05 ± 0.03 | -0.09 | +5.64 | +5.74 | -0.00 | +0.00 | -0.01 | +1.46 | -0.54 | +3.00 | +1.31 | – | – | – |
| K of L3H0@7 (query 12) | 0.00 ± 0.00 | -1.45 | +1.66 | +3.12 | +0.00 | +0.01 | -0.01 | +0.89 | +0.09 | +0.40 | +0.43 | +0.73 | -1.05 | +1.54 |
| K of L3H1@7 (query 12) | 0.05 ± 0.04 | +8.66 | +23.78 | +15.12 | -0.00 | +0.01 | -0.06 | -0.88 | +1.57 | +6.48 | +0.34 | +2.47 | -1.43 | +6.30 |
| K of L0H0@3 (query 12) | 0.00 ± 0.00 | +0.16 | -0.03 | -0.19 | -0.19 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 12) | 0.00 ± 0.00 | +0.09 | -0.33 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 12) | 0.00 ± 0.00 | +1.17 | +0.28 | -0.88 | -0.01 | -0.01 | +0.00 | -0.86 | – | – | – | – | – | – |
| K of L1H1@3 (query 12) | 0.00 ± 0.00 | -1.18 | -2.86 | -1.68 | -0.03 | +0.03 | -0.07 | -1.62 | – | – | – | – | – | – |
| K of L2H0@3 (query 12) | 0.00 ± 0.00 | +2.83 | +2.86 | +0.03 | -0.03 | +0.04 | -0.08 | -2.06 | -0.64 | -0.22 | +3.16 | – | – | – |
| K of L2H1@3 (query 12) | 0.03 ± 0.03 | +6.89 | +0.94 | -5.96 | -0.01 | -0.04 | -0.04 | -4.70 | +0.37 | -0.44 | -1.49 | – | – | – |
| K of L3H0@3 (query 12) | 0.00 ± 0.00 | +2.88 | +1.68 | -1.19 | +0.01 | +0.01 | -0.02 | +0.19 | -0.66 | +0.07 | -0.05 | +0.69 | +0.01 | -1.29 |
| K of L3H1@3 (query 12) | 0.35 ± 0.11 | +25.92 | +7.11 | -18.81 | -0.02 | -0.06 | -0.10 | -7.29 | -2.56 | -2.72 | +0.93 | +0.99 | +0.04 | -8.16 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@3 (query 12)**: node patch 0.35 ± 0.11; attention score +25.92 in the original, +7.11 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.06 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.06 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.10 ± 0.01 | +1% |
| MLP0 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 | -7.29 ± 0.86 | +39% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.56 ± 0.19 | +14% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.72 ± 0.32 | +14% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.93 ± 0.24 | -5% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.99 ± 0.20 | -5% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.02 | -0% |
| MLP2 | 0.02 ± 0.03 | none | 1.00 / 0.00 / 0.00 | -8.16 ± 0.48 | +43% |

**V of L3H1@3 (query 12)**: node patch 0.40 ± 0.11.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.32 ± 0.17 | partial | 0.33 / 0.03 / 0.64 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.06 ± 0.03 | none | 1.00 / 0.00 / 0.00 |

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
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.39 ± 0.05 | partial | 0.95 / 0.05 / 0.00 |
| MLP2 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.78 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

**MLP0@3**: node patch 0.63 ± 0.17.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.53 ± 0.18 | carries | 0.00 / 0.00 / 1.00 |
| L0H0 | 0.03 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 13 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@3 (query 12): 0.35 ± 0.11
- V of L3H1@3 (query 12): 0.40 ± 0.11
  - edge from MLP0: 0.32 ± 0.17; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@3: 0.63 ± 0.17
      - edge from emb: 0.53 ± 0.18; a path ends here
- MLP3@12: 0.99 ± 0.00
  - edge from L2H1: 0.39 ± 0.05; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2
  - edge from L3H1: 0.78 ± 0.04; it becomes 25 receivers (6 new, 19 already in the exploration), 23 below 0.2
    - K of L3H1@3 (query 12): 0.35 ± 0.11 (already in the exploration: an initial receiver)
    - V of L3H1@3 (query 12): 0.40 ± 0.11 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_bare_adj_into_verb_offset0_m2](paths_C2_bare_adj_into_verb_offset0_m2.png)

![paths_C2_bare_adj_into_verb_offset0_m2_edges](paths_C2_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: -8.65 ± 0.03 in the original, +8.78 ± 0.05 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@7 | 0 | initial | 0.95 ± 0.01 | carries | – |
| V of L0H1@3 (query 7) | 0 | initial | 0.83 ± 0.20 | carries | – |
| MLP2@7 | 0 | initial | 0.29 ± 0.03 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.04 | 0.00 ± 0.03 | 0.83 ± 0.20 | 0.95 ± 0.01 | 0.95 ± 0.01 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.07 | 0.00 ± 0.00 | 0.02 ± 0.07 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.96 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.49 ± 0.05 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.03 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.86 ± 0.18 | carries | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.06 ± 0.10 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.22 ± 0.14 | partial | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.18 ± 0.02 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.16 ± 0.01 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | +0.40 | -0.04 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.02 | +0.12 | -0.32 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | +0.39 | -1.13 | -1.52 | -0.01 | +0.00 | -0.02 | -1.49 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | +0.46 | -4.71 | -5.17 | -0.02 | +0.04 | -0.20 | -5.01 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | +2.51 | -2.22 | -4.73 | -0.03 | +0.06 | +0.02 | +0.18 | -0.11 | +0.25 | -5.71 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -3.79 | -7.30 | -3.51 | -0.07 | -0.08 | -0.09 | -6.31 | -0.62 | +1.17 | +2.92 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | +1.54 | -9.53 | -11.07 | +0.05 | +0.08 | +0.01 | -6.53 | -0.53 | +2.78 | -2.06 | -1.92 | -0.02 | -3.33 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | -11.74 | -20.06 | -8.32 | +0.00 | +0.05 | -0.04 | -9.92 | +1.70 | +1.29 | -1.42 | -2.98 | -0.02 | +2.06 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@3 (query 7)**: node patch 0.83 ± 0.20.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.83 ± 0.20 | carries | – |

**MLP0@7**: node patch 0.95 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.03 | none | – |
| L0H1 | 0.85 ± 0.19 | carries | – |

**MLP2@7**: node patch 0.29 ± 0.03.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.04 ± 0.09 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.08 ± 0.01 | none | – |
| L3H0 | 0.17 ± 0.02 | none | – |
| L3H1 | 0.15 ± 0.01 | none | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@3 (query 7): 0.83 ± 0.20
  - edge from emb: 0.83 ± 0.20; a path ends here
- MLP0@7: 0.95 ± 0.01
  - edge from L0H1: 0.85 ± 0.19; it becomes 17 receivers (6 new, 11 already in the exploration), 16 below 0.2
    - V of L0H1@3 (query 7): 0.83 ± 0.20 (already in the exploration: an initial receiver)
- MLP2@7: 0.29 ± 0.03
- MLP3@7: 0.99 ± 0.00

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C2_bare_adj_into_verb_offset0_m1](paths_C2_bare_adj_into_verb_offset0_m1.png)

![paths_C2_bare_adj_into_verb_offset0_m1_edges](paths_C2_bare_adj_into_verb_offset0_m1_edges.png)

### C2, det, verb_into_adj (verb sentence copied into adjective sentence)

Not reported: 0 of 64 pairs translated, fewer than 16.

### C2, det, adj_into_verb (adjective sentence copied into verb sentence)

Not reported: 0 of 64 pairs translated, fewer than 16.

### C3, bare, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- Swapped word at position 6, shared verb at position 8, `<sep>` at position 10 of the original (10 of the counterfactual), M2 reading position 12 of the original (11 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 12 → 11.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 9 (`waits`), 11 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 12 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 11)

Unpatched value of the measurement before it is normalized: -16.13 ± 3.17 in the original, +15.99 ± 3.14 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 10 (`<sep>`), 12 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H1@8 (query 12) | 0 | initial | 0.25 ± 0.10 | partial | 0.89 / 0.02 / 0.09 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.03 ± 0.04 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.03 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.25 ± 0.10 | 0.30 ± 0.09 | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.02 ± 0.03 | 0.30 ± 0.09 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.04 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.54 ± 0.11 | carries | 0.00 / 0.08 / 0.92 |
| All layers: K and V of all heads at the swapped word | 16 | 0.12 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.23 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.65 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 12) | 0.00 ± 0.00 | +0.15 | +0.15 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 12) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 12) | 0.00 ± 0.00 | +0.55 | +0.23 | -0.32 | -0.00 | +0.00 | -0.00 | -0.32 | – | – | – | – | – | – |
| K of L1H1@8 (query 12) | 0.00 ± 0.00 | +0.53 | +0.70 | +0.16 | +0.00 | +0.01 | +0.02 | +0.14 | – | – | – | – | – | – |
| K of L2H0@8 (query 12) | 0.00 ± 0.00 | +5.20 | +2.03 | -3.17 | -0.00 | -0.01 | +0.01 | +1.02 | -0.62 | -1.66 | -2.25 | – | – | – |
| K of L2H1@8 (query 12) | 0.03 ± 0.04 | +11.97 | +3.29 | -8.68 | +0.00 | -0.01 | +0.01 | -1.44 | -0.37 | -5.51 | -2.08 | – | – | – |
| K of L3H0@8 (query 12) | 0.00 ± 0.00 | +4.16 | -1.19 | -5.35 | +0.00 | -0.00 | -0.02 | -1.77 | -0.11 | -0.50 | -1.08 | -1.33 | -0.59 | +0.08 |
| K of L3H1@8 (query 12) | 0.25 ± 0.10 | +30.79 | +9.10 | -21.69 | -0.00 | -0.03 | -0.03 | -3.37 | -0.03 | -9.56 | -1.08 | -1.01 | -2.59 | -2.43 |
| K of L0H0@6 (query 12) | 0.00 ± 0.00 | -0.04 | +0.16 | +0.20 | +0.20 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 12) | 0.00 ± 0.00 | -0.29 | +0.13 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 12) | 0.00 ± 0.00 | +0.48 | +1.05 | +0.57 | +0.01 | +0.01 | -0.00 | +0.56 | – | – | – | – | – | – |
| K of L1H1@6 (query 12) | 0.00 ± 0.00 | -1.13 | -0.48 | +0.66 | +0.03 | -0.02 | +0.03 | +0.63 | – | – | – | – | – | – |
| K of L2H0@6 (query 12) | 0.00 ± 0.00 | +5.20 | +4.87 | -0.33 | +0.02 | -0.01 | +0.01 | +1.01 | +0.25 | -0.02 | -1.62 | – | – | – |
| K of L2H1@6 (query 12) | 0.01 ± 0.02 | +7.03 | +12.06 | +5.03 | +0.04 | +0.11 | +0.06 | +5.26 | +0.24 | -0.10 | -0.98 | – | – | – |
| K of L3H0@6 (query 12) | 0.00 ± 0.00 | +3.63 | +4.38 | +0.75 | +0.00 | +0.01 | -0.02 | +0.87 | +0.00 | -0.05 | -0.49 | -1.14 | -0.00 | +1.92 |
| K of L3H1@6 (query 12) | 0.00 ± 0.01 | +16.62 | +28.17 | +11.55 | +0.12 | +0.13 | -0.01 | +6.51 | -0.15 | +0.07 | -0.73 | -1.09 | -0.01 | +8.22 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@8 (query 12)**: node patch 0.25 ± 0.10; attention score +30.79 in the original, +9.10 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.37 ± 0.43 | +16% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.05 | +0% |
| L1H1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 | -9.56 ± 0.65 | +44% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.08 ± 0.25 | +5% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.01 ± 0.18 | +5% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.59 ± 0.35 | +12% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.43 ± 0.47 | +11% |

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
| L2H1 | 0.30 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.65 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |

The recursion (depth at most 4) reached 24 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@8 (query 12): 0.25 ± 0.10
- MLP3@12: 0.99 ± 0.00
  - edge from L2H1: 0.30 ± 0.04; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2
  - edge from L3H1: 0.65 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 22 below 0.2
    - K of L3H1@8 (query 12): 0.25 ± 0.10 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.6e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.01. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_bare_verb_into_adj_offset0_m2](paths_C3_bare_verb_into_adj_offset0_m2.png)

![paths_C3_bare_verb_into_adj_offset0_m2_edges](paths_C3_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.70 ± 0.05 in the original, -8.65 ± 0.03 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP2@8 | 0 | initial | 0.81 ± 0.04 | carries | – |
| V of L0H1@6 (query 8) | 0 | initial | 0.56 ± 0.39 | carries | – |
| Q of L3H0@8 | 0 | initial | 0.29 ± 0.04 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.56 ± 0.39 | 1.00 ± 0.03 | 1.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.01 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 1.00 ± 0.02 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 1.00 ± 0.00 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.21 ± 0.24 | partial | – |
| L2H0: Q, and K and V at every source position | 7 | 0.08 ± 0.02 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.15 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.22 ± 0.01 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | -0.10 | +0.41 | +0.51 | +0.51 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | -0.30 | +0.15 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | -0.24 | +0.76 | +1.00 | +0.01 | -0.00 | +0.01 | +0.98 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | -0.75 | +2.83 | +3.58 | +0.03 | -0.01 | +0.10 | +3.47 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | +8.16 | +9.32 | +1.16 | +0.00 | -0.02 | +0.01 | +0.14 | -0.68 | -0.39 | +1.97 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | +0.98 | -1.26 | -2.24 | +0.06 | +0.03 | -0.01 | -1.12 | -0.32 | +0.01 | -0.76 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | +15.49 | +8.10 | -7.39 | +0.12 | +0.09 | +0.04 | -2.80 | -0.98 | +0.09 | +0.47 | -0.98 | -0.00 | -2.19 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | -3.35 | -13.17 | -9.81 | -0.10 | -0.15 | -0.18 | -1.21 | -1.33 | -0.81 | +1.90 | -4.32 | +0.01 | -3.08 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@6 (query 8)**: node patch 0.56 ± 0.39.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.56 ± 0.39 | carries | – |

**Q of L3H0@8**: node patch 0.29 ± 0.04.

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
| MLP2 | 0.05 ± 0.00 | none | – |

**MLP0@8**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.01 ± 0.00 | none | – |
| L0H1 | 1.00 ± 0.00 | carries | – |

**MLP2@8**: node patch 0.81 ± 0.04.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.05 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.02 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.34 ± 0.03 | partial | – |
| L3H0 | 0.14 ± 0.00 | none | – |
| L3H1 | 0.22 ± 0.01 | partial | – |

The recursion (depth at most 4) reached 24 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@6 (query 8): 0.56 ± 0.39
  - edge from emb: 0.56 ± 0.39; a path ends here
- Q of L3H0@8: 0.29 ± 0.04
- MLP0@8: 1.00 ± 0.00
  - edge from L0H1: 1.00 ± 0.00; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - V of L0H1@6 (query 8): 0.56 ± 0.39 (already in the exploration: an initial receiver)
- MLP2@8: 0.81 ± 0.04
- MLP3@8: 0.99 ± 0.00
  - edge from MLP2: 0.34 ± 0.03; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.81 ± 0.04 (already in the exploration: an initial receiver)
  - edge from L3H1: 0.22 ± 0.01; it becomes 19 receivers (12 new, 7 already in the exploration), 19 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.99 ± 3.14 in the original, -16.13 ± 3.17 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 10 (`<sep>`), 11 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@11 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H1@8 (query 11) | 0 | initial | 0.65 ± 0.08 | carries | 0.02 / 0.98 / 0.00 |
| MLP0@6 | 1 | MLP0 → V of L3H1@6 (query 11) | 0.46 ± 0.16 | partial | 0.03 / 0.00 / 0.97 |
| V of L3H1@6 (query 11) | 0 | initial | 0.36 ± 0.16 | partial | 0.30 / 0.06 / 0.64 |
| K of L3H1@6 (query 11) | 0 | initial | 0.29 ± 0.15 | partial | 0.22 / 0.02 / 0.77 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | -0.01 ± 0.01 | -0.01 ± 0.01 | -0.01 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.10 ± 0.03 | 0.10 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.12 ± 0.04 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.12 ± 0.08 | 0.12 ± 0.08 | 0.05 ± 0.05 |
| 3 | the shared verb (position 8) | -0.01 ± 0.01 | 0.65 ± 0.08 | 0.62 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.75 ± 0.05 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.29 ± 0.15 | 0.29 ± 0.15 | 0.01 ± 0.01 | 0.36 ± 0.16 | 0.37 ± 0.15 | 0.31 ± 0.15 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.89 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.49 ± 0.16 | partial | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.04 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.30 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.03 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.77 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 11) | 0.00 ± 0.00 | +0.11 | +0.11 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 11) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 11) | 0.00 ± 0.00 | +0.21 | +0.53 | +0.32 | -0.00 | -0.00 | +0.00 | +0.32 | – | – | – | – | – | – |
| K of L1H1@8 (query 11) | 0.00 ± 0.00 | +0.64 | +0.55 | -0.09 | -0.00 | -0.01 | -0.02 | -0.06 | – | – | – | – | – | – |
| K of L2H0@8 (query 11) | 0.00 ± 0.00 | +1.61 | +4.88 | +3.27 | +0.00 | +0.01 | -0.01 | -1.28 | +0.66 | +1.05 | +2.46 | – | – | – |
| K of L2H1@8 (query 11) | 0.10 ± 0.03 | +3.08 | +11.66 | +8.58 | -0.00 | +0.00 | -0.02 | +0.94 | +0.34 | +4.87 | +1.73 | – | – | – |
| K of L3H0@8 (query 11) | -0.01 ± 0.01 | -2.23 | +4.09 | +6.32 | -0.00 | -0.00 | +0.01 | +2.00 | +0.05 | +1.14 | +0.83 | +1.39 | +0.42 | -0.07 |
| K of L3H1@8 (query 11) | 0.65 ± 0.08 | +6.52 | +30.80 | +24.28 | +0.00 | +0.02 | +0.00 | +3.37 | +0.20 | +9.67 | +1.39 | +1.41 | +3.06 | +4.40 |
| K of L0H0@6 (query 11) | 0.00 ± 0.00 | +0.12 | -0.03 | -0.14 | -0.14 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 11) | 0.00 ± 0.01 | +0.13 | -0.29 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 11) | 0.00 ± 0.00 | +1.03 | +0.46 | -0.57 | -0.01 | -0.01 | +0.00 | -0.55 | – | – | – | – | – | – |
| K of L1H1@6 (query 11) | 0.00 ± 0.00 | -0.43 | -1.04 | -0.60 | -0.02 | +0.02 | -0.03 | -0.57 | – | – | – | – | – | – |
| K of L2H0@6 (query 11) | 0.00 ± 0.00 | +4.36 | +4.96 | +0.59 | -0.01 | +0.01 | -0.01 | -0.75 | -0.43 | +0.03 | +1.75 | – | – | – |
| K of L2H1@6 (query 11) | 0.03 ± 0.03 | +11.72 | +7.46 | -4.26 | -0.01 | -0.11 | -0.05 | -5.18 | -0.50 | +0.15 | +1.07 | – | – | – |
| K of L3H0@6 (query 11) | 0.00 ± 0.00 | +3.95 | +3.75 | -0.20 | +0.00 | -0.00 | +0.02 | -0.30 | +0.07 | +0.06 | +0.33 | +1.22 | +0.00 | -1.38 |
| K of L3H1@6 (query 11) | 0.29 ± 0.15 | +26.97 | +18.82 | -8.14 | -0.06 | -0.10 | +0.01 | -2.31 | -0.29 | -0.11 | +0.28 | +0.42 | +0.01 | -4.35 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@6 (query 11)**: node patch 0.29 ± 0.15; attention score +26.97 in the original, +18.82 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.06 ± 0.03 | +1% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.10 ± 0.01 | +1% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.01 | -0% |
| MLP0 | 0.03 ± 0.06 | none | 1.00 / 0.00 / 0.00 | -2.31 ± 0.91 | +28% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.29 ± 0.11 | +4% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.11 ± 0.13 | +1% |
| MLP1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 | +0.28 ± 0.27 | -3% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.42 ± 0.20 | -5% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.01 | -0% |
| MLP2 | 0.18 ± 0.14 | none | 0.77 / 0.02 / 0.22 | -4.35 ± 0.61 | +53% |

**K of L3H1@8 (query 11)**: node patch 0.65 ± 0.08; attention score +6.52 in the original, +30.80 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.37 ± 0.34 | +14% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.20 ± 0.06 | +1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +9.67 ± 0.51 | +40% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.39 ± 0.43 | +6% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.41 ± 0.18 | +6% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.06 ± 0.40 | +13% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.40 ± 0.34 | +18% |

**V of L3H1@6 (query 11)**: node patch 0.36 ± 0.16.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.33 ± 0.16 | partial | 0.34 / 0.08 / 0.58 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.03 ± 0.03 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.42 ± 0.05 | partial | 0.95 / 0.05 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.77 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

**MLP0@6**: node patch 0.46 ± 0.16.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.54 ± 0.19 | carries | 0.00 / 0.02 / 0.98 |
| L0H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | -0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 25 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@6 (query 11): 0.29 ± 0.15
- K of L3H1@8 (query 11): 0.65 ± 0.08
- V of L3H1@6 (query 11): 0.36 ± 0.16
  - edge from MLP0: 0.33 ± 0.16; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@6: 0.46 ± 0.16
      - edge from emb: 0.54 ± 0.19; a path ends here
- MLP3@11: 0.99 ± 0.00
  - edge from L2H1: 0.42 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2
  - edge from L3H1: 0.77 ± 0.04; it becomes 23 receivers (12 new, 11 already in the exploration), 20 below 0.2
    - K of L3H1@6 (query 11): 0.29 ± 0.15 (already in the exploration: an initial receiver)
    - K of L3H1@8 (query 11): 0.65 ± 0.08 (already in the exploration: an initial receiver)
    - V of L3H1@6 (query 11): 0.36 ± 0.16 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 6.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 6.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.01. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_bare_adj_into_verb_offset0_m2](paths_C3_bare_adj_into_verb_offset0_m2.png)

![paths_C3_bare_adj_into_verb_offset0_m2_edges](paths_C3_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.65 ± 0.03 in the original, +8.70 ± 0.05 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.97 ± 0.01 | carries | – |
| V of L0H1@6 (query 8) | 0 | initial | 0.87 ± 0.17 | carries | – |
| MLP2@8 | 0 | initial | 0.46 ± 0.11 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.87 ± 0.17 | 0.97 ± 0.01 | 0.97 ± 0.01 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.48 ± 0.03 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.91 ± 0.11 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.01 ± 0.02 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.06 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.14 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.15 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | +0.41 | -0.10 | -0.51 | -0.51 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | +0.15 | -0.30 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | +0.85 | -0.32 | -1.18 | -0.01 | +0.00 | -0.01 | -1.15 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | +2.32 | -0.31 | -2.62 | -0.01 | +0.03 | -0.11 | -2.52 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -3.13 | -5.11 | -1.98 | -0.04 | +0.03 | +0.01 | +0.23 | -0.16 | -0.16 | -2.04 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | +1.17 | -3.30 | -4.47 | -0.06 | -0.05 | -0.05 | -5.76 | -0.72 | +0.26 | +1.66 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | +2.06 | -9.45 | -11.52 | +0.06 | +0.08 | +0.01 | -6.21 | -0.29 | +0.41 | -1.36 | -0.73 | +0.00 | -3.67 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | -8.01 | -15.40 | -7.39 | +0.00 | +0.05 | -0.05 | -6.39 | +0.76 | +0.07 | -0.72 | -2.78 | +0.00 | +0.89 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@6 (query 8)**: node patch 0.87 ± 0.17.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.87 ± 0.17 | carries | – |

**MLP0@8**: node patch 0.97 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.90 ± 0.13 | carries | – |

**MLP2@8**: node patch 0.46 ± 0.11.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | -0.02 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | -0.01 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.15 ± 0.01 | none | – |
| L3H0 | 0.14 ± 0.01 | none | – |
| L3H1 | 0.15 ± 0.01 | none | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@6 (query 8): 0.87 ± 0.17
  - edge from emb: 0.87 ± 0.17; a path ends here
- MLP0@8: 0.97 ± 0.01
  - edge from L0H1: 0.90 ± 0.13; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - V of L0H1@6 (query 8): 0.87 ± 0.17 (already in the exploration: an initial receiver)
- MLP2@8: 0.46 ± 0.11
- MLP3@8: 0.99 ± 0.00

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 8.8e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 8.9e-08 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C3_bare_adj_into_verb_offset0_m1](paths_C3_bare_adj_into_verb_offset0_m1.png)

![paths_C3_bare_adj_into_verb_offset0_m1_edges](paths_C3_bare_adj_into_verb_offset0_m1_edges.png)

### C3, det, verb_into_adj (verb sentence copied into adjective sentence)

Not reported: 10 of 64 pairs translated, fewer than 16.

### C3, det, adj_into_verb (adjective sentence copied into verb sentence)

Not reported: 10 of 64 pairs translated, fewer than 16.

### C4, bare, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `iguana who dog which zany tiger touches admires waits` -> `zany tiger touches which dog admires who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who dog which kicks tiger touches waits` -> `tiger kicks which dog touches who iguana waits`.
- Swapped word at position 5, shared verb at position 7, `<sep>` at position 10 of the original (9 of the counterfactual), M2 reading position 12 of the original (10 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 10 → 9, 12 → 10.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 8 (`admires`), 9 (`waits`), 11 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 12 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 10)

Unpatched value of the measurement before it is normalized: -16.27 ± 3.22 in the original, +16.47 ± 3.26 in the counterfactual. Source positions: 5 (swapped word), 6, 7 (shared verb), 10 (`<sep>`), 12 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H1@7 (query 12) | 0 | initial | 0.23 ± 0.12 | partial | 0.86 / 0.00 / 0.14 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.02 ± 0.04 | 0.02 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.02 | 0.02 ± 0.04 |
| 2 | the swapped word (position 5) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.11 ± 0.02 |
| 3 | the shared verb (position 7) | 0.01 ± 0.00 | 0.23 ± 0.12 | 0.29 ± 0.10 | 0.00 ± 0.00 | -0.01 ± 0.02 | -0.01 ± 0.02 | 0.29 ± 0.10 |
| 3 | the swapped word (position 5) | 0.00 ± 0.01 | 0.02 ± 0.04 | 0.02 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.15 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.50 ± 0.13 | partial | 0.02 / 0.03 / 0.95 |
| All layers: K and V of all heads at the swapped word | 16 | 0.27 ± 0.08 | partial | 0.98 / 0.02 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.23 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.69 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 5), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 12) | 0.00 ± 0.00 | +0.14 | +0.14 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 12) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 12) | 0.00 ± 0.00 | +1.03 | +0.62 | -0.41 | -0.00 | +0.00 | +0.00 | -0.41 | – | – | – | – | – | – |
| K of L1H1@7 (query 12) | 0.00 ± 0.00 | +0.90 | +0.58 | -0.33 | +0.00 | +0.01 | +0.02 | -0.36 | – | – | – | – | – | – |
| K of L2H0@7 (query 12) | 0.00 ± 0.00 | +5.38 | +2.23 | -3.16 | +0.00 | -0.02 | +0.00 | -0.22 | +0.06 | -0.13 | -2.49 | – | – | – |
| K of L2H1@7 (query 12) | 0.02 ± 0.04 | +14.52 | +7.68 | -6.84 | -0.00 | -0.01 | +0.02 | -2.16 | +0.30 | -2.65 | -1.75 | – | – | – |
| K of L3H0@7 (query 12) | 0.01 ± 0.00 | +4.67 | +1.04 | -3.63 | +0.00 | -0.00 | -0.01 | -1.86 | -0.05 | -0.04 | -1.13 | -0.57 | +0.00 | +0.11 |
| K of L3H1@7 (query 12) | 0.23 ± 0.12 | +32.97 | +18.42 | -14.55 | -0.00 | -0.03 | -0.03 | -4.09 | +0.53 | -4.04 | -3.70 | -0.55 | +0.00 | -1.84 |
| K of L0H0@5 (query 12) | 0.00 ± 0.00 | -0.04 | +0.15 | +0.19 | +0.19 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 12) | 0.00 ± 0.00 | -0.30 | +0.11 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 12) | 0.00 ± 0.00 | +0.75 | +1.38 | +0.63 | +0.01 | +0.01 | -0.00 | +0.62 | – | – | – | – | – | – |
| K of L1H1@5 (query 12) | 0.00 ± 0.00 | -0.77 | -0.31 | +0.46 | +0.02 | -0.02 | +0.03 | +0.43 | – | – | – | – | – | – |
| K of L2H0@5 (query 12) | 0.00 ± 0.00 | +5.57 | +5.04 | -0.52 | +0.02 | -0.00 | +0.01 | +0.07 | +0.38 | +0.05 | -1.01 | – | – | – |
| K of L2H1@5 (query 12) | 0.01 ± 0.02 | +8.65 | +14.79 | +6.14 | +0.04 | +0.13 | +0.06 | +6.01 | +0.33 | -0.13 | -0.53 | – | – | – |
| K of L3H0@5 (query 12) | 0.00 ± 0.01 | +3.93 | +5.41 | +1.48 | +0.01 | +0.01 | -0.02 | +1.12 | +0.12 | +0.00 | -0.23 | -1.14 | -0.00 | +1.78 |
| K of L3H1@5 (query 12) | 0.02 ± 0.04 | +21.59 | +32.06 | +10.47 | +0.12 | +0.15 | -0.02 | +6.64 | +0.18 | +0.34 | -0.96 | -1.31 | -0.00 | +5.97 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@7 (query 12)**: node patch 0.23 ± 0.12; attention score +32.97 in the original, +18.42 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.09 ± 0.41 | +28% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.53 ± 0.07 | -4% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.04 ± 0.55 | +28% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.70 ± 0.22 | +25% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.55 ± 0.11 | +4% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.84 ± 0.47 | +13% |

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
| L2H1 | 0.28 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.69 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |

The recursion (depth at most 4) reached 20 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@7 (query 12): 0.23 ± 0.12
- MLP3@12: 0.99 ± 0.00
  - edge from L2H1: 0.28 ± 0.04; it becomes 21 receivers (10 new, 11 already in the exploration), 21 below 0.2
  - edge from L3H1: 0.69 ± 0.05; it becomes 21 receivers (10 new, 11 already in the exploration), 20 below 0.2
    - K of L3H1@7 (query 12): 0.23 ± 0.12 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.01. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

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

Unpatched value of the measurement before it is normalized: +16.47 ± 3.26 in the original, -16.27 ± 3.22 in the counterfactual. Source positions: 5 (swapped word), 6, 7 (shared verb), 9 (`<sep>`), 10 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H1@7 (query 10) | 0 | initial | 0.58 ± 0.10 | carries | 0.14 / 0.86 / 0.00 |
| MLP0@5 | 1 | MLP0 → V of L3H1@5 (query 10) | 0.48 ± 0.14 | partial | 0.05 / 0.02 / 0.94 |
| V of L3H1@5 (query 10) | 0 | initial | 0.33 ± 0.15 | partial | 0.28 / 0.08 / 0.64 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.10 ± 0.03 | 0.10 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.02 |
| 2 | the swapped word (position 5) | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.06 ± 0.05 | 0.06 ± 0.05 | 0.02 ± 0.03 |
| 3 | the shared verb (position 7) | 0.01 ± 0.01 | 0.58 ± 0.10 | 0.60 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.56 ± 0.09 |
| 3 | the swapped word (position 5) | 0.01 ± 0.01 | 0.17 ± 0.13 | 0.24 ± 0.14 | 0.02 ± 0.02 | 0.33 ± 0.15 | 0.38 ± 0.14 | 0.29 ± 0.14 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.72 ± 0.09 | carries | 0.03 / 0.97 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.49 ± 0.16 | partial | 0.02 / 0.02 / 0.97 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.24 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.72 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 5), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 10) | 0.00 ± 0.00 | +0.16 | +0.16 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 10) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 10) | 0.00 ± 0.00 | +0.65 | +1.06 | +0.41 | -0.00 | -0.00 | +0.00 | +0.41 | – | – | – | – | – | – |
| K of L1H1@7 (query 10) | 0.00 ± 0.00 | +0.56 | +0.93 | +0.37 | -0.00 | -0.01 | -0.02 | +0.40 | – | – | – | – | – | – |
| K of L2H0@7 (query 10) | 0.00 ± 0.00 | +1.88 | +4.62 | +2.74 | +0.00 | +0.02 | -0.00 | +0.46 | -0.05 | +0.12 | +2.49 | – | – | – |
| K of L2H1@7 (query 10) | 0.10 ± 0.03 | +7.52 | +15.85 | +8.33 | +0.00 | +0.01 | -0.03 | +3.31 | -0.36 | +3.66 | +2.35 | – | – | – |
| K of L3H0@7 (query 10) | 0.01 ± 0.01 | +1.02 | +5.68 | +4.66 | +0.00 | +0.00 | +0.01 | +2.39 | +0.07 | +0.46 | +0.99 | +0.64 | -0.00 | +0.11 |
| K of L3H1@7 (query 10) | 0.58 ± 0.10 | +16.95 | +34.47 | +17.52 | +0.00 | +0.03 | +0.03 | +4.90 | -0.23 | +4.98 | +4.19 | +0.91 | -0.00 | +3.21 |
| K of L0H0@5 (query 10) | 0.00 ± 0.00 | +0.17 | -0.03 | -0.20 | -0.20 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 10) | 0.00 ± 0.00 | +0.12 | -0.30 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 10) | 0.00 ± 0.00 | +1.41 | +0.77 | -0.64 | -0.01 | -0.01 | +0.00 | -0.62 | – | – | – | – | – | – |
| K of L1H1@5 (query 10) | 0.00 ± 0.00 | -0.29 | -0.76 | -0.48 | -0.02 | +0.03 | -0.03 | -0.45 | – | – | – | – | – | – |
| K of L2H0@5 (query 10) | 0.00 ± 0.00 | +4.38 | +5.26 | +0.88 | -0.01 | +0.01 | -0.00 | +0.39 | -0.54 | -0.08 | +1.15 | – | – | – |
| K of L2H1@5 (query 10) | 0.01 ± 0.03 | +16.15 | +9.76 | -6.39 | -0.02 | -0.14 | -0.07 | -6.17 | -0.83 | +0.22 | +0.32 | – | – | – |
| K of L3H0@5 (query 10) | 0.01 ± 0.01 | +6.40 | +4.48 | -1.92 | +0.00 | -0.00 | +0.02 | -1.24 | -0.13 | +0.03 | +0.13 | +1.22 | +0.00 | -1.92 |
| K of L3H1@5 (query 10) | 0.17 ± 0.13 | +33.07 | +21.92 | -11.14 | -0.08 | -0.13 | +0.03 | -5.67 | -0.32 | -0.40 | +0.39 | +0.71 | +0.00 | -5.39 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@7 (query 10)**: node patch 0.58 ± 0.10; attention score +16.95 in the original, +34.47 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.90 ± 0.37 | +28% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.23 ± 0.08 | -1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.98 ± 0.56 | +28% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.19 ± 0.33 | +24% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.91 ± 0.14 | +5% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.21 ± 0.44 | +18% |

**V of L3H1@5 (query 10)**: node patch 0.33 ± 0.15.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.29 ± 0.15 | partial | 0.34 / 0.03 / 0.62 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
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
| L2H1 | 0.31 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.72 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

**MLP0@5**: node patch 0.48 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.54 ± 0.18 | carries | 0.00 / 0.00 / 1.00 |
| L0H0 | 0.01 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 21 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@7 (query 10): 0.58 ± 0.10
- V of L3H1@5 (query 10): 0.33 ± 0.15
  - edge from MLP0: 0.29 ± 0.15; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@5: 0.48 ± 0.14
      - edge from emb: 0.54 ± 0.18; a path ends here
- MLP3@10: 0.99 ± 0.00
  - edge from L2H1: 0.31 ± 0.04; it becomes 21 receivers (10 new, 11 already in the exploration), 21 below 0.2
  - edge from L3H1: 0.72 ± 0.04; it becomes 21 receivers (10 new, 11 already in the exploration), 19 below 0.2
    - K of L3H1@7 (query 10): 0.58 ± 0.10 (already in the exploration: an initial receiver)
    - V of L3H1@5 (query 10): 0.33 ± 0.15 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.01. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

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

Unpatched value of the measurement before it is normalized: -16.41 ± 3.16 in the original, +16.51 ± 3.14 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 12 (`<sep>`), 13 (head-final word), 14 (head-final word), 16 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H1@9 (query 16) | 0 | initial | 0.28 ± 0.11 | partial | 0.86 / 0.00 / 0.14 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.02 ± 0.03 |
| 2 | the swapped word (position 7) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.02 |
| 3 | the shared verb (position 9) | 0.00 ± 0.00 | 0.28 ± 0.11 | 0.33 ± 0.09 | 0.00 ± 0.00 | -0.01 ± 0.02 | -0.01 ± 0.02 | 0.33 ± 0.09 |
| 3 | the swapped word (position 7) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.50 ± 0.11 | carries | 0.03 / 0.05 / 0.92 |
| All layers: K and V of all heads at the swapped word | 16 | 0.21 ± 0.06 | partial | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.20 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.69 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 16) | 0.00 ± 0.00 | +0.13 | +0.13 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 16) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 16) | 0.00 ± 0.00 | +1.09 | +0.65 | -0.44 | -0.00 | +0.00 | +0.00 | -0.44 | – | – | – | – | – | – |
| K of L1H1@9 (query 16) | 0.00 ± 0.00 | +0.64 | +0.40 | -0.25 | -0.00 | +0.01 | +0.02 | -0.28 | – | – | – | – | – | – |
| K of L2H0@9 (query 16) | 0.00 ± 0.00 | +4.24 | +1.33 | -2.91 | -0.00 | -0.01 | +0.01 | -0.34 | +0.08 | +0.12 | -2.46 | – | – | – |
| K of L2H1@9 (query 16) | 0.02 ± 0.03 | +15.00 | +7.19 | -7.81 | -0.00 | -0.01 | +0.02 | -2.44 | +0.07 | -3.08 | -1.72 | – | – | – |
| K of L3H0@9 (query 16) | 0.00 ± 0.00 | +4.11 | +1.16 | -2.95 | +0.00 | +0.00 | -0.01 | -1.47 | +0.03 | +0.07 | -1.14 | -0.51 | +0.00 | +0.11 |
| K of L3H1@9 (query 16) | 0.28 ± 0.11 | +34.72 | +18.66 | -16.06 | -0.00 | -0.03 | -0.03 | -4.49 | +0.34 | -4.08 | -4.13 | -0.60 | +0.00 | -2.50 |
| K of L0H0@7 (query 16) | 0.00 ± 0.00 | -0.04 | +0.11 | +0.15 | +0.15 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 16) | 0.00 ± 0.00 | -0.32 | +0.09 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 16) | 0.00 ± 0.00 | +0.70 | +1.50 | +0.80 | +0.01 | +0.01 | +0.00 | +0.79 | – | – | – | – | – | – |
| K of L1H1@7 (query 16) | 0.00 ± 0.00 | -1.24 | -0.46 | +0.78 | +0.03 | -0.02 | +0.03 | +0.75 | – | – | – | – | – | – |
| K of L2H0@7 (query 16) | 0.00 ± 0.00 | +4.12 | +3.84 | -0.28 | +0.02 | -0.01 | +0.01 | +0.85 | +0.16 | +0.03 | -1.30 | – | – | – |
| K of L2H1@7 (query 16) | 0.01 ± 0.02 | +8.57 | +15.46 | +6.90 | +0.04 | +0.09 | +0.05 | +6.78 | -0.06 | -0.31 | -0.08 | – | – | – |
| K of L3H0@7 (query 16) | 0.00 ± 0.00 | +2.02 | +4.50 | +2.48 | +0.01 | +0.01 | -0.01 | +1.83 | +0.24 | +0.00 | -0.38 | -1.06 | -0.00 | +1.92 |
| K of L3H1@7 (query 16) | 0.01 ± 0.02 | +19.14 | +33.29 | +14.15 | +0.13 | +0.12 | -0.02 | +9.26 | -0.29 | -0.18 | -1.12 | -1.77 | -0.00 | +8.46 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@9 (query 16)**: node patch 0.28 ± 0.11; attention score +34.72 in the original, +18.66 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.49 ± 0.43 | +28% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.34 ± 0.06 | -2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.08 ± 0.59 | +25% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.13 ± 0.37 | +26% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.60 ± 0.12 | +4% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.50 ± 0.44 | +16% |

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
| L2H1 | 0.26 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.68 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

The recursion (depth at most 4) reached 28 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@9 (query 16): 0.28 ± 0.11
- MLP3@16: 0.99 ± 0.00
  - edge from L2H1: 0.26 ± 0.04; it becomes 29 receivers (14 new, 15 already in the exploration), 29 below 0.2
  - edge from L3H1: 0.68 ± 0.04; it becomes 29 receivers (14 new, 15 already in the exploration), 28 below 0.2
    - K of L3H1@9 (query 16): 0.28 ± 0.11 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +16.51 ± 3.14 in the original, -16.41 ± 3.16 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 11 (`<sep>`), 12 (head-final word), 13 (head-final word), 14 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@14 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H1@9 (query 14) | 0 | initial | 0.69 ± 0.07 | carries | 0.02 / 0.98 / 0.00 |
| MLP0@7 | 1 | MLP0 → V of L3H1@7 (query 14) | 0.52 ± 0.15 | carries | 0.03 / 0.11 / 0.86 |
| V of L3H1@7 (query 14) | 0 | initial | 0.35 ± 0.15 | partial | 0.34 / 0.08 / 0.58 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.00 ± 0.00 | 0.10 ± 0.02 | 0.10 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.02 |
| 2 | the swapped word (position 7) | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.06 ± 0.05 | 0.06 ± 0.05 | 0.02 ± 0.03 |
| 3 | the shared verb (position 9) | 0.01 ± 0.01 | 0.69 ± 0.07 | 0.69 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.65 ± 0.06 |
| 3 | the swapped word (position 7) | 0.01 ± 0.01 | 0.19 ± 0.11 | 0.28 ± 0.11 | 0.01 ± 0.02 | 0.35 ± 0.15 | 0.38 ± 0.14 | 0.30 ± 0.11 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.79 ± 0.06 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.49 ± 0.13 | partial | 0.03 / 0.05 / 0.92 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.26 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.76 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 14) | 0.00 ± 0.00 | +0.12 | +0.12 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 14) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 14) | 0.00 ± 0.00 | +0.64 | +1.08 | +0.44 | +0.00 | -0.00 | -0.00 | +0.45 | – | – | – | – | – | – |
| K of L1H1@9 (query 14) | 0.00 ± 0.00 | +0.39 | +0.61 | +0.23 | -0.00 | -0.01 | -0.02 | +0.26 | – | – | – | – | – | – |
| K of L2H0@9 (query 14) | 0.00 ± 0.00 | +1.39 | +3.74 | +2.35 | +0.00 | +0.01 | -0.00 | +0.36 | -0.07 | -0.20 | +2.48 | – | – | – |
| K of L2H1@9 (query 14) | 0.10 ± 0.02 | +7.31 | +15.87 | +8.55 | +0.00 | +0.01 | -0.02 | +3.29 | -0.00 | +3.86 | +2.03 | – | – | – |
| K of L3H0@9 (query 14) | 0.01 ± 0.01 | +1.37 | +5.10 | +3.72 | +0.00 | -0.00 | +0.01 | +1.87 | +0.03 | +0.28 | +1.05 | +0.50 | -0.00 | -0.03 |
| K of L3H1@9 (query 14) | 0.69 ± 0.07 | +17.53 | +35.42 | +17.89 | +0.00 | +0.02 | +0.03 | +4.99 | +0.08 | +4.40 | +4.51 | +0.93 | -0.00 | +3.08 |
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | +0.11 | -0.02 | -0.13 | -0.13 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | +0.09 | -0.32 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | +1.50 | +0.71 | -0.79 | -0.01 | -0.00 | +0.00 | -0.77 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | -0.49 | -1.26 | -0.77 | -0.02 | +0.02 | -0.03 | -0.73 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.00 ± 0.00 | +3.41 | +4.01 | +0.60 | -0.02 | +0.01 | -0.01 | -0.44 | -0.30 | -0.07 | +1.48 | – | – | – |
| K of L2H1@7 (query 14) | 0.01 ± 0.03 | +16.36 | +9.21 | -7.15 | -0.02 | -0.09 | -0.06 | -7.26 | -0.38 | +0.32 | -0.10 | – | – | – |
| K of L3H0@7 (query 14) | 0.01 ± 0.01 | +5.72 | +3.00 | -2.71 | -0.00 | -0.00 | +0.01 | -1.88 | -0.26 | +0.04 | +0.22 | +1.05 | +0.00 | -1.96 |
| K of L3H1@7 (query 14) | 0.19 ± 0.11 | +33.59 | +18.43 | -15.16 | -0.08 | -0.11 | +0.03 | -8.88 | +0.11 | +0.24 | +0.25 | +1.14 | +0.01 | -8.11 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@9 (query 14)**: node patch 0.69 ± 0.07; attention score +17.53 in the original, +35.42 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.99 ± 0.41 | +28% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.08 ± 0.07 | +0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.40 ± 0.60 | +25% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.51 ± 0.47 | +25% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.93 ± 0.17 | +5% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.08 ± 0.48 | +17% |

**V of L3H1@7 (query 14)**: node patch 0.35 ± 0.15.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.32 ± 0.15 | partial | 0.30 / 0.05 / 0.66 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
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
| L2H1 | 0.35 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.76 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

**MLP0@7**: node patch 0.52 ± 0.15.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.54 ± 0.17 | carries | 0.02 / 0.05 / 0.94 |
| L0H0 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 29 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@9 (query 14): 0.69 ± 0.07
- V of L3H1@7 (query 14): 0.35 ± 0.15
  - edge from MLP0: 0.32 ± 0.15; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@7: 0.52 ± 0.15
      - edge from emb: 0.54 ± 0.17; a path ends here
- MLP3@14: 0.99 ± 0.00
  - edge from L2H1: 0.35 ± 0.04; it becomes 29 receivers (14 new, 15 already in the exploration), 29 below 0.2
  - edge from L3H1: 0.76 ± 0.04; it becomes 29 receivers (14 new, 15 already in the exploration), 27 below 0.2
    - K of L3H1@9 (query 14): 0.69 ± 0.07 (already in the exploration: an initial receiver)
    - V of L3H1@7 (query 14): 0.35 ± 0.15 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): K of L3H1@7 (query 14) 0.194 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.2e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -16.19 ± 3.17 in the original, +16.25 ± 3.16 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 11 (`<sep>`), 12 (head-final word), 14 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@14 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H1@9 (query 14) | 0 | initial | 0.38 ± 0.09 | partial | 0.50 / 0.02 / 0.48 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.02 ± 0.01 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.01 |
| 2 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.04 ± 0.01 |
| 3 | the shared verb (position 9) | 0.00 ± 0.00 | 0.38 ± 0.09 | 0.39 ± 0.09 | 0.00 ± 0.00 | -0.01 ± 0.01 | -0.01 ± 0.01 | 0.40 ± 0.09 |
| 3 | the swapped word (position 7) | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.09 ± 0.08 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.49 ± 0.10 | partial | 0.02 / 0.06 / 0.92 |
| All layers: K and V of all heads at the swapped word | 16 | 0.23 ± 0.10 | partial | 0.98 / 0.02 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.02 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.09 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | -0.09 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.89 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 14) | 0.00 ± 0.00 | +0.12 | +0.12 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 14) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 14) | 0.00 ± 0.00 | +0.42 | +0.06 | -0.36 | -0.00 | +0.00 | +0.00 | -0.36 | – | – | – | – | – | – |
| K of L1H1@9 (query 14) | 0.00 ± 0.00 | +2.45 | +2.19 | -0.26 | +0.00 | +0.01 | +0.02 | -0.28 | – | – | – | – | – | – |
| K of L2H0@9 (query 14) | 0.00 ± 0.00 | +0.14 | -2.10 | -2.24 | +0.00 | +0.00 | +0.03 | -0.83 | -0.00 | -2.13 | +0.64 | – | – | – |
| K of L2H1@9 (query 14) | 0.01 ± 0.01 | +5.76 | +2.68 | -3.08 | +0.00 | +0.00 | +0.01 | -1.19 | +0.04 | -1.64 | -0.34 | – | – | – |
| K of L3H0@9 (query 14) | 0.00 ± 0.00 | +2.46 | -0.10 | -2.55 | +0.00 | +0.00 | +0.01 | -1.03 | +0.06 | -0.51 | +0.13 | -0.76 | -0.00 | -0.43 |
| K of L3H1@9 (query 14) | 0.38 ± 0.09 | +30.58 | +8.93 | -21.65 | -0.00 | -0.03 | -0.06 | -3.93 | +0.16 | -6.22 | +0.87 | -2.34 | -0.03 | -10.37 |
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | -0.02 | +0.11 | +0.12 | +0.12 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | -0.33 | +0.09 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | -0.01 | +0.73 | +0.74 | +0.01 | +0.01 | +0.00 | +0.72 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | +0.64 | +0.61 | -0.03 | +0.03 | -0.02 | +0.02 | -0.05 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.00 ± 0.00 | -0.84 | +0.60 | +1.45 | +0.01 | -0.02 | +0.04 | +1.72 | -0.18 | -0.12 | -0.14 | – | – | – |
| K of L2H1@7 (query 14) | 0.00 ± 0.01 | +3.33 | +5.44 | +2.11 | +0.01 | +0.06 | +0.01 | +2.59 | -0.58 | -0.11 | -0.08 | – | – | – |
| K of L3H0@7 (query 14) | 0.00 ± 0.00 | +0.83 | +1.76 | +0.93 | +0.00 | +0.01 | +0.01 | +1.11 | -0.09 | -0.15 | +0.12 | -0.77 | -0.00 | +0.84 |
| K of L3H1@7 (query 14) | 0.01 ± 0.03 | +11.40 | +28.76 | +17.35 | +0.08 | +0.14 | -0.07 | +10.58 | -1.33 | -0.54 | +1.33 | -2.89 | -0.01 | +11.02 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@9 (query 14)**: node patch 0.38 ± 0.09; attention score +30.58 in the original, +8.93 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.06 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.93 ± 0.36 | +18% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.16 ± 0.13 | -1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -6.22 ± 0.42 | +29% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.87 ± 0.19 | -4% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.34 ± 0.24 | +11% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.02 | +0% |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 | -10.37 ± 0.65 | +48% |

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
| L2H1 | 0.31 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.09 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.89 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |

The recursion (depth at most 4) reached 28 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@9 (query 14): 0.38 ± 0.09
- MLP3@14: 0.99 ± 0.00
  - edge from L2H1: 0.31 ± 0.05; it becomes 27 receivers (14 new, 13 already in the exploration), 27 below 0.2
  - edge from L3H1: 0.89 ± 0.02; it becomes 27 receivers (14 new, 13 already in the exploration), 26 below 0.2
    - K of L3H1@9 (query 14): 0.38 ± 0.09 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.5e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +16.25 ± 3.16 in the original, -16.19 ± 3.17 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 10 (`<sep>`), 11 (head-final word), 12 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@7 | 1 | MLP0 → V of L3H1@7 (query 12) | 0.97 ± 0.07 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H1@9 (query 12) | 0 | initial | 0.80 ± 0.11 | carries | 0.03 / 0.97 / 0.00 |
| V of L3H1@7 (query 12) | 0 | initial | 0.47 ± 0.16 | partial | 0.00 / 0.05 / 0.95 |
| K of L3H1@7 (query 12) | 0 | initial | 0.38 ± 0.10 | partial | 0.45 / 0.00 / 0.55 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | -0.01 ± 0.01 | -0.01 ± 0.01 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.00 ± 0.00 | 0.06 ± 0.01 | 0.06 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.02 |
| 2 | the swapped word (position 7) | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.04 ± 0.04 | 0.04 ± 0.04 | 0.03 ± 0.02 |
| 3 | the shared verb (position 9) | 0.00 ± 0.00 | 0.80 ± 0.11 | 0.80 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.78 ± 0.10 |
| 3 | the swapped word (position 7) | 0.00 ± 0.00 | 0.38 ± 0.10 | 0.38 ± 0.10 | 0.00 ± 0.00 | 0.47 ± 0.16 | 0.47 ± 0.16 | 0.40 ± 0.09 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.87 ± 0.08 | carries | 0.02 / 0.98 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.51 ± 0.11 | carries | 0.06 / 0.03 / 0.91 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.01 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.12 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | -0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.90 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 12) | 0.00 ± 0.00 | +0.16 | +0.16 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 12) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 12) | 0.00 ± 0.00 | +0.05 | +0.41 | +0.36 | -0.00 | -0.00 | -0.00 | +0.36 | – | – | – | – | – | – |
| K of L1H1@9 (query 12) | 0.00 ± 0.00 | +2.06 | +2.38 | +0.33 | -0.00 | -0.01 | -0.01 | +0.35 | – | – | – | – | – | – |
| K of L2H0@9 (query 12) | 0.00 ± 0.00 | -2.08 | -0.16 | +1.93 | +0.00 | -0.00 | -0.04 | +0.47 | +0.01 | +1.93 | -0.51 | – | – | – |
| K of L2H1@9 (query 12) | 0.06 ± 0.01 | +2.82 | +6.02 | +3.20 | +0.00 | -0.00 | -0.01 | +1.12 | -0.05 | +1.70 | +0.40 | – | – | – |
| K of L3H0@9 (query 12) | 0.00 ± 0.00 | -1.10 | +2.36 | +3.46 | -0.00 | -0.00 | -0.01 | +1.28 | -0.05 | +0.78 | -0.22 | +0.90 | +0.00 | +0.74 |
| K of L3H1@9 (query 12) | 0.80 ± 0.11 | +10.10 | +31.56 | +21.46 | +0.00 | +0.02 | +0.05 | +3.07 | -0.08 | +6.28 | -0.86 | +2.72 | +0.03 | +9.65 |
| K of L0H0@7 (query 12) | 0.00 ± 0.00 | +0.15 | -0.04 | -0.19 | -0.19 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 12) | 0.00 ± 0.00 | +0.09 | -0.32 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 12) | 0.00 ± 0.00 | +0.73 | -0.00 | -0.73 | -0.01 | -0.00 | +0.00 | -0.71 | – | – | – | – | – | – |
| K of L1H1@7 (query 12) | 0.00 ± 0.00 | +0.53 | +0.63 | +0.10 | -0.02 | +0.03 | -0.02 | +0.13 | – | – | – | – | – | – |
| K of L2H0@7 (query 12) | 0.00 ± 0.00 | +0.49 | -0.56 | -1.05 | -0.01 | +0.03 | -0.05 | -1.57 | +0.11 | +0.10 | +0.22 | – | – | – |
| K of L2H1@7 (query 12) | 0.01 ± 0.01 | +5.70 | +3.63 | -2.07 | +0.00 | -0.06 | -0.01 | -2.72 | +0.51 | +0.11 | -0.13 | – | – | – |
| K of L3H0@7 (query 12) | 0.00 ± 0.00 | +1.35 | +0.19 | -1.17 | -0.00 | -0.01 | -0.01 | -1.16 | +0.13 | +0.12 | -0.14 | +0.80 | +0.00 | -0.87 |
| K of L3H1@7 (query 12) | 0.38 ± 0.10 | +29.66 | +12.23 | -17.43 | -0.01 | -0.11 | +0.07 | -9.09 | +1.01 | +0.55 | -2.71 | +2.48 | +0.01 | -8.78 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@7 (query 12)**: node patch 0.38 ± 0.10; attention score +29.66 in the original, +12.23 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.05 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.11 ± 0.02 | +1% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.07 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -9.09 ± 1.33 | +52% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.01 ± 0.18 | -6% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.55 ± 0.29 | -3% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.71 ± 0.44 | +16% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.48 ± 0.30 | -14% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.01 | -0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -8.78 ± 0.67 | +50% |

**K of L3H1@9 (query 12)**: node patch 0.80 ± 0.11; attention score +10.10 in the original, +31.56 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.07 ± 0.34 | +14% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.08 ± 0.16 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.28 ± 0.43 | +29% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.86 ± 0.19 | -4% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.72 ± 0.25 | +13% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.02 | +0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +9.65 ± 0.67 | +45% |

**V of L3H1@7 (query 12)**: node patch 0.47 ± 0.16.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.44 ± 0.17 | partial | 0.00 / 0.02 / 0.98 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.03 ± 0.03 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.31 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.90 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |

**MLP0@7**: node patch 0.97 ± 0.07.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.56 ± 0.18 | carries | 0.00 / 0.05 / 0.95 |
| L0H0 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 29 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@7 (query 12): 0.38 ± 0.10
- K of L3H1@9 (query 12): 0.80 ± 0.11
- V of L3H1@7 (query 12): 0.47 ± 0.16
  - edge from MLP0: 0.44 ± 0.17; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@7: 0.97 ± 0.07
      - edge from emb: 0.56 ± 0.18; a path ends here
- MLP3@12: 0.99 ± 0.00
  - edge from L2H1: 0.31 ± 0.05; it becomes 27 receivers (14 new, 13 already in the exploration), 27 below 0.2
  - edge from L3H1: 0.90 ± 0.02; it becomes 27 receivers (14 new, 13 already in the exploration), 24 below 0.2
    - K of L3H1@7 (query 12): 0.38 ± 0.10 (already in the exploration: an initial receiver)
    - K of L3H1@9 (query 12): 0.80 ± 0.11 (already in the exploration: an initial receiver)
    - V of L3H1@7 (query 12): 0.47 ± 0.16 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -16.43 ± 3.14 in the original, +16.17 ± 3.20 in the counterfactual. Source positions: 10 (swapped word), 11, 12 (shared verb), 14 (`<sep>`), 15 (head-final word), 16 (head-final word), 17 (head-final word), 18 (head-final word), 20 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@20 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H1@12 (query 20) | 0 | initial | 0.36 ± 0.11 | partial | 0.48 / 0.02 / 0.50 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 2 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 |
| 3 | the shared verb (position 12) | 0.00 ± 0.00 | 0.36 ± 0.11 | 0.37 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.37 ± 0.11 |
| 3 | the swapped word (position 10) | 0.00 ± 0.00 | 0.02 ± 0.05 | 0.02 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.11 ± 0.10 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.39 ± 0.14 | partial | 0.23 / 0.00 / 0.77 |
| All layers: K and V of all heads at the swapped word | 16 | 0.19 ± 0.14 | none | 0.94 / 0.06 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 64 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.10 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.04 | none | 0.98 / 0.00 / 0.02 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | -0.10 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.89 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 12) and to the swapped word (position 10), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@12 (query 20) | 0.00 ± 0.00 | +0.16 | +0.16 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@12 (query 20) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@12 (query 20) | 0.00 ± 0.00 | +0.56 | +0.17 | -0.39 | +0.00 | +0.00 | +0.00 | -0.39 | – | – | – | – | – | – |
| K of L1H1@12 (query 20) | 0.00 ± 0.00 | +2.56 | +2.51 | -0.05 | -0.00 | +0.01 | +0.02 | -0.07 | – | – | – | – | – | – |
| K of L2H0@12 (query 20) | 0.00 ± 0.00 | -0.36 | -1.54 | -1.18 | +0.00 | +0.00 | +0.03 | -0.06 | -0.02 | -1.30 | +0.13 | – | – | – |
| K of L2H1@12 (query 20) | 0.00 ± 0.01 | +8.39 | +4.49 | -3.90 | +0.00 | -0.00 | +0.01 | -1.42 | -0.07 | -2.05 | -0.35 | – | – | – |
| K of L3H0@12 (query 20) | 0.00 ± 0.00 | +2.77 | +0.88 | -1.89 | +0.00 | +0.00 | +0.01 | -0.81 | +0.02 | -0.48 | +0.06 | -0.43 | -0.00 | -0.18 |
| K of L3H1@12 (query 20) | 0.36 ± 0.11 | +38.60 | +15.68 | -22.91 | -0.00 | -0.02 | -0.05 | -4.38 | +0.09 | -6.69 | +1.22 | -2.01 | -0.05 | -11.01 |
| K of L0H0@10 (query 20) | 0.00 ± 0.00 | -0.04 | +0.17 | +0.21 | +0.21 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 20) | 0.00 ± 0.00 | -0.32 | +0.11 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 20) | 0.00 ± 0.00 | -0.05 | +0.79 | +0.84 | +0.01 | +0.01 | +0.00 | +0.83 | – | – | – | – | – | – |
| K of L1H1@10 (query 20) | 0.00 ± 0.00 | +0.34 | +0.52 | +0.17 | +0.03 | -0.01 | +0.03 | +0.14 | – | – | – | – | – | – |
| K of L2H0@10 (query 20) | 0.00 ± 0.00 | -1.56 | +0.04 | +1.60 | +0.01 | -0.02 | +0.04 | +1.84 | -0.10 | -0.15 | -0.15 | – | – | – |
| K of L2H1@10 (query 20) | 0.00 ± 0.01 | +2.53 | +8.01 | +5.48 | +0.03 | +0.06 | +0.01 | +5.64 | -0.70 | -0.30 | +0.33 | – | – | – |
| K of L3H0@10 (query 20) | 0.00 ± 0.00 | +1.36 | +2.30 | +0.93 | +0.01 | +0.01 | +0.01 | +1.42 | -0.05 | -0.22 | -0.08 | -0.56 | -0.00 | +0.53 |
| K of L3H1@10 (query 20) | 0.02 ± 0.05 | +15.21 | +36.83 | +21.63 | +0.09 | +0.13 | -0.06 | +13.31 | -1.42 | -1.18 | +1.25 | -3.19 | -0.02 | +13.97 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@12 (query 20)**: node patch 0.36 ± 0.11; attention score +38.60 in the original, +15.68 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.05 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.38 ± 0.44 | +19% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.09 ± 0.14 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -6.69 ± 0.38 | +29% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.22 ± 0.18 | -5% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.01 ± 0.25 | +9% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.05 ± 0.03 | +0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -11.01 ± 0.65 | +48% |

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
| L2H1 | 0.40 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.10 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.89 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |

The recursion (depth at most 4) reached 40 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@12 (query 20): 0.36 ± 0.11
- MLP3@20: 0.99 ± 0.00
  - edge from L2H1: 0.40 ± 0.05; it becomes 39 receivers (20 new, 19 already in the exploration), 39 below 0.2
  - edge from L3H1: 0.89 ± 0.02; it becomes 39 receivers (20 new, 19 already in the exploration), 38 below 0.2
    - K of L3H1@12 (query 20): 0.36 ± 0.11 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +16.17 ± 3.20 in the original, -16.43 ± 3.14 in the counterfactual. Source positions: 10 (swapped word), 11, 12 (shared verb), 13 (`<sep>`), 14 (head-final word), 15 (head-final word), 16 (head-final word), 17 (head-final word), 18 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@10 | 1 | MLP0 → V of L3H1@10 (query 18) | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| MLP3@18 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H1@12 (query 18) | 0 | initial | 0.81 ± 0.12 | carries | 0.05 / 0.95 / 0.00 |
| V of L3H1@10 (query 18) | 0 | initial | 0.47 ± 0.16 | partial | 0.05 / 0.09 / 0.86 |
| K of L3H1@10 (query 18) | 0 | initial | 0.40 ± 0.13 | partial | 0.42 / 0.08 / 0.50 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 12) | 0.00 ± 0.00 | 0.06 ± 0.01 | 0.06 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.06 ± 0.01 |
| 2 | the swapped word (position 10) | 0.00 ± 0.00 | 0.04 ± 0.01 | 0.04 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.02 ± 0.02 | 0.04 ± 0.01 |
| 3 | the shared verb (position 12) | 0.00 ± 0.00 | 0.81 ± 0.12 | 0.81 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.79 ± 0.12 |
| 3 | the swapped word (position 10) | 0.00 ± 0.00 | 0.40 ± 0.13 | 0.40 ± 0.13 | 0.00 ± 0.00 | 0.47 ± 0.16 | 0.48 ± 0.16 | 0.44 ± 0.13 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.87 ± 0.10 | carries | 0.02 / 0.98 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.71 ± 0.18 | carries | 0.03 / 0.50 / 0.47 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 64 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.10 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.11 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | -0.10 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.92 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 12) and to the swapped word (position 10), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@12 (query 18) | 0.00 ± 0.00 | +0.12 | +0.12 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@12 (query 18) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@12 (query 18) | 0.00 ± 0.00 | +0.11 | +0.49 | +0.38 | -0.00 | -0.00 | -0.00 | +0.38 | – | – | – | – | – | – |
| K of L1H1@12 (query 18) | 0.00 ± 0.00 | +2.45 | +2.51 | +0.05 | -0.00 | -0.01 | -0.01 | +0.08 | – | – | – | – | – | – |
| K of L2H0@12 (query 18) | 0.00 ± 0.00 | -1.55 | -0.59 | +0.97 | +0.00 | -0.00 | -0.03 | -0.01 | +0.03 | +1.34 | -0.40 | – | – | – |
| K of L2H1@12 (query 18) | 0.06 ± 0.01 | +4.00 | +7.64 | +3.64 | +0.00 | -0.00 | -0.01 | +1.48 | +0.04 | +1.91 | +0.25 | – | – | – |
| K of L3H0@12 (query 18) | 0.00 ± 0.00 | -0.29 | +2.45 | +2.74 | +0.00 | -0.00 | -0.01 | +0.97 | -0.01 | +0.63 | -0.07 | +0.52 | +0.00 | +0.70 |
| K of L3H1@12 (query 18) | 0.81 ± 0.12 | +14.88 | +37.76 | +22.88 | +0.00 | +0.02 | +0.05 | +3.61 | +0.09 | +6.68 | -1.03 | +2.61 | +0.05 | +10.44 |
| K of L0H0@10 (query 18) | 0.00 ± 0.00 | +0.14 | -0.01 | -0.15 | -0.15 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 18) | 0.00 ± 0.00 | +0.11 | -0.33 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 18) | 0.00 ± 0.00 | +0.75 | -0.07 | -0.82 | -0.01 | -0.00 | -0.00 | -0.80 | – | – | – | – | – | – |
| K of L1H1@10 (query 18) | 0.00 ± 0.00 | +0.46 | +0.29 | -0.16 | -0.03 | +0.02 | -0.03 | -0.12 | – | – | – | – | – | – |
| K of L2H0@10 (query 18) | 0.00 ± 0.00 | -0.30 | -1.78 | -1.48 | -0.01 | +0.02 | -0.04 | -2.04 | +0.07 | +0.13 | +0.26 | – | – | – |
| K of L2H1@10 (query 18) | 0.04 ± 0.01 | +7.07 | +2.44 | -4.63 | -0.02 | -0.05 | -0.01 | -5.06 | +0.57 | +0.16 | -0.59 | – | – | – |
| K of L3H0@10 (query 18) | 0.00 ± 0.00 | +1.93 | +0.73 | -1.20 | -0.01 | -0.01 | -0.01 | -1.40 | +0.07 | +0.18 | +0.18 | +0.56 | +0.00 | -0.72 |
| K of L3H1@10 (query 18) | 0.40 ± 0.13 | +35.82 | +14.48 | -21.34 | -0.02 | -0.10 | +0.06 | -10.96 | +1.02 | +1.01 | -2.65 | +2.56 | +0.02 | -11.36 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@10 (query 18)**: node patch 0.40 ± 0.13; attention score +35.82 in the original, +14.48 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.05 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.10 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.06 ± 0.01 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -10.96 ± 1.59 | +51% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.02 ± 0.16 | -5% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.01 ± 0.30 | -5% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.65 ± 0.45 | +12% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.56 ± 0.32 | -12% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | -0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -11.36 ± 0.59 | +53% |

**K of L3H1@12 (query 18)**: node patch 0.81 ± 0.12; attention score +14.88 in the original, +37.76 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.61 ± 0.42 | +16% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.09 ± 0.18 | +0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.68 ± 0.37 | +29% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.03 ± 0.18 | -4% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.61 ± 0.31 | +11% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.04 | +0% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.44 ± 0.64 | +46% |

**V of L3H1@10 (query 18)**: node patch 0.47 ± 0.16.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.44 ± 0.18 | partial | 0.06 / 0.02 / 0.92 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.04 ± 0.03 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.43 ± 0.04 | partial | 0.89 / 0.11 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.09 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.91 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |

**MLP0@10**: node patch 1.00 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.62 ± 0.22 | carries | 0.00 / 0.19 / 0.81 |
| L0H0 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 41 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@10 (query 18): 0.40 ± 0.13
- K of L3H1@12 (query 18): 0.81 ± 0.12
- V of L3H1@10 (query 18): 0.47 ± 0.16
  - edge from MLP0: 0.44 ± 0.18; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@10: 1.00 ± 0.01
      - edge from emb: 0.62 ± 0.22; a path ends here
- MLP3@18: 0.99 ± 0.00
  - edge from L2H1: 0.43 ± 0.04; it becomes 39 receivers (20 new, 19 already in the exploration), 39 below 0.2
  - edge from L3H1: 0.91 ± 0.02; it becomes 39 receivers (20 new, 19 already in the exploration), 36 below 0.2
    - K of L3H1@10 (query 18): 0.40 ± 0.13 (already in the exploration: an initial receiver)
    - K of L3H1@12 (query 18): 0.81 ± 0.12 (already in the exploration: an initial receiver)
    - V of L3H1@10 (query 18): 0.47 ± 0.16 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -16.18 ± 3.12 in the original, +16.43 ± 3.20 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 13 (`<sep>`), 15 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H1@3 (query 15) | 0 | initial | 0.26 ± 0.11 | partial | 0.61 / 0.00 / 0.39 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.00 ± 0.00 | 0.03 ± 0.05 | 0.03 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.03 ± 0.05 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.02 ± 0.04 | 0.02 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.04 |
| 3 | the shared verb (position 5) | 0.00 ± 0.00 | 0.09 ± 0.05 | 0.09 ± 0.05 | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.09 ± 0.05 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.26 ± 0.11 | 0.26 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.57 ± 0.07 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.49 ± 0.13 | partial | 0.03 / 0.03 / 0.94 |
| All layers: K and V of all heads at the swapped word | 16 | 0.82 ± 0.07 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.28 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.63 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 15) | 0.00 ± 0.00 | +0.14 | +0.14 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 15) | 0.00 ± 0.00 | +0.12 | +0.12 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 15) | 0.00 ± 0.00 | +0.87 | +0.49 | -0.39 | -0.00 | +0.00 | +0.00 | -0.38 | – | – | – | – | – | – |
| K of L1H1@5 (query 15) | 0.00 ± 0.00 | +0.55 | +1.29 | +0.73 | +0.00 | +0.01 | +0.04 | +0.69 | – | – | – | – | – | – |
| K of L2H0@5 (query 15) | 0.00 ± 0.00 | +0.72 | +2.70 | +1.98 | -0.00 | -0.02 | +0.02 | +2.83 | -0.84 | -2.92 | +2.68 | – | – | – |
| K of L2H1@5 (query 15) | 0.03 ± 0.05 | +7.29 | -0.75 | -8.04 | +0.00 | -0.02 | +0.01 | -2.74 | +0.23 | -5.06 | -1.41 | – | – | – |
| K of L3H0@5 (query 15) | 0.00 ± 0.00 | +0.93 | -1.70 | -2.63 | -0.00 | -0.00 | -0.00 | -1.38 | -0.39 | -0.96 | -0.76 | -0.63 | -0.23 | +1.98 |
| K of L3H1@5 (query 15) | 0.09 ± 0.05 | +20.77 | +6.48 | -14.28 | -0.00 | -0.03 | -0.01 | -3.76 | -1.19 | -8.38 | +0.20 | -1.68 | +0.42 | +0.96 |
| K of L0H0@3 (query 15) | 0.00 ± 0.00 | -0.02 | +0.15 | +0.17 | +0.17 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 15) | 0.00 ± 0.00 | -0.32 | +0.09 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 15) | 0.00 ± 0.00 | +0.34 | +1.16 | +0.82 | +0.01 | +0.01 | -0.00 | +0.80 | – | – | – | – | – | – |
| K of L1H1@3 (query 15) | 0.00 ± 0.00 | -2.73 | -1.13 | +1.60 | +0.03 | -0.02 | +0.06 | +1.53 | – | – | – | – | – | – |
| K of L2H0@3 (query 15) | 0.00 ± 0.00 | +4.93 | +3.57 | -1.36 | +0.02 | -0.01 | +0.02 | +1.79 | +0.46 | +0.23 | -3.65 | – | – | – |
| K of L2H1@3 (query 15) | 0.02 ± 0.04 | +2.83 | +7.76 | +4.93 | +0.03 | +0.07 | +0.07 | +4.16 | -0.12 | +0.45 | -0.03 | – | – | – |
| K of L3H0@3 (query 15) | 0.00 ± 0.00 | +2.84 | +3.41 | +0.57 | +0.02 | +0.00 | -0.01 | +0.13 | +0.16 | +0.05 | -0.18 | -0.87 | -0.00 | +1.64 |
| K of L3H1@3 (query 15) | 0.26 ± 0.11 | +9.86 | +23.49 | +13.63 | +0.10 | +0.13 | +0.02 | +5.18 | +1.43 | +1.73 | -2.19 | -1.01 | -0.01 | +9.00 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@3 (query 15)**: node patch 0.26 ± 0.11; attention score +9.86 in the original, +23.49 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.10 ± 0.04 | +1% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.13 ± 0.02 | +1% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.18 ± 0.71 | +38% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.43 ± 0.19 | +10% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.73 ± 0.28 | +13% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.19 ± 0.24 | -16% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.01 ± 0.17 | -7% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | -0% |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 | +9.00 ± 0.60 | +66% |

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
| L2H1 | 0.30 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.63 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@3 (query 15): 0.26 ± 0.11
- MLP3@15: 0.99 ± 0.00
  - edge from L2H1: 0.30 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2
  - edge from L3H1: 0.63 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 16 below 0.2
    - K of L3H1@3 (query 15): 0.26 ± 0.11 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.7e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_bare_verb_into_adj_offset0_m2](paths_C1-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C1-trained_bare_verb_into_adj_offset0_m2_edges](paths_C1-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: +9.85 ± 0.07 in the original, -8.72 ± 0.03 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@5 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@5 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP2@5 | 0 | initial | 0.56 ± 0.12 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.11 ± 0.03 | 0.37 ± 0.28 | 1.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.04 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 1.02 ± 0.01 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.01 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.68 ± 0.34 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.12 ± 0.02 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.07 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.04 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.11 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.18 ± 0.02 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | -0.09 | +0.42 | +0.51 | +0.51 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | -0.32 | +0.11 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | 0.00 ± 0.00 | -0.46 | +0.42 | +0.88 | +0.01 | -0.00 | +0.01 | +0.87 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | -4.58 | +1.00 | +5.58 | +0.03 | -0.01 | +0.15 | +5.40 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | +6.14 | +5.61 | -0.53 | +0.00 | -0.03 | +0.03 | -1.60 | -0.55 | -1.38 | +2.75 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | -1.98 | -4.91 | -2.92 | +0.05 | +0.02 | -0.04 | -1.03 | +0.20 | -0.14 | -1.73 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | +9.14 | +4.84 | -4.31 | +0.08 | +0.02 | +0.04 | -3.53 | -0.89 | +0.96 | +2.26 | -0.42 | -0.02 | -2.50 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | -1.00 | -2.81 | -1.81 | -0.11 | -0.18 | -0.25 | +3.38 | -2.47 | -3.57 | +2.00 | -2.56 | -0.01 | +2.86 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@5**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.01 ± 0.01 | none | – |
| L0H1 | 0.66 ± 0.34 | carries | – |

**MLP2@5**: node patch 0.56 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.04 ± 0.01 | none | – |
| L2H1 | 0.04 ± 0.00 | none | – |

**MLP3@5**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.02 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.46 ± 0.03 | partial | – |
| L3H0 | 0.10 ± 0.01 | none | – |
| L3H1 | 0.18 ± 0.02 | none | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@5: 1.00 ± 0.00
  - edge from L0H1: 0.66 ± 0.34; it becomes 13 receivers (6 new, 7 already in the exploration), 13 below 0.2
- MLP2@5: 0.56 ± 0.12
- MLP3@5: 1.00 ± 0.00
  - edge from MLP2: 0.46 ± 0.03; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@5: 0.56 ± 0.12 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +16.43 ± 3.20 in the original, -16.18 ± 3.12 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 12 (`<sep>`), 13 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@13 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@3 | 1 | MLP0 → V of L3H1@3 (query 13) | 0.51 ± 0.16 | carries | 0.03 / 0.02 / 0.95 |
| V of L3H1@3 (query 13) | 0 | initial | 0.36 ± 0.12 | partial | 0.25 / 0.03 / 0.72 |
| K of L3H1@3 (query 13) | 0 | initial | 0.22 ± 0.11 | partial | 0.89 / 0.00 / 0.11 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.00 ± 0.00 | 0.08 ± 0.03 | 0.08 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.03 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.09 ± 0.08 | 0.09 ± 0.08 | 0.05 ± 0.05 |
| 3 | the shared verb (position 5) | 0.00 ± 0.00 | 0.07 ± 0.06 | 0.07 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.09 ± 0.08 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.22 ± 0.11 | 0.23 ± 0.11 | 0.00 ± 0.00 | 0.36 ± 0.12 | 0.38 ± 0.12 | 0.26 ± 0.11 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.22 ± 0.14 | partial | 0.94 / 0.06 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.51 ± 0.14 | carries | 0.03 / 0.00 / 0.97 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.34 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.72 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 13) | 0.00 ± 0.00 | +0.14 | +0.14 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 13) | 0.00 ± 0.00 | +0.12 | +0.12 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 13) | 0.00 ± 0.00 | +0.51 | +0.90 | +0.39 | -0.00 | -0.00 | +0.00 | +0.40 | – | – | – | – | – | – |
| K of L1H1@5 (query 13) | 0.00 ± 0.00 | +1.31 | +0.61 | -0.71 | -0.00 | -0.01 | -0.03 | -0.65 | – | – | – | – | – | – |
| K of L2H0@5 (query 13) | 0.00 ± 0.00 | +2.27 | +0.45 | -1.82 | +0.00 | +0.01 | -0.02 | -2.59 | +0.55 | +2.42 | -2.45 | – | – | – |
| K of L2H1@5 (query 13) | 0.08 ± 0.03 | -0.88 | +7.08 | +7.96 | +0.00 | +0.01 | -0.02 | +1.90 | -0.13 | +4.43 | +0.85 | – | – | – |
| K of L3H0@5 (query 13) | 0.00 ± 0.00 | -2.02 | +2.01 | +4.02 | -0.00 | +0.00 | +0.00 | +1.97 | +0.23 | +1.26 | +0.45 | +0.46 | +0.00 | -0.41 |
| K of L3H1@5 (query 13) | 0.07 ± 0.06 | +6.22 | +20.82 | +14.60 | +0.00 | +0.02 | -0.02 | +3.28 | +0.92 | +8.60 | -0.58 | +1.59 | -0.98 | +1.64 |
| K of L0H0@3 (query 13) | 0.00 ± 0.00 | +0.15 | -0.04 | -0.19 | -0.19 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 13) | 0.00 ± 0.00 | +0.09 | -0.33 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 13) | 0.00 ± 0.00 | +1.16 | +0.28 | -0.88 | -0.01 | -0.01 | +0.00 | -0.86 | – | – | – | – | – | – |
| K of L1H1@3 (query 13) | 0.00 ± 0.00 | -1.06 | -2.74 | -1.68 | -0.03 | +0.03 | -0.07 | -1.61 | – | – | – | – | – | – |
| K of L2H0@3 (query 13) | 0.00 ± 0.00 | +3.44 | +4.96 | +1.52 | -0.01 | +0.02 | -0.02 | -1.44 | -0.49 | -0.27 | +3.97 | – | – | – |
| K of L2H1@3 (query 13) | 0.03 ± 0.04 | +7.87 | +3.37 | -4.50 | -0.01 | -0.08 | -0.05 | -4.51 | -0.20 | -0.42 | +0.53 | – | – | – |
| K of L3H0@3 (query 13) | 0.00 ± 0.00 | +3.63 | +3.05 | -0.59 | -0.01 | -0.01 | +0.02 | +0.14 | -0.13 | -0.08 | +0.30 | +0.73 | -0.00 | -1.36 |
| K of L3H1@3 (query 13) | 0.22 ± 0.11 | +22.51 | +9.20 | -13.31 | -0.07 | -0.12 | -0.01 | -5.02 | -1.76 | -2.04 | +2.69 | +0.70 | +0.00 | -7.55 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@3 (query 13)**: node patch 0.22 ± 0.11; attention score +22.51 in the original, +9.20 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.07 ± 0.04 | +1% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.12 ± 0.02 | +1% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.01 | +0% |
| MLP0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 | -5.02 ± 0.90 | +38% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.76 ± 0.21 | +13% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.04 ± 0.36 | +15% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.69 ± 0.24 | -20% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.70 ± 0.16 | -5% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| MLP2 | 0.03 ± 0.03 | none | 1.00 / 0.00 / 0.00 | -7.55 ± 0.43 | +57% |

**V of L3H1@3 (query 13)**: node patch 0.36 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.30 ± 0.16 | partial | 0.44 / 0.06 / 0.50 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.05 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.40 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.72 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

**MLP0@3**: node patch 0.51 ± 0.16.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.53 ± 0.19 | carries | 0.00 / 0.00 / 1.00 |
| L0H0 | 0.02 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 13 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@3 (query 13): 0.22 ± 0.11
- V of L3H1@3 (query 13): 0.36 ± 0.12
  - edge from MLP0: 0.30 ± 0.16; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@3: 0.51 ± 0.16
      - edge from emb: 0.53 ± 0.19; a path ends here
- MLP3@13: 0.99 ± 0.00
  - edge from L2H1: 0.40 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2
  - edge from L3H1: 0.72 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 15 below 0.2
    - K of L3H1@3 (query 13): 0.22 ± 0.11 (already in the exploration: an initial receiver)
    - V of L3H1@3 (query 13): 0.36 ± 0.12 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.4e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_bare_adj_into_verb_offset0_m2](paths_C1-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C1-trained_bare_adj_into_verb_offset0_m2_edges](paths_C1-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: -8.72 ± 0.03 in the original, +9.85 ± 0.07 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@5 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@5 | 0 | initial | 0.92 ± 0.02 | carries | – |
| V of L0H1@3 (query 5) | 0 | initial | 0.60 ± 0.23 | carries | – |
| MLP2@5 | 0 | initial | 0.48 ± 0.11 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.60 ± 0.23 | 0.92 ± 0.02 | 0.92 ± 0.02 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.96 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.29 ± 0.03 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.69 ± 0.20 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.02 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.06 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.13 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | +0.42 | -0.09 | -0.51 | -0.51 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | +0.11 | -0.32 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | 0.00 ± 0.00 | +0.51 | -0.76 | -1.27 | -0.01 | -0.00 | -0.01 | -1.25 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | +0.29 | -4.39 | -4.68 | -0.01 | +0.03 | -0.19 | -4.52 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | +2.18 | -3.12 | -5.29 | -0.04 | +0.05 | +0.01 | -0.41 | -0.50 | +0.25 | -5.24 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | -2.29 | -5.61 | -3.32 | -0.04 | -0.05 | -0.11 | -5.83 | -1.54 | +1.44 | +3.21 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | +1.88 | -9.95 | -11.84 | +0.06 | +0.11 | +0.03 | -6.52 | -0.83 | +3.01 | -2.03 | -2.20 | -0.02 | -3.92 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | -10.28 | -21.13 | -10.85 | +0.01 | +0.05 | -0.11 | -10.19 | +0.96 | +0.57 | -1.25 | -3.69 | -0.02 | +1.66 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@3 (query 5)**: node patch 0.60 ± 0.23.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.60 ± 0.23 | carries | – |

**MLP0@5**: node patch 0.92 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.67 ± 0.21 | carries | – |

**MLP2@5**: node patch 0.48 ± 0.11.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | -0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@5**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | -0.01 ± 0.00 | none | – |
| MLP2 | 0.27 ± 0.01 | partial | – |
| L3H0 | 0.06 ± 0.01 | none | – |
| L3H1 | 0.13 ± 0.01 | none | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@3 (query 5): 0.60 ± 0.23
  - edge from emb: 0.60 ± 0.23; a path ends here
- MLP0@5: 0.92 ± 0.02
  - edge from L0H1: 0.67 ± 0.21; it becomes 13 receivers (6 new, 7 already in the exploration), 12 below 0.2
    - V of L0H1@3 (query 5): 0.60 ± 0.23 (already in the exploration: an initial receiver)
- MLP2@5: 0.48 ± 0.11
- MLP3@5: 0.98 ± 0.00
  - edge from MLP2: 0.27 ± 0.01; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@5: 0.48 ± 0.11 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.2e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -16.44 ± 3.19 in the original, +16.41 ± 3.26 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 16 (`<sep>`), 17 (head-final word), 19 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@19 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.00 ± 0.00 | 0.04 ± 0.05 | 0.04 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.04 ± 0.05 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.02 ± 0.04 | 0.02 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.15 ± 0.04 |
| 3 | the shared verb (position 6) | 0.00 ± 0.00 | 0.08 ± 0.05 | 0.09 ± 0.05 | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.09 ± 0.05 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.20 ± 0.11 | 0.20 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.54 ± 0.09 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.50 ± 0.13 | partial | 0.02 / 0.05 / 0.94 |
| All layers: K and V of all heads at the swapped word | 16 | 0.81 ± 0.07 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.02 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.30 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.65 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 19) | 0.00 ± 0.00 | +0.14 | +0.14 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 19) | 0.00 ± 0.00 | +0.13 | +0.13 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 19) | 0.00 ± 0.00 | +0.93 | +0.50 | -0.43 | +0.00 | +0.00 | +0.00 | -0.43 | – | – | – | – | – | – |
| K of L1H1@6 (query 19) | 0.00 ± 0.00 | +0.43 | +1.61 | +1.18 | +0.00 | +0.01 | +0.04 | +1.13 | – | – | – | – | – | – |
| K of L2H0@6 (query 19) | 0.00 ± 0.00 | +1.43 | +3.11 | +1.68 | -0.00 | -0.02 | +0.02 | +2.72 | -0.67 | -3.40 | +2.74 | – | – | – |
| K of L2H1@6 (query 19) | 0.04 ± 0.05 | +8.21 | -0.35 | -8.55 | +0.00 | -0.02 | +0.02 | -2.99 | +0.11 | -5.49 | -1.27 | – | – | – |
| K of L3H0@6 (query 19) | 0.00 ± 0.00 | +1.81 | -0.95 | -2.76 | -0.00 | -0.00 | -0.01 | -0.93 | -0.72 | -0.42 | -1.08 | -0.45 | -0.42 | +1.44 |
| K of L3H1@6 (query 19) | 0.08 ± 0.05 | +22.92 | +8.25 | -14.67 | -0.00 | -0.03 | -0.00 | -3.68 | -1.16 | -8.90 | +0.41 | -1.92 | +0.24 | +0.82 |
| K of L0H0@4 (query 19) | 0.00 ± 0.00 | -0.04 | +0.13 | +0.17 | +0.17 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 19) | 0.00 ± 0.00 | -0.30 | +0.12 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 19) | 0.00 ± 0.00 | +0.21 | +1.19 | +0.97 | +0.01 | +0.01 | +0.00 | +0.96 | – | – | – | – | – | – |
| K of L1H1@4 (query 19) | 0.00 ± 0.00 | -3.33 | -1.26 | +2.07 | +0.03 | -0.02 | +0.06 | +1.99 | – | – | – | – | – | – |
| K of L2H0@4 (query 19) | 0.00 ± 0.00 | +4.16 | +3.31 | -0.85 | +0.02 | -0.01 | +0.02 | +2.37 | +0.26 | +0.12 | -3.41 | – | – | – |
| K of L2H1@4 (query 19) | 0.02 ± 0.04 | +3.19 | +8.68 | +5.49 | +0.03 | +0.05 | +0.06 | +5.09 | -0.19 | +0.42 | -0.28 | – | – | – |
| K of L3H0@4 (query 19) | 0.00 ± 0.00 | +2.05 | +3.80 | +1.75 | +0.02 | +0.01 | -0.01 | +1.09 | +0.29 | +0.07 | -0.72 | -0.70 | +0.00 | +2.09 |
| K of L3H1@4 (query 19) | 0.20 ± 0.11 | +7.24 | +25.02 | +17.77 | +0.10 | +0.11 | +0.02 | +8.01 | +1.16 | +1.61 | -2.46 | -1.19 | -0.00 | +11.22 |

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
| L2H1 | 0.32 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.65 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@19: 0.99 ± 0.00
  - edge from L2H1: 0.32 ± 0.03; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2
  - edge from L3H1: 0.65 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): K of L3H1@4 (query 19) 0.195 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 8.9e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_det_verb_into_adj_offset0_m2](paths_C1-trained_det_verb_into_adj_offset0_m2.png)

![paths_C1-trained_det_verb_into_adj_offset0_m2_edges](paths_C1-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: +9.72 ± 0.10 in the original, -8.71 ± 0.03 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP2@6 | 0 | initial | 0.69 ± 0.07 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.13 ± 0.03 | 0.63 ± 0.36 | 1.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.05 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 1.01 ± 0.00 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.02 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.90 ± 0.21 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.11 ± 0.02 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.10 ± 0.02 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.04 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.11 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.20 ± 0.02 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | -0.10 | +0.41 | +0.51 | +0.51 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | -0.29 | +0.14 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | 0.00 ± 0.00 | -0.62 | +0.44 | +1.06 | +0.01 | -0.00 | +0.01 | +1.05 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | -4.51 | +1.53 | +6.03 | +0.03 | -0.00 | +0.13 | +5.87 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | +5.64 | +5.28 | -0.36 | +0.00 | -0.03 | +0.02 | -1.23 | -0.52 | -1.36 | +2.50 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | -2.63 | -5.04 | -2.41 | +0.05 | +0.02 | -0.03 | -0.87 | +0.16 | +0.02 | -1.51 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | +8.76 | +4.98 | -3.78 | +0.08 | +0.01 | +0.03 | -3.02 | -0.87 | +0.50 | +2.35 | -0.28 | -0.02 | -2.21 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | +0.41 | -0.77 | -1.19 | -0.11 | -0.15 | -0.19 | +4.37 | -2.18 | -3.05 | +1.24 | -2.81 | -0.01 | +2.67 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.02 ± 0.01 | none | – |
| L0H1 | 0.89 ± 0.22 | carries | – |

**MLP2@6**: node patch 0.69 ± 0.07.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.05 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.06 ± 0.01 | none | – |
| L2H1 | 0.04 ± 0.00 | none | – |

**MLP3@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.03 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.03 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.48 ± 0.03 | partial | – |
| L3H0 | 0.11 ± 0.01 | none | – |
| L3H1 | 0.20 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@6: 1.00 ± 0.00
  - edge from L0H1: 0.89 ± 0.22; it becomes 15 receivers (8 new, 7 already in the exploration), 15 below 0.2
- MLP2@6: 0.69 ± 0.07
- MLP3@6: 1.00 ± 0.00
  - edge from MLP2: 0.48 ± 0.03; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@6: 0.69 ± 0.07 (already in the exploration: an initial receiver)
  - edge from L3H1: 0.20 ± 0.02; it becomes 15 receivers (8 new, 7 already in the exploration), 15 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): L3H1 → MLP3@6 0.201 (reaches it).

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

Unpatched value of the measurement before it is normalized: +16.41 ± 3.26 in the original, -16.44 ± 3.19 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 15 (`<sep>`), 16 (head-final word), 17 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@17 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@4 | 1 | MLP0 → V of L3H1@4 (query 17) | 0.50 ± 0.14 | partial | 0.09 / 0.02 / 0.89 |
| V of L3H1@4 (query 17) | 0 | initial | 0.32 ± 0.13 | partial | 0.48 / 0.05 / 0.47 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.00 ± 0.00 | 0.09 ± 0.04 | 0.09 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.04 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.05 ± 0.05 | 0.05 ± 0.05 | 0.00 ± 0.00 | 0.08 ± 0.07 | 0.08 ± 0.07 | 0.07 ± 0.06 |
| 3 | the shared verb (position 6) | 0.00 ± 0.00 | 0.07 ± 0.06 | 0.07 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.07 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.08 ± 0.05 | 0.09 ± 0.05 | 0.00 ± 0.00 | 0.32 ± 0.13 | 0.34 ± 0.12 | 0.09 ± 0.05 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.28 ± 0.15 | partial | 0.91 / 0.09 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.50 ± 0.15 | carries | 0.03 / 0.02 / 0.95 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.34 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.69 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 17) | 0.00 ± 0.00 | +0.15 | +0.15 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 17) | 0.00 ± 0.00 | +0.14 | +0.14 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 17) | 0.00 ± 0.00 | +0.51 | +0.95 | +0.44 | +0.00 | -0.00 | -0.00 | +0.44 | – | – | – | – | – | – |
| K of L1H1@6 (query 17) | 0.00 ± 0.00 | +1.77 | +0.47 | -1.29 | -0.00 | -0.01 | -0.04 | -1.23 | – | – | – | – | – | – |
| K of L2H0@6 (query 17) | 0.00 ± 0.00 | +3.01 | +1.35 | -1.66 | +0.00 | +0.01 | -0.01 | -2.72 | +0.50 | +2.75 | -2.49 | – | – | – |
| K of L2H1@6 (query 17) | 0.09 ± 0.04 | -0.36 | +8.14 | +8.51 | -0.00 | +0.01 | -0.02 | +2.07 | -0.06 | +4.62 | +0.85 | – | – | – |
| K of L3H0@6 (query 17) | 0.00 ± 0.00 | -1.40 | +2.85 | +4.25 | -0.00 | +0.00 | +0.00 | +1.41 | +0.53 | +0.76 | +0.86 | +0.39 | +0.31 | -0.20 |
| K of L3H1@6 (query 17) | 0.07 ± 0.06 | +8.69 | +23.61 | +14.92 | +0.00 | +0.02 | -0.02 | +3.20 | +0.82 | +8.62 | -0.63 | +1.95 | -0.47 | +1.05 |
| K of L0H0@4 (query 17) | 0.00 ± 0.00 | +0.14 | -0.03 | -0.18 | -0.18 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 17) | 0.00 ± 0.00 | +0.13 | -0.31 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 17) | 0.00 ± 0.00 | +1.18 | +0.17 | -1.01 | -0.01 | -0.01 | -0.00 | -0.99 | – | – | – | – | – | – |
| K of L1H1@4 (query 17) | 0.00 ± 0.00 | -1.22 | -3.41 | -2.19 | -0.03 | +0.02 | -0.07 | -2.11 | – | – | – | – | – | – |
| K of L2H0@4 (query 17) | 0.00 ± 0.00 | +3.37 | +4.31 | +0.94 | -0.02 | +0.02 | -0.02 | -2.06 | -0.31 | -0.14 | +3.71 | – | – | – |
| K of L2H1@4 (query 17) | 0.05 ± 0.05 | +8.64 | +3.14 | -5.50 | -0.01 | -0.05 | -0.05 | -5.69 | -0.04 | -0.36 | +0.43 | – | – | – |
| K of L3H0@4 (query 17) | 0.00 ± 0.00 | +4.17 | +2.31 | -1.86 | -0.01 | -0.01 | +0.01 | -0.81 | -0.29 | -0.03 | +0.67 | +0.65 | -0.00 | -1.87 |
| K of L3H1@4 (query 17) | 0.08 ± 0.05 | +25.09 | +6.12 | -18.97 | -0.06 | -0.11 | -0.00 | -8.69 | -1.53 | -1.74 | +2.66 | +1.14 | +0.00 | -10.73 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L3H1@4 (query 17)**: node patch 0.32 ± 0.13.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.27 ± 0.16 | partial | 0.48 / 0.03 / 0.48 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.04 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.36 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.68 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |

**MLP0@4**: node patch 0.50 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.52 ± 0.18 | carries | 0.03 / 0.02 / 0.95 |
| L0H0 | 0.02 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 17 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L3H1@4 (query 17): 0.32 ± 0.13
  - edge from MLP0: 0.27 ± 0.16; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@4: 0.50 ± 0.14
      - edge from emb: 0.52 ± 0.18; a path ends here
- MLP3@17: 0.99 ± 0.00
  - edge from L2H1: 0.36 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2
  - edge from L3H1: 0.68 ± 0.03; it becomes 21 receivers (8 new, 13 already in the exploration), 20 below 0.2
    - V of L3H1@4 (query 17): 0.32 ± 0.13 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_det_adj_into_verb_offset0_m2](paths_C1-trained_det_adj_into_verb_offset0_m2.png)

![paths_C1-trained_det_adj_into_verb_offset0_m2_edges](paths_C1-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: -8.71 ± 0.03 in the original, +9.72 ± 0.10 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@6 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@6 | 0 | initial | 0.89 ± 0.05 | carries | – |
| V of L0H1@4 (query 6) | 0 | initial | 0.34 ± 0.25 | partial | – |
| MLP2@6 | 0 | initial | 0.33 ± 0.12 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.34 ± 0.25 | 0.90 ± 0.04 | 0.90 ± 0.05 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.95 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.27 ± 0.02 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.39 ± 0.25 | partial | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.02 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.06 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.13 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | +0.41 | -0.10 | -0.51 | -0.51 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | +0.14 | -0.29 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | 0.00 ± 0.00 | +0.60 | -0.89 | -1.48 | -0.01 | -0.00 | -0.01 | -1.46 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | +0.80 | -4.24 | -5.05 | -0.01 | +0.02 | -0.17 | -4.90 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | +2.39 | -3.04 | -5.43 | -0.04 | +0.04 | +0.01 | -0.46 | -0.50 | -0.18 | -4.94 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | -1.91 | -6.10 | -4.18 | -0.04 | -0.04 | -0.09 | -6.26 | -1.43 | +0.96 | +3.06 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | +3.11 | -9.82 | -12.93 | +0.07 | +0.07 | +0.02 | -7.03 | -0.87 | +2.48 | -1.81 | -2.09 | -0.01 | -4.27 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | -8.12 | -21.04 | -12.91 | +0.01 | +0.01 | -0.08 | -11.69 | +1.06 | +0.37 | -1.07 | -3.47 | -0.01 | +0.70 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@4 (query 6)**: node patch 0.34 ± 0.25.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.34 ± 0.25 | partial | – |

**MLP0@6**: node patch 0.89 ± 0.05.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.37 ± 0.25 | partial | – |

**MLP2@6**: node patch 0.33 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | -0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@6**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.25 ± 0.01 | partial | – |
| L3H0 | 0.06 ± 0.01 | none | – |
| L3H1 | 0.12 ± 0.01 | none | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@4 (query 6): 0.34 ± 0.25
  - edge from emb: 0.34 ± 0.25; a path ends here
- MLP0@6: 0.89 ± 0.05
  - edge from L0H1: 0.37 ± 0.25; it becomes 15 receivers (8 new, 7 already in the exploration), 14 below 0.2
    - V of L0H1@4 (query 6): 0.34 ± 0.25 (already in the exploration: an initial receiver)
- MLP2@6: 0.33 ± 0.12
- MLP3@6: 0.98 ± 0.00
  - edge from MLP2: 0.25 ± 0.01; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@6: 0.33 ± 0.12 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 6.7e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -16.30 ± 3.28 in the original, +16.51 ± 3.19 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 12 (`<sep>`), 13 (head-final word), 14 (head-final word), 16 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.02 ± 0.02 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.04 |
| 3 | the shared verb (position 7) | 0.00 ± 0.00 | 0.18 ± 0.09 | 0.20 ± 0.09 | 0.00 ± 0.00 | 0.04 ± 0.04 | 0.04 ± 0.04 | 0.21 ± 0.09 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.16 ± 0.12 | 0.16 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.46 ± 0.16 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.48 ± 0.11 | partial | 0.06 / 0.05 / 0.89 |
| All layers: K and V of all heads at the swapped word | 16 | 0.70 ± 0.17 | carries | 0.14 / 0.86 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.05 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.19 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | -0.03 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.76 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 16) | 0.00 ± 0.00 | +0.11 | +0.11 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 16) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 16) | 0.00 ± 0.00 | +0.79 | +0.43 | -0.36 | -0.00 | +0.00 | +0.00 | -0.36 | – | – | – | – | – | – |
| K of L1H1@7 (query 16) | 0.00 ± 0.00 | +1.25 | +2.05 | +0.80 | +0.00 | +0.01 | +0.03 | +0.76 | – | – | – | – | – | – |
| K of L2H0@7 (query 16) | 0.00 ± 0.00 | +2.25 | +3.81 | +1.56 | +0.00 | -0.01 | +0.03 | +1.22 | +0.49 | -2.22 | +1.95 | – | – | – |
| K of L2H1@7 (query 16) | 0.02 ± 0.02 | +5.97 | -0.78 | -6.76 | +0.00 | -0.01 | -0.01 | -2.29 | +0.53 | -4.16 | -1.44 | – | – | – |
| K of L3H0@7 (query 16) | 0.00 ± 0.00 | +3.18 | -3.95 | -7.14 | -0.00 | -0.01 | +0.01 | -1.81 | -0.14 | -1.39 | -0.85 | -1.17 | +1.41 | -3.43 |
| K of L3H1@7 (query 16) | 0.18 ± 0.09 | +26.29 | +8.20 | -18.09 | -0.00 | -0.02 | +0.01 | -2.22 | -1.51 | -6.85 | -0.33 | -2.25 | +1.89 | -6.09 |
| K of L0H0@3 (query 16) | 0.00 ± 0.00 | -0.02 | +0.13 | +0.15 | +0.15 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 16) | 0.00 ± 0.00 | -0.33 | +0.09 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 16) | 0.00 ± 0.00 | +0.15 | +1.13 | +0.98 | +0.01 | +0.01 | +0.00 | +0.96 | – | – | – | – | – | – |
| K of L1H1@3 (query 16) | 0.00 ± 0.00 | -3.08 | -1.04 | +2.04 | +0.03 | -0.02 | +0.07 | +1.96 | – | – | – | – | – | – |
| K of L2H0@3 (query 16) | 0.00 ± 0.00 | +3.49 | +3.18 | -0.31 | +0.04 | -0.03 | +0.06 | +2.17 | +0.40 | +0.16 | -2.97 | – | – | – |
| K of L2H1@3 (query 16) | 0.02 ± 0.03 | +2.23 | +7.62 | +5.38 | +0.03 | +0.04 | +0.04 | +3.76 | -0.44 | +0.63 | +0.95 | – | – | – |
| K of L3H0@3 (query 16) | 0.00 ± 0.00 | +3.60 | +3.64 | +0.04 | +0.02 | +0.00 | +0.03 | -0.29 | +0.48 | +0.29 | +0.13 | -1.19 | -0.01 | +0.98 |
| K of L3H1@3 (query 16) | 0.16 ± 0.12 | +10.50 | +27.19 | +16.69 | +0.07 | +0.08 | +0.07 | +6.26 | +2.11 | +2.18 | -1.30 | -1.66 | -0.04 | +9.60 |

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
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.32 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.03 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.76 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@16: 0.99 ± 0.00
  - edge from L2H1: 0.32 ± 0.05; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2
  - edge from L3H1: 0.76 ± 0.05; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.3e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_bare_verb_into_adj_offset0_m2](paths_C2-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C2-trained_bare_verb_into_adj_offset0_m2_edges](paths_C2-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: +8.78 ± 0.05 in the original, -8.65 ± 0.03 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@7 | 0 | initial | 0.77 ± 0.35 | carries | – |
| Q of L3H0@7 | 0 | initial | 0.39 ± 0.07 | partial | – |
| MLP2@7 | 0 | initial | 0.30 ± 0.12 | partial | – |
| Q of L2H0@7 | 0 | initial | 0.28 ± 0.12 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.05 ± 0.03 | 0.78 ± 0.35 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.04 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 1.01 ± 0.01 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.09 ± 0.07 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.03 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.08 ± 0.02 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.16 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.18 ± 0.02 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | -0.04 | +0.40 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.00 | -0.32 | +0.12 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | -0.95 | +0.35 | +1.29 | +0.01 | -0.00 | +0.02 | +1.27 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | -4.81 | +1.12 | +5.93 | +0.03 | -0.01 | +0.16 | +5.74 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | +5.44 | +5.21 | -0.23 | +0.00 | -0.03 | +0.01 | -2.18 | -0.71 | -1.11 | +3.47 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -4.41 | -6.47 | -2.05 | +0.08 | +0.05 | -0.03 | +0.17 | -0.58 | +0.01 | -1.46 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | +9.89 | +9.00 | -0.89 | +0.12 | +0.08 | +0.13 | +0.43 | -1.41 | +0.87 | +1.27 | -1.49 | -0.03 | -0.10 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | +4.40 | -11.84 | -16.24 | -0.07 | -0.19 | -0.22 | -4.06 | -1.83 | -3.80 | +2.19 | -0.31 | +0.03 | -7.11 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L2H0@7**: node patch 0.28 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.09 ± 0.05 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.03 ± 0.01 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |

**Q of L3H0@7**: node patch 0.39 ± 0.07.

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
| MLP2 | 0.10 ± 0.04 | none | – |

**MLP0@7**: node patch 0.77 ± 0.35.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.08 ± 0.07 | none | – |

**MLP2@7**: node patch 0.30 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.01 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.04 ± 0.01 | none | – |
| L2H1 | -0.01 ± 0.00 | none | – |

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.03 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.20 ± 0.04 | none | – |
| L3H0 | 0.16 ± 0.01 | none | – |
| L3H1 | 0.18 ± 0.02 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L2H0@7: 0.28 ± 0.12
- Q of L3H0@7: 0.39 ± 0.07
- MLP0@7: 0.77 ± 0.35
- MLP2@7: 0.30 ± 0.12
- MLP3@7: 0.99 ± 0.00

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): MLP2 → MLP3@7 0.199 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.2e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +16.51 ± 3.19 in the original, -16.30 ± 3.28 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 11 (`<sep>`), 12 (head-final word), 13 (head-final word), 14 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@14 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@3 | 1 | MLP0 → V of L3H1@3 (query 14) | 0.52 ± 0.14 | carries | 0.05 / 0.05 / 0.91 |
| V of L3H1@3 (query 14) | 0 | initial | 0.39 ± 0.12 | partial | 0.03 / 0.02 / 0.95 |
| K of L3H1@3 (query 14) | 0 | initial | 0.36 ± 0.10 | partial | 0.55 / 0.00 / 0.45 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.00 ± 0.00 | 0.04 ± 0.02 | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.02 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.07 ± 0.07 | 0.07 ± 0.07 | 0.03 ± 0.03 |
| 3 | the shared verb (position 7) | 0.00 ± 0.00 | 0.05 ± 0.04 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.06 ± 0.06 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.36 ± 0.10 | 0.37 ± 0.10 | 0.00 ± 0.01 | 0.39 ± 0.12 | 0.40 ± 0.11 | 0.39 ± 0.09 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.13 ± 0.10 | none | 0.98 / 0.02 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.51 ± 0.09 | carries | 0.03 / 0.02 / 0.95 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.24 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | -0.06 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.77 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | +0.09 | +0.09 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | +0.42 | +0.78 | +0.35 | -0.00 | -0.00 | -0.00 | +0.36 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | +2.08 | +1.24 | -0.84 | -0.00 | -0.01 | -0.03 | -0.80 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.00 ± 0.00 | +4.18 | +2.28 | -1.90 | -0.00 | +0.01 | -0.03 | -1.38 | -0.50 | +1.84 | -1.97 | – | – | – |
| K of L2H1@7 (query 14) | 0.04 ± 0.02 | -0.65 | +6.26 | +6.91 | -0.00 | +0.01 | -0.00 | +1.84 | -0.51 | +3.58 | +1.41 | – | – | – |
| K of L3H0@7 (query 14) | 0.00 ± 0.00 | -1.99 | +2.05 | +4.05 | +0.00 | +0.01 | -0.01 | +1.27 | +0.07 | +0.71 | +0.42 | +0.75 | -1.12 | +1.75 |
| K of L3H1@7 (query 14) | 0.05 ± 0.04 | +7.47 | +24.65 | +17.18 | -0.00 | +0.01 | -0.05 | +0.50 | +1.35 | +7.45 | +0.13 | +2.54 | -1.67 | +6.41 |
| K of L0H0@3 (query 14) | 0.00 ± 0.00 | +0.12 | -0.01 | -0.12 | -0.12 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 14) | 0.00 ± 0.00 | +0.08 | -0.34 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 14) | 0.00 ± 0.00 | +1.14 | +0.17 | -0.96 | -0.01 | -0.01 | -0.00 | -0.94 | – | – | – | – | – | – |
| K of L1H1@3 (query 14) | 0.00 ± 0.00 | -1.08 | -3.13 | -2.05 | -0.03 | +0.03 | -0.08 | -1.98 | – | – | – | – | – | – |
| K of L2H0@3 (query 14) | 0.00 ± 0.00 | +3.32 | +3.79 | +0.47 | -0.03 | +0.04 | -0.07 | -1.93 | -0.58 | -0.20 | +3.41 | – | – | – |
| K of L2H1@3 (query 14) | 0.03 ± 0.03 | +7.84 | +2.24 | -5.61 | -0.01 | -0.03 | -0.03 | -4.25 | +0.21 | -0.62 | -1.29 | – | – | – |
| K of L3H0@3 (query 14) | 0.00 ± 0.00 | +3.48 | +2.69 | -0.79 | -0.00 | +0.01 | -0.02 | +0.39 | -0.62 | -0.06 | +0.01 | +0.80 | +0.01 | -1.11 |
| K of L3H1@3 (query 14) | 0.36 ± 0.10 | +26.93 | +8.76 | -18.16 | -0.03 | -0.07 | -0.08 | -6.73 | -2.38 | -2.84 | +1.24 | +1.24 | +0.04 | -8.56 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@3 (query 14)**: node patch 0.36 ± 0.10; attention score +26.93 in the original, +8.76 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.06 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.07 ± 0.02 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.08 ± 0.01 | +0% |
| MLP0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 | -6.73 ± 0.97 | +37% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.38 ± 0.18 | +13% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.84 ± 0.36 | +16% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.24 ± 0.28 | -7% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.24 ± 0.19 | -7% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.02 | -0% |
| MLP2 | 0.04 ± 0.05 | none | 1.00 / 0.00 / 0.00 | -8.56 ± 0.50 | +47% |

**V of L3H1@3 (query 14)**: node patch 0.39 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.32 ± 0.17 | partial | 0.38 / 0.03 / 0.59 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.05 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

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
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.37 ± 0.05 | partial | 0.98 / 0.02 / 0.00 |
| MLP2 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.06 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.77 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

**MLP0@3**: node patch 0.52 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.53 ± 0.18 | carries | 0.00 / 0.00 / 1.00 |
| L0H0 | 0.02 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 13 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@3 (query 14): 0.36 ± 0.10
- V of L3H1@3 (query 14): 0.39 ± 0.12
  - edge from MLP0: 0.32 ± 0.17; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@3: 0.52 ± 0.14
      - edge from emb: 0.53 ± 0.18; a path ends here
- MLP3@14: 0.99 ± 0.00
  - edge from L2H1: 0.37 ± 0.05; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2
  - edge from L3H1: 0.77 ± 0.04; it becomes 25 receivers (6 new, 19 already in the exploration), 23 below 0.2
    - K of L3H1@3 (query 14): 0.36 ± 0.10 (already in the exploration: an initial receiver)
    - V of L3H1@3 (query 14): 0.39 ± 0.12 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.6e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.5e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_bare_adj_into_verb_offset0_m2](paths_C2-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C2-trained_bare_adj_into_verb_offset0_m2_edges](paths_C2-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: -8.65 ± 0.03 in the original, +8.78 ± 0.05 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@7 | 0 | initial | 0.95 ± 0.01 | carries | – |
| V of L0H1@3 (query 7) | 0 | initial | 0.83 ± 0.20 | carries | – |
| MLP2@7 | 0 | initial | 0.29 ± 0.03 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.04 | 0.00 ± 0.03 | 0.83 ± 0.20 | 0.95 ± 0.01 | 0.95 ± 0.01 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.07 | 0.00 ± 0.00 | 0.02 ± 0.07 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.96 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.49 ± 0.05 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.03 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.86 ± 0.18 | carries | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.06 ± 0.10 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.22 ± 0.14 | partial | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.18 ± 0.02 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.16 ± 0.01 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | +0.40 | -0.04 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.02 | +0.12 | -0.32 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | +0.39 | -1.13 | -1.52 | -0.01 | +0.00 | -0.02 | -1.49 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | +0.46 | -4.71 | -5.17 | -0.02 | +0.04 | -0.20 | -5.01 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | +2.51 | -2.22 | -4.73 | -0.03 | +0.06 | +0.02 | +0.18 | -0.11 | +0.25 | -5.71 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -3.79 | -7.30 | -3.51 | -0.07 | -0.08 | -0.09 | -6.31 | -0.62 | +1.17 | +2.92 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | +1.54 | -9.53 | -11.07 | +0.05 | +0.08 | +0.01 | -6.53 | -0.53 | +2.78 | -2.06 | -1.92 | -0.02 | -3.33 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | -11.74 | -20.06 | -8.32 | +0.00 | +0.05 | -0.04 | -9.92 | +1.70 | +1.29 | -1.42 | -2.98 | -0.02 | +2.06 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@3 (query 7)**: node patch 0.83 ± 0.20.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.83 ± 0.20 | carries | – |

**MLP0@7**: node patch 0.95 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.03 | none | – |
| L0H1 | 0.85 ± 0.19 | carries | – |

**MLP2@7**: node patch 0.29 ± 0.03.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.04 ± 0.09 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.08 ± 0.01 | none | – |
| L3H0 | 0.17 ± 0.02 | none | – |
| L3H1 | 0.15 ± 0.01 | none | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@3 (query 7): 0.83 ± 0.20
  - edge from emb: 0.83 ± 0.20; a path ends here
- MLP0@7: 0.95 ± 0.01
  - edge from L0H1: 0.85 ± 0.19; it becomes 17 receivers (6 new, 11 already in the exploration), 16 below 0.2
    - V of L0H1@3 (query 7): 0.83 ± 0.20 (already in the exploration: an initial receiver)
- MLP2@7: 0.29 ± 0.03
- MLP3@7: 0.99 ± 0.00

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

Unpatched value of the measurement before it is normalized: -16.34 ± 3.18 in the original, +16.55 ± 3.28 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 14 (`<sep>`), 15 (head-final word), 16 (head-final word), 17 (head-final word), 19 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@19 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.02 ± 0.02 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.17 ± 0.04 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.10 ± 0.07 | 0.12 ± 0.07 | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.12 ± 0.07 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.15 ± 0.12 | 0.15 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.46 ± 0.16 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.45 ± 0.14 | partial | 0.12 / 0.00 / 0.88 |
| All layers: K and V of all heads at the swapped word | 16 | 0.77 ± 0.15 | carries | 0.09 / 0.91 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.23 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | 0.72 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 19) | 0.00 ± 0.00 | +0.13 | +0.13 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 19) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 19) | 0.00 ± 0.00 | +0.86 | +0.46 | -0.40 | -0.00 | +0.00 | +0.00 | -0.40 | – | – | – | – | – | – |
| K of L1H1@8 (query 19) | 0.00 ± 0.00 | +1.03 | +2.24 | +1.21 | -0.00 | +0.01 | +0.04 | +1.17 | – | – | – | – | – | – |
| K of L2H0@8 (query 19) | 0.00 ± 0.00 | +1.80 | +3.67 | +1.88 | +0.00 | -0.01 | +0.03 | +1.34 | +0.56 | -2.42 | +2.29 | – | – | – |
| K of L2H1@8 (query 19) | 0.02 ± 0.02 | +6.94 | -0.44 | -7.37 | +0.00 | -0.01 | -0.00 | -2.49 | +0.49 | -4.47 | -1.59 | – | – | – |
| K of L3H0@8 (query 19) | 0.00 ± 0.00 | +3.77 | -2.91 | -6.68 | -0.00 | -0.01 | +0.01 | -1.38 | -0.40 | -1.07 | -0.82 | -0.89 | +1.26 | -3.51 |
| K of L3H1@8 (query 19) | 0.10 ± 0.07 | +28.02 | +10.19 | -17.82 | +0.00 | -0.02 | +0.01 | -1.84 | -1.67 | -7.10 | -0.15 | -2.35 | +2.13 | -5.84 |
| K of L0H0@4 (query 19) | 0.00 ± 0.00 | -0.04 | +0.13 | +0.17 | +0.17 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 19) | 0.00 ± 0.00 | -0.30 | +0.12 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 19) | 0.00 ± 0.00 | -0.02 | +1.13 | +1.16 | +0.01 | +0.01 | +0.00 | +1.14 | – | – | – | – | – | – |
| K of L1H1@4 (query 19) | 0.00 ± 0.00 | -3.59 | -1.12 | +2.47 | +0.03 | -0.02 | +0.07 | +2.38 | – | – | – | – | – | – |
| K of L2H0@4 (query 19) | 0.00 ± 0.00 | +2.88 | +3.07 | +0.19 | +0.04 | -0.03 | +0.06 | +2.61 | +0.32 | +0.01 | -2.70 | – | – | – |
| K of L2H1@4 (query 19) | 0.02 ± 0.03 | +2.23 | +8.55 | +6.32 | +0.03 | +0.02 | +0.04 | +4.91 | -0.52 | +0.67 | +0.76 | – | – | – |
| K of L3H0@4 (query 19) | 0.00 ± 0.00 | +3.03 | +3.76 | +0.73 | +0.02 | +0.00 | +0.03 | +0.21 | +0.56 | +0.32 | -0.24 | -0.93 | -0.01 | +1.17 |
| K of L3H1@4 (query 19) | 0.15 ± 0.12 | +8.79 | +29.12 | +20.33 | +0.06 | +0.06 | +0.06 | +8.38 | +1.96 | +2.33 | -1.36 | -1.67 | -0.03 | +11.22 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@19**: node patch 0.99 ± 0.00.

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
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.33 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.72 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@19: 0.99 ± 0.00
  - edge from L2H1: 0.33 ± 0.05; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2
  - edge from L3H1: 0.72 ± 0.04; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.5e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_det_verb_into_adj_offset0_m2](paths_C2-trained_det_verb_into_adj_offset0_m2.png)

![paths_C2-trained_det_verb_into_adj_offset0_m2_edges](paths_C2-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.79 ± 0.05 in the original, -8.64 ± 0.03 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.84 ± 0.30 | carries | – |
| Q of L3H0@8 | 0 | initial | 0.38 ± 0.09 | partial | – |
| MLP2@8 | 0 | initial | 0.38 ± 0.14 | partial | – |
| Q of L2H0@8 | 0 | initial | 0.24 ± 0.12 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.05 ± 0.03 | 0.85 ± 0.30 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.04 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 1.01 ± 0.01 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.11 ± 0.13 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.03 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.08 ± 0.02 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.15 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.19 ± 0.02 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | -0.09 | +0.41 | +0.50 | +0.50 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | -0.31 | +0.15 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -1.06 | +0.37 | +1.43 | +0.01 | -0.00 | +0.02 | +1.41 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | -4.88 | +1.59 | +6.47 | +0.03 | -0.01 | +0.14 | +6.30 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | +5.40 | +5.07 | -0.33 | -0.00 | -0.03 | +0.01 | -2.01 | -0.68 | -1.15 | +3.20 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -5.27 | -7.23 | -1.96 | +0.08 | +0.05 | -0.03 | +0.26 | -0.66 | +0.01 | -1.34 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | +9.60 | +8.00 | -1.59 | +0.12 | +0.05 | +0.10 | +0.38 | -1.43 | +0.37 | +1.38 | -1.35 | -0.02 | -0.37 |
| K of L3H1@4 (query 8) | 0.00 ± 0.00 | +4.84 | -10.27 | -15.12 | -0.07 | -0.16 | -0.17 | -2.95 | -1.79 | -3.69 | +1.95 | -0.62 | +0.02 | -6.68 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**Q of L2H0@8**: node patch 0.24 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.10 ± 0.06 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.04 ± 0.01 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |

**Q of L3H0@8**: node patch 0.38 ± 0.09.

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
| MLP2 | 0.07 ± 0.04 | none | – |

**MLP0@8**: node patch 0.84 ± 0.30.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.11 ± 0.13 | none | – |

**MLP2@8**: node patch 0.38 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.01 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.04 ± 0.01 | none | – |
| L2H1 | -0.01 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.03 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.23 ± 0.04 | partial | – |
| L3H0 | 0.15 ± 0.01 | none | – |
| L3H1 | 0.19 ± 0.02 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- Q of L2H0@8: 0.24 ± 0.12
- Q of L3H0@8: 0.38 ± 0.09
- MLP0@8: 0.84 ± 0.30
- MLP2@8: 0.38 ± 0.14
- MLP3@8: 0.99 ± 0.00
  - edge from MLP2: 0.23 ± 0.04; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.38 ± 0.14 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): L3H1 → MLP3@8 0.194 (below).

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

Unpatched value of the measurement before it is normalized: +16.55 ± 3.28 in the original, -16.34 ± 3.18 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 13 (`<sep>`), 14 (head-final word), 15 (head-final word), 16 (head-final word), 17 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@17 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@4 | 1 | MLP0 → V of L3H1@4 (query 17) | 0.51 ± 0.13 | carries | 0.09 / 0.03 / 0.88 |
| V of L3H1@4 (query 17) | 0 | initial | 0.33 ± 0.14 | partial | 0.45 / 0.05 / 0.50 |
| K of L3H1@4 (query 17) | 0 | initial | 0.24 ± 0.12 | partial | 0.81 / 0.00 / 0.19 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.02 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.07 ± 0.07 | 0.07 ± 0.07 | 0.03 ± 0.04 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.06 ± 0.06 | 0.05 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.07 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.24 ± 0.12 | 0.25 ± 0.12 | 0.00 ± 0.00 | 0.33 ± 0.14 | 0.34 ± 0.13 | 0.26 ± 0.12 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.15 ± 0.12 | none | 0.95 / 0.05 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.51 ± 0.12 | carries | 0.05 / 0.00 / 0.95 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.30 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | -0.05 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | 0.73 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 17) | 0.00 ± 0.00 | +0.14 | +0.14 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 17) | 0.00 ± 0.00 | +0.11 | +0.11 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 17) | 0.00 ± 0.00 | +0.41 | +0.80 | +0.39 | -0.00 | -0.00 | -0.00 | +0.39 | – | – | – | – | – | – |
| K of L1H1@8 (query 17) | 0.00 ± 0.00 | +2.14 | +0.95 | -1.18 | -0.00 | -0.01 | -0.03 | -1.14 | – | – | – | – | – | – |
| K of L2H0@8 (query 17) | 0.00 ± 0.00 | +3.99 | +1.93 | -2.06 | -0.00 | +0.01 | -0.02 | -1.48 | -0.48 | +2.13 | -2.34 | – | – | – |
| K of L2H1@8 (query 17) | 0.03 ± 0.02 | -0.60 | +7.11 | +7.70 | -0.00 | +0.01 | -0.00 | +2.06 | -0.45 | +3.81 | +1.62 | – | – | – |
| K of L3H0@8 (query 17) | 0.00 ± 0.00 | -1.13 | +2.78 | +3.91 | +0.00 | +0.00 | -0.01 | +0.91 | +0.32 | +0.59 | +0.38 | +0.59 | -0.91 | +1.93 |
| K of L3H1@8 (query 17) | 0.06 ± 0.06 | +8.85 | +25.99 | +17.14 | -0.00 | +0.01 | -0.04 | +0.54 | +1.40 | +7.41 | +0.09 | +2.64 | -1.79 | +6.48 |
| K of L0H0@4 (query 17) | 0.00 ± 0.00 | +0.14 | -0.03 | -0.18 | -0.18 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 17) | 0.00 ± 0.00 | +0.13 | -0.31 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 17) | 0.00 ± 0.00 | +1.16 | +0.10 | -1.06 | -0.01 | -0.01 | -0.00 | -1.04 | – | – | – | – | – | – |
| K of L1H1@4 (query 17) | 0.00 ± 0.00 | -1.18 | -3.58 | -2.40 | -0.03 | +0.02 | -0.08 | -2.32 | – | – | – | – | – | – |
| K of L2H0@4 (query 17) | 0.00 ± 0.00 | +3.40 | +3.51 | +0.11 | -0.03 | +0.03 | -0.05 | -2.36 | -0.49 | -0.03 | +3.22 | – | – | – |
| K of L2H1@4 (query 17) | 0.03 ± 0.03 | +8.85 | +2.70 | -6.15 | -0.01 | -0.01 | -0.02 | -4.86 | +0.18 | -0.68 | -1.20 | – | – | – |
| K of L3H0@4 (query 17) | 0.00 ± 0.00 | +3.64 | +2.40 | -1.24 | -0.00 | +0.00 | -0.01 | -0.03 | -0.63 | -0.14 | +0.35 | +0.56 | +0.00 | -1.13 |
| K of L3H1@4 (query 17) | 0.24 ± 0.12 | +27.94 | +7.64 | -20.30 | -0.03 | -0.06 | -0.06 | -7.93 | -2.34 | -2.79 | +1.28 | +1.09 | +0.03 | -9.58 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@4 (query 17)**: node patch 0.24 ± 0.12; attention score +27.94 in the original, +7.64 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.06 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.06 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.06 ± 0.01 | +0% |
| MLP0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 | -7.93 ± 1.10 | +39% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.34 ± 0.20 | +12% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.79 ± 0.40 | +14% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.28 ± 0.31 | -6% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.09 ± 0.22 | -5% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.02 | -0% |
| MLP2 | 0.02 ± 0.03 | none | 1.00 / 0.00 / 0.00 | -9.58 ± 0.53 | +47% |

**V of L3H1@4 (query 17)**: node patch 0.33 ± 0.14.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.28 ± 0.16 | partial | 0.47 / 0.05 / 0.48 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.04 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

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
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.36 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.05 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.72 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

**MLP0@4**: node patch 0.51 ± 0.13.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.53 ± 0.18 | carries | 0.00 / 0.00 / 1.00 |
| L0H0 | 0.02 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 17 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@4 (query 17): 0.24 ± 0.12
- V of L3H1@4 (query 17): 0.33 ± 0.14
  - edge from MLP0: 0.28 ± 0.16; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@4: 0.51 ± 0.13
      - edge from emb: 0.53 ± 0.18; a path ends here
- MLP3@17: 0.99 ± 0.00
  - edge from L2H1: 0.36 ± 0.05; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2
  - edge from L3H1: 0.72 ± 0.04; it becomes 29 receivers (8 new, 21 already in the exploration), 27 below 0.2
    - K of L3H1@4 (query 17): 0.24 ± 0.12 (already in the exploration: an initial receiver)
    - V of L3H1@4 (query 17): 0.33 ± 0.14 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.2e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_det_adj_into_verb_offset0_m2](paths_C2-trained_det_adj_into_verb_offset0_m2.png)

![paths_C2-trained_det_adj_into_verb_offset0_m2_edges](paths_C2-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.64 ± 0.03 in the original, +8.79 ± 0.05 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.94 ± 0.01 | carries | – |
| V of L0H1@4 (query 8) | 0 | initial | 0.78 ± 0.24 | carries | – |
| MLP2@8 | 0 | initial | 0.25 ± 0.02 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.03 | 0.00 ± 0.01 | 0.78 ± 0.24 | 0.94 ± 0.01 | 0.94 ± 0.01 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.03 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.96 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.47 ± 0.05 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.80 ± 0.23 | carries | – |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.02 ± 0.07 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.14 ± 0.12 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.17 ± 0.02 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.15 ± 0.01 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | +0.41 | -0.09 | -0.50 | -0.50 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | +0.15 | -0.31 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | +0.47 | -1.24 | -1.71 | -0.01 | +0.00 | -0.02 | -1.68 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | +0.95 | -4.70 | -5.65 | -0.02 | +0.02 | -0.17 | -5.50 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | +2.85 | -1.95 | -4.80 | -0.03 | +0.05 | +0.01 | +0.24 | -0.18 | -0.09 | -5.47 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -3.66 | -8.00 | -4.34 | -0.07 | -0.07 | -0.08 | -6.95 | -0.54 | +0.90 | +2.89 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | +2.85 | -9.36 | -12.21 | +0.05 | +0.05 | +0.00 | -7.05 | -0.60 | +2.38 | -1.95 | -1.89 | -0.01 | -3.64 |
| K of L3H1@4 (query 8) | 0.00 ± 0.00 | -9.32 | -20.20 | -10.88 | +0.01 | +0.02 | -0.04 | -11.70 | +1.67 | +1.15 | -1.18 | -2.92 | -0.02 | +1.06 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@4 (query 8)**: node patch 0.78 ± 0.24.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.78 ± 0.24 | carries | – |

**MLP0@8**: node patch 0.94 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.01 | none | – |
| L0H1 | 0.79 ± 0.23 | carries | – |

**MLP2@8**: node patch 0.25 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.06 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.08 ± 0.01 | none | – |
| L3H0 | 0.16 ± 0.02 | none | – |
| L3H1 | 0.15 ± 0.01 | none | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@4 (query 8): 0.78 ± 0.24
  - edge from emb: 0.78 ± 0.24; a path ends here
- MLP0@8: 0.94 ± 0.01
  - edge from L0H1: 0.79 ± 0.23; it becomes 19 receivers (8 new, 11 already in the exploration), 18 below 0.2
    - V of L0H1@4 (query 8): 0.78 ± 0.24 (already in the exploration: an initial receiver)
- MLP2@8: 0.25 ± 0.02
- MLP3@8: 0.99 ± 0.00

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 8.7e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 8.7e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -16.17 ± 3.19 in the original, +16.22 ± 3.12 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 13 (`<sep>`), 15 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H1@8 (query 15) | 0 | initial | 0.23 ± 0.12 | partial | 0.89 / 0.02 / 0.09 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.04 ± 0.05 | 0.04 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.04 ± 0.05 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.09 ± 0.03 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.23 ± 0.12 | 0.27 ± 0.11 | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.02 ± 0.03 | 0.27 ± 0.11 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.03 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.55 ± 0.14 | carries | 0.00 / 0.08 / 0.92 |
| All layers: K and V of all heads at the swapped word | 16 | 0.11 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.22 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.04 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.70 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 15) | 0.00 ± 0.00 | +0.14 | +0.14 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 15) | 0.00 ± 0.00 | +0.11 | +0.11 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 15) | 0.00 ± 0.00 | +0.59 | +0.28 | -0.31 | -0.00 | +0.00 | +0.00 | -0.31 | – | – | – | – | – | – |
| K of L1H1@8 (query 15) | 0.00 ± 0.00 | +0.89 | +1.40 | +0.51 | +0.00 | +0.01 | +0.03 | +0.48 | – | – | – | – | – | – |
| K of L2H0@8 (query 15) | 0.00 ± 0.00 | +5.32 | +2.09 | -3.23 | -0.00 | -0.02 | +0.00 | +1.00 | -0.59 | -2.01 | -2.00 | – | – | – |
| K of L2H1@8 (query 15) | 0.04 ± 0.05 | +12.53 | +2.75 | -9.78 | +0.00 | -0.02 | +0.01 | -1.80 | -0.33 | -6.34 | -2.14 | – | – | – |
| K of L3H0@8 (query 15) | 0.00 ± 0.00 | +4.38 | -1.85 | -6.23 | +0.00 | -0.00 | -0.02 | -2.18 | -0.02 | -1.05 | -1.02 | -1.44 | -0.52 | -0.05 |
| K of L3H1@8 (query 15) | 0.23 ± 0.12 | +32.14 | +8.47 | -23.67 | -0.00 | -0.03 | -0.03 | -3.98 | +0.06 | -10.85 | -1.18 | -1.19 | -2.59 | -2.27 |
| K of L0H0@6 (query 15) | 0.00 ± 0.00 | -0.03 | +0.15 | +0.18 | +0.18 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 15) | 0.00 ± 0.00 | -0.28 | +0.13 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 15) | 0.00 ± 0.00 | +0.40 | +1.03 | +0.64 | +0.01 | +0.01 | -0.00 | +0.63 | – | – | – | – | – | – |
| K of L1H1@6 (query 15) | 0.00 ± 0.00 | -1.10 | -0.17 | +0.93 | +0.03 | -0.02 | +0.04 | +0.89 | – | – | – | – | – | – |
| K of L2H0@6 (query 15) | 0.00 ± 0.00 | +5.69 | +5.30 | -0.38 | +0.02 | -0.01 | +0.01 | +1.07 | +0.21 | -0.03 | -1.67 | – | – | – |
| K of L2H1@6 (query 15) | 0.01 ± 0.02 | +7.64 | +12.61 | +4.97 | +0.04 | +0.11 | +0.05 | +5.33 | +0.17 | -0.11 | -1.04 | – | – | – |
| K of L3H0@6 (query 15) | 0.00 ± 0.00 | +4.45 | +4.34 | -0.10 | +0.01 | +0.01 | -0.02 | +0.64 | -0.03 | -0.03 | -0.43 | -1.24 | -0.00 | +1.40 |
| K of L3H1@6 (query 15) | 0.00 ± 0.01 | +16.61 | +29.41 | +12.79 | +0.13 | +0.15 | -0.02 | +7.46 | -0.37 | +0.05 | -0.81 | -1.36 | -0.01 | +9.18 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@8 (query 15)**: node patch 0.23 ± 0.12; attention score +32.14 in the original, +8.47 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.98 ± 0.48 | +17% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.06 ± 0.05 | -0% |
| L1H1 | 0.04 ± 0.05 | none | 1.00 / 0.00 / 0.00 | -10.85 ± 0.64 | +46% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.18 ± 0.26 | +5% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.19 ± 0.18 | +5% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.59 ± 0.35 | +11% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.27 ± 0.54 | +10% |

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
| L2H1 | 0.29 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.05 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.69 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |

The recursion (depth at most 4) reached 24 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@8 (query 15): 0.23 ± 0.12
- MLP3@15: 0.99 ± 0.00
  - edge from L2H1: 0.29 ± 0.04; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2
  - edge from L3H1: 0.69 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 22 below 0.2
    - K of L3H1@8 (query 15): 0.23 ± 0.12 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.01. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_bare_verb_into_adj_offset0_m2](paths_C3-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C3-trained_bare_verb_into_adj_offset0_m2_edges](paths_C3-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.70 ± 0.05 in the original, -8.65 ± 0.03 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP2@8 | 0 | initial | 0.81 ± 0.04 | carries | – |
| V of L0H1@6 (query 8) | 0 | initial | 0.56 ± 0.39 | carries | – |
| Q of L3H0@8 | 0 | initial | 0.29 ± 0.04 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.56 ± 0.39 | 1.00 ± 0.03 | 1.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.01 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 1.00 ± 0.02 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 1.00 ± 0.00 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.21 ± 0.24 | partial | – |
| L2H0: Q, and K and V at every source position | 7 | 0.08 ± 0.02 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.15 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.22 ± 0.01 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | -0.10 | +0.41 | +0.51 | +0.51 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | -0.30 | +0.15 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | -0.24 | +0.76 | +1.00 | +0.01 | -0.00 | +0.01 | +0.98 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | -0.75 | +2.83 | +3.58 | +0.03 | -0.01 | +0.10 | +3.47 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | +8.16 | +9.32 | +1.16 | +0.00 | -0.02 | +0.01 | +0.14 | -0.68 | -0.39 | +1.97 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | +0.98 | -1.26 | -2.24 | +0.06 | +0.03 | -0.01 | -1.12 | -0.32 | +0.01 | -0.76 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | +15.49 | +8.10 | -7.39 | +0.12 | +0.09 | +0.04 | -2.80 | -0.98 | +0.09 | +0.47 | -0.98 | -0.00 | -2.19 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | -3.35 | -13.17 | -9.81 | -0.10 | -0.15 | -0.18 | -1.21 | -1.33 | -0.81 | +1.90 | -4.32 | +0.01 | -3.08 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@6 (query 8)**: node patch 0.56 ± 0.39.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.56 ± 0.39 | carries | – |

**Q of L3H0@8**: node patch 0.29 ± 0.04.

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
| MLP2 | 0.05 ± 0.00 | none | – |

**MLP0@8**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.01 ± 0.00 | none | – |
| L0H1 | 1.00 ± 0.00 | carries | – |

**MLP2@8**: node patch 0.81 ± 0.04.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.05 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.02 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.34 ± 0.03 | partial | – |
| L3H0 | 0.14 ± 0.00 | none | – |
| L3H1 | 0.22 ± 0.01 | partial | – |

The recursion (depth at most 4) reached 24 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@6 (query 8): 0.56 ± 0.39
  - edge from emb: 0.56 ± 0.39; a path ends here
- Q of L3H0@8: 0.29 ± 0.04
- MLP0@8: 1.00 ± 0.00
  - edge from L0H1: 1.00 ± 0.00; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - V of L0H1@6 (query 8): 0.56 ± 0.39 (already in the exploration: an initial receiver)
- MLP2@8: 0.81 ± 0.04
- MLP3@8: 0.99 ± 0.00
  - edge from MLP2: 0.34 ± 0.03; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.81 ± 0.04 (already in the exploration: an initial receiver)
  - edge from L3H1: 0.22 ± 0.01; it becomes 19 receivers (12 new, 7 already in the exploration), 19 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +16.22 ± 3.12 in the original, -16.17 ± 3.19 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 12 (`<sep>`), 13 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@13 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H1@8 (query 13) | 0 | initial | 0.69 ± 0.09 | carries | 0.02 / 0.98 / 0.00 |
| MLP0@6 | 1 | MLP0 → V of L3H1@6 (query 13) | 0.46 ± 0.17 | partial | 0.03 / 0.02 / 0.95 |
| V of L3H1@6 (query 13) | 0 | initial | 0.41 ± 0.17 | partial | 0.14 / 0.06 / 0.80 |
| K of L3H1@6 (query 13) | 0 | initial | 0.31 ± 0.16 | partial | 0.22 / 0.02 / 0.77 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.00 ± 0.00 | 0.08 ± 0.03 | 0.08 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.09 ± 0.03 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.07 ± 0.06 | 0.07 ± 0.06 | 0.02 ± 0.03 |
| 3 | the shared verb (position 8) | -0.02 ± 0.01 | 0.69 ± 0.09 | 0.65 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.77 ± 0.06 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.31 ± 0.16 | 0.29 ± 0.16 | 0.00 ± 0.00 | 0.41 ± 0.17 | 0.42 ± 0.16 | 0.32 ± 0.16 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.89 ± 0.06 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.48 ± 0.18 | partial | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.05 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.21 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.81 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 13) | 0.00 ± 0.00 | +0.14 | +0.14 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 13) | 0.00 ± 0.00 | +0.10 | +0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 13) | 0.00 ± 0.00 | +0.30 | +0.62 | +0.32 | -0.00 | -0.00 | -0.00 | +0.32 | – | – | – | – | – | – |
| K of L1H1@8 (query 13) | 0.00 ± 0.00 | +1.43 | +0.95 | -0.48 | -0.00 | -0.01 | -0.02 | -0.45 | – | – | – | – | – | – |
| K of L2H0@8 (query 13) | 0.00 ± 0.00 | +1.54 | +4.92 | +3.38 | +0.00 | +0.01 | -0.01 | -1.05 | +0.47 | +1.79 | +1.76 | – | – | – |
| K of L2H1@8 (query 13) | 0.08 ± 0.03 | +2.81 | +12.93 | +10.13 | -0.00 | +0.01 | -0.02 | +1.21 | +0.35 | +5.79 | +1.93 | – | – | – |
| K of L3H0@8 (query 13) | -0.02 ± 0.01 | -3.03 | +4.94 | +7.97 | -0.00 | +0.00 | +0.01 | +2.43 | -0.02 | +1.84 | +0.79 | +1.48 | +0.40 | +0.26 |
| K of L3H1@8 (query 13) | 0.69 ± 0.09 | +7.80 | +33.45 | +25.65 | +0.00 | +0.02 | +0.01 | +4.04 | +0.04 | +10.84 | +1.49 | +1.98 | +3.16 | +3.45 |
| K of L0H0@6 (query 13) | 0.00 ± 0.00 | +0.15 | -0.05 | -0.20 | -0.20 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 13) | 0.00 ± 0.00 | +0.13 | -0.29 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 13) | 0.00 ± 0.00 | +1.06 | +0.38 | -0.67 | -0.01 | -0.00 | +0.00 | -0.65 | – | – | – | – | – | – |
| K of L1H1@6 (query 13) | 0.00 ± 0.00 | -0.10 | -1.07 | -0.97 | -0.02 | +0.03 | -0.04 | -0.92 | – | – | – | – | – | – |
| K of L2H0@6 (query 13) | 0.00 ± 0.00 | +5.04 | +5.67 | +0.63 | -0.01 | +0.02 | -0.01 | -0.75 | -0.27 | +0.03 | +1.63 | – | – | – |
| K of L2H1@6 (query 13) | 0.01 ± 0.02 | +13.03 | +8.41 | -4.63 | -0.01 | -0.12 | -0.05 | -5.42 | -0.47 | +0.15 | +0.90 | – | – | – |
| K of L3H0@6 (query 13) | 0.00 ± 0.00 | +4.35 | +4.84 | +0.49 | -0.00 | -0.01 | +0.02 | -0.16 | +0.08 | +0.02 | +0.44 | +1.33 | +0.00 | -0.95 |
| K of L3H1@6 (query 13) | 0.31 ± 0.16 | +30.12 | +17.55 | -12.56 | -0.07 | -0.12 | +0.03 | -5.20 | +0.14 | -0.03 | +0.01 | +1.10 | +0.01 | -6.90 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@6 (query 13)**: node patch 0.31 ± 0.16; attention score +30.12 in the original, +17.55 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.07 ± 0.04 | +1% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.12 ± 0.02 | +1% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.01 | -0% |
| MLP0 | 0.04 ± 0.07 | none | 0.98 / 0.00 / 0.02 | -5.20 ± 0.98 | +41% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.14 ± 0.09 | -1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.15 | +0% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.28 | -0% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.10 ± 0.20 | -9% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.01 | -0% |
| MLP2 | 0.14 ± 0.14 | none | 0.84 / 0.02 / 0.14 | -6.90 ± 0.53 | +55% |

**K of L3H1@8 (query 13)**: node patch 0.69 ± 0.09; attention score +7.80 in the original, +33.45 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.04 ± 0.36 | +16% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.06 | +0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.84 ± 0.48 | +42% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.49 ± 0.44 | +6% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.98 ± 0.18 | +8% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.16 ± 0.42 | +12% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.45 ± 0.37 | +13% |

**V of L3H1@6 (query 13)**: node patch 0.41 ± 0.17.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.37 ± 0.17 | partial | 0.19 / 0.08 / 0.73 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.04 ± 0.03 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.41 ± 0.04 | partial | 0.95 / 0.05 / 0.00 |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.81 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

**MLP0@6**: node patch 0.46 ± 0.17.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.54 ± 0.18 | carries | 0.00 / 0.03 / 0.97 |
| L0H0 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 25 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@6 (query 13): 0.31 ± 0.16
- K of L3H1@8 (query 13): 0.69 ± 0.09
- V of L3H1@6 (query 13): 0.41 ± 0.17
  - edge from MLP0: 0.37 ± 0.17; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@6: 0.46 ± 0.17
      - edge from emb: 0.54 ± 0.18; a path ends here
- MLP3@13: 0.99 ± 0.00
  - edge from L2H1: 0.41 ± 0.04; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2
  - edge from L3H1: 0.81 ± 0.04; it becomes 23 receivers (12 new, 11 already in the exploration), 20 below 0.2
    - K of L3H1@6 (query 13): 0.31 ± 0.16 (already in the exploration: an initial receiver)
    - K of L3H1@8 (query 13): 0.69 ± 0.09 (already in the exploration: an initial receiver)
    - V of L3H1@6 (query 13): 0.41 ± 0.17 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.01. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_bare_adj_into_verb_offset0_m2](paths_C3-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C3-trained_bare_adj_into_verb_offset0_m2_edges](paths_C3-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.65 ± 0.03 in the original, +8.70 ± 0.05 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.97 ± 0.01 | carries | – |
| V of L0H1@6 (query 8) | 0 | initial | 0.87 ± 0.17 | carries | – |
| MLP2@8 | 0 | initial | 0.46 ± 0.11 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.87 ± 0.17 | 0.97 ± 0.01 | 0.97 ± 0.01 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.48 ± 0.03 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.91 ± 0.11 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.01 ± 0.02 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.06 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.14 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.15 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | +0.41 | -0.10 | -0.51 | -0.51 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | +0.15 | -0.30 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | +0.85 | -0.32 | -1.18 | -0.01 | +0.00 | -0.01 | -1.15 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | +2.32 | -0.31 | -2.62 | -0.01 | +0.03 | -0.11 | -2.52 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -3.13 | -5.11 | -1.98 | -0.04 | +0.03 | +0.01 | +0.23 | -0.16 | -0.16 | -2.04 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | +1.17 | -3.30 | -4.47 | -0.06 | -0.05 | -0.05 | -5.76 | -0.72 | +0.26 | +1.66 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | +2.06 | -9.45 | -11.52 | +0.06 | +0.08 | +0.01 | -6.21 | -0.29 | +0.41 | -1.36 | -0.73 | +0.00 | -3.67 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | -8.01 | -15.40 | -7.39 | +0.00 | +0.05 | -0.05 | -6.39 | +0.76 | +0.07 | -0.72 | -2.78 | +0.00 | +0.89 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@6 (query 8)**: node patch 0.87 ± 0.17.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.87 ± 0.17 | carries | – |

**MLP0@8**: node patch 0.97 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.90 ± 0.13 | carries | – |

**MLP2@8**: node patch 0.46 ± 0.11.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | -0.02 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | -0.01 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.15 ± 0.01 | none | – |
| L3H0 | 0.14 ± 0.01 | none | – |
| L3H1 | 0.15 ± 0.01 | none | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@6 (query 8): 0.87 ± 0.17
  - edge from emb: 0.87 ± 0.17; a path ends here
- MLP0@8: 0.97 ± 0.01
  - edge from L0H1: 0.90 ± 0.13; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - V of L0H1@6 (query 8): 0.87 ± 0.17 (already in the exploration: an initial receiver)
- MLP2@8: 0.46 ± 0.11
- MLP3@8: 0.99 ± 0.00

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 8.8e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 8.9e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -16.32 ± 3.18 in the original, +16.42 ± 3.13 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 16 (`<sep>`), 17 (head-final word), 18 (head-final word), 20 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@20 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L3H1@10 (query 20) | 0 | initial | 0.26 ± 0.12 | partial | 0.83 / 0.02 / 0.16 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.03 ± 0.03 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.15 ± 0.03 |
| 3 | the shared verb (position 10) | 0.00 ± 0.00 | 0.26 ± 0.12 | 0.31 ± 0.11 | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.01 ± 0.03 | 0.31 ± 0.11 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.04 ± 0.07 | 0.04 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.20 ± 0.14 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.54 ± 0.13 | carries | 0.00 / 0.06 / 0.94 |
| All layers: K and V of all heads at the swapped word | 16 | 0.38 ± 0.16 | partial | 0.84 / 0.16 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.05 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.22 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | -0.05 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.76 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 20) | 0.00 ± 0.00 | +0.17 | +0.17 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 20) | 0.00 ± 0.00 | +0.11 | +0.11 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 20) | 0.00 ± 0.00 | +0.68 | +0.32 | -0.36 | +0.00 | +0.00 | +0.00 | -0.36 | – | – | – | – | – | – |
| K of L1H1@10 (query 20) | 0.00 ± 0.00 | +0.91 | +1.60 | +0.69 | -0.00 | +0.01 | +0.03 | +0.66 | – | – | – | – | – | – |
| K of L2H0@10 (query 20) | 0.00 ± 0.00 | +4.79 | +1.99 | -2.80 | -0.00 | -0.01 | +0.00 | +0.84 | -0.41 | -2.39 | -1.27 | – | – | – |
| K of L2H1@10 (query 20) | 0.03 ± 0.03 | +12.34 | +2.57 | -9.77 | -0.00 | -0.01 | +0.01 | -2.02 | -0.29 | -7.02 | -1.53 | – | – | – |
| K of L3H0@10 (query 20) | 0.00 ± 0.00 | +4.43 | -1.38 | -5.80 | +0.00 | -0.00 | -0.01 | -1.77 | -0.14 | -0.91 | -0.95 | -1.07 | -0.44 | -0.64 |
| K of L3H1@10 (query 20) | 0.26 ± 0.12 | +34.88 | +11.47 | -23.41 | -0.00 | -0.03 | -0.04 | -4.38 | +0.15 | -11.16 | -0.76 | -1.43 | -2.82 | -1.70 |
| K of L0H0@8 (query 20) | 0.00 ± 0.00 | -0.06 | +0.16 | +0.22 | +0.22 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 20) | 0.00 ± 0.00 | -0.31 | +0.10 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 20) | 0.00 ± 0.00 | +0.25 | +1.07 | +0.83 | +0.01 | +0.01 | +0.00 | +0.82 | – | – | – | – | – | – |
| K of L1H1@8 (query 20) | 0.00 ± 0.00 | -1.74 | -0.44 | +1.30 | +0.03 | -0.01 | +0.04 | +1.25 | – | – | – | – | – | – |
| K of L2H0@8 (query 20) | 0.00 ± 0.00 | +4.53 | +4.58 | +0.05 | +0.02 | -0.01 | +0.01 | +1.48 | +0.08 | -0.01 | -1.57 | – | – | – |
| K of L2H1@8 (query 20) | 0.02 ± 0.03 | +7.35 | +13.63 | +6.28 | +0.04 | +0.08 | +0.04 | +6.44 | -0.10 | -0.01 | -0.76 | – | – | – |
| K of L3H0@8 (query 20) | 0.00 ± 0.00 | +3.15 | +4.68 | +1.53 | +0.01 | +0.02 | -0.01 | +1.73 | +0.09 | -0.01 | -0.65 | -1.07 | -0.00 | +1.76 |
| K of L3H1@8 (query 20) | 0.04 ± 0.07 | +14.77 | +34.21 | +19.44 | +0.13 | +0.13 | -0.03 | +11.91 | -0.67 | +0.09 | -1.38 | -1.96 | -0.01 | +12.64 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@10 (query 20)**: node patch 0.26 ± 0.12; attention score +34.88 in the original, +11.47 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -4.38 ± 0.46 | +19% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.15 ± 0.05 | -1% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -11.16 ± 0.54 | +48% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.76 ± 0.23 | +3% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.43 ± 0.18 | +6% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.82 ± 0.35 | +12% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.70 ± 0.53 | +7% |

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
| L2H1 | 0.35 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.05 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.75 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

The recursion (depth at most 4) reached 32 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@10 (query 20): 0.26 ± 0.12
- MLP3@20: 0.99 ± 0.00
  - edge from L2H1: 0.35 ± 0.05; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2
  - edge from L3H1: 0.75 ± 0.04; it becomes 31 receivers (16 new, 15 already in the exploration), 30 below 0.2
    - K of L3H1@10 (query 20): 0.26 ± 0.12 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_det_verb_into_adj_offset0_m2](paths_C3-trained_det_verb_into_adj_offset0_m2.png)

![paths_C3-trained_det_verb_into_adj_offset0_m2_edges](paths_C3-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: +8.67 ± 0.04 in the original, -8.63 ± 0.04 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@10 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP2@10 | 0 | initial | 0.76 ± 0.04 | carries | – |
| V of L0H1@8 (query 10) | 0 | initial | 0.67 ± 0.37 | carries | – |
| Q of L3H0@10 | 0 | initial | 0.35 ± 0.02 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.67 ± 0.37 | 1.00 ± 0.03 | 1.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.02 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 1.00 ± 0.02 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.01 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 1.00 ± 0.00 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.18 ± 0.25 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.12 ± 0.04 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.15 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.23 ± 0.02 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | -0.07 | +0.46 | +0.54 | +0.54 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | -0.31 | +0.12 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.00 ± 0.00 | -0.55 | +0.70 | +1.25 | +0.01 | -0.00 | +0.01 | +1.23 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | -1.18 | +2.76 | +3.94 | +0.03 | -0.01 | +0.08 | +3.84 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | +6.38 | +8.80 | +2.42 | +0.00 | -0.02 | +0.01 | +1.39 | -0.73 | -0.28 | +1.77 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | -0.22 | -2.58 | -2.35 | +0.06 | +0.02 | -0.01 | -1.20 | -0.34 | +0.02 | -0.75 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | +12.69 | +6.55 | -6.14 | +0.11 | +0.05 | +0.02 | -1.73 | -0.94 | +0.11 | -0.25 | -0.98 | +0.00 | -1.45 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | -6.46 | -14.86 | -8.40 | -0.10 | -0.13 | -0.12 | +0.73 | -1.38 | -0.71 | +1.57 | -4.29 | +0.01 | -3.48 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@8 (query 10)**: node patch 0.67 ± 0.37.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.67 ± 0.37 | carries | – |

**Q of L3H0@10**: node patch 0.35 ± 0.02.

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
| MLP2 | 0.04 ± 0.00 | none | – |

**MLP0@10**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.01 ± 0.01 | none | – |
| L0H1 | 1.00 ± 0.00 | carries | – |

**MLP2@10**: node patch 0.76 ± 0.04.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.06 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.02 ± 0.00 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.35 ± 0.03 | partial | – |
| L3H0 | 0.14 ± 0.01 | none | – |
| L3H1 | 0.23 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 32 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@8 (query 10): 0.67 ± 0.37
  - edge from emb: 0.67 ± 0.37; a path ends here
- Q of L3H0@10: 0.35 ± 0.02
- MLP0@10: 1.00 ± 0.00
  - edge from L0H1: 1.00 ± 0.00; it becomes 23 receivers (16 new, 7 already in the exploration), 22 below 0.2
    - V of L0H1@8 (query 10): 0.67 ± 0.37 (already in the exploration: an initial receiver)
- MLP2@10: 0.76 ± 0.04
- MLP3@10: 0.99 ± 0.00
  - edge from MLP2: 0.35 ± 0.03; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@10: 0.76 ± 0.04 (already in the exploration: an initial receiver)
  - edge from L3H1: 0.23 ± 0.02; it becomes 23 receivers (16 new, 7 already in the exploration), 23 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.6e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +16.42 ± 3.13 in the original, -16.32 ± 3.18 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 15 (`<sep>`), 16 (head-final word), 17 (head-final word), 18 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@18 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@8 | 1 | MLP0 → V of L3H1@8 (query 18) | 0.46 ± 0.16 | partial | 0.05 / 0.02 / 0.94 |
| K of L3H1@10 (query 18) | 0 | initial | 0.42 ± 0.16 | partial | 0.64 / 0.34 / 0.02 |
| V of L3H1@8 (query 18) | 0 | initial | 0.38 ± 0.15 | partial | 0.36 / 0.08 / 0.56 |
| K of L3H1@8 (query 18) | 0 | initial | 0.29 ± 0.14 | partial | 0.50 / 0.02 / 0.48 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.02 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.04 ± 0.05 | 0.04 ± 0.05 | 0.01 ± 0.02 |
| 3 | the shared verb (position 10) | -0.01 ± 0.01 | 0.42 ± 0.16 | 0.39 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.52 ± 0.16 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.29 ± 0.14 | 0.32 ± 0.14 | 0.00 ± 0.01 | 0.38 ± 0.15 | 0.40 ± 0.15 | 0.33 ± 0.14 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.61 ± 0.18 | carries | 0.23 / 0.77 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.48 ± 0.16 | partial | 0.03 / 0.03 / 0.94 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.05 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.19 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.78 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 18) | 0.00 ± 0.00 | +0.14 | +0.14 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 18) | 0.00 ± 0.00 | +0.11 | +0.11 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 18) | 0.00 ± 0.00 | +0.35 | +0.72 | +0.37 | -0.00 | -0.00 | -0.00 | +0.37 | – | – | – | – | – | – |
| K of L1H1@10 (query 18) | 0.00 ± 0.00 | +1.85 | +1.05 | -0.80 | -0.00 | -0.01 | -0.02 | -0.77 | – | – | – | – | – | – |
| K of L2H0@10 (query 18) | 0.00 ± 0.00 | +1.79 | +4.68 | +2.89 | +0.00 | +0.01 | -0.01 | -1.01 | +0.34 | +2.00 | +1.10 | – | – | – |
| K of L2H1@10 (query 18) | 0.03 ± 0.02 | +2.72 | +12.67 | +9.95 | -0.00 | +0.01 | -0.01 | +1.26 | +0.32 | +6.20 | +1.07 | – | – | – |
| K of L3H0@10 (query 18) | -0.01 ± 0.01 | -2.16 | +4.93 | +7.09 | -0.00 | -0.00 | +0.00 | +1.78 | +0.13 | +1.41 | +0.71 | +1.08 | +0.33 | +0.93 |
| K of L3H1@10 (query 18) | 0.42 ± 0.16 | +11.43 | +35.90 | +24.47 | +0.00 | +0.02 | +0.02 | +4.33 | -0.01 | +10.26 | +0.67 | +2.34 | +3.13 | +2.93 |
| K of L0H0@8 (query 18) | 0.00 ± 0.00 | +0.13 | -0.03 | -0.15 | -0.15 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 18) | 0.00 ± 0.00 | +0.10 | -0.32 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 18) | 0.00 ± 0.00 | +1.09 | +0.23 | -0.86 | -0.01 | -0.00 | -0.00 | -0.84 | – | – | – | – | – | – |
| K of L1H1@8 (query 18) | 0.00 ± 0.00 | -0.32 | -1.70 | -1.37 | -0.03 | +0.02 | -0.04 | -1.32 | – | – | – | – | – | – |
| K of L2H0@8 (query 18) | 0.00 ± 0.00 | +4.50 | +4.55 | +0.05 | -0.02 | +0.02 | -0.01 | -1.37 | -0.14 | +0.00 | +1.51 | – | – | – |
| K of L2H1@8 (query 18) | 0.01 ± 0.02 | +14.02 | +7.61 | -6.41 | -0.02 | -0.08 | -0.04 | -7.16 | -0.15 | +0.03 | +0.42 | – | – | – |
| K of L3H0@8 (query 18) | 0.00 ± 0.00 | +4.95 | +3.50 | -1.45 | -0.01 | -0.02 | +0.01 | -1.36 | -0.11 | +0.00 | +0.58 | +1.08 | +0.00 | -1.47 |
| K of L3H1@8 (query 18) | 0.29 ± 0.14 | +34.89 | +14.75 | -20.13 | -0.07 | -0.11 | +0.04 | -10.31 | +0.37 | -0.05 | +0.08 | +1.71 | +0.01 | -10.86 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L3H1@8 (query 18)**: node patch 0.29 ± 0.14; attention score +34.89 in the original, +14.75 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.07 ± 0.04 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.11 ± 0.01 | +1% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.00 | -0% |
| MLP0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 | -10.31 ± 1.25 | +51% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.37 ± 0.08 | -2% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.05 ± 0.12 | +0% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.08 ± 0.31 | -0% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.71 ± 0.24 | -8% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.01 | -0% |
| MLP2 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 | -10.86 ± 0.59 | +54% |

**K of L3H1@10 (query 18)**: node patch 0.42 ± 0.16; attention score +11.43 in the original, +35.90 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.33 ± 0.43 | +18% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.08 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.26 ± 0.56 | +42% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.67 ± 0.38 | +3% |
| L2H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.34 ± 0.22 | +10% |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.13 ± 0.39 | +13% |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.93 ± 0.39 | +12% |

**V of L3H1@8 (query 18)**: node patch 0.38 ± 0.15.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.35 ± 0.16 | partial | 0.27 / 0.09 / 0.64 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.04 ± 0.03 | none | 1.00 / 0.00 / 0.00 |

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
| L2H1 | 0.38 ± 0.05 | partial | 0.98 / 0.02 / 0.00 |
| MLP2 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.78 ± 0.04 | carries | 0.00 / 1.00 / 0.00 |

**MLP0@8**: node patch 0.46 ± 0.16.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.54 ± 0.18 | carries | 0.03 / 0.03 / 0.94 |
| L0H0 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 33 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L3H1@8 (query 18): 0.29 ± 0.14
- K of L3H1@10 (query 18): 0.42 ± 0.16
- V of L3H1@8 (query 18): 0.38 ± 0.15
  - edge from MLP0: 0.35 ± 0.16; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@8: 0.46 ± 0.16
      - edge from emb: 0.54 ± 0.18; a path ends here
- MLP3@18: 0.99 ± 0.00
  - edge from L2H1: 0.38 ± 0.05; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2
  - edge from L3H1: 0.78 ± 0.04; it becomes 31 receivers (16 new, 15 already in the exploration), 28 below 0.2
    - K of L3H1@8 (query 18): 0.29 ± 0.14 (already in the exploration: an initial receiver)
    - K of L3H1@10 (query 18): 0.42 ± 0.16 (already in the exploration: an initial receiver)
    - V of L3H1@8 (query 18): 0.38 ± 0.15 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_det_adj_into_verb_offset0_m2](paths_C3-trained_det_adj_into_verb_offset0_m2.png)

![paths_C3-trained_det_adj_into_verb_offset0_m2_edges](paths_C3-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: -8.63 ± 0.04 in the original, +8.67 ± 0.04 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@10 | 0 | initial | 0.95 ± 0.01 | carries | – |
| V of L0H1@8 (query 10) | 0 | initial | 0.70 ± 0.30 | carries | – |
| MLP2@10 | 0 | initial | 0.34 ± 0.09 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.70 ± 0.30 | 0.96 ± 0.01 | 0.95 ± 0.01 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.98 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.47 ± 0.03 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.78 ± 0.24 | carries | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.01 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.06 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.15 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.15 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | +0.46 | -0.07 | -0.54 | -0.54 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | +0.12 | -0.31 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.00 ± 0.00 | +0.85 | -0.57 | -1.42 | -0.01 | +0.00 | -0.01 | -1.39 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | +2.39 | -0.46 | -2.85 | -0.01 | +0.02 | -0.10 | -2.75 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -2.71 | -5.09 | -2.38 | -0.04 | +0.03 | +0.01 | -0.47 | -0.03 | -0.13 | -1.91 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | +0.26 | -4.20 | -4.46 | -0.06 | -0.04 | -0.04 | -5.54 | -0.74 | +0.24 | +1.52 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | +0.94 | -10.37 | -11.31 | +0.05 | +0.05 | +0.00 | -6.91 | -0.32 | +0.37 | -1.13 | -0.68 | +0.00 | -3.06 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | -9.17 | -16.66 | -7.49 | +0.01 | +0.02 | -0.04 | -7.07 | +0.92 | +0.05 | -0.29 | -2.72 | -0.00 | +0.74 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H1@8 (query 10)**: node patch 0.70 ± 0.30.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.70 ± 0.30 | carries | – |

**MLP0@10**: node patch 0.95 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.76 ± 0.26 | carries | – |

**MLP2@10**: node patch 0.34 ± 0.09.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | -0.02 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | -0.01 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.15 ± 0.01 | none | – |
| L3H0 | 0.14 ± 0.01 | none | – |
| L3H1 | 0.14 ± 0.01 | none | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H1@8 (query 10): 0.70 ± 0.30
  - edge from emb: 0.70 ± 0.30; a path ends here
- MLP0@10: 0.95 ± 0.01
  - edge from L0H1: 0.76 ± 0.26; it becomes 23 receivers (16 new, 7 already in the exploration), 22 below 0.2
    - V of L0H1@8 (query 10): 0.70 ± 0.30 (already in the exploration: an initial receiver)
- MLP2@10: 0.34 ± 0.09
- MLP3@10: 0.99 ± 0.00

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C3-trained_det_adj_into_verb_offset0_m1](paths_C3-trained_det_adj_into_verb_offset0_m1.png)

![paths_C3-trained_det_adj_into_verb_offset0_m1_edges](paths_C3-trained_det_adj_into_verb_offset0_m1_edges.png)

## Other offsets against offset 0

Node and joint patches only. One row per patch of an initial receiver or joint set whose mean reaches 0.2 at some offset of the grid; a dash where the grid is not reported or was not run at that offset.

| Grid | Exploration | Patch | Offset 0 | Offset 50 | Offset 99 |
|---|---|---|---|---|---|
| C1 bare verb_into_adj | P-M2 | MLP3@9 | 0.97 | – | – |
| C1 bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.35 | – | – |
| C1 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.49 | – | – |
| C1 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.59 | – | – |
| C1 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.17 | – | – |
| C1 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.97 | – | – |
| C1 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.29 | – | – |
| C1 bare verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.31 | – | – |
| C1 bare verb_into_adj | P-M2 | Everything together | 1.00 | – | – |
| C1 bare verb_into_adj | P-M1 | MLP0@5 | 1.00 | – | – |
| C1 bare verb_into_adj | P-M1 | MLP2@5 | 0.57 | – | – |
| C1 bare verb_into_adj | P-M1 | MLP3@5 | 1.00 | – | – |
| C1 bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.43 | – | – |
| C1 bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | – | – |
| C1 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | – | – |
| C1 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | – | – |
| C1 bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 1.01 | – | – |
| C1 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | – | – |
| C1 bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.68 | – | – |
| C1 bare verb_into_adj | P-M1 | Everything together | 1.00 | – | – |
| C1 bare adj_into_verb | P-M2 | K of L2H1@3 (query 8) | 0.31 | – | – |
| C1 bare adj_into_verb | P-M2 | K of L2H1@5 (query 8) | 0.43 | – | – |
| C1 bare adj_into_verb | P-M2 | V of L2H1@3 (query 8) | 0.38 | – | – |
| C1 bare adj_into_verb | P-M2 | MLP3@8 | 0.98 | – | – |
| C1 bare adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.43 | – | – |
| C1 bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.43 | – | – |
| C1 bare adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.32 | – | – |
| C1 bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.38 | – | – |
| C1 bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.44 | – | – |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.54 | – | – |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.43 | – | – |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.75 | – | – |
| C1 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | – | – |
| C1 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.72 | – | – |
| C1 bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.68 | – | – |
| C1 bare adj_into_verb | P-M2 | Everything together | 1.00 | – | – |
| C1 bare adj_into_verb | P-M1 | V of L0H1@3 (query 5) | 0.54 | – | – |
| C1 bare adj_into_verb | P-M1 | MLP0@5 | 0.92 | – | – |
| C1 bare adj_into_verb | P-M1 | MLP2@5 | 0.48 | – | – |
| C1 bare adj_into_verb | P-M1 | MLP3@5 | 0.98 | – | – |
| C1 bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.92 | – | – |
| C1 bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.92 | – | – |
| C1 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.96 | – | – |
| C1 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | – | – |
| C1 bare adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.29 | – | – |
| C1 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | – | – |
| C1 bare adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.63 | – | – |
| C1 bare adj_into_verb | P-M1 | Everything together | 1.00 | – | – |
| C1 det verb_into_adj | P-M2 | MLP3@11 | 0.99 | 0.99 | 0.99 |
| C1 det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.29 | 0.25 | 0.45 |
| C1 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.46 | 0.48 | 0.46 |
| C1 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.55 | 0.50 | 0.71 |
| C1 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 1.01 | 1.02 |
| C1 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.30 | 0.31 | 0.32 |
| C1 det verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.66 | 0.67 | 0.68 |
| C1 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | MLP0@6 | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | MLP2@6 | 0.69 | 0.58 | 0.66 |
| C1 det verb_into_adj | P-M1 | MLP3@6 | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.63 | 0.31 | 0.17 |
| C1 det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 1.01 | 0.99 | 0.99 |
| C1 det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.90 | 0.64 | 0.41 |
| C1 det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M2 | K of L2H1@6 (query 11) | 0.15 | 0.22 | 0.18 |
| C1 det adj_into_verb | P-M2 | K of L3H1@4 (query 11) | 0.21 | 0.24 | 0.23 |
| C1 det adj_into_verb | P-M2 | V of L3H1@4 (query 11) | 0.30 | 0.30 | 0.29 |
| C1 det adj_into_verb | P-M2 | MLP3@11 | 0.99 | 0.99 | 0.99 |
| C1 det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.15 | 0.22 | 0.18 |
| C1 det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.16 | 0.23 | 0.17 |
| C1 det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.22 | 0.25 | 0.26 |
| C1 det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.31 | 0.31 | 0.31 |
| C1 det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.22 | 0.25 | 0.26 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.48 | 0.55 | 0.29 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.50 | 0.48 | 0.49 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 0.95 | 0.95 |
| C1 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.34 | 0.34 | 0.34 |
| C1 det adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.68 | 0.64 | 0.63 |
| C1 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | V of L0H1@4 (query 6) | 0.34 | 0.80 | 0.61 |
| C1 det adj_into_verb | P-M1 | MLP0@6 | 0.89 | 0.94 | 0.93 |
| C1 det adj_into_verb | P-M1 | MLP2@6 | 0.33 | 0.49 | 0.46 |
| C1 det adj_into_verb | P-M1 | MLP3@6 | 0.98 | 0.98 | 0.98 |
| C1 det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.90 | 0.94 | 0.93 |
| C1 det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.90 | 0.94 | 0.93 |
| C1 det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.95 | 0.96 | 0.95 |
| C1 det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.27 | 0.33 | 0.31 |
| C1 det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.39 | 0.86 | 0.64 |
| C1 det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M2 | MLP3@13 | 0.99 | 0.99 | 0.99 |
| C2 bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.37 | 0.37 | 0.25 |
| C2 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.46 | 0.42 | 0.44 |
| C2 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.57 | 0.53 | 0.43 |
| C2 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.20 | 0.20 | 0.21 |
| C2 bare verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.75 | 0.71 | 0.70 |
| C2 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | Q of L2H0@7 | 0.28 | 0.19 | 0.19 |
| C2 bare verb_into_adj | P-M1 | Q of L3H0@7 | 0.39 | 0.25 | 0.27 |
| C2 bare verb_into_adj | P-M1 | MLP0@7 | 0.77 | 0.66 | 0.42 |
| C2 bare verb_into_adj | P-M1 | MLP2@7 | 0.30 | 0.35 | 0.34 |
| C2 bare verb_into_adj | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2 bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.78 | 0.67 | 0.44 |
| C2 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 1.01 | 1.01 | 1.02 |
| C2 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M2 | K of L3H1@3 (query 12) | 0.35 | 0.36 | 0.37 |
| C2 bare adj_into_verb | P-M2 | V of L3H1@3 (query 12) | 0.40 | 0.38 | 0.37 |
| C2 bare adj_into_verb | P-M2 | MLP3@12 | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.36 | 0.38 | 0.39 |
| C2 bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.41 | 0.39 | 0.38 |
| C2 bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.37 | 0.38 | 0.40 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.15 | 0.31 | 0.35 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.53 | 0.52 | 0.52 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.25 | 0.27 | 0.27 |
| C2 bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.78 | 0.78 | 0.78 |
| C2 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | V of L0H1@3 (query 7) | 0.83 | 0.93 | 0.93 |
| C2 bare adj_into_verb | P-M1 | MLP0@7 | 0.95 | 0.95 | 0.95 |
| C2 bare adj_into_verb | P-M1 | MLP2@7 | 0.29 | 0.30 | 0.31 |
| C2 bare adj_into_verb | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.95 | 0.96 | 0.95 |
| C2 bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.95 | 0.95 | 0.95 |
| C2 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.96 | 0.96 | 0.96 |
| C2 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.49 | 0.53 | 0.54 |
| C2 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.86 | 0.93 | 0.94 |
| C2 bare adj_into_verb | P-M1 | L2H0: Q, and K and V at every source position | 0.22 | 0.25 | 0.33 |
| C2 bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M2 | K of L3H1@8 (query 12) | 0.25 | 0.24 | 0.24 |
| C3 bare verb_into_adj | P-M2 | MLP3@12 | 0.99 | 0.99 | 0.99 |
| C3 bare verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.30 | 0.29 | 0.28 |
| C3 bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.30 | 0.29 | 0.28 |
| C3 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.54 | 0.53 | 0.53 |
| C3 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.23 | 0.25 | 0.26 |
| C3 bare verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.65 | 0.67 | 0.68 |
| C3 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | V of L0H1@6 (query 8) | 0.56 | 0.19 | 0.40 |
| C3 bare verb_into_adj | P-M1 | Q of L3H0@8 | 0.29 | 0.30 | 0.31 |
| C3 bare verb_into_adj | P-M1 | MLP0@8 | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | MLP2@8 | 0.81 | 0.75 | 0.75 |
| C3 bare verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3 bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 1.00 | 0.92 | 0.99 |
| C3 bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 1.00 | 0.99 | 1.02 |
| C3 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | L1H1: Q, and K and V at every source position | 0.21 | 0.07 | 0.29 |
| C3 bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.22 | 0.20 | 0.20 |
| C3 bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M2 | K of L3H1@6 (query 11) | 0.29 | 0.28 | 0.26 |
| C3 bare adj_into_verb | P-M2 | K of L3H1@8 (query 11) | 0.65 | 0.59 | 0.54 |
| C3 bare adj_into_verb | P-M2 | V of L3H1@6 (query 11) | 0.36 | 0.35 | 0.33 |
| C3 bare adj_into_verb | P-M2 | MLP3@11 | 0.99 | 0.99 | 0.99 |
| C3 bare adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.62 | 0.56 | 0.52 |
| C3 bare adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.75 | 0.69 | 0.64 |
| C3 bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.29 | 0.30 | 0.27 |
| C3 bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.37 | 0.37 | 0.35 |
| C3 bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.31 | 0.32 | 0.29 |
| C3 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.89 | 0.85 | 0.80 |
| C3 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.49 | 0.49 | 0.49 |
| C3 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.30 | 0.28 | 0.29 |
| C3 bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.77 | 0.74 | 0.73 |
| C3 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M1 | V of L0H1@6 (query 8) | 0.87 | 0.95 | 0.93 |
| C3 bare adj_into_verb | P-M1 | MLP0@8 | 0.97 | 0.97 | 0.96 |
| C3 bare adj_into_verb | P-M1 | MLP2@8 | 0.46 | 0.59 | 0.51 |
| C3 bare adj_into_verb | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3 bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.97 | 0.97 | 0.96 |
| C3 bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.97 | 0.97 | 0.96 |
| C3 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C3 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.48 | 0.52 | 0.49 |
| C3 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.91 | 0.95 | 0.94 |
| C3 bare adj_into_verb | P-M1 | L2H0: Q, and K and V at every source position | 0.00 | 0.17 | 0.21 |
| C3 bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 bare verb_into_adj | P-M2 | K of L3H1@7 (query 12) | 0.23 | 0.20 | 0.19 |
| C4 bare verb_into_adj | P-M2 | MLP3@12 | 0.99 | 0.99 | 0.99 |
| C4 bare verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.29 | 0.27 | 0.23 |
| C4 bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.29 | 0.27 | 0.23 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.50 | 0.50 | 0.48 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.27 | 0.24 | 0.28 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 0.99 | 0.98 |
| C4 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.23 | 0.23 | 0.26 |
| C4 bare verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.69 | 0.66 | 0.69 |
| C4 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 bare adj_into_verb | P-M2 | K of L3H1@7 (query 10) | 0.58 | 0.57 | 0.55 |
| C4 bare adj_into_verb | P-M2 | V of L3H1@5 (query 10) | 0.33 | 0.32 | 0.32 |
| C4 bare adj_into_verb | P-M2 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C4 bare adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.60 | 0.59 | 0.57 |
| C4 bare adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.56 | 0.54 | 0.52 |
| C4 bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.24 | 0.21 | 0.18 |
| C4 bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.38 | 0.37 | 0.37 |
| C4 bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.29 | 0.31 | 0.28 |
| C4 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.72 | 0.75 | 0.73 |
| C4 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.49 | 0.49 | 0.50 |
| C4 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.01 |
| C4 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.24 | 0.27 | 0.24 |
| C4 bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.72 | 0.72 | 0.71 |
| C4 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 det verb_into_adj | P-M2 | K of L3H1@9 (query 16) | 0.28 | 0.26 | 0.27 |
| C4 det verb_into_adj | P-M2 | MLP3@16 | 0.99 | 0.99 | 0.99 |
| C4 det verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.33 | 0.33 | 0.32 |
| C4 det verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.33 | 0.32 | 0.32 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.50 | 0.49 | 0.49 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.21 | 0.26 | 0.28 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 1.00 | 0.99 |
| C4 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.20 | 0.22 | 0.23 |
| C4 det verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.69 | 0.71 | 0.70 |
| C4 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 det adj_into_verb | P-M2 | K of L3H1@9 (query 14) | 0.69 | 0.62 | 0.56 |
| C4 det adj_into_verb | P-M2 | V of L3H1@7 (query 14) | 0.35 | 0.33 | 0.34 |
| C4 det adj_into_verb | P-M2 | MLP3@14 | 0.99 | 0.99 | 0.99 |
| C4 det adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.69 | 0.63 | 0.57 |
| C4 det adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.65 | 0.57 | 0.52 |
| C4 det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.28 | 0.27 | 0.25 |
| C4 det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.38 | 0.37 | 0.38 |
| C4 det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.30 | 0.30 | 0.31 |
| C4 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.79 | 0.73 | 0.67 |
| C4 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.49 | 0.50 | 0.50 |
| C4 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.26 | 0.25 | 0.26 |
| C4 det adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.76 | 0.73 | 0.73 |
| C4 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 bare verb_into_adj | P-M2 | K of L3H1@9 (query 14) | 0.38 | 0.36 | 0.38 |
| C5 bare verb_into_adj | P-M2 | MLP3@14 | 0.99 | 0.99 | 0.99 |
| C5 bare verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.39 | 0.38 | 0.39 |
| C5 bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.40 | 0.38 | 0.39 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.49 | 0.49 | 0.48 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.23 | 0.27 | 0.30 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 0.99 | 0.99 |
| C5 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 bare verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.89 | 0.88 | 0.89 |
| C5 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 bare adj_into_verb | P-M2 | K of L3H1@7 (query 12) | 0.38 | 0.36 | 0.32 |
| C5 bare adj_into_verb | P-M2 | K of L3H1@9 (query 12) | 0.80 | 0.73 | 0.74 |
| C5 bare adj_into_verb | P-M2 | V of L3H1@7 (query 12) | 0.47 | 0.47 | 0.47 |
| C5 bare adj_into_verb | P-M2 | MLP3@12 | 0.99 | 0.99 | 0.99 |
| C5 bare adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.80 | 0.73 | 0.74 |
| C5 bare adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.78 | 0.71 | 0.72 |
| C5 bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.38 | 0.36 | 0.32 |
| C5 bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.47 | 0.47 | 0.47 |
| C5 bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.40 | 0.40 | 0.39 |
| C5 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.87 | 0.81 | 0.81 |
| C5 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.51 | 0.52 | 0.52 |
| C5 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.01 | 1.01 | 1.01 |
| C5 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 0.99 | 0.99 |
| C5 bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.90 | 0.89 | 0.89 |
| C5 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 det verb_into_adj | P-M2 | K of L3H1@12 (query 20) | 0.36 | 0.38 | 0.37 |
| C5 det verb_into_adj | P-M2 | MLP3@20 | 0.99 | 0.99 | 0.99 |
| C5 det verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.37 | 0.39 | 0.38 |
| C5 det verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.37 | 0.39 | 0.38 |
| C5 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.39 | 0.43 | 0.43 |
| C5 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.19 | 0.30 | 0.22 |
| C5 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 0.99 | 0.99 |
| C5 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 det verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.89 | 0.90 | 0.90 |
| C5 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 det adj_into_verb | P-M2 | K of L3H1@10 (query 18) | 0.40 | 0.43 | 0.39 |
| C5 det adj_into_verb | P-M2 | K of L3H1@12 (query 18) | 0.81 | 0.72 | 0.81 |
| C5 det adj_into_verb | P-M2 | V of L3H1@10 (query 18) | 0.47 | 0.48 | 0.48 |
| C5 det adj_into_verb | P-M2 | MLP3@18 | 0.99 | 0.99 | 0.99 |
| C5 det adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.81 | 0.72 | 0.81 |
| C5 det adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.79 | 0.70 | 0.78 |
| C5 det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.40 | 0.44 | 0.40 |
| C5 det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.48 | 0.48 | 0.48 |
| C5 det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.44 | 0.47 | 0.46 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.87 | 0.76 | 0.84 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.71 | 0.71 | 0.67 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C5 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 det adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.92 | 0.92 | 0.92 |
| C5 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M2 | K of L3H1@3 (query 15) | 0.26 | 0.30 | 0.27 |
| C1-trained bare verb_into_adj | P-M2 | MLP3@15 | 0.99 | 0.99 | 0.99 |
| C1-trained bare verb_into_adj | P-M2 | L3: K of both heads at the swapped word | 0.26 | 0.30 | 0.28 |
| C1-trained bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.57 | 0.67 | 0.63 |
| C1-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.49 | 0.49 | 0.49 |
| C1-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.82 | 0.90 | 0.85 |
| C1-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.28 | 0.29 | 0.29 |
| C1-trained bare verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.63 | 0.68 | 0.65 |
| C1-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | V of L0H1@3 (query 5) | 0.11 | 0.23 | 0.10 |
| C1-trained bare verb_into_adj | P-M1 | MLP0@5 | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | MLP2@5 | 0.56 | 0.77 | 0.72 |
| C1-trained bare verb_into_adj | P-M1 | MLP3@5 | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.37 | 0.88 | 0.49 |
| C1-trained bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 1.02 | 1.02 | 1.01 |
| C1-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.68 | 1.00 | 0.91 |
| C1-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M2 | K of L3H1@3 (query 13) | 0.22 | 0.21 | 0.26 |
| C1-trained bare adj_into_verb | P-M2 | V of L3H1@3 (query 13) | 0.36 | 0.34 | 0.34 |
| C1-trained bare adj_into_verb | P-M2 | MLP3@13 | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.23 | 0.22 | 0.27 |
| C1-trained bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.38 | 0.36 | 0.36 |
| C1-trained bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.26 | 0.24 | 0.30 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.22 | 0.13 | 0.21 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.51 | 0.51 | 0.51 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.01 |
| C1-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.34 | 0.30 | 0.33 |
| C1-trained bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.72 | 0.70 | 0.70 |
| C1-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | V of L0H1@3 (query 5) | 0.60 | 0.33 | 0.54 |
| C1-trained bare adj_into_verb | P-M1 | MLP0@5 | 0.92 | 0.91 | 0.93 |
| C1-trained bare adj_into_verb | P-M1 | MLP2@5 | 0.48 | 0.51 | 0.42 |
| C1-trained bare adj_into_verb | P-M1 | MLP3@5 | 0.98 | 0.98 | 0.98 |
| C1-trained bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.92 | 0.92 | 0.93 |
| C1-trained bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.92 | 0.92 | 0.93 |
| C1-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.96 | 0.96 | 0.96 |
| C1-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.29 | 0.26 | 0.28 |
| C1-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.69 | 0.40 | 0.65 |
| C1-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M2 | K of L3H1@4 (query 19) | 0.20 | 0.20 | 0.25 |
| C1-trained det verb_into_adj | P-M2 | MLP3@19 | 0.99 | 0.99 | 0.99 |
| C1-trained det verb_into_adj | P-M2 | L3: K of both heads at the swapped word | 0.20 | 0.20 | 0.26 |
| C1-trained det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.54 | 0.56 | 0.65 |
| C1-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.50 | 0.50 | 0.49 |
| C1-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.81 | 0.78 | 0.86 |
| C1-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.30 | 0.32 | 0.32 |
| C1-trained det verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.65 | 0.66 | 0.65 |
| C1-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | MLP0@6 | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | MLP2@6 | 0.69 | 0.58 | 0.67 |
| C1-trained det verb_into_adj | P-M1 | MLP3@6 | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.63 | 0.31 | 0.17 |
| C1-trained det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 1.01 | 1.00 | 0.99 |
| C1-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.90 | 0.64 | 0.42 |
| C1-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M2 | V of L3H1@4 (query 17) | 0.32 | 0.32 | 0.30 |
| C1-trained det adj_into_verb | P-M2 | MLP3@17 | 0.99 | 0.99 | 0.99 |
| C1-trained det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.34 | 0.34 | 0.34 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.28 | 0.33 | 0.14 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.50 | 0.51 | 0.51 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.34 | 0.33 | 0.34 |
| C1-trained det adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.69 | 0.67 | 0.65 |
| C1-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | V of L0H1@4 (query 6) | 0.34 | 0.80 | 0.61 |
| C1-trained det adj_into_verb | P-M1 | MLP0@6 | 0.89 | 0.94 | 0.93 |
| C1-trained det adj_into_verb | P-M1 | MLP2@6 | 0.33 | 0.49 | 0.46 |
| C1-trained det adj_into_verb | P-M1 | MLP3@6 | 0.98 | 0.98 | 0.98 |
| C1-trained det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.90 | 0.94 | 0.93 |
| C1-trained det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.90 | 0.94 | 0.93 |
| C1-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.95 | 0.96 | 0.95 |
| C1-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.27 | 0.33 | 0.31 |
| C1-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.39 | 0.86 | 0.65 |
| C1-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M2 | K of L3H1@7 (query 16) | 0.18 | 0.22 | 0.17 |
| C2-trained bare verb_into_adj | P-M2 | MLP3@16 | 0.99 | 0.99 | 0.99 |
| C2-trained bare verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.20 | 0.26 | 0.20 |
| C2-trained bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.21 | 0.26 | 0.20 |
| C2-trained bare verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.46 | 0.37 | 0.30 |
| C2-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.48 | 0.48 | 0.48 |
| C2-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.70 | 0.55 | 0.53 |
| C2-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.19 | 0.18 | 0.21 |
| C2-trained bare verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.76 | 0.75 | 0.71 |
| C2-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | Q of L2H0@7 | 0.28 | 0.19 | 0.19 |
| C2-trained bare verb_into_adj | P-M1 | Q of L3H0@7 | 0.39 | 0.25 | 0.27 |
| C2-trained bare verb_into_adj | P-M1 | MLP0@7 | 0.77 | 0.66 | 0.42 |
| C2-trained bare verb_into_adj | P-M1 | MLP2@7 | 0.30 | 0.35 | 0.34 |
| C2-trained bare verb_into_adj | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2-trained bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.78 | 0.67 | 0.44 |
| C2-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 1.01 | 1.01 | 1.02 |
| C2-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M2 | K of L3H1@3 (query 14) | 0.36 | 0.34 | 0.35 |
| C2-trained bare adj_into_verb | P-M2 | V of L3H1@3 (query 14) | 0.39 | 0.35 | 0.35 |
| C2-trained bare adj_into_verb | P-M2 | MLP3@14 | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.37 | 0.35 | 0.36 |
| C2-trained bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.40 | 0.37 | 0.37 |
| C2-trained bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.39 | 0.36 | 0.38 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.13 | 0.34 | 0.30 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.51 | 0.50 | 0.50 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.24 | 0.26 | 0.28 |
| C2-trained bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.77 | 0.77 | 0.76 |
| C2-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | V of L0H1@3 (query 7) | 0.83 | 0.93 | 0.93 |
| C2-trained bare adj_into_verb | P-M1 | MLP0@7 | 0.95 | 0.95 | 0.95 |
| C2-trained bare adj_into_verb | P-M1 | MLP2@7 | 0.29 | 0.30 | 0.31 |
| C2-trained bare adj_into_verb | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.95 | 0.96 | 0.95 |
| C2-trained bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.95 | 0.95 | 0.95 |
| C2-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.96 | 0.96 | 0.96 |
| C2-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.49 | 0.53 | 0.54 |
| C2-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.86 | 0.93 | 0.94 |
| C2-trained bare adj_into_verb | P-M1 | L2H0: Q, and K and V at every source position | 0.22 | 0.25 | 0.33 |
| C2-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M2 | K of L3H1@4 (query 19) | 0.15 | 0.07 | 0.21 |
| C2-trained det verb_into_adj | P-M2 | MLP3@19 | 0.99 | 0.99 | 0.99 |
| C2-trained det verb_into_adj | P-M2 | L3: K of both heads at the swapped word | 0.15 | 0.07 | 0.21 |
| C2-trained det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.46 | 0.28 | 0.61 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.45 | 0.41 | 0.41 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.77 | 0.51 | 0.90 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.23 | 0.22 | 0.25 |
| C2-trained det verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.72 | 0.72 | 0.72 |
| C2-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | Q of L2H0@8 | 0.24 | 0.15 | 0.28 |
| C2-trained det verb_into_adj | P-M1 | Q of L3H0@8 | 0.38 | 0.27 | 0.39 |
| C2-trained det verb_into_adj | P-M1 | MLP0@8 | 0.84 | 0.64 | 0.66 |
| C2-trained det verb_into_adj | P-M1 | MLP2@8 | 0.38 | 0.27 | 0.51 |
| C2-trained det verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C2-trained det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.85 | 0.66 | 0.68 |
| C2-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 1.01 | 1.01 | 1.01 |
| C2-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M2 | K of L3H1@4 (query 17) | 0.24 | 0.34 | 0.28 |
| C2-trained det adj_into_verb | P-M2 | V of L3H1@4 (query 17) | 0.33 | 0.33 | 0.31 |
| C2-trained det adj_into_verb | P-M2 | MLP3@17 | 0.99 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.08 | 0.25 | 0.02 |
| C2-trained det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.25 | 0.35 | 0.31 |
| C2-trained det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.34 | 0.34 | 0.34 |
| C2-trained det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.26 | 0.35 | 0.32 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.15 | 0.42 | 0.06 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.51 | 0.50 | 0.51 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.30 | 0.29 | 0.29 |
| C2-trained det adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.73 | 0.74 | 0.71 |
| C2-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M1 | V of L0H1@4 (query 8) | 0.78 | 0.92 | 0.64 |
| C2-trained det adj_into_verb | P-M1 | MLP0@8 | 0.94 | 0.95 | 0.92 |
| C2-trained det adj_into_verb | P-M1 | MLP2@8 | 0.25 | 0.29 | 0.24 |
| C2-trained det adj_into_verb | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.94 | 0.95 | 0.93 |
| C2-trained det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.94 | 0.95 | 0.93 |
| C2-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.96 | 0.96 | 0.94 |
| C2-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.47 | 0.54 | 0.44 |
| C2-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.80 | 0.93 | 0.65 |
| C2-trained det adj_into_verb | P-M1 | L2H0: Q, and K and V at every source position | 0.14 | 0.24 | 0.24 |
| C2-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M2 | K of L3H1@8 (query 15) | 0.23 | 0.21 | 0.24 |
| C3-trained bare verb_into_adj | P-M2 | MLP3@15 | 0.99 | 0.99 | 0.99 |
| C3-trained bare verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.27 | 0.27 | 0.28 |
| C3-trained bare verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.27 | 0.27 | 0.28 |
| C3-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.55 | 0.54 | 0.54 |
| C3-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.11 | 0.15 | 0.21 |
| C3-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.22 | 0.23 | 0.24 |
| C3-trained bare verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.70 | 0.69 | 0.72 |
| C3-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | V of L0H1@6 (query 8) | 0.56 | 0.19 | 0.40 |
| C3-trained bare verb_into_adj | P-M1 | Q of L3H0@8 | 0.29 | 0.30 | 0.31 |
| C3-trained bare verb_into_adj | P-M1 | MLP0@8 | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | MLP2@8 | 0.81 | 0.75 | 0.75 |
| C3-trained bare verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3-trained bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 1.00 | 0.92 | 0.99 |
| C3-trained bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 1.00 | 0.99 | 1.02 |
| C3-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | L1H1: Q, and K and V at every source position | 0.21 | 0.07 | 0.29 |
| C3-trained bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.22 | 0.20 | 0.20 |
| C3-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M2 | K of L3H1@6 (query 13) | 0.31 | 0.31 | 0.30 |
| C3-trained bare adj_into_verb | P-M2 | K of L3H1@8 (query 13) | 0.69 | 0.61 | 0.58 |
| C3-trained bare adj_into_verb | P-M2 | V of L3H1@6 (query 13) | 0.41 | 0.38 | 0.38 |
| C3-trained bare adj_into_verb | P-M2 | MLP3@13 | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.65 | 0.56 | 0.54 |
| C3-trained bare adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.77 | 0.70 | 0.67 |
| C3-trained bare adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.29 | 0.32 | 0.30 |
| C3-trained bare adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.42 | 0.40 | 0.40 |
| C3-trained bare adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.32 | 0.35 | 0.32 |
| C3-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.89 | 0.84 | 0.79 |
| C3-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.48 | 0.49 | 0.49 |
| C3-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.21 | 0.22 | 0.20 |
| C3-trained bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.81 | 0.78 | 0.78 |
| C3-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | V of L0H1@6 (query 8) | 0.87 | 0.95 | 0.93 |
| C3-trained bare adj_into_verb | P-M1 | MLP0@8 | 0.97 | 0.97 | 0.96 |
| C3-trained bare adj_into_verb | P-M1 | MLP2@8 | 0.46 | 0.59 | 0.51 |
| C3-trained bare adj_into_verb | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.97 | 0.97 | 0.96 |
| C3-trained bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.97 | 0.97 | 0.96 |
| C3-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.48 | 0.52 | 0.49 |
| C3-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.91 | 0.95 | 0.94 |
| C3-trained bare adj_into_verb | P-M1 | L2H0: Q, and K and V at every source position | 0.00 | 0.17 | 0.21 |
| C3-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M2 | K of L3H1@10 (query 20) | 0.26 | 0.29 | 0.32 |
| C3-trained det verb_into_adj | P-M2 | MLP3@20 | 0.99 | 0.99 | 0.99 |
| C3-trained det verb_into_adj | P-M2 | L3: K of both heads at the shared verb | 0.31 | 0.34 | 0.36 |
| C3-trained det verb_into_adj | P-M2 | L3: K and V of both heads at the shared verb | 0.31 | 0.34 | 0.36 |
| C3-trained det verb_into_adj | P-M2 | L3: K and V of both heads at the swapped word | 0.20 | 0.14 | 0.21 |
| C3-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.54 | 0.54 | 0.53 |
| C3-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.38 | 0.29 | 0.41 |
| C3-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.22 | 0.21 | 0.23 |
| C3-trained det verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.76 | 0.75 | 0.74 |
| C3-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | V of L0H1@8 (query 10) | 0.67 | 0.42 | 0.88 |
| C3-trained det verb_into_adj | P-M1 | Q of L3H0@10 | 0.35 | 0.32 | 0.34 |
| C3-trained det verb_into_adj | P-M1 | MLP0@10 | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | MLP2@10 | 0.76 | 0.73 | 0.78 |
| C3-trained det verb_into_adj | P-M1 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C3-trained det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 1.00 | 0.98 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 1.00 | 0.98 | 1.02 |
| C3-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | L1H1: Q, and K and V at every source position | 0.18 | 0.14 | 0.70 |
| C3-trained det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.23 | 0.20 | 0.21 |
| C3-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M2 | K of L3H1@8 (query 18) | 0.29 | 0.31 | 0.30 |
| C3-trained det adj_into_verb | P-M2 | K of L3H1@10 (query 18) | 0.42 | 0.51 | 0.40 |
| C3-trained det adj_into_verb | P-M2 | V of L3H1@8 (query 18) | 0.38 | 0.37 | 0.36 |
| C3-trained det adj_into_verb | P-M2 | MLP3@18 | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M2 | L3: K of both heads at the shared verb | 0.39 | 0.47 | 0.37 |
| C3-trained det adj_into_verb | P-M2 | L3: K and V of both heads at the shared verb | 0.52 | 0.60 | 0.49 |
| C3-trained det adj_into_verb | P-M2 | L3: K of both heads at the swapped word | 0.32 | 0.34 | 0.33 |
| C3-trained det adj_into_verb | P-M2 | L3: V of both heads at the swapped word | 0.40 | 0.39 | 0.38 |
| C3-trained det adj_into_verb | P-M2 | L3: K and V of both heads at the swapped word | 0.33 | 0.35 | 0.34 |
| C3-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.61 | 0.70 | 0.59 |
| C3-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.48 | 0.48 | 0.48 |
| C3-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.19 | 0.21 | 0.22 |
| C3-trained det adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.78 | 0.78 | 0.76 |
| C3-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | V of L0H1@8 (query 10) | 0.70 | 0.92 | 0.57 |
| C3-trained det adj_into_verb | P-M1 | MLP0@10 | 0.95 | 0.96 | 0.95 |
| C3-trained det adj_into_verb | P-M1 | MLP2@10 | 0.34 | 0.43 | 0.26 |
| C3-trained det adj_into_verb | P-M1 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.96 | 0.96 | 0.95 |
| C3-trained det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.95 | 0.96 | 0.95 |
| C3-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.98 | 0.98 | 0.98 |
| C3-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | All layers: Q of all heads at the reading position | 0.47 | 0.50 | 0.44 |
| C3-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.78 | 0.93 | 0.68 |
| C3-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |

## Construction checks

All reported grids pass within 0.001.

| Grid | P-M2: own input (0) | P-M2: layer 0 K, V at the shared verb (0) | P-M1: own input (0) | P-M1: layer 0 K, V at the shared verb (0) | P-M1: everything together (1) |
|---|---|---|---|---|---|
| C1_bare_verb_into_adj_offset0 | 2.9e-07 | 2.9e-07 | 9.3e-08 | 9.3e-08 | 1.0000 to 1.0000 |
| C1_bare_adj_into_verb_offset0 | 1e-06 | 1e-06 | 9.6e-08 | 9.6e-08 | 1.0000 to 1.0000 |
| C1_det_verb_into_adj_offset0 | 2.7e-07 | 2.2e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C1_det_verb_into_adj_offset50 | 2.4e-07 | 1.8e-07 | 9.8e-08 | 9.8e-08 | 1.0000 to 1.0000 |
| C1_det_verb_into_adj_offset99 | 3.5e-07 | 2.8e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C1_det_adj_into_verb_offset0 | 4.5e-07 | 4.5e-07 | 6.7e-08 | 1.1e-07 | 1.0000 to 1.0000 |
| C1_det_adj_into_verb_offset50 | 6.3e-07 | 6.4e-07 | 8.6e-08 | 9.6e-08 | 1.0000 to 1.0000 |
| C1_det_adj_into_verb_offset99 | 1.5e-06 | 1.5e-06 | 9e-08 | 1.1e-07 | 1.0000 to 1.0000 |
| C2_bare_verb_into_adj_offset0 | 2.8e-07 | 2.8e-07 | 1.1e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2_bare_verb_into_adj_offset50 | 2.4e-07 | 2.8e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C2_bare_verb_into_adj_offset99 | 3e-07 | 2.5e-07 | 9.2e-08 | 9.1e-08 | 1.0000 to 1.0000 |
| C2_bare_adj_into_verb_offset0 | 3.4e-07 | 3.8e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2_bare_adj_into_verb_offset50 | 2.6e-07 | 2.8e-07 | 1.2e-07 | 9.9e-08 | 1.0000 to 1.0000 |
| C2_bare_adj_into_verb_offset99 | 2.9e-07 | 2.9e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C3_bare_verb_into_adj_offset0 | 3e-07 | 2.6e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C3_bare_verb_into_adj_offset50 | 3.1e-07 | 3.1e-07 | 8.9e-08 | 1.1e-07 | 1.0000 to 1.0000 |
| C3_bare_verb_into_adj_offset99 | 3.3e-07 | 3.1e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C3_bare_adj_into_verb_offset0 | 6.8e-07 | 6.8e-07 | 8.8e-08 | 8.9e-08 | 1.0000 to 1.0000 |
| C3_bare_adj_into_verb_offset50 | 2.7e-07 | 2.3e-07 | 1.3e-07 | 9.1e-08 | 1.0000 to 1.0000 |
| C3_bare_adj_into_verb_offset99 | 5.9e-07 | 5.9e-07 | 9.2e-08 | 9.2e-08 | 1.0000 to 1.0000 |
| C4_bare_verb_into_adj_offset0 | 3.2e-07 | 2.8e-07 | – | – | – |
| C4_bare_verb_into_adj_offset50 | 3.5e-07 | 3.5e-07 | – | – | – |
| C4_bare_verb_into_adj_offset99 | 3.5e-07 | 3.5e-07 | – | – | – |
| C4_bare_adj_into_verb_offset0 | 3.2e-07 | 2.9e-07 | – | – | – |
| C4_bare_adj_into_verb_offset50 | 3e-07 | 3e-07 | – | – | – |
| C4_bare_adj_into_verb_offset99 | 2.5e-07 | 2.5e-07 | – | – | – |
| C4_det_verb_into_adj_offset0 | 1.7e-07 | 3.1e-07 | – | – | – |
| C4_det_verb_into_adj_offset50 | 1.7e-07 | 1.7e-07 | – | – | – |
| C4_det_verb_into_adj_offset99 | 7e-08 | 1.7e-07 | – | – | – |
| C4_det_adj_into_verb_offset0 | 1.4e-07 | 2.2e-07 | – | – | – |
| C4_det_adj_into_verb_offset50 | 1.3e-07 | 2.6e-07 | – | – | – |
| C4_det_adj_into_verb_offset99 | 1.2e-07 | 2.1e-07 | – | – | – |
| C5_bare_verb_into_adj_offset0 | 1.8e-07 | 1.5e-07 | – | – | – |
| C5_bare_verb_into_adj_offset50 | 1.4e-07 | 1.9e-07 | – | – | – |
| C5_bare_verb_into_adj_offset99 | 1.3e-07 | 2.1e-07 | – | – | – |
| C5_bare_adj_into_verb_offset0 | 3e-07 | 3e-07 | – | – | – |
| C5_bare_adj_into_verb_offset50 | 3.2e-07 | 3.5e-07 | – | – | – |
| C5_bare_adj_into_verb_offset99 | 3e-07 | 3e-07 | – | – | – |
| C5_det_verb_into_adj_offset0 | 1.3e-07 | 1.8e-07 | – | – | – |
| C5_det_verb_into_adj_offset50 | 1.1e-07 | 1.4e-07 | – | – | – |
| C5_det_verb_into_adj_offset99 | 1.4e-07 | 2e-07 | – | – | – |
| C5_det_adj_into_verb_offset0 | 1.8e-07 | 2.3e-07 | – | – | – |
| C5_det_adj_into_verb_offset50 | 2.6e-07 | 1.9e-07 | – | – | – |
| C5_det_adj_into_verb_offset99 | 1.6e-07 | 1.6e-07 | – | – | – |
| C1-trained_bare_verb_into_adj_offset0 | 1.7e-07 | 1.7e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_verb_into_adj_offset50 | 1.1e-07 | 2.6e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_verb_into_adj_offset99 | 1.2e-07 | 2.2e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset0 | 3.4e-07 | 3.4e-07 | 1.1e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset50 | 3.2e-07 | 2.8e-07 | 8.7e-08 | 8.7e-08 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset99 | 3.3e-07 | 2.8e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset0 | 8.9e-08 | 1.8e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset50 | 1.5e-07 | 1.8e-07 | 9.8e-08 | 9.8e-08 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset99 | 1.4e-07 | 2.6e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset0 | 1.5e-07 | 2e-07 | 6.7e-08 | 1.1e-07 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset50 | 1.8e-07 | 1.6e-07 | 8.6e-08 | 9.6e-08 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset99 | 2.2e-07 | 1.8e-07 | 9e-08 | 1.1e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset0 | 2e-07 | 2.3e-07 | 1.1e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset50 | 1.5e-07 | 1.4e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset99 | 9.6e-08 | 1.8e-07 | 9.2e-08 | 9.1e-08 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset0 | 1.6e-07 | 1.5e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset50 | 1.5e-07 | 1.5e-07 | 1.2e-07 | 9.9e-08 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset99 | 1.3e-07 | 1.7e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset0 | 1.3e-07 | 1.5e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset50 | 1e-07 | 1.8e-07 | 1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset99 | 1.3e-07 | 1.6e-07 | 1.1e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset0 | 2.4e-07 | 2.2e-07 | 8.7e-08 | 8.7e-08 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset50 | 1.6e-07 | 1.4e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset99 | 1.2e-07 | 2.1e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset0 | 1.3e-07 | 1.9e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset50 | 1.8e-07 | 1.6e-07 | 8.9e-08 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset99 | 1.8e-07 | 1.7e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset0 | 3.1e-07 | 2.8e-07 | 8.8e-08 | 8.9e-08 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset50 | 3.5e-07 | 3.5e-07 | 1.3e-07 | 9.1e-08 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset99 | 2.6e-07 | 2.6e-07 | 9.2e-08 | 9.2e-08 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset0 | 1.7e-07 | 2e-07 | 9.6e-08 | 1.4e-07 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset50 | 1.4e-07 | 1.7e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset99 | 3.2e-07 | 1.4e-07 | 1e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset0 | 1.3e-07 | 2e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset50 | 1.5e-07 | 2e-07 | 8.9e-08 | 9.8e-08 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset99 | 1.8e-07 | 2.2e-07 | 9.3e-08 | 9.3e-08 | 1.0000 to 1.0000 |
