# Experiment 5, seed 42: path patching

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

Unpatched value of the measurement before it is normalized: -15.93 ± 1.96 in the original, +15.80 ± 2.21 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 7 (`<sep>`), 9 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@9 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.01 ± 0.02 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.03 ± 0.03 | 0.05 ± 0.03 | 0.19 ± 0.11 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.01 ± 0.03 | 0.19 ± 0.11 |
| 2 | the swapped word (position 3) | 0.03 ± 0.03 | 0.04 ± 0.04 | 0.19 ± 0.09 | 0.00 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.54 ± 0.08 |
| 3 | the shared verb (position 5) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.01 ± 0.03 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.13 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.32 ± 0.15 | partial | 0.52 / 0.02 / 0.47 |
| All layers: K and V of all heads at the swapped word | 16 | 0.81 ± 0.08 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.93 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.22 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.34 ± 0.04 | partial | 0.98 / 0.02 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.20 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 9) | 0.00 ± 0.00 | -0.01 | -0.01 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 9) | 0.00 ± 0.00 | +0.29 | +0.29 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 9) | 0.00 ± 0.00 | -0.22 | +0.69 | +0.92 | -0.00 | +0.04 | +0.03 | +0.86 | – | – | – | – | – | – |
| K of L1H1@5 (query 9) | 0.00 ± 0.00 | +0.12 | +0.08 | -0.04 | -0.00 | -0.00 | -0.01 | -0.03 | – | – | – | – | – | – |
| K of L2H0@5 (query 9) | 0.03 ± 0.03 | +10.73 | +5.24 | -5.48 | +0.00 | +0.06 | +0.03 | +0.27 | -3.19 | -0.49 | -2.43 | – | – | – |
| K of L2H1@5 (query 9) | 0.05 ± 0.03 | +9.71 | +4.49 | -5.22 | -0.00 | +0.04 | +0.01 | -2.35 | -2.39 | -0.10 | -0.69 | – | – | – |
| K of L3H0@5 (query 9) | 0.00 ± 0.00 | -0.62 | -3.12 | -2.50 | -0.00 | -0.00 | -0.01 | -0.05 | -0.49 | -0.76 | -0.14 | -0.88 | -0.00 | -0.43 |
| K of L3H1@5 (query 9) | 0.01 ± 0.02 | +10.97 | +6.81 | -4.16 | +0.00 | +0.02 | -0.00 | +0.38 | -2.36 | -1.30 | -0.21 | +0.01 | +0.02 | -0.51 |
| K of L0H0@3 (query 9) | 0.00 ± 0.00 | -0.35 | -0.05 | +0.30 | +0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 9) | 0.00 ± 0.00 | -0.08 | +0.24 | +0.33 | +0.33 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 9) | 0.00 ± 0.00 | -1.49 | -1.14 | +0.34 | -0.00 | +0.04 | +0.01 | +0.29 | – | – | – | – | – | – |
| K of L1H1@3 (query 9) | 0.00 ± 0.00 | +0.17 | +0.29 | +0.11 | -0.00 | -0.00 | -0.00 | +0.13 | – | – | – | – | – | – |
| K of L2H0@3 (query 9) | 0.03 ± 0.03 | +6.21 | +11.76 | +5.55 | +0.01 | +0.11 | +0.05 | +1.15 | +0.06 | +2.35 | +1.15 | – | – | – |
| K of L2H1@3 (query 9) | 0.04 ± 0.04 | +6.70 | +11.26 | +4.56 | -0.02 | +0.07 | +0.01 | +1.15 | +0.02 | +1.19 | +1.56 | – | – | – |
| K of L3H0@3 (query 9) | 0.00 ± 0.00 | +0.25 | -0.45 | -0.70 | +0.01 | -0.01 | +0.00 | -0.75 | -0.00 | -0.10 | -1.01 | -0.00 | -0.00 | +1.46 |
| K of L3H1@3 (query 9) | 0.02 ± 0.03 | +1.87 | +11.96 | +10.09 | +0.05 | +0.03 | +0.01 | +3.58 | -0.02 | +0.28 | -0.36 | -0.00 | -0.01 | +6.70 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@9**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.16 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.24 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.20 ± 0.05 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@9: 0.98 ± 0.00
  - edge from L2H1: 0.24 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): L3H1 → MLP3@9 0.199 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 4.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_bare_verb_into_adj_offset0_m2](paths_C1_bare_verb_into_adj_offset0_m2.png)

![paths_C1_bare_verb_into_adj_offset0_m2_edges](paths_C1_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: +10.13 ± 0.08 in the original, -8.94 ± 0.03 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@5 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@5 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP2@5 | 0 | initial | 0.43 ± 0.06 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.03 | 0.01 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.70 ± 0.03 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.36 ± 0.34 | partial | – |
| L0H1: Q, and K and V at every source position | 7 | 0.06 ± 0.12 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.04 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.03 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.06 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.24 ± 0.02 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | -0.33 | -0.04 | +0.30 | +0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | -0.14 | +0.32 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | 0.00 ± 0.00 | -7.17 | -2.06 | +5.11 | -0.00 | +0.09 | +0.01 | +4.95 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | -0.72 | +0.19 | +0.91 | +0.01 | +0.00 | -0.00 | +0.89 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | +7.09 | +10.10 | +3.01 | +0.14 | -0.13 | -0.06 | +10.81 | -0.11 | -2.45 | -4.51 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | -5.13 | -3.54 | +1.59 | -0.08 | -0.01 | +0.06 | +4.82 | -0.05 | -0.11 | -2.40 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | -0.06 | -1.32 | -1.26 | -0.03 | -0.01 | -0.03 | -1.16 | -0.01 | +0.28 | -1.78 | +0.01 | +0.00 | +1.82 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | +2.00 | +16.47 | +14.47 | +0.04 | +0.02 | +0.00 | +4.27 | -0.15 | -0.13 | -2.13 | +0.02 | -0.01 | +13.12 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@5**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.34 ± 0.33 | partial | – |
| L0H1 | 0.06 ± 0.11 | none | – |

**MLP2@5**: node patch 0.43 ± 0.06.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.02 ± 0.02 | none | – |
| L1H0 | 0.05 ± 0.01 | none | – |
| L1H1 | -0.02 ± 0.00 | none | – |
| MLP1 | -0.01 ± 0.01 | none | – |
| L2H0 | 0.02 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@5**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.05 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | -0.05 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.40 ± 0.05 | partial | – |
| L3H0 | 0.06 ± 0.00 | none | – |
| L3H1 | 0.24 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@5: 1.00 ± 0.00
  - edge from L0H0: 0.34 ± 0.33; it becomes 13 receivers (6 new, 7 already in the exploration), 13 below 0.2
- MLP2@5: 0.43 ± 0.06
- MLP3@5: 1.00 ± 0.00
  - edge from MLP2: 0.40 ± 0.05; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@5: 0.43 ± 0.06 (already in the exploration: an initial receiver)
  - edge from L3H1: 0.24 ± 0.02; it becomes 13 receivers (6 new, 7 already in the exploration), 13 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.80 ± 2.21 in the original, -15.93 ± 1.96 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 7 (`<sep>`), 8 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.04 ± 0.02 | 0.07 ± 0.02 | 0.12 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.13 ± 0.05 |
| 2 | the swapped word (position 3) | 0.01 ± 0.01 | 0.03 ± 0.03 | 0.05 ± 0.04 | 0.04 ± 0.05 | 0.12 ± 0.08 | 0.35 ± 0.12 | 0.33 ± 0.10 |
| 3 | the shared verb (position 5) | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.10 ± 0.04 | 0.10 ± 0.04 | 0.00 ± 0.00 | 0.05 ± 0.05 | 0.05 ± 0.05 | 0.10 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.23 ± 0.07 | partial | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.59 ± 0.15 | carries | 0.03 / 0.14 / 0.83 |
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
| L2H0: Q, and K and V at every source position | 11 | 0.25 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.40 ± 0.06 | partial | 0.94 / 0.06 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.26 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 8) | 0.00 ± 0.00 | -0.01 | -0.01 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 8) | 0.00 ± 0.00 | +0.28 | +0.28 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 8) | 0.00 ± 0.00 | +0.62 | -0.19 | -0.81 | -0.00 | -0.03 | -0.03 | -0.74 | – | – | – | – | – | – |
| K of L1H1@5 (query 8) | 0.00 ± 0.00 | +0.09 | +0.11 | +0.03 | -0.00 | +0.01 | +0.01 | +0.02 | – | – | – | – | – | – |
| K of L2H0@5 (query 8) | 0.04 ± 0.02 | +1.97 | +8.30 | +6.33 | +0.00 | -0.03 | -0.01 | +0.31 | +2.73 | +0.75 | +2.32 | – | – | – |
| K of L2H1@5 (query 8) | 0.07 ± 0.02 | +3.92 | +9.46 | +5.54 | -0.00 | -0.01 | -0.01 | +2.41 | +1.75 | +0.42 | +0.70 | – | – | – |
| K of L3H0@5 (query 8) | 0.00 ± 0.00 | -4.47 | -1.01 | +3.46 | -0.00 | +0.00 | +0.00 | +0.31 | +0.50 | +0.65 | -0.04 | +0.71 | +0.00 | +0.85 |
| K of L3H1@5 (query 8) | 0.02 ± 0.01 | +6.43 | +9.74 | +3.31 | +0.00 | -0.01 | +0.00 | -0.31 | +1.61 | +0.96 | -0.09 | +0.48 | -0.01 | +0.72 |
| K of L0H0@3 (query 8) | 0.00 ± 0.00 | -0.05 | -0.36 | -0.31 | -0.31 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 8) | 0.00 ± 0.00 | +0.24 | -0.07 | -0.30 | -0.30 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 8) | 0.00 ± 0.00 | -1.04 | -1.35 | -0.31 | +0.01 | -0.05 | -0.01 | -0.26 | – | – | – | – | – | – |
| K of L1H1@3 (query 8) | 0.00 ± 0.00 | +0.29 | +0.18 | -0.11 | +0.00 | +0.01 | +0.00 | -0.12 | – | – | – | – | – | – |
| K of L2H0@3 (query 8) | 0.01 ± 0.01 | +9.57 | +6.08 | -3.49 | +0.04 | -0.06 | -0.01 | +0.42 | -0.11 | -3.20 | -1.35 | – | – | – |
| K of L2H1@3 (query 8) | 0.03 ± 0.03 | +10.42 | +6.81 | -3.61 | +0.05 | -0.03 | +0.01 | -1.27 | -0.07 | -1.51 | -1.37 | – | – | – |
| K of L3H0@3 (query 8) | 0.00 ± 0.00 | -1.27 | +0.13 | +1.39 | -0.01 | +0.01 | -0.01 | +0.59 | +0.01 | +0.27 | +1.02 | +0.00 | +0.00 | -0.27 |
| K of L3H1@3 (query 8) | 0.10 ± 0.04 | +11.22 | +0.97 | -10.25 | -0.04 | -0.02 | -0.00 | -4.00 | +0.01 | -0.62 | +0.84 | -0.00 | +0.00 | -6.49 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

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
| L2H0 | 0.19 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.29 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.09 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.25 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@8: 0.99 ± 0.00
  - edge from L2H1: 0.29 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2
  - edge from L3H1: 0.25 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): L2H0 → MLP3@8 0.193 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_bare_adj_into_verb_offset0_m2](paths_C1_bare_adj_into_verb_offset0_m2.png)

![paths_C1_bare_adj_into_verb_offset0_m2_edges](paths_C1_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: -8.94 ± 0.03 in the original, +10.13 ± 0.08 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@5 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@5 | 0 | initial | 0.99 ± 0.01 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.12 | 0.03 ± 0.02 | 0.99 ± 0.01 | 0.99 ± 0.01 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.10 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.13 ± 0.14 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.03 ± 0.02 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.10 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | -0.04 | -0.33 | -0.30 | -0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | +0.32 | -0.14 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | 0.00 ± 0.00 | -2.87 | -8.03 | -5.16 | -0.01 | -0.16 | -0.02 | -5.04 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | +0.08 | -0.53 | -0.61 | -0.01 | -0.01 | +0.00 | -0.60 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | -3.19 | -11.37 | -8.18 | +0.08 | -0.40 | -0.18 | -2.32 | -0.03 | -4.30 | -1.12 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | -1.02 | -0.58 | +0.44 | +0.07 | -0.05 | -0.08 | -0.81 | -0.00 | -1.37 | +2.94 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | +1.70 | -8.69 | -10.39 | -0.01 | -0.08 | -0.04 | -2.88 | +0.00 | +0.08 | -2.32 | +0.00 | +0.02 | -5.94 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | -10.30 | -17.09 | -6.79 | -0.00 | -0.14 | -0.03 | +0.20 | +0.02 | +1.69 | -6.13 | -0.00 | -0.03 | -3.67 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@5**: node patch 0.99 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.12 ± 0.13 | none | – |
| L0H1 | 0.03 ± 0.02 | none | – |

**MLP3@5**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.11 ± 0.02 | none | – |
| L3H0 | -0.01 ± 0.00 | none | – |
| L3H1 | 0.09 ± 0.01 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@5: 0.99 ± 0.01
- MLP3@5: 0.99 ± 0.00

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.2e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -16.01 ± 1.93 in the original, +15.88 ± 2.19 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 8 (`<sep>`), 9 (head-final word), 11 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@11 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 2 | the shared verb (position 6) | 0.04 ± 0.03 | 0.06 ± 0.04 | 0.27 ± 0.11 | 0.00 ± 0.02 | 0.01 ± 0.02 | 0.01 ± 0.03 | 0.27 ± 0.11 |
| 2 | the swapped word (position 4) | 0.03 ± 0.02 | 0.04 ± 0.03 | 0.17 ± 0.09 | 0.01 ± 0.01 | 0.01 ± 0.00 | 0.01 ± 0.02 | 0.53 ± 0.07 |
| 3 | the shared verb (position 6) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.01 ± 0.02 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.13 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.43 ± 0.13 | partial | 0.17 / 0.02 / 0.81 |
| All layers: K and V of all heads at the swapped word | 16 | 0.81 ± 0.07 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.98 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.02 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.02 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.22 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.36 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.20 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 11) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 11) | 0.00 ± 0.00 | +0.29 | +0.29 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 11) | 0.00 ± 0.00 | -0.63 | -0.02 | +0.62 | -0.00 | +0.03 | +0.03 | +0.56 | – | – | – | – | – | – |
| K of L1H1@6 (query 11) | 0.00 ± 0.00 | +0.20 | +0.14 | -0.06 | -0.00 | -0.00 | -0.01 | -0.04 | – | – | – | – | – | – |
| K of L2H0@6 (query 11) | 0.04 ± 0.03 | +10.58 | +2.74 | -7.83 | +0.00 | +0.04 | +0.02 | -0.70 | -4.62 | -0.52 | -2.33 | – | – | – |
| K of L2H1@6 (query 11) | 0.06 ± 0.04 | +10.21 | +4.16 | -6.05 | -0.00 | +0.03 | +0.01 | -2.11 | -2.95 | -0.25 | -1.03 | – | – | – |
| K of L3H0@6 (query 11) | 0.00 ± 0.00 | -1.16 | -2.98 | -1.82 | +0.00 | -0.00 | -0.01 | +0.30 | +0.54 | -0.81 | +0.08 | -1.03 | +0.04 | -1.15 |
| K of L3H1@6 (query 11) | 0.01 ± 0.02 | +11.04 | +6.64 | -4.41 | +0.00 | +0.02 | -0.00 | +0.60 | -2.24 | -1.30 | -0.58 | -0.09 | +0.07 | -0.66 |
| K of L0H0@4 (query 11) | 0.00 ± 0.00 | -0.36 | -0.05 | +0.31 | +0.31 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 11) | 0.00 ± 0.00 | -0.07 | +0.29 | +0.36 | +0.36 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 11) | 0.00 ± 0.00 | -1.38 | -1.40 | -0.01 | -0.00 | +0.04 | +0.02 | -0.06 | – | – | – | – | – | – |
| K of L1H1@4 (query 11) | 0.00 ± 0.00 | +0.26 | +0.37 | +0.11 | -0.00 | -0.00 | -0.00 | +0.12 | – | – | – | – | – | – |
| K of L2H0@4 (query 11) | 0.03 ± 0.02 | +6.99 | +11.91 | +4.93 | +0.01 | +0.08 | +0.02 | +0.85 | +0.02 | +2.03 | +1.41 | – | – | – |
| K of L2H1@4 (query 11) | 0.04 ± 0.03 | +6.69 | +11.33 | +4.64 | -0.01 | +0.06 | -0.00 | +1.71 | +0.00 | +1.05 | +1.45 | – | – | – |
| K of L3H0@4 (query 11) | 0.00 ± 0.00 | -0.21 | -1.27 | -1.06 | +0.01 | -0.01 | +0.01 | -1.31 | +0.01 | -0.04 | -0.73 | -0.00 | -0.02 | +1.20 |
| K of L3H1@4 (query 11) | 0.02 ± 0.03 | +2.70 | +12.12 | +9.42 | +0.05 | +0.02 | +0.00 | +3.39 | -0.01 | +0.27 | -0.40 | -0.00 | -0.05 | +6.70 |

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
| L2H0 | 0.16 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.25 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.19 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@11: 0.99 ± 0.00
  - edge from L2H1: 0.25 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): L3H1 → MLP3@11 0.193 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.5e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_det_verb_into_adj_offset0_m2](paths_C1_det_verb_into_adj_offset0_m2.png)

![paths_C1_det_verb_into_adj_offset0_m2_edges](paths_C1_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: +10.25 ± 0.07 in the original, -9.00 ± 0.03 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP2@6 | 0 | initial | 0.37 ± 0.06 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.97 ± 0.13 | 1.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.66 ± 0.04 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.17 ± 0.22 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.02 ± 0.12 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.02 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.03 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.05 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.24 ± 0.02 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | -0.35 | -0.04 | +0.31 | +0.31 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | -0.12 | +0.32 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | 0.00 ± 0.00 | -7.54 | -2.40 | +5.14 | -0.01 | +0.08 | +0.02 | +5.00 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | -0.82 | +0.18 | +1.00 | +0.01 | +0.00 | -0.00 | +0.99 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | +7.83 | +11.10 | +3.27 | +0.15 | -0.14 | -0.04 | +11.47 | -0.06 | -2.50 | -5.07 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | -4.81 | -3.39 | +1.42 | -0.06 | -0.01 | +0.07 | +5.01 | -0.02 | -0.20 | -2.86 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | +0.25 | -1.68 | -1.92 | -0.03 | -0.01 | -0.01 | -1.01 | -0.01 | +0.13 | -1.84 | +0.03 | +0.04 | +1.10 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | +2.83 | +16.47 | +13.64 | +0.04 | +0.04 | +0.01 | +4.98 | -0.08 | +0.11 | -2.36 | +0.04 | -0.06 | +11.86 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.16 ± 0.22 | none | – |
| L0H1 | 0.02 ± 0.12 | none | – |

**MLP2@6**: node patch 0.37 ± 0.06.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.01 ± 0.02 | none | – |
| L1H0 | 0.03 ± 0.00 | none | – |
| L1H1 | -0.03 ± 0.00 | none | – |
| MLP1 | -0.02 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.02 ± 0.00 | none | – |
| L2H0 | -0.03 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.35 ± 0.05 | partial | – |
| L3H0 | 0.05 ± 0.00 | none | – |
| L3H1 | 0.24 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@6: 1.00 ± 0.00
- MLP2@6: 0.37 ± 0.06
- MLP3@6: 1.00 ± 0.00
  - edge from MLP2: 0.35 ± 0.05; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@6: 0.37 ± 0.06 (already in the exploration: an initial receiver)
  - edge from L3H1: 0.24 ± 0.02; it becomes 15 receivers (8 new, 7 already in the exploration), 15 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.88 ± 2.19 in the original, -16.01 ± 1.93 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 9 (`<sep>`), 10 (head-final word), 11 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@11 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.08 ± 0.03 | 0.11 ± 0.03 | 0.25 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.28 ± 0.07 |
| 2 | the swapped word (position 4) | 0.03 ± 0.03 | 0.05 ± 0.02 | 0.11 ± 0.07 | 0.03 ± 0.05 | 0.09 ± 0.08 | 0.32 ± 0.13 | 0.32 ± 0.11 |
| 3 | the shared verb (position 6) | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.10 ± 0.04 | 0.10 ± 0.04 | 0.00 ± 0.00 | 0.05 ± 0.04 | 0.05 ± 0.04 | 0.10 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.40 ± 0.10 | partial | 0.86 / 0.14 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.58 ± 0.15 | carries | 0.02 / 0.16 / 0.83 |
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
| L2H0: Q, and K and V at every source position | 13 | 0.24 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.40 ± 0.05 | partial | 0.97 / 0.03 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.24 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 11) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 11) | 0.00 ± 0.00 | +0.29 | +0.29 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 11) | 0.00 ± 0.00 | +0.19 | -0.70 | -0.89 | +0.00 | -0.03 | -0.03 | -0.83 | – | – | – | – | – | – |
| K of L1H1@6 (query 11) | 0.00 ± 0.00 | +0.16 | +0.24 | +0.07 | +0.00 | +0.01 | +0.01 | +0.06 | – | – | – | – | – | – |
| K of L2H0@6 (query 11) | 0.08 ± 0.03 | +3.79 | +13.93 | +10.14 | +0.00 | -0.01 | -0.01 | +1.92 | +4.39 | +1.53 | +1.91 | – | – | – |
| K of L2H1@6 (query 11) | 0.11 ± 0.03 | +3.46 | +10.22 | +6.76 | -0.00 | -0.02 | -0.01 | +1.43 | +2.59 | +1.22 | +1.27 | – | – | – |
| K of L3H0@6 (query 11) | 0.00 ± 0.00 | -1.99 | +0.69 | +2.69 | +0.00 | +0.01 | +0.01 | +0.56 | -0.04 | +0.78 | -0.54 | +0.94 | +0.01 | +0.69 |
| K of L3H1@6 (query 11) | 0.02 ± 0.01 | +9.87 | +13.82 | +3.95 | +0.00 | -0.01 | +0.01 | +0.10 | +1.46 | +1.42 | +0.08 | +0.62 | +0.02 | +0.39 |
| K of L0H0@4 (query 11) | 0.00 ± 0.00 | -0.05 | -0.36 | -0.31 | -0.31 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 11) | 0.00 ± 0.00 | +0.29 | -0.07 | -0.36 | -0.36 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 11) | 0.00 ± 0.00 | -1.61 | -1.70 | -0.09 | +0.01 | -0.04 | -0.02 | -0.04 | – | – | – | – | – | – |
| K of L1H1@4 (query 11) | 0.00 ± 0.00 | +0.36 | +0.17 | -0.19 | +0.00 | +0.01 | +0.00 | -0.20 | – | – | – | – | – | – |
| K of L2H0@4 (query 11) | 0.03 ± 0.03 | +14.06 | +5.61 | -8.45 | -0.04 | -0.03 | -0.02 | -7.25 | -0.04 | -1.15 | -0.13 | – | – | – |
| K of L2H1@4 (query 11) | 0.05 ± 0.02 | +10.51 | +4.70 | -5.81 | +0.01 | -0.04 | -0.01 | -4.87 | -0.02 | -0.49 | -0.56 | – | – | – |
| K of L3H0@4 (query 11) | 0.00 ± 0.00 | +0.56 | +0.25 | -0.31 | -0.01 | +0.02 | +0.00 | +0.73 | +0.00 | +0.21 | +0.99 | -0.00 | -0.00 | -2.10 |
| K of L3H1@4 (query 11) | 0.10 ± 0.04 | +15.50 | +1.09 | -14.41 | -0.06 | -0.02 | +0.00 | -5.69 | +0.01 | -0.13 | +1.64 | -0.01 | +0.02 | -9.80 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@11**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.17 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.28 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.10 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.23 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@11: 0.98 ± 0.00
  - edge from L2H1: 0.28 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2
  - edge from L3H1: 0.23 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.1e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_det_adj_into_verb_offset0_m2](paths_C1_det_adj_into_verb_offset0_m2.png)

![paths_C1_det_adj_into_verb_offset0_m2_edges](paths_C1_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: -9.00 ± 0.03 in the original, +10.25 ± 0.07 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@6 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@6 | 0 | initial | 0.98 ± 0.01 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.10 | 0.04 ± 0.03 | 0.98 ± 0.01 | 0.98 ± 0.01 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.11 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.17 ± 0.12 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.04 ± 0.03 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.11 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | -0.04 | -0.35 | -0.31 | -0.31 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | +0.32 | -0.12 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | 0.00 ± 0.00 | -3.60 | -8.85 | -5.25 | -0.01 | -0.14 | -0.04 | -5.12 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | +0.06 | -0.62 | -0.69 | -0.01 | -0.01 | +0.00 | -0.67 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | -4.07 | -11.32 | -7.25 | +0.07 | -0.34 | -0.16 | -1.74 | -0.02 | -3.87 | -1.21 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | -1.19 | -0.93 | +0.25 | +0.06 | -0.05 | -0.09 | -1.22 | -0.00 | -1.09 | +2.86 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | +1.43 | -9.55 | -10.99 | -0.00 | -0.07 | -0.02 | -2.98 | -0.00 | -0.25 | -2.07 | +0.01 | +0.09 | -6.21 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | -8.70 | -17.61 | -8.91 | -0.01 | -0.12 | -0.01 | -0.59 | +0.01 | +1.03 | -5.40 | -0.01 | -0.19 | -4.78 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@6**: node patch 0.98 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.16 ± 0.11 | none | – |
| L0H1 | 0.04 ± 0.03 | none | – |

**MLP3@6**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.16 ± 0.02 | none | – |
| L3H0 | -0.01 ± 0.00 | none | – |
| L3H1 | 0.10 ± 0.01 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@6: 0.98 ± 0.01
- MLP3@6: 0.99 ± 0.00

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 7.8e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 7.8e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.80 ± 2.14 in the original, +16.01 ± 2.23 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 9 (`<sep>`), 10 (head-final word), 11 (head-final word), 13 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@13 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.02 ± 0.03 | 0.07 ± 0.04 | 0.21 ± 0.11 | 0.01 ± 0.02 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.21 ± 0.11 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.05 ± 0.04 | 0.06 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.29 ± 0.07 |
| 3 | the shared verb (position 7) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.03 | 0.00 ± 0.03 | 0.01 ± 0.02 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.13 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.38 ± 0.17 | partial | 0.25 / 0.09 / 0.66 |
| All layers: K and V of all heads at the swapped word | 16 | 0.56 ± 0.09 | carries | 0.25 / 0.75 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 0.98 ± 0.03 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.20 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.34 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.19 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 13) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 13) | 0.00 ± 0.00 | +0.31 | +0.31 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 13) | 0.00 ± 0.00 | -0.49 | +1.33 | +1.83 | +0.00 | +0.03 | +0.02 | +1.78 | – | – | – | – | – | – |
| K of L1H1@7 (query 13) | 0.00 ± 0.00 | +0.18 | +0.11 | -0.07 | +0.00 | -0.00 | -0.00 | -0.06 | – | – | – | – | – | – |
| K of L2H0@7 (query 13) | 0.02 ± 0.03 | +21.37 | +10.50 | -10.87 | +0.00 | +0.06 | +0.02 | -0.05 | -4.50 | -1.01 | -4.49 | – | – | – |
| K of L2H1@7 (query 13) | 0.07 ± 0.04 | +19.21 | +9.19 | -10.02 | -0.00 | +0.04 | +0.01 | -3.02 | -5.05 | +0.52 | -1.48 | – | – | – |
| K of L3H0@7 (query 13) | 0.00 ± 0.00 | +0.45 | +0.27 | -0.18 | +0.00 | -0.00 | -0.01 | +0.58 | -0.28 | -0.97 | +0.51 | -0.31 | -0.01 | +0.70 |
| K of L3H1@7 (query 13) | 0.01 ± 0.02 | +15.80 | +6.15 | -9.65 | -0.00 | +0.02 | -0.01 | +0.74 | -4.24 | -2.54 | -0.41 | +1.06 | -0.01 | -1.45 |
| K of L0H0@3 (query 13) | 0.00 ± 0.00 | -0.35 | -0.05 | +0.30 | +0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 13) | 0.00 ± 0.00 | -0.09 | +0.26 | +0.35 | +0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 13) | 0.00 ± 0.00 | -1.96 | -1.52 | +0.44 | -0.00 | +0.05 | +0.01 | +0.39 | – | – | – | – | – | – |
| K of L1H1@3 (query 13) | 0.00 ± 0.00 | -0.05 | +0.42 | +0.47 | +0.00 | -0.00 | -0.00 | +0.48 | – | – | – | – | – | – |
| K of L2H0@3 (query 13) | 0.00 ± 0.00 | +11.56 | +19.42 | +7.86 | +0.03 | +0.17 | +0.07 | +3.56 | -0.04 | +1.73 | +1.51 | – | – | – |
| K of L2H1@3 (query 13) | 0.05 ± 0.04 | +12.62 | +20.59 | +7.96 | -0.00 | +0.13 | +0.02 | +4.00 | -0.09 | +1.02 | +2.08 | – | – | – |
| K of L3H0@3 (query 13) | 0.00 ± 0.00 | +1.33 | +1.97 | +0.64 | -0.00 | -0.01 | -0.01 | -1.77 | -0.00 | +0.27 | -0.94 | +0.00 | -0.01 | +3.51 |
| K of L3H1@3 (query 13) | 0.03 ± 0.04 | +3.81 | +17.26 | +13.46 | +0.05 | +0.06 | +0.01 | +4.43 | -0.07 | +1.10 | -0.82 | +0.00 | -0.02 | +9.05 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@13**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.15 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.25 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.19 ± 0.05 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@13: 0.98 ± 0.00
  - edge from L2H1: 0.25 ± 0.03; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.9e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.1e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_bare_verb_into_adj_offset0_m2](paths_C2_bare_verb_into_adj_offset0_m2.png)

![paths_C2_bare_verb_into_adj_offset0_m2_edges](paths_C2_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: +8.42 ± 0.05 in the original, -8.86 ± 0.03 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@7 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP2@7 | 0 | initial | 0.28 ± 0.07 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.43 ± 0.45 | 1.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.01 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.17 ± 0.14 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.02 ± 0.02 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.01 ± 0.02 | none | – |
| L2H0: Q, and K and V at every source position | 11 | -0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | -0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.13 ± 0.01 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | -0.32 | -0.03 | +0.29 | +0.29 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.00 | -0.14 | +0.33 | +0.46 | +0.46 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | -7.24 | -2.49 | +4.76 | -0.01 | +0.10 | +0.01 | +4.60 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | -1.13 | +0.06 | +1.19 | +0.01 | +0.01 | -0.00 | +1.17 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | +2.43 | +5.18 | +2.75 | +0.13 | -0.09 | -0.04 | +12.14 | -0.18 | -2.54 | -5.57 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -9.51 | -4.10 | +5.40 | -0.06 | +0.03 | +0.11 | +8.85 | -0.09 | -0.14 | -2.37 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | -2.91 | +6.14 | +9.05 | -0.02 | +0.04 | -0.01 | +1.45 | -0.02 | +0.62 | -1.07 | +0.02 | +0.01 | +8.05 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | +1.10 | +13.69 | +12.59 | +0.07 | -0.05 | -0.02 | +4.57 | -0.15 | -1.93 | -2.40 | +0.03 | -0.01 | +13.31 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@7**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.02 ± 0.02 | none | – |
| L0H1 | 0.00 ± 0.01 | none | – |

**MLP2@7**: node patch 0.28 ± 0.07.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.04 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | -0.01 ± 0.00 | none | – |
| MLP1 | -0.02 ± 0.01 | none | – |
| L2H0 | 0.02 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.03 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.08 ± 0.00 | none | – |
| L2H0 | -0.03 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.27 ± 0.06 | partial | – |
| L3H0 | -0.01 ± 0.00 | none | – |
| L3H1 | 0.13 ± 0.01 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@7: 1.00 ± 0.00
- MLP2@7: 0.28 ± 0.07
- MLP3@7: 0.99 ± 0.00
  - edge from MLP2: 0.27 ± 0.06; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@7: 0.28 ± 0.07 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 8.5e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 8.5e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +16.01 ± 2.23 in the original, -15.80 ± 2.14 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 9 (`<sep>`), 10 (head-final word), 11 (head-final word), 12 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.18 ± 0.04 | 0.07 ± 0.03 | 0.31 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.38 ± 0.08 |
| 2 | the swapped word (position 3) | 0.02 ± 0.02 | 0.08 ± 0.07 | 0.15 ± 0.09 | 0.04 ± 0.05 | 0.08 ± 0.08 | 0.31 ± 0.15 | 0.27 ± 0.12 |
| 3 | the shared verb (position 7) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.03 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.06 ± 0.06 | 0.06 ± 0.06 | 0.00 ± 0.00 | 0.05 ± 0.05 | 0.05 ± 0.05 | 0.06 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.44 ± 0.10 | partial | 0.70 / 0.30 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.51 ± 0.15 | carries | 0.06 / 0.08 / 0.86 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.25 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.42 ± 0.05 | partial | 0.92 / 0.08 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.25 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 12) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 12) | 0.00 ± 0.00 | +0.26 | +0.26 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 12) | 0.00 ± 0.00 | +1.32 | -0.47 | -1.79 | -0.00 | -0.03 | -0.02 | -1.74 | – | – | – | – | – | – |
| K of L1H1@7 (query 12) | 0.00 ± 0.00 | +0.08 | +0.15 | +0.07 | +0.00 | +0.00 | +0.00 | +0.07 | – | – | – | – | – | – |
| K of L2H0@7 (query 12) | 0.18 ± 0.04 | +7.32 | +19.14 | +11.82 | +0.00 | -0.07 | -0.01 | -0.74 | +5.21 | +1.60 | +6.79 | – | – | – |
| K of L2H1@7 (query 12) | 0.07 ± 0.03 | +9.54 | +19.57 | +10.03 | -0.00 | -0.04 | -0.00 | +3.77 | +5.34 | -0.85 | +2.77 | – | – | – |
| K of L3H0@7 (query 12) | 0.00 ± 0.00 | -1.80 | -0.84 | +0.96 | -0.00 | +0.00 | +0.01 | -0.59 | +0.34 | +0.90 | -0.29 | +0.27 | +0.00 | +0.47 |
| K of L3H1@7 (query 12) | 0.03 ± 0.03 | +5.18 | +13.72 | +8.53 | -0.00 | -0.03 | -0.00 | -1.96 | +4.40 | +2.42 | +2.30 | -0.14 | +0.00 | +3.57 |
| K of L0H0@3 (query 12) | 0.00 ± 0.00 | -0.05 | -0.36 | -0.31 | -0.31 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 12) | 0.00 ± 0.00 | +0.22 | -0.08 | -0.30 | -0.30 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 12) | 0.00 ± 0.00 | -1.48 | -1.92 | -0.44 | +0.01 | -0.05 | -0.01 | -0.39 | – | – | – | – | – | – |
| K of L1H1@3 (query 12) | 0.00 ± 0.00 | +0.38 | -0.08 | -0.47 | +0.00 | +0.00 | +0.01 | -0.47 | – | – | – | – | – | – |
| K of L2H0@3 (query 12) | 0.02 ± 0.02 | +16.42 | +11.62 | -4.80 | +0.07 | -0.15 | -0.01 | +0.51 | +0.02 | -3.58 | -2.82 | – | – | – |
| K of L2H1@3 (query 12) | 0.08 ± 0.07 | +20.59 | +14.13 | -6.46 | +0.07 | -0.08 | +0.04 | -2.44 | +0.05 | -2.14 | -3.05 | – | – | – |
| K of L3H0@3 (query 12) | 0.00 ± 0.00 | +0.30 | +0.42 | +0.12 | +0.01 | +0.01 | +0.01 | +1.36 | +0.01 | -0.14 | +0.78 | +0.00 | +0.01 | -1.71 |
| K of L3H1@3 (query 12) | 0.06 ± 0.06 | +15.27 | +1.68 | -13.59 | -0.02 | -0.07 | +0.00 | -4.63 | +0.07 | -2.02 | +1.00 | -0.01 | +0.03 | -8.00 |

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
| L2H0 | 0.19 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.31 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.09 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.25 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@12: 0.99 ± 0.00
  - edge from L2H1: 0.31 ± 0.04; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2
  - edge from L3H1: 0.25 ± 0.05; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): L2H0 → MLP3@12 0.194 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.2e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_bare_adj_into_verb_offset0_m2](paths_C2_bare_adj_into_verb_offset0_m2.png)

![paths_C2_bare_adj_into_verb_offset0_m2_edges](paths_C2_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: -8.86 ± 0.03 in the original, +8.42 ± 0.05 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@7 | 0 | initial | 0.99 ± 0.01 | carries | – |
| V of L0H0@3 (query 7) | 0 | initial | 0.63 ± 0.34 | carries | – |
| V of L0H1@3 (query 7) | 0 | initial | 0.23 ± 0.29 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.03 ± 0.06 | 0.63 ± 0.34 | 0.23 ± 0.29 | 0.99 ± 0.01 | 0.99 ± 0.01 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.08 ± 0.03 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.66 ± 0.33 | carries | – |
| L0H1: Q, and K and V at every source position | 11 | 0.24 ± 0.29 | partial | – |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 11 | -0.01 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.12 ± 0.02 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | -0.03 | -0.32 | -0.29 | -0.29 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.01 | +0.33 | -0.14 | -0.46 | -0.46 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | -3.48 | -8.63 | -5.14 | -0.01 | -0.17 | -0.02 | -5.02 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | -0.09 | -1.02 | -0.92 | -0.01 | -0.02 | +0.00 | -0.90 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | -4.71 | -14.42 | -9.71 | +0.08 | -0.44 | -0.19 | -2.61 | -0.00 | -4.56 | -2.11 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -1.74 | -4.21 | -2.46 | +0.05 | -0.04 | -0.07 | -2.81 | -0.01 | -0.93 | +1.64 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | +1.14 | -8.84 | -9.97 | +0.00 | -0.08 | -0.05 | -2.41 | -0.00 | +0.14 | -3.03 | +0.00 | +0.02 | -5.43 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | -10.67 | -18.13 | -7.46 | -0.01 | -0.12 | -0.03 | -0.53 | +0.05 | +2.21 | -6.20 | -0.00 | -0.03 | -4.13 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@3 (query 7)**: node patch 0.63 ± 0.34.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.63 ± 0.34 | carries | – |

**V of L0H1@3 (query 7)**: node patch 0.23 ± 0.29.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.23 ± 0.29 | partial | – |

**MLP0@7**: node patch 0.99 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.64 ± 0.34 | carries | – |
| L0H1 | 0.23 ± 0.29 | partial | – |

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.02 ± 0.01 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.17 ± 0.06 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.12 ± 0.02 | none | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@3 (query 7): 0.63 ± 0.34
  - edge from emb: 0.63 ± 0.34; a path ends here
- V of L0H1@3 (query 7): 0.23 ± 0.29
  - edge from emb: 0.23 ± 0.29; a path ends here
- MLP0@7: 0.99 ± 0.01
  - edge from L0H0: 0.64 ± 0.34; it becomes 17 receivers (6 new, 11 already in the exploration), 16 below 0.2
    - V of L0H0@3 (query 7): 0.63 ± 0.34 (already in the exploration: an initial receiver)
  - edge from L0H1: 0.23 ± 0.29; it becomes 17 receivers (6 new, 11 already in the exploration), 16 below 0.2
    - V of L0H1@3 (query 7): 0.23 ± 0.29 (already in the exploration: an initial receiver)
- MLP3@7: 0.99 ± 0.00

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

Unpatched value of the measurement before it is normalized: -15.78 ± 2.15 in the original, +15.99 ± 2.18 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 10 (`<sep>`), 11 (head-final word), 12 (head-final word), 13 (head-final word), 15 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.03 ± 0.04 | 0.06 ± 0.05 | 0.21 ± 0.12 | 0.01 ± 0.02 | 0.02 ± 0.02 | 0.02 ± 0.03 | 0.21 ± 0.12 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.22 ± 0.07 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.03 | 0.00 ± 0.03 | 0.01 ± 0.02 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.39 ± 0.18 | partial | 0.20 / 0.05 / 0.75 |
| All layers: K and V of all heads at the swapped word | 16 | 0.42 ± 0.09 | partial | 0.73 / 0.27 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 0.99 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.22 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.37 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | 0.20 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 15) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 15) | 0.00 ± 0.00 | +0.31 | +0.31 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 15) | 0.00 ± 0.00 | -0.60 | +0.93 | +1.54 | +0.00 | +0.03 | +0.03 | +1.49 | – | – | – | – | – | – |
| K of L1H1@8 (query 15) | 0.00 ± 0.00 | +0.22 | +0.12 | -0.10 | +0.00 | -0.00 | -0.00 | -0.09 | – | – | – | – | – | – |
| K of L2H0@8 (query 15) | 0.03 ± 0.04 | +22.52 | +10.37 | -12.15 | +0.00 | +0.04 | +0.00 | -0.96 | -4.68 | -1.00 | -4.41 | – | – | – |
| K of L2H1@8 (query 15) | 0.06 ± 0.05 | +19.77 | +10.11 | -9.65 | -0.00 | +0.03 | +0.00 | -2.84 | -4.84 | +0.41 | -1.33 | – | – | – |
| K of L3H0@8 (query 15) | 0.00 ± 0.00 | +0.38 | +0.24 | -0.14 | +0.00 | -0.00 | -0.01 | +0.68 | +0.12 | -1.09 | +0.66 | -0.43 | +0.08 | +0.22 |
| K of L3H1@8 (query 15) | 0.01 ± 0.02 | +16.26 | +6.42 | -9.84 | -0.00 | +0.01 | -0.01 | +0.24 | -3.79 | -2.66 | -0.31 | +0.82 | +0.06 | -1.34 |
| K of L0H0@4 (query 15) | 0.00 ± 0.00 | -0.35 | -0.05 | +0.30 | +0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 15) | 0.00 ± 0.00 | -0.08 | +0.27 | +0.35 | +0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 15) | 0.00 ± 0.00 | -2.19 | -1.89 | +0.30 | -0.00 | +0.04 | +0.01 | +0.24 | – | – | – | – | – | – |
| K of L1H1@4 (query 15) | 0.00 ± 0.00 | -0.04 | +0.46 | +0.50 | +0.00 | -0.00 | -0.00 | +0.51 | – | – | – | – | – | – |
| K of L2H0@4 (query 15) | 0.00 ± 0.00 | +11.43 | +19.89 | +8.45 | +0.05 | +0.13 | +0.03 | +4.97 | -0.02 | +1.21 | +1.55 | – | – | – |
| K of L2H1@4 (query 15) | 0.03 ± 0.03 | +11.97 | +20.41 | +8.43 | +0.01 | +0.12 | +0.00 | +5.10 | -0.05 | +0.79 | +1.96 | – | – | – |
| K of L3H0@4 (query 15) | 0.00 ± 0.00 | +1.49 | +1.44 | -0.05 | -0.00 | -0.01 | -0.01 | -2.09 | +0.00 | +0.24 | -0.88 | +0.00 | -0.08 | +3.19 |
| K of L3H1@4 (query 15) | 0.03 ± 0.03 | +5.35 | +17.53 | +12.18 | +0.07 | +0.04 | -0.00 | +4.00 | -0.04 | +0.67 | -0.85 | +0.00 | -0.13 | +9.36 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@15**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.17 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.27 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.20 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@15: 0.98 ± 0.00
  - edge from L2H1: 0.27 ± 0.04; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2
  - edge from L3H1: 0.20 ± 0.05; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): L3H1 → MLP3@15 0.201 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_det_verb_into_adj_offset0_m2](paths_C2_det_verb_into_adj_offset0_m2.png)

![paths_C2_det_verb_into_adj_offset0_m2_edges](paths_C2_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.46 ± 0.05 in the original, -8.88 ± 0.03 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 1.00 ± 0.01 | carries | – |
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP2@8 | 0 | initial | 0.29 ± 0.07 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.30 ± 0.41 | 1.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.02 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.23 ± 0.12 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 11 | -0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.15 ± 0.02 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | -0.34 | -0.04 | +0.30 | +0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | -0.12 | +0.31 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -7.52 | -2.80 | +4.72 | -0.01 | +0.09 | +0.02 | +4.57 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | -1.26 | +0.09 | +1.35 | +0.01 | +0.01 | -0.00 | +1.33 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | +2.33 | +4.57 | +2.24 | +0.13 | -0.08 | -0.00 | +10.94 | -0.10 | -2.11 | -5.74 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -9.77 | -4.44 | +5.34 | -0.06 | +0.03 | +0.12 | +8.85 | -0.04 | -0.10 | -2.73 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | -3.01 | +6.71 | +9.72 | -0.02 | +0.04 | -0.01 | +2.20 | -0.01 | +0.39 | -1.01 | +0.04 | +0.12 | +8.16 |
| K of L3H1@4 (query 8) | 0.00 ± 0.00 | +1.45 | +14.21 | +12.76 | +0.07 | -0.04 | -0.02 | +5.41 | -0.09 | -1.72 | -2.40 | +0.05 | -0.01 | +12.48 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@8**: node patch 1.00 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.01 ± 0.01 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@8**: node patch 0.29 ± 0.07.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.04 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | -0.01 ± 0.00 | none | – |
| MLP1 | -0.01 ± 0.02 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.08 ± 0.01 | none | – |
| L2H0 | -0.02 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.28 ± 0.07 | partial | – |
| L3H0 | -0.01 ± 0.01 | none | – |
| L3H1 | 0.15 ± 0.02 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@8: 1.00 ± 0.01
- MLP2@8: 0.29 ± 0.07
- MLP3@8: 0.99 ± 0.00
  - edge from MLP2: 0.28 ± 0.07; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.29 ± 0.07 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.99 ± 2.18 in the original, -15.78 ± 2.15 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 11 (`<sep>`), 12 (head-final word), 13 (head-final word), 14 (head-final word), 15 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.19 ± 0.04 | 0.10 ± 0.04 | 0.37 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.40 ± 0.09 |
| 2 | the swapped word (position 4) | 0.06 ± 0.05 | 0.08 ± 0.06 | 0.26 ± 0.13 | 0.03 ± 0.05 | 0.07 ± 0.08 | 0.29 ± 0.15 | 0.32 ± 0.15 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.02 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.04 ± 0.04 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.05 ± 0.05 | 0.05 ± 0.05 | 0.04 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.42 ± 0.11 | partial | 0.78 / 0.22 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.52 ± 0.17 | carries | 0.06 / 0.05 / 0.89 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.24 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.39 ± 0.05 | partial | 0.98 / 0.02 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | 0.23 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 15) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 15) | 0.00 ± 0.00 | +0.31 | +0.31 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 15) | 0.00 ± 0.00 | +0.86 | -0.67 | -1.53 | +0.00 | -0.03 | -0.02 | -1.47 | – | – | – | – | – | – |
| K of L1H1@8 (query 15) | 0.00 ± 0.00 | +0.14 | +0.23 | +0.10 | +0.00 | +0.00 | +0.00 | +0.09 | – | – | – | – | – | – |
| K of L2H0@8 (query 15) | 0.19 ± 0.04 | +11.12 | +22.95 | +11.82 | -0.00 | -0.05 | -0.01 | +0.28 | +5.55 | +1.38 | +5.81 | – | – | – |
| K of L2H1@8 (query 15) | 0.10 ± 0.04 | +10.25 | +19.68 | +9.44 | -0.00 | -0.05 | -0.00 | +2.25 | +5.68 | -0.25 | +2.79 | – | – | – |
| K of L3H0@8 (query 15) | 0.00 ± 0.00 | -0.59 | +0.72 | +1.31 | -0.00 | +0.01 | +0.01 | -0.38 | +0.33 | +1.09 | -0.35 | +0.46 | -0.06 | +0.52 |
| K of L3H1@8 (query 15) | 0.02 ± 0.02 | +7.47 | +15.82 | +8.35 | +0.00 | -0.03 | -0.00 | -1.80 | +4.35 | +2.75 | +2.51 | -0.00 | -0.08 | +2.94 |
| K of L0H0@4 (query 15) | 0.00 ± 0.00 | -0.05 | -0.35 | -0.30 | -0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 15) | 0.00 ± 0.00 | +0.27 | -0.08 | -0.35 | -0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 15) | 0.00 ± 0.00 | -1.88 | -2.11 | -0.23 | +0.01 | -0.05 | -0.02 | -0.18 | – | – | – | – | – | – |
| K of L1H1@4 (query 15) | 0.00 ± 0.00 | +0.48 | -0.03 | -0.51 | +0.00 | +0.00 | +0.00 | -0.51 | – | – | – | – | – | – |
| K of L2H0@4 (query 15) | 0.06 ± 0.05 | +20.55 | +11.55 | -9.00 | -0.02 | -0.11 | -0.01 | -6.41 | +0.01 | -1.66 | -1.31 | – | – | – |
| K of L2H1@4 (query 15) | 0.08 ± 0.06 | +20.31 | +12.22 | -8.09 | +0.04 | -0.09 | +0.02 | -5.41 | +0.04 | -1.34 | -1.88 | – | – | – |
| K of L3H0@4 (query 15) | 0.00 ± 0.00 | +1.67 | +1.36 | -0.31 | +0.01 | +0.01 | +0.01 | +1.48 | +0.00 | -0.21 | +1.03 | -0.00 | +0.08 | -2.44 |
| K of L3H1@4 (query 15) | 0.04 ± 0.04 | +17.96 | +3.37 | -14.59 | -0.03 | -0.06 | +0.00 | -4.86 | +0.04 | -1.47 | +1.74 | -0.01 | +0.21 | -9.49 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@15**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.17 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.28 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.23 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@15: 0.98 ± 0.00
  - edge from L2H1: 0.28 ± 0.04; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2
  - edge from L3H1: 0.23 ± 0.05; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): K of L2H0@8 (query 15) 0.193 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_det_adj_into_verb_offset0_m2](paths_C2_det_adj_into_verb_offset0_m2.png)

![paths_C2_det_adj_into_verb_offset0_m2_edges](paths_C2_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.88 ± 0.03 in the original, +8.46 ± 0.05 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.98 ± 0.01 | carries | – |
| V of L0H0@4 (query 8) | 0 | initial | 0.49 ± 0.36 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.49 ± 0.36 | 0.15 ± 0.22 | 0.98 ± 0.01 | 0.98 ± 0.01 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.98 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.08 ± 0.03 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.52 ± 0.36 | carries | – |
| L0H1: Q, and K and V at every source position | 11 | 0.15 ± 0.22 | none | – |
| L1H0: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 11 | -0.01 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.13 ± 0.04 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | -0.04 | -0.34 | -0.30 | -0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | +0.31 | -0.12 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -4.18 | -9.32 | -5.14 | -0.00 | -0.15 | -0.04 | -5.01 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | -0.07 | -1.14 | -1.07 | -0.01 | -0.02 | +0.00 | -1.05 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | -6.89 | -14.51 | -7.62 | +0.08 | -0.37 | -0.16 | -0.61 | -0.01 | -4.26 | -2.36 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -2.20 | -4.63 | -2.43 | +0.05 | -0.04 | -0.07 | -2.94 | -0.01 | -0.78 | +1.62 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | +0.92 | -9.85 | -10.77 | +0.00 | -0.07 | -0.02 | -2.59 | -0.01 | -0.16 | -2.81 | +0.01 | +0.07 | -5.80 |
| K of L3H1@4 (query 8) | 0.00 ± 0.00 | -9.19 | -19.05 | -9.87 | -0.02 | -0.10 | -0.01 | -1.34 | +0.02 | +1.55 | -5.76 | -0.01 | -0.19 | -5.25 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@4 (query 8)**: node patch 0.49 ± 0.36.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.49 ± 0.36 | partial | – |

**MLP0@8**: node patch 0.98 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.50 ± 0.36 | carries | – |
| L0H1 | 0.15 ± 0.21 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.01 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.19 ± 0.06 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.13 ± 0.04 | none | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@4 (query 8): 0.49 ± 0.36
  - edge from emb: 0.49 ± 0.36; a path ends here
- MLP0@8: 0.98 ± 0.01
  - edge from L0H0: 0.50 ± 0.36; it becomes 19 receivers (8 new, 11 already in the exploration), 18 below 0.2
    - V of L0H0@4 (query 8): 0.49 ± 0.36 (already in the exploration: an initial receiver)
- MLP3@8: 0.99 ± 0.00

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): MLP2 → MLP3@8 0.191 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.4e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.53 ± 1.91 in the original, +15.82 ± 2.05 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 10 (`<sep>`), 12 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.02 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.15 ± 0.04 | 0.10 ± 0.05 | 0.39 ± 0.05 | 0.00 ± 0.02 | 0.01 ± 0.02 | 0.01 ± 0.03 | 0.39 ± 0.05 |
| 2 | the swapped word (position 6) | 0.01 ± 0.02 | 0.05 ± 0.04 | 0.09 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.21 ± 0.07 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.03 | 0.00 ± 0.03 | 0.01 ± 0.03 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.01 ± 0.04 | 0.01 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.13 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.48 ± 0.12 | partial | 0.03 / 0.02 / 0.95 |
| All layers: K and V of all heads at the swapped word | 16 | 0.53 ± 0.14 | carries | 0.45 / 0.55 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.21 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.33 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.19 ± 0.06 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 12) | 0.00 ± 0.00 | -0.06 | -0.06 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 12) | 0.00 ± 0.00 | +0.25 | +0.25 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 12) | 0.00 ± 0.00 | -0.05 | +1.30 | +1.35 | +0.00 | +0.03 | +0.02 | +1.31 | – | – | – | – | – | – |
| K of L1H1@8 (query 12) | 0.00 ± 0.00 | -0.06 | -0.13 | -0.07 | +0.00 | -0.00 | -0.00 | -0.06 | – | – | – | – | – | – |
| K of L2H0@8 (query 12) | 0.15 ± 0.04 | +28.00 | +8.64 | -19.36 | +0.00 | +0.01 | +0.00 | -3.53 | -6.67 | -1.31 | -7.57 | – | – | – |
| K of L2H1@8 (query 12) | 0.10 ± 0.05 | +24.87 | +8.10 | -16.77 | -0.00 | +0.03 | +0.03 | -1.49 | -6.21 | -2.00 | -6.89 | – | – | – |
| K of L3H0@8 (query 12) | 0.00 ± 0.00 | +0.02 | -4.49 | -4.52 | +0.00 | -0.00 | -0.00 | -0.50 | -1.19 | -0.45 | -0.92 | -1.45 | -0.01 | -0.26 |
| K of L3H1@8 (query 12) | 0.01 ± 0.03 | +15.69 | +8.63 | -7.06 | -0.00 | -0.02 | -0.02 | -1.88 | -1.31 | -0.97 | -1.45 | -0.49 | +0.01 | +1.21 |
| K of L0H0@6 (query 12) | 0.00 ± 0.00 | -0.35 | -0.05 | +0.31 | +0.31 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 12) | 0.00 ± 0.00 | -0.09 | +0.22 | +0.30 | +0.30 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 12) | 0.00 ± 0.00 | -0.65 | -1.11 | -0.47 | +0.00 | +0.03 | -0.01 | -0.48 | – | – | – | – | – | – |
| K of L1H1@6 (query 12) | 0.00 ± 0.00 | -0.26 | +0.03 | +0.29 | -0.00 | -0.00 | -0.00 | +0.29 | – | – | – | – | – | – |
| K of L2H0@6 (query 12) | 0.01 ± 0.02 | +17.60 | +26.40 | +8.80 | +0.11 | +0.03 | +0.06 | +8.36 | -0.10 | +0.41 | +0.14 | – | – | – |
| K of L2H1@6 (query 12) | 0.05 ± 0.04 | +14.02 | +25.34 | +11.32 | +0.10 | +0.05 | +0.10 | +10.04 | -0.15 | -0.13 | +1.60 | – | – | – |
| K of L3H0@6 (query 12) | 0.00 ± 0.00 | +0.88 | +0.14 | -0.74 | +0.01 | -0.00 | +0.01 | -1.29 | -0.03 | +0.09 | -0.33 | +1.35 | -0.00 | -0.65 |
| K of L3H1@6 (query 12) | 0.01 ± 0.04 | +3.52 | +17.30 | +13.78 | +0.09 | -0.01 | +0.01 | +5.05 | -0.03 | -0.42 | +0.01 | +2.14 | +0.00 | +7.19 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@12**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| pos | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.18 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.27 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.18 ± 0.05 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@12: 0.98 ± 0.00
  - edge from L2H1: 0.27 ± 0.04; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.01. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_bare_verb_into_adj_offset0_m2](paths_C3_bare_verb_into_adj_offset0_m2.png)

![paths_C3_bare_verb_into_adj_offset0_m2_edges](paths_C3_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.32 ± 0.05 in the original, -8.94 ± 0.03 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP2@8 | 0 | initial | 0.56 ± 0.09 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.07 | 0.01 ± 0.00 | 0.90 ± 0.22 | 1.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.18 ± 0.13 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.21 ± 0.30 | partial | – |
| L0H1: Q, and K and V at every source position | 7 | 0.02 ± 0.02 | none | – |
| L1H0: Q, and K and V at every source position | 7 | -0.01 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.10 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | -0.33 | -0.04 | +0.29 | +0.29 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | -0.14 | +0.30 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | -6.65 | -2.42 | +4.23 | -0.01 | +0.08 | +0.00 | +4.14 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | -0.33 | +1.04 | +1.37 | +0.02 | +0.01 | -0.00 | +1.35 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -0.63 | -2.55 | -1.93 | +0.12 | -0.21 | -0.15 | +7.15 | +0.11 | -5.63 | -2.82 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | -0.58 | -0.04 | +0.54 | -0.07 | -0.02 | +0.02 | +3.27 | +0.08 | +0.04 | -2.53 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | +1.96 | +7.13 | +5.16 | -0.03 | +0.01 | -0.02 | +1.21 | -0.08 | +0.60 | -0.91 | +0.73 | +0.01 | +3.84 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | +3.74 | +6.57 | +2.82 | +0.03 | -0.06 | -0.01 | +1.18 | -0.02 | -1.73 | -1.60 | -1.46 | +0.02 | +7.19 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@8**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.19 ± 0.28 | none | – |
| L0H1 | 0.02 ± 0.02 | none | – |

**MLP2@8**: node patch 0.56 ± 0.09.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.02 ± 0.01 | none | – |
| L1H0 | 0.02 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.03 ± 0.01 | none | – |
| L2H0 | 0.03 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.02 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.05 ± 0.00 | none | – |
| L2H0 | -0.03 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.32 ± 0.06 | partial | – |
| L3H0 | -0.01 ± 0.00 | none | – |
| L3H1 | 0.10 ± 0.01 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@8: 1.00 ± 0.00
- MLP2@8: 0.56 ± 0.09
- MLP3@8: 0.99 ± 0.00
  - edge from MLP2: 0.32 ± 0.06; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.56 ± 0.09 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.82 ± 2.05 in the original, -15.53 ± 1.91 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 10 (`<sep>`), 11 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@11 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.17 ± 0.04 | 0.14 ± 0.06 | 0.41 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.45 ± 0.13 |
| 2 | the swapped word (position 6) | 0.01 ± 0.03 | 0.02 ± 0.03 | 0.09 ± 0.06 | 0.04 ± 0.06 | 0.10 ± 0.09 | 0.31 ± 0.15 | 0.16 ± 0.09 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.05 ± 0.04 | 0.05 ± 0.04 | 0.00 ± 0.00 | 0.06 ± 0.06 | 0.06 ± 0.06 | 0.05 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.48 ± 0.14 | partial | 0.56 / 0.44 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.50 ± 0.09 | carries | 0.02 / 0.08 / 0.91 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.26 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.42 ± 0.06 | partial | 0.88 / 0.12 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.28 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 11) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 11) | 0.00 ± 0.00 | +0.33 | +0.33 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 11) | 0.00 ± 0.00 | +1.23 | -0.12 | -1.35 | -0.00 | -0.02 | -0.02 | -1.30 | – | – | – | – | – | – |
| K of L1H1@8 (query 11) | 0.00 ± 0.00 | -0.08 | -0.03 | +0.05 | +0.00 | +0.00 | +0.00 | +0.05 | – | – | – | – | – | – |
| K of L2H0@8 (query 11) | 0.17 ± 0.04 | +8.32 | +27.22 | +18.90 | +0.00 | +0.01 | +0.00 | +3.45 | +4.71 | +1.85 | +8.95 | – | – | – |
| K of L2H1@8 (query 11) | 0.14 ± 0.06 | +8.16 | +24.69 | +16.53 | -0.00 | -0.01 | -0.03 | +1.36 | +4.59 | +2.56 | +8.08 | – | – | – |
| K of L3H0@8 (query 11) | 0.00 ± 0.00 | -4.71 | -0.36 | +4.35 | +0.00 | -0.00 | -0.00 | +0.61 | +1.03 | +0.39 | +0.33 | +0.90 | +0.00 | +0.22 |
| K of L3H1@8 (query 11) | 0.01 ± 0.01 | +7.95 | +13.00 | +5.05 | +0.00 | +0.01 | +0.01 | +1.54 | +0.67 | +0.99 | +2.32 | +1.17 | -0.00 | -0.47 |
| K of L0H0@6 (query 11) | 0.00 ± 0.00 | -0.05 | -0.35 | -0.30 | -0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 11) | 0.00 ± 0.00 | +0.28 | -0.09 | -0.37 | -0.37 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 11) | 0.00 ± 0.00 | -1.12 | -0.58 | +0.53 | +0.01 | -0.03 | +0.01 | +0.55 | – | – | – | – | – | – |
| K of L1H1@6 (query 11) | 0.00 ± 0.00 | +0.07 | -0.24 | -0.31 | +0.00 | +0.00 | +0.00 | -0.32 | – | – | – | – | – | – |
| K of L2H0@6 (query 11) | 0.01 ± 0.03 | +25.63 | +17.84 | -7.80 | -0.04 | -0.02 | -0.02 | -6.52 | +0.15 | -1.34 | +0.07 | – | – | – |
| K of L2H1@6 (query 11) | 0.02 ± 0.03 | +24.88 | +14.12 | -10.76 | -0.07 | -0.03 | -0.08 | -9.38 | +0.19 | -0.17 | -1.03 | – | – | – |
| K of L3H0@6 (query 11) | 0.00 ± 0.00 | -0.53 | +0.86 | +1.38 | -0.01 | +0.00 | -0.02 | +1.01 | +0.02 | -0.09 | +0.63 | -0.94 | +0.00 | +0.82 |
| K of L3H1@6 (query 11) | 0.05 ± 0.04 | +15.63 | +1.68 | -13.95 | -0.09 | +0.01 | -0.01 | -5.17 | +0.02 | +0.15 | +1.09 | -2.21 | -0.01 | -7.63 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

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
| L2H0 | 0.23 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.37 ± 0.05 | partial | 0.98 / 0.02 / 0.00 |
| MLP2 | 0.11 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.27 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 36 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@11: 0.99 ± 0.00
  - edge from L2H0: 0.23 ± 0.03; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2
  - edge from L2H1: 0.37 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2
  - edge from L3H1: 0.27 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.7e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_bare_adj_into_verb_offset0_m2](paths_C3_bare_adj_into_verb_offset0_m2.png)

![paths_C3_bare_adj_into_verb_offset0_m2_edges](paths_C3_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.94 ± 0.03 in the original, +8.32 ± 0.05 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| V of L0H0@6 (query 8) | 0 | initial | 0.83 ± 0.23 | carries | – |
| MLP1@8 | 0 | initial | 0.41 ± 0.33 | partial | – |
| MLP2@8 | 0 | initial | 0.32 ± 0.16 | partial | – |
| V of L0H1@6 (query 8) | 0 | initial | 0.21 ± 0.23 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.83 ± 0.23 | 0.21 ± 0.23 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.10 ± 0.03 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.84 ± 0.21 | carries | – |
| L0H1: Q, and K and V at every source position | 7 | 0.17 ± 0.19 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.03 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.14 ± 0.02 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | -0.04 | -0.33 | -0.29 | -0.29 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | +0.30 | -0.14 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | -5.00 | -8.73 | -3.73 | -0.01 | -0.11 | +0.00 | -3.66 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | +0.82 | -0.26 | -1.07 | -0.01 | -0.01 | +0.01 | -1.05 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -6.68 | -11.73 | -5.05 | +0.07 | -0.27 | -0.09 | +0.58 | -0.12 | -5.04 | -0.11 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | +0.14 | -3.35 | -3.49 | +0.04 | -0.03 | -0.05 | -3.72 | -0.02 | -0.75 | +1.28 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | +0.57 | -9.04 | -9.60 | -0.00 | -0.05 | -0.03 | -2.65 | +0.03 | +0.12 | -1.91 | +0.91 | +0.00 | -6.25 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | -10.99 | -10.29 | +0.70 | -0.01 | -0.07 | -0.01 | +1.08 | +0.03 | +1.17 | -3.35 | +2.29 | +0.00 | -0.74 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@6 (query 8)**: node patch 0.83 ± 0.23.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.83 ± 0.23 | carries | – |

**V of L0H1@6 (query 8)**: node patch 0.21 ± 0.23.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.21 ± 0.23 | partial | – |

**MLP0@8**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.83 ± 0.22 | carries | – |
| L0H1 | 0.16 ± 0.18 | none | – |

**MLP1@8**: node patch 0.41 ± 0.33.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.03 ± 0.01 | none | – |
| L1H0 | 0.03 ± 0.01 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |

**MLP2@8**: node patch 0.32 ± 0.16.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.01 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.31 ± 0.05 | partial | – |
| L3H0 | -0.01 ± 0.00 | none | – |
| L3H1 | 0.13 ± 0.02 | none | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@6 (query 8): 0.83 ± 0.23
  - edge from emb: 0.83 ± 0.23; a path ends here
- V of L0H1@6 (query 8): 0.21 ± 0.23
  - edge from emb: 0.21 ± 0.23; a path ends here
- MLP0@8: 1.00 ± 0.00
  - edge from L0H0: 0.83 ± 0.22; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - V of L0H0@6 (query 8): 0.83 ± 0.23 (already in the exploration: an initial receiver)
- MLP1@8: 0.41 ± 0.33
- MLP2@8: 0.32 ± 0.16
- MLP3@8: 0.99 ± 0.00
  - edge from MLP2: 0.31 ± 0.05; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.32 ± 0.16 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): V of L0H1@6 (query 8) 0.209 (reaches it); emb → V of L0H1@6 (query 8) 0.209 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.6e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.72 ± 1.92 in the original, +16.01 ± 2.13 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 12 (`<sep>`), 13 (head-final word), 14 (head-final word), 16 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.09 ± 0.04 | 0.08 ± 0.05 | 0.33 ± 0.06 | 0.01 ± 0.02 | 0.02 ± 0.02 | 0.02 ± 0.03 | 0.33 ± 0.06 |
| 2 | the swapped word (position 8) | 0.01 ± 0.01 | 0.03 ± 0.02 | 0.05 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.13 ± 0.06 |
| 3 | the shared verb (position 10) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.02 | 0.02 ± 0.03 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.02 ± 0.04 | 0.02 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.15 ± 0.05 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.48 ± 0.11 | partial | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.52 ± 0.14 | carries | 0.44 / 0.56 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.20 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.33 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.19 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 16) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 16) | 0.00 ± 0.00 | +0.26 | +0.26 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 16) | 0.00 ± 0.00 | -1.07 | +0.18 | +1.25 | +0.00 | +0.02 | +0.02 | +1.21 | – | – | – | – | – | – |
| K of L1H1@10 (query 16) | 0.00 ± 0.00 | +0.05 | -0.07 | -0.12 | +0.00 | -0.00 | -0.00 | -0.12 | – | – | – | – | – | – |
| K of L2H0@10 (query 16) | 0.09 ± 0.04 | +29.90 | +8.36 | -21.53 | +0.00 | +0.00 | -0.00 | -6.14 | -6.71 | -2.09 | -6.99 | – | – | – |
| K of L2H1@10 (query 16) | 0.08 ± 0.05 | +26.48 | +7.73 | -18.75 | -0.00 | +0.02 | +0.03 | -1.75 | -7.26 | -2.50 | -7.49 | – | – | – |
| K of L3H0@10 (query 16) | 0.00 ± 0.00 | +0.07 | -4.15 | -4.22 | +0.00 | -0.01 | -0.00 | -0.79 | -0.47 | -0.50 | -0.89 | -1.53 | -0.03 | -0.44 |
| K of L3H1@10 (query 16) | 0.02 ± 0.03 | +15.97 | +8.74 | -7.23 | -0.00 | -0.02 | -0.02 | -2.97 | -0.67 | -1.12 | -1.46 | -0.98 | -0.16 | +1.84 |
| K of L0H0@8 (query 16) | 0.00 ± 0.00 | -0.35 | -0.05 | +0.29 | +0.29 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 16) | 0.00 ± 0.00 | -0.05 | +0.26 | +0.32 | +0.32 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 16) | 0.00 ± 0.00 | -0.72 | -1.61 | -0.89 | -0.00 | +0.03 | +0.00 | -0.91 | – | – | – | – | – | – |
| K of L1H1@8 (query 16) | 0.00 ± 0.00 | -0.28 | +0.19 | +0.47 | -0.00 | -0.00 | -0.00 | +0.48 | – | – | – | – | – | – |
| K of L2H0@8 (query 16) | 0.01 ± 0.01 | +15.59 | +27.93 | +12.34 | +0.15 | +0.02 | +0.04 | +13.75 | -0.14 | -0.40 | -0.78 | – | – | – |
| K of L2H1@8 (query 16) | 0.03 ± 0.02 | +12.79 | +26.24 | +13.45 | +0.12 | +0.04 | +0.07 | +13.02 | -0.21 | -0.25 | +0.91 | – | – | – |
| K of L3H0@8 (query 16) | 0.00 ± 0.00 | +1.52 | +0.33 | -1.19 | +0.01 | -0.01 | +0.00 | -2.04 | -0.05 | +0.08 | -0.20 | +1.30 | -0.00 | -0.43 |
| K of L3H1@8 (query 16) | 0.02 ± 0.04 | +2.64 | +18.01 | +15.37 | +0.10 | -0.02 | -0.00 | +5.81 | -0.05 | -0.52 | -0.13 | +2.28 | -0.00 | +8.38 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@16**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.17 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.28 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.18 ± 0.05 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@16: 0.98 ± 0.00
  - edge from L2H1: 0.28 ± 0.04; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.7e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_det_verb_into_adj_offset0_m2](paths_C3_det_verb_into_adj_offset0_m2.png)

![paths_C3_det_verb_into_adj_offset0_m2_edges](paths_C3_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: +8.40 ± 0.05 in the original, -8.89 ± 0.03 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@10 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP2@10 | 0 | initial | 0.71 ± 0.05 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.08 | 0.01 ± 0.00 | 0.92 ± 0.09 | 1.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.11 ± 0.11 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.34 ± 0.34 | partial | – |
| L0H1: Q, and K and V at every source position | 7 | 0.04 ± 0.11 | none | – |
| L1H0: Q, and K and V at every source position | 7 | -0.01 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | -0.02 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.14 ± 0.02 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | -0.31 | -0.03 | +0.28 | +0.28 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | -0.11 | +0.41 | +0.52 | +0.52 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.00 ± 0.00 | -7.00 | -3.09 | +3.91 | -0.01 | +0.07 | +0.02 | +3.81 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | -0.48 | +1.04 | +1.52 | +0.02 | +0.01 | -0.00 | +1.50 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | +0.19 | -1.21 | -1.41 | +0.10 | -0.19 | -0.10 | +6.44 | +0.16 | -5.20 | -2.20 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | +0.04 | +0.07 | +0.04 | -0.06 | -0.02 | +0.02 | +2.56 | +0.10 | -0.00 | -2.36 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | +1.27 | +6.07 | +4.80 | -0.03 | +0.00 | -0.02 | +2.64 | -0.10 | +0.23 | -1.18 | +0.10 | +0.00 | +3.45 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | +4.64 | +6.68 | +2.04 | +0.01 | -0.05 | -0.01 | +2.40 | -0.03 | -1.95 | -1.38 | -2.12 | +0.00 | +5.73 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@10**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.32 ± 0.33 | partial | – |
| L0H1 | 0.04 ± 0.11 | none | – |

**MLP2@10**: node patch 0.71 ± 0.05.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.01 | none | – |
| L1H0 | 0.03 ± 0.01 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.01 ± 0.01 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.03 ± 0.00 | none | – |
| L1H0 | 0.02 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.05 ± 0.00 | none | – |
| L2H0 | -0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.46 ± 0.05 | partial | – |
| L3H0 | -0.02 ± 0.00 | none | – |
| L3H1 | 0.14 ± 0.02 | none | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@10: 1.00 ± 0.00
  - edge from L0H0: 0.32 ± 0.33; it becomes 23 receivers (16 new, 7 already in the exploration), 23 below 0.2
- MLP2@10: 0.71 ± 0.05
- MLP3@10: 0.99 ± 0.00
  - edge from MLP2: 0.46 ± 0.05; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@10: 0.71 ± 0.05 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +16.01 ± 2.13 in the original, -15.72 ± 1.92 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 13 (`<sep>`), 14 (head-final word), 15 (head-final word), 16 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H1@10 (query 16) | 0 | initial | 0.20 ± 0.08 | partial | 1.00 / 0.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.19 ± 0.04 | 0.20 ± 0.08 | 0.53 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.56 ± 0.12 |
| 2 | the swapped word (position 8) | 0.01 ± 0.03 | 0.01 ± 0.02 | 0.07 ± 0.05 | 0.03 ± 0.05 | 0.08 ± 0.08 | 0.30 ± 0.15 | 0.13 ± 0.07 |
| 3 | the shared verb (position 10) | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.05 ± 0.04 | 0.05 ± 0.04 | 0.00 ± 0.00 | 0.05 ± 0.05 | 0.05 ± 0.05 | 0.05 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.59 ± 0.14 | carries | 0.33 / 0.67 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.51 ± 0.12 | carries | 0.02 / 0.02 / 0.97 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.05 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.26 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.42 ± 0.05 | partial | 0.95 / 0.05 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.27 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 16) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 16) | 0.00 ± 0.00 | +0.26 | +0.26 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 16) | 0.00 ± 0.00 | +0.10 | -1.14 | -1.23 | +0.00 | -0.02 | -0.02 | -1.19 | – | – | – | – | – | – |
| K of L1H1@10 (query 16) | 0.00 ± 0.00 | -0.05 | +0.06 | +0.11 | -0.00 | +0.00 | +0.00 | +0.10 | – | – | – | – | – | – |
| K of L2H0@10 (query 16) | 0.19 ± 0.04 | +8.84 | +30.75 | +21.92 | -0.00 | +0.02 | +0.00 | +6.02 | +4.58 | +2.80 | +7.99 | – | – | – |
| K of L2H1@10 (query 16) | 0.20 ± 0.08 | +7.87 | +27.00 | +19.14 | -0.00 | -0.00 | -0.03 | +1.54 | +5.67 | +3.10 | +8.52 | – | – | – |
| K of L3H0@10 (query 16) | 0.00 ± 0.00 | -3.69 | +0.23 | +3.92 | +0.00 | +0.01 | -0.00 | +1.01 | +0.14 | +0.43 | +0.33 | +1.14 | +0.06 | +0.01 |
| K of L3H1@10 (query 16) | 0.01 ± 0.01 | +8.91 | +14.96 | +6.06 | +0.00 | +0.02 | +0.02 | +2.64 | -0.05 | +1.12 | +2.75 | +1.45 | +0.16 | -1.11 |
| K of L0H0@8 (query 16) | 0.00 ± 0.00 | -0.05 | -0.35 | -0.29 | -0.29 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 16) | 0.00 ± 0.00 | +0.26 | -0.05 | -0.32 | -0.32 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 16) | 0.00 ± 0.00 | -1.61 | -0.64 | +0.97 | +0.01 | -0.03 | -0.00 | +1.00 | – | – | – | – | – | – |
| K of L1H1@8 (query 16) | 0.00 ± 0.00 | +0.21 | -0.27 | -0.47 | +0.00 | +0.00 | +0.00 | -0.48 | – | – | – | – | – | – |
| K of L2H0@8 (query 16) | 0.01 ± 0.03 | +28.68 | +15.72 | -12.96 | -0.10 | -0.00 | -0.02 | -14.20 | +0.22 | +0.02 | +1.37 | – | – | – |
| K of L2H1@8 (query 16) | 0.01 ± 0.02 | +26.53 | +12.85 | -13.68 | -0.09 | -0.03 | -0.05 | -13.18 | +0.29 | +0.05 | -0.47 | – | – | – |
| K of L3H0@8 (query 16) | 0.00 ± 0.00 | +0.41 | +1.15 | +0.74 | -0.01 | +0.01 | -0.00 | +1.54 | +0.02 | -0.06 | +0.34 | -0.91 | +0.00 | -0.18 |
| K of L3H1@8 (query 16) | 0.05 ± 0.04 | +18.01 | +1.02 | -16.99 | -0.10 | +0.01 | +0.00 | -6.48 | +0.03 | +0.33 | +1.22 | -2.47 | -0.00 | -9.25 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H1@10 (query 16)**: node patch 0.20 ± 0.08; attention score +7.87 in the original, +27.00 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.00 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.54 ± 0.29 | +8% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.67 ± 0.53 | +30% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.10 ± 0.18 | +16% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +8.52 ± 0.42 | +45% |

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
| L2H0 | 0.23 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.37 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.11 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.05 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.26 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 48 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H1@10 (query 16): 0.20 ± 0.08
- MLP3@16: 0.99 ± 0.00
  - edge from L2H0: 0.23 ± 0.03; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2
  - edge from L2H1: 0.37 ± 0.04; it becomes 31 receivers (16 new, 15 already in the exploration), 30 below 0.2
    - K of L2H1@10 (query 16): 0.20 ± 0.08 (already in the exploration: an initial receiver)
  - edge from L3H1: 0.26 ± 0.05; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): K of L2H1@10 (query 16) 0.202 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 8.2e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_det_adj_into_verb_offset0_m2](paths_C3_det_adj_into_verb_offset0_m2.png)

![paths_C3_det_adj_into_verb_offset0_m2_edges](paths_C3_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: -8.89 ± 0.03 in the original, +8.40 ± 0.05 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@10 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| V of L0H0@8 (query 10) | 0 | initial | 0.68 ± 0.33 | carries | – |
| MLP2@10 | 0 | initial | 0.23 ± 0.06 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.68 ± 0.33 | 0.14 ± 0.15 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.08 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.73 ± 0.31 | carries | – |
| L0H1: Q, and K and V at every source position | 7 | 0.12 ± 0.12 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.01 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.12 ± 0.02 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | -0.03 | -0.31 | -0.28 | -0.28 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | +0.41 | -0.11 | -0.52 | -0.52 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.00 ± 0.00 | -6.67 | -9.88 | -3.21 | -0.00 | -0.10 | -0.02 | -3.13 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | +0.82 | -0.32 | -1.14 | -0.01 | -0.01 | +0.00 | -1.12 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -9.81 | -12.09 | -2.28 | +0.08 | -0.24 | -0.10 | +3.84 | -0.17 | -5.06 | -0.75 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | -1.86 | -3.59 | -1.73 | +0.05 | -0.03 | -0.04 | -1.86 | -0.04 | -0.90 | +1.23 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | +1.23 | -9.36 | -10.59 | -0.00 | -0.04 | -0.02 | -2.81 | +0.06 | -0.05 | -1.64 | +0.95 | -0.00 | -7.21 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | -11.36 | -11.05 | +0.31 | -0.02 | -0.06 | -0.00 | +1.02 | +0.06 | +1.05 | -2.92 | +2.68 | +0.01 | -1.85 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@8 (query 10)**: node patch 0.68 ± 0.33.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.68 ± 0.33 | carries | – |

**MLP0@10**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.71 ± 0.32 | carries | – |
| L0H1 | 0.11 ± 0.11 | none | – |

**MLP2@10**: node patch 0.23 ± 0.06.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.02 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.32 ± 0.04 | partial | – |
| L3H0 | -0.01 ± 0.00 | none | – |
| L3H1 | 0.12 ± 0.02 | none | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@8 (query 10): 0.68 ± 0.33
  - edge from emb: 0.68 ± 0.33; a path ends here
- MLP0@10: 1.00 ± 0.00
  - edge from L0H0: 0.71 ± 0.32; it becomes 23 receivers (16 new, 7 already in the exploration), 22 below 0.2
    - V of L0H0@8 (query 10): 0.68 ± 0.33 (already in the exploration: an initial receiver)
- MLP2@10: 0.23 ± 0.06
- MLP3@10: 0.99 ± 0.00
  - edge from MLP2: 0.32 ± 0.04; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@10: 0.23 ± 0.06 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.7e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.85 ± 1.96 in the original, +15.43 ± 2.09 in the counterfactual. Source positions: 5 (swapped word), 6, 7 (shared verb), 10 (`<sep>`), 12 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.02 ± 0.03 | 0.03 ± 0.03 | 0.17 ± 0.09 | 0.00 ± 0.02 | 0.01 ± 0.02 | 0.01 ± 0.03 | 0.17 ± 0.09 |
| 2 | the swapped word (position 5) | 0.01 ± 0.03 | 0.05 ± 0.05 | 0.16 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.50 ± 0.10 |
| 3 | the shared verb (position 7) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.04 ± 0.02 | 0.04 ± 0.02 | 0.03 ± 0.03 |
| 3 | the swapped word (position 5) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.15 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.38 ± 0.10 | partial | 0.42 / 0.00 / 0.58 |
| All layers: K and V of all heads at the swapped word | 16 | 0.87 ± 0.07 | carries | 0.00 / 1.00 / 0.00 |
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
| L2H0: Q, and K and V at every source position | 11 | 0.18 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.31 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.22 ± 0.06 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 5), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 12) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 12) | 0.00 ± 0.00 | +0.25 | +0.25 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 12) | 0.00 ± 0.00 | -1.23 | -0.13 | +1.10 | -0.00 | +0.03 | +0.02 | +1.04 | – | – | – | – | – | – |
| K of L1H1@7 (query 12) | 0.00 ± 0.00 | +0.21 | -0.06 | -0.27 | +0.00 | -0.00 | -0.00 | -0.26 | – | – | – | – | – | – |
| K of L2H0@7 (query 12) | 0.02 ± 0.03 | +27.86 | +17.13 | -10.73 | +0.00 | +0.02 | +0.01 | -4.70 | -4.93 | -0.54 | -1.14 | – | – | – |
| K of L2H1@7 (query 12) | 0.03 ± 0.03 | +23.50 | +10.79 | -12.71 | +0.00 | +0.04 | +0.04 | -3.12 | -4.72 | -1.32 | -4.08 | – | – | – |
| K of L3H0@7 (query 12) | 0.00 ± 0.00 | +1.43 | -1.32 | -2.75 | -0.00 | -0.01 | -0.01 | -0.64 | -0.64 | -0.32 | -1.13 | -0.50 | +0.12 | +0.13 |
| K of L3H1@7 (query 12) | 0.03 ± 0.03 | +17.77 | +8.21 | -9.56 | -0.00 | -0.01 | -0.02 | -3.75 | -1.60 | -0.45 | -2.46 | -2.45 | +0.06 | +0.80 |
| K of L0H0@5 (query 12) | 0.00 ± 0.00 | -0.33 | -0.00 | +0.33 | +0.33 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 12) | 0.00 ± 0.00 | -0.05 | +0.25 | +0.30 | +0.30 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 12) | 0.00 ± 0.00 | -0.19 | -1.30 | -1.11 | +0.00 | +0.04 | -0.01 | -1.13 | – | – | – | – | – | – |
| K of L1H1@5 (query 12) | 0.00 ± 0.00 | +0.04 | +0.26 | +0.22 | +0.00 | -0.00 | -0.00 | +0.23 | – | – | – | – | – | – |
| K of L2H0@5 (query 12) | 0.01 ± 0.03 | +20.99 | +28.60 | +7.60 | +0.12 | +0.02 | +0.07 | +7.41 | -0.48 | +0.11 | -0.21 | – | – | – |
| K of L2H1@5 (query 12) | 0.05 ± 0.05 | +15.12 | +25.65 | +10.53 | +0.12 | +0.04 | +0.11 | +10.33 | -0.69 | +0.03 | +0.35 | – | – | – |
| K of L3H0@5 (query 12) | 0.00 ± 0.00 | +0.58 | +0.94 | +0.36 | +0.01 | -0.01 | +0.01 | -0.32 | -0.12 | -0.02 | -0.07 | +1.44 | -0.01 | -0.65 |
| K of L3H1@5 (query 12) | 0.03 ± 0.03 | +4.49 | +18.96 | +14.47 | +0.09 | -0.02 | +0.00 | +6.62 | -0.12 | -0.38 | -0.79 | +2.48 | +0.00 | +6.12 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@12**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.16 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.26 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.21 ± 0.06 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 20 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@12: 0.98 ± 0.00
  - edge from L2H1: 0.26 ± 0.04; it becomes 21 receivers (10 new, 11 already in the exploration), 21 below 0.2
  - edge from L3H1: 0.21 ± 0.06; it becomes 21 receivers (10 new, 11 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 4.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 4e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.43 ± 2.09 in the original, -15.85 ± 1.96 in the counterfactual. Source positions: 5 (swapped word), 6, 7 (shared verb), 9 (`<sep>`), 10 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.05 ± 0.04 | 0.03 ± 0.02 | 0.10 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.07 |
| 2 | the swapped word (position 5) | 0.00 ± 0.01 | 0.02 ± 0.03 | 0.04 ± 0.04 | 0.03 ± 0.05 | 0.10 ± 0.09 | 0.27 ± 0.15 | 0.17 ± 0.10 |
| 3 | the shared verb (position 7) | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 |
| 3 | the swapped word (position 5) | 0.00 ± 0.00 | 0.08 ± 0.05 | 0.08 ± 0.05 | 0.00 ± 0.00 | 0.07 ± 0.06 | 0.07 ± 0.06 | 0.08 ± 0.05 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.12 ± 0.08 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.64 ± 0.11 | carries | 0.00 / 0.55 / 0.45 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.27 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.42 ± 0.07 | partial | 0.84 / 0.16 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.05 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.30 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 5), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 10) | 0.00 ± 0.00 | -0.04 | -0.04 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 10) | 0.00 ± 0.00 | +0.33 | +0.33 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 10) | 0.00 ± 0.00 | -0.21 | -1.38 | -1.17 | +0.00 | -0.03 | -0.03 | -1.12 | – | – | – | – | – | – |
| K of L1H1@7 (query 10) | 0.00 ± 0.00 | -0.07 | +0.19 | +0.26 | +0.00 | +0.00 | +0.00 | +0.25 | – | – | – | – | – | – |
| K of L2H0@7 (query 10) | 0.05 ± 0.04 | +14.72 | +25.32 | +10.60 | +0.00 | +0.01 | -0.01 | +4.27 | +4.14 | +1.01 | +0.31 | – | – | – |
| K of L2H1@7 (query 10) | 0.03 ± 0.02 | +8.67 | +22.51 | +13.84 | -0.00 | -0.01 | -0.04 | +3.43 | +3.91 | +1.81 | +3.90 | – | – | – |
| K of L3H0@7 (query 10) | 0.00 ± 0.00 | -1.04 | +1.20 | +2.24 | +0.00 | +0.00 | +0.00 | +0.19 | +0.39 | +0.25 | +0.76 | +0.49 | -0.07 | -0.03 |
| K of L3H1@7 (query 10) | 0.02 ± 0.01 | +7.77 | +14.50 | +6.73 | -0.00 | +0.01 | +0.01 | +2.46 | +0.64 | +0.32 | +1.88 | +1.55 | -0.08 | -0.37 |
| K of L0H0@5 (query 10) | 0.00 ± 0.00 | +0.01 | -0.32 | -0.32 | -0.32 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 10) | 0.00 ± 0.00 | +0.34 | -0.04 | -0.37 | -0.37 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 10) | 0.00 ± 0.00 | -1.51 | -0.34 | +1.17 | +0.01 | -0.03 | +0.01 | +1.20 | – | – | – | – | – | – |
| K of L1H1@5 (query 10) | 0.00 ± 0.00 | +0.23 | +0.02 | -0.21 | +0.00 | +0.00 | +0.00 | -0.21 | – | – | – | – | – | – |
| K of L2H0@5 (query 10) | 0.00 ± 0.01 | +26.44 | +19.14 | -7.30 | -0.05 | -0.03 | -0.05 | -6.67 | +0.49 | -1.84 | +0.31 | – | – | – |
| K of L2H1@5 (query 10) | 0.02 ± 0.03 | +24.62 | +13.85 | -10.76 | -0.09 | -0.04 | -0.10 | -10.40 | +0.72 | -0.99 | -0.14 | – | – | – |
| K of L3H0@5 (query 10) | 0.00 ± 0.00 | +0.85 | +0.51 | -0.34 | -0.01 | +0.01 | -0.01 | +0.06 | +0.09 | -0.03 | +0.40 | -1.13 | +0.01 | +0.29 |
| K of L3H1@5 (query 10) | 0.08 ± 0.05 | +16.92 | +0.37 | -16.55 | -0.09 | -0.01 | -0.01 | -7.41 | +0.07 | -0.36 | +1.13 | -2.78 | -0.00 | -8.07 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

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
| MLP1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.23 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.37 ± 0.06 | partial | 0.95 / 0.05 / 0.00 |
| MLP2 | 0.12 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.29 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 30 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@10: 0.99 ± 0.00
  - edge from L2H0: 0.23 ± 0.04; it becomes 21 receivers (10 new, 11 already in the exploration), 21 below 0.2
  - edge from L2H1: 0.37 ± 0.06; it becomes 21 receivers (10 new, 11 already in the exploration), 21 below 0.2
  - edge from L3H1: 0.29 ± 0.05; it becomes 21 receivers (10 new, 11 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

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

Unpatched value of the measurement before it is normalized: -15.82 ± 2.10 in the original, +15.87 ± 2.14 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 12 (`<sep>`), 13 (head-final word), 14 (head-final word), 16 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.01 ± 0.02 | 0.02 ± 0.02 | 0.09 ± 0.06 | 0.00 ± 0.01 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.09 ± 0.06 |
| 2 | the swapped word (position 7) | 0.00 ± 0.01 | 0.04 ± 0.04 | 0.08 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.36 ± 0.10 |
| 3 | the shared verb (position 9) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.03 ± 0.02 | 0.02 ± 0.03 |
| 3 | the swapped word (position 7) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.05 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.32 ± 0.11 | partial | 0.28 / 0.00 / 0.72 |
| All layers: K and V of all heads at the swapped word | 16 | 0.77 ± 0.11 | carries | 0.02 / 0.98 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.20 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.34 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.24 ± 0.06 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 16) | 0.00 ± 0.00 | -0.11 | -0.11 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 16) | 0.00 ± 0.00 | +0.24 | +0.24 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 16) | 0.00 ± 0.00 | -1.91 | -0.79 | +1.12 | -0.00 | +0.02 | +0.02 | +1.07 | – | – | – | – | – | – |
| K of L1H1@9 (query 16) | 0.00 ± 0.00 | +0.34 | +0.06 | -0.28 | -0.00 | -0.00 | -0.00 | -0.27 | – | – | – | – | – | – |
| K of L2H0@9 (query 16) | 0.01 ± 0.02 | +31.69 | +18.93 | -12.76 | +0.00 | +0.02 | +0.01 | -4.57 | -4.82 | -1.15 | -2.29 | – | – | – |
| K of L2H1@9 (query 16) | 0.02 ± 0.02 | +25.67 | +12.55 | -13.12 | +0.00 | +0.03 | +0.04 | -2.66 | -4.97 | -1.51 | -4.05 | – | – | – |
| K of L3H0@9 (query 16) | 0.00 ± 0.00 | +1.26 | -1.81 | -3.07 | -0.00 | -0.01 | -0.01 | -0.89 | -0.51 | -0.36 | -1.04 | -0.47 | -0.03 | -0.02 |
| K of L3H1@9 (query 16) | 0.02 ± 0.03 | +18.84 | +8.93 | -9.91 | -0.00 | -0.00 | -0.02 | -4.25 | -1.50 | -0.51 | -2.28 | -1.91 | -0.02 | +0.55 |
| K of L0H0@7 (query 16) | 0.00 ± 0.00 | -0.35 | -0.04 | +0.31 | +0.31 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 16) | 0.00 ± 0.00 | -0.05 | +0.26 | +0.31 | +0.31 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 16) | 0.00 ± 0.00 | -0.48 | -1.87 | -1.39 | +0.00 | +0.03 | +0.00 | -1.41 | – | – | – | – | – | – |
| K of L1H1@7 (query 16) | 0.00 ± 0.00 | -0.05 | +0.37 | +0.42 | +0.00 | -0.00 | -0.00 | +0.43 | – | – | – | – | – | – |
| K of L2H0@7 (query 16) | 0.00 ± 0.01 | +18.93 | +31.19 | +12.26 | +0.15 | +0.02 | +0.04 | +13.22 | -0.56 | -0.56 | -0.41 | – | – | – |
| K of L2H1@7 (query 16) | 0.04 ± 0.04 | +13.94 | +26.90 | +12.97 | +0.13 | +0.04 | +0.07 | +12.98 | -0.74 | -0.10 | +0.40 | – | – | – |
| K of L3H0@7 (query 16) | 0.00 ± 0.00 | +0.97 | +0.54 | -0.43 | +0.01 | -0.01 | +0.00 | -1.29 | -0.10 | +0.03 | +0.18 | +1.35 | -0.01 | -0.71 |
| K of L3H1@7 (query 16) | 0.03 ± 0.03 | +3.66 | +19.92 | +16.25 | +0.10 | -0.01 | +0.00 | +7.06 | -0.12 | -0.56 | -0.69 | +2.73 | -0.01 | +7.15 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@16**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.17 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.29 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.09 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.24 ± 0.06 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 28 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@16: 0.98 ± 0.00
  - edge from L2H1: 0.29 ± 0.04; it becomes 29 receivers (14 new, 15 already in the exploration), 29 below 0.2
  - edge from L3H1: 0.24 ± 0.06; it becomes 29 receivers (14 new, 15 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.5e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.87 ± 2.14 in the original, -15.82 ± 2.10 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 11 (`<sep>`), 12 (head-final word), 13 (head-final word), 14 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@14 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.10 ± 0.04 | 0.06 ± 0.04 | 0.20 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.19 ± 0.10 |
| 2 | the swapped word (position 7) | 0.03 ± 0.03 | 0.02 ± 0.03 | 0.09 ± 0.06 | 0.03 ± 0.05 | 0.09 ± 0.08 | 0.28 ± 0.14 | 0.18 ± 0.09 |
| 3 | the shared verb (position 9) | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 |
| 3 | the swapped word (position 7) | 0.00 ± 0.00 | 0.11 ± 0.05 | 0.11 ± 0.05 | 0.00 ± 0.00 | 0.06 ± 0.06 | 0.06 ± 0.06 | 0.11 ± 0.05 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.24 ± 0.11 | partial | 0.98 / 0.02 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.73 ± 0.10 | carries | 0.00 / 0.77 / 0.23 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.05 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.24 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.38 ± 0.05 | partial | 0.95 / 0.05 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | -0.05 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.26 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 14) | 0.00 ± 0.00 | -0.10 | -0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 14) | 0.00 ± 0.00 | +0.28 | +0.28 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 14) | 0.00 ± 0.00 | -0.75 | -1.69 | -0.94 | +0.00 | -0.03 | -0.03 | -0.89 | – | – | – | – | – | – |
| K of L1H1@9 (query 14) | 0.00 ± 0.00 | +0.00 | +0.27 | +0.27 | -0.00 | +0.00 | +0.00 | +0.27 | – | – | – | – | – | – |
| K of L2H0@9 (query 14) | 0.10 ± 0.04 | +16.88 | +29.15 | +12.27 | +0.00 | +0.01 | -0.00 | +4.36 | +4.26 | +1.52 | +1.73 | – | – | – |
| K of L2H1@9 (query 14) | 0.06 ± 0.04 | +10.49 | +24.37 | +13.88 | -0.00 | -0.00 | -0.02 | +3.30 | +4.43 | +1.97 | +3.76 | – | – | – |
| K of L3H0@9 (query 14) | 0.00 ± 0.00 | -1.90 | +0.65 | +2.56 | +0.00 | +0.01 | +0.00 | +0.51 | +0.27 | +0.33 | +0.75 | +0.44 | +0.08 | -0.16 |
| K of L3H1@9 (query 14) | 0.02 ± 0.01 | +8.52 | +15.45 | +6.93 | -0.00 | +0.01 | +0.01 | +2.99 | +0.62 | +0.46 | +1.76 | +1.41 | +0.00 | -0.47 |
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | -0.04 | -0.34 | -0.30 | -0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | +0.30 | -0.05 | -0.35 | -0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | -1.60 | -0.21 | +1.39 | +0.01 | -0.03 | -0.00 | +1.42 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | +0.32 | -0.03 | -0.35 | +0.00 | +0.00 | +0.00 | -0.36 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.03 ± 0.03 | +29.13 | +18.42 | -10.71 | -0.08 | -0.03 | -0.03 | -11.29 | +0.63 | -1.17 | +0.83 | – | – | – |
| K of L2H1@7 (query 14) | 0.02 ± 0.03 | +25.59 | +13.69 | -11.90 | -0.09 | -0.03 | -0.05 | -12.07 | +0.80 | -0.82 | +0.07 | – | – | – |
| K of L3H0@7 (query 14) | 0.00 ± 0.00 | +0.25 | +0.77 | +0.52 | -0.01 | +0.02 | -0.01 | +1.13 | +0.07 | +0.05 | -0.08 | -1.06 | +0.01 | +0.49 |
| K of L3H1@7 (query 14) | 0.11 ± 0.05 | +17.58 | +0.79 | -16.78 | -0.10 | -0.00 | -0.00 | -7.59 | +0.08 | +0.06 | +0.93 | -2.96 | +0.00 | -8.37 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@14**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.20 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.32 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.11 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.25 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 28 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@14: 0.98 ± 0.00
  - edge from L2H1: 0.32 ± 0.05; it becomes 29 receivers (14 new, 15 already in the exploration), 29 below 0.2
  - edge from L3H1: 0.25 ± 0.04; it becomes 29 receivers (14 new, 15 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): L2H0 → MLP3@14 0.198 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.6e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.46 ± 2.11 in the original, +15.79 ± 2.06 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 11 (`<sep>`), 12 (head-final word), 14 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@14 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.04 ± 0.04 | 0.08 ± 0.06 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.03 ± 0.03 | 0.04 ± 0.04 | 0.15 ± 0.08 | 0.00 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.01 | 0.15 ± 0.08 |
| 2 | the swapped word (position 7) | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.03 ± 0.04 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.18 ± 0.05 |
| 3 | the shared verb (position 9) | 0.00 ± 0.00 | 0.04 ± 0.04 | 0.04 ± 0.04 | 0.00 ± 0.00 | -0.01 ± 0.01 | -0.01 ± 0.01 | 0.04 ± 0.04 |
| 3 | the swapped word (position 7) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.09 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.31 ± 0.13 | partial | 0.39 / 0.00 / 0.61 |
| All layers: K and V of all heads at the swapped word | 16 | 0.20 ± 0.09 | none | 0.94 / 0.00 / 0.06 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.78 ± 0.17 | carries | 0.02 / 0.58 / 0.41 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.06 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.20 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.35 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | -0.04 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.30 ± 0.08 | partial | 0.97 / 0.03 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 14) | 0.00 ± 0.00 | -0.10 | -0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 14) | 0.00 ± 0.00 | +0.29 | +0.29 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 14) | 0.00 ± 0.00 | +0.70 | +1.86 | +1.16 | +0.00 | +0.02 | +0.02 | +1.13 | – | – | – | – | – | – |
| K of L1H1@9 (query 14) | 0.00 ± 0.00 | -0.07 | -0.19 | -0.12 | +0.00 | -0.00 | -0.00 | -0.12 | – | – | – | – | – | – |
| K of L2H0@9 (query 14) | 0.03 ± 0.03 | +12.40 | +7.16 | -5.24 | +0.00 | +0.02 | +0.01 | -1.95 | +0.01 | -0.28 | -3.04 | – | – | – |
| K of L2H1@9 (query 14) | 0.04 ± 0.04 | +12.13 | +6.75 | -5.38 | -0.00 | -0.02 | -0.03 | -2.79 | +0.04 | -0.54 | -2.04 | – | – | – |
| K of L3H0@9 (query 14) | 0.00 ± 0.00 | +3.70 | +1.87 | -1.83 | +0.00 | +0.01 | +0.01 | -0.28 | -0.01 | -0.02 | +0.43 | -0.85 | +0.04 | -1.03 |
| K of L3H1@9 (query 14) | 0.04 ± 0.04 | +15.76 | +5.97 | -9.79 | +0.00 | +0.00 | -0.01 | -1.93 | +0.03 | -0.34 | -0.06 | -2.56 | -1.39 | -3.62 |
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | -0.34 | -0.03 | +0.30 | +0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | -0.05 | +0.31 | +0.36 | +0.36 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | +0.53 | -0.14 | -0.67 | +0.01 | +0.03 | -0.01 | -0.67 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | -0.49 | +0.04 | +0.53 | -0.00 | -0.00 | -0.00 | +0.53 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.01 ± 0.02 | +9.67 | +12.06 | +2.39 | +0.06 | +0.03 | +0.04 | +5.13 | -0.74 | -0.05 | -2.07 | – | – | – |
| K of L2H1@7 (query 14) | 0.01 ± 0.02 | +6.53 | +11.49 | +4.96 | +0.07 | -0.02 | -0.02 | +6.98 | -0.07 | -2.03 | +0.10 | – | – | – |
| K of L3H0@7 (query 14) | 0.00 ± 0.00 | +0.93 | +3.49 | +2.56 | +0.02 | +0.01 | +0.01 | +0.23 | +0.09 | -0.29 | +0.96 | +0.14 | +0.01 | +1.39 |
| K of L3H1@7 (query 14) | 0.02 ± 0.03 | +4.76 | +15.45 | +10.69 | +0.09 | +0.01 | +0.01 | +5.87 | +0.26 | -1.39 | +0.10 | +0.29 | -0.49 | +6.34 |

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
| L2H0 | 0.20 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.34 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.05 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.04 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.29 ± 0.08 | partial | 0.97 / 0.03 / 0.00 |

The recursion (depth at most 4) reached 42 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@14: 0.99 ± 0.00
  - edge from L2H0: 0.20 ± 0.05; it becomes 27 receivers (14 new, 13 already in the exploration), 27 below 0.2
  - edge from L2H1: 0.34 ± 0.05; it becomes 27 receivers (14 new, 13 already in the exploration), 27 below 0.2
  - edge from L3H1: 0.29 ± 0.08; it becomes 27 receivers (14 new, 13 already in the exploration), 27 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): L2H0 → MLP3@14 0.202 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.79 ± 2.06 in the original, -15.46 ± 2.11 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 10 (`<sep>`), 11 (head-final word), 12 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.09 ± 0.03 | 0.16 ± 0.04 | 0.33 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.35 ± 0.09 |
| 2 | the swapped word (position 7) | 0.00 ± 0.01 | 0.08 ± 0.03 | 0.09 ± 0.05 | 0.03 ± 0.06 | 0.10 ± 0.08 | 0.30 ± 0.14 | 0.29 ± 0.12 |
| 3 | the shared verb (position 9) | 0.00 ± 0.00 | 0.04 ± 0.02 | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.03 |
| 3 | the swapped word (position 7) | 0.00 ± 0.00 | 0.08 ± 0.05 | 0.08 ± 0.05 | 0.00 ± 0.00 | 0.09 ± 0.07 | 0.09 ± 0.07 | 0.08 ± 0.05 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.55 ± 0.14 | carries | 0.38 / 0.62 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.86 ± 0.10 | carries | 0.00 / 0.94 / 0.06 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.18 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.33 ± 0.06 | partial | 0.98 / 0.02 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | -0.04 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.30 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 12) | 0.00 ± 0.00 | -0.10 | -0.10 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 12) | 0.00 ± 0.00 | +0.24 | +0.24 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 12) | 0.00 ± 0.00 | +1.97 | +0.75 | -1.22 | -0.00 | -0.02 | -0.02 | -1.17 | – | – | – | – | – | – |
| K of L1H1@9 (query 12) | 0.00 ± 0.00 | -0.21 | -0.08 | +0.13 | +0.00 | +0.00 | +0.00 | +0.12 | – | – | – | – | – | – |
| K of L2H0@9 (query 12) | 0.09 ± 0.03 | +6.15 | +11.51 | +5.36 | -0.00 | -0.00 | -0.00 | +2.33 | -0.00 | +0.16 | +2.87 | – | – | – |
| K of L2H1@9 (query 12) | 0.16 ± 0.04 | +6.04 | +11.40 | +5.36 | -0.00 | +0.03 | +0.03 | +3.02 | -0.04 | +0.42 | +1.90 | – | – | – |
| K of L3H0@9 (query 12) | 0.00 ± 0.00 | +1.57 | +3.36 | +1.79 | +0.00 | -0.00 | -0.01 | +0.57 | +0.02 | -0.04 | -0.50 | +0.55 | +0.14 | +1.11 |
| K of L3H1@9 (query 12) | 0.04 ± 0.02 | +5.88 | +14.74 | +8.86 | +0.00 | -0.00 | +0.00 | +1.76 | -0.03 | +0.17 | +0.03 | +2.14 | +1.31 | +3.05 |
| K of L0H0@7 (query 12) | 0.00 ± 0.00 | -0.04 | -0.35 | -0.31 | -0.31 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 12) | 0.00 ± 0.00 | +0.26 | -0.06 | -0.32 | -0.32 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 12) | 0.00 ± 0.00 | -0.13 | +0.43 | +0.56 | +0.01 | -0.03 | +0.02 | +0.59 | – | – | – | – | – | – |
| K of L1H1@7 (query 12) | 0.00 ± 0.00 | +0.01 | -0.47 | -0.48 | +0.00 | +0.00 | +0.00 | -0.48 | – | – | – | – | – | – |
| K of L2H0@7 (query 12) | 0.00 ± 0.01 | +11.12 | +9.47 | -1.65 | -0.02 | -0.02 | -0.02 | -4.40 | +0.81 | -0.29 | +2.25 | – | – | – |
| K of L2H1@7 (query 12) | 0.08 ± 0.03 | +10.91 | +6.15 | -4.76 | -0.04 | +0.03 | +0.03 | -6.48 | +0.26 | +1.56 | -0.10 | – | – | – |
| K of L3H0@7 (query 12) | 0.00 ± 0.00 | +3.55 | +1.16 | -2.39 | -0.01 | -0.01 | -0.01 | -0.37 | -0.12 | +0.23 | -0.73 | -0.09 | +0.04 | -1.31 |
| K of L3H1@7 (query 12) | 0.08 ± 0.05 | +16.20 | +4.95 | -11.25 | -0.08 | -0.01 | -0.00 | -5.95 | -0.12 | +1.07 | +0.41 | -0.30 | +0.47 | -6.44 |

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
| L2H0 | 0.18 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.33 ± 0.06 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.05 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.29 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 28 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@12: 0.99 ± 0.00
  - edge from L2H1: 0.33 ± 0.06; it becomes 27 receivers (14 new, 13 already in the exploration), 27 below 0.2
  - edge from L3H1: 0.29 ± 0.05; it becomes 27 receivers (14 new, 13 already in the exploration), 27 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.62 ± 2.03 in the original, +15.93 ± 2.08 in the counterfactual. Source positions: 10 (swapped word), 11, 12 (shared verb), 14 (`<sep>`), 15 (head-final word), 16 (head-final word), 17 (head-final word), 18 (head-final word), 20 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@20 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 12) | 0.02 ± 0.03 | 0.04 ± 0.03 | 0.15 ± 0.08 | 0.00 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.15 ± 0.08 |
| 2 | the swapped word (position 10) | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.04 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.21 ± 0.08 |
| 3 | the shared verb (position 12) | 0.00 ± 0.00 | 0.07 ± 0.05 | 0.07 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.02 | 0.07 ± 0.05 |
| 3 | the swapped word (position 10) | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.33 ± 0.12 | partial | 0.38 / 0.02 / 0.61 |
| All layers: K and V of all heads at the swapped word | 16 | 0.39 ± 0.13 | partial | 0.77 / 0.23 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 64 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.98 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.23 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.38 ± 0.05 | partial | 0.98 / 0.02 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.30 ± 0.07 | partial | 0.98 / 0.02 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 12) and to the swapped word (position 10), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@12 (query 20) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@12 (query 20) | 0.00 ± 0.00 | +0.27 | +0.27 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@12 (query 20) | 0.00 ± 0.00 | -0.30 | +1.20 | +1.50 | -0.00 | +0.02 | +0.02 | +1.46 | – | – | – | – | – | – |
| K of L1H1@12 (query 20) | 0.00 ± 0.00 | +0.12 | -0.03 | -0.15 | -0.00 | -0.00 | -0.00 | -0.15 | – | – | – | – | – | – |
| K of L2H0@12 (query 20) | 0.02 ± 0.03 | +15.50 | +7.20 | -8.30 | +0.00 | -0.00 | -0.00 | -4.27 | -0.06 | -0.78 | -3.07 | – | – | – |
| K of L2H1@12 (query 20) | 0.04 ± 0.03 | +13.88 | +7.21 | -6.67 | -0.00 | -0.02 | -0.03 | -3.50 | -0.01 | -0.79 | -2.17 | – | – | – |
| K of L3H0@12 (query 20) | 0.00 ± 0.00 | +3.93 | +1.60 | -2.33 | +0.00 | +0.01 | +0.01 | -0.32 | +0.00 | -0.06 | +0.42 | -0.82 | -0.11 | -1.28 |
| K of L3H1@12 (query 20) | 0.07 ± 0.05 | +17.42 | +5.32 | -12.09 | +0.00 | +0.00 | -0.01 | -2.75 | +0.00 | -0.38 | +0.07 | -2.82 | -2.01 | -4.23 |
| K of L0H0@10 (query 20) | 0.00 ± 0.00 | -0.33 | -0.04 | +0.29 | +0.29 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 20) | 0.00 ± 0.00 | -0.06 | +0.30 | +0.36 | +0.36 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 20) | 0.00 ± 0.00 | -0.94 | -1.27 | -0.32 | +0.00 | +0.03 | +0.00 | -0.34 | – | – | – | – | – | – |
| K of L1H1@10 (query 20) | 0.00 ± 0.00 | -0.49 | +0.22 | +0.71 | +0.00 | -0.00 | -0.00 | +0.72 | – | – | – | – | – | – |
| K of L2H0@10 (query 20) | 0.01 ± 0.02 | +8.73 | +15.19 | +6.46 | +0.09 | +0.01 | +0.01 | +9.27 | -0.80 | -1.05 | -0.83 | – | – | – |
| K of L2H1@10 (query 20) | 0.01 ± 0.02 | +6.42 | +13.28 | +6.86 | +0.10 | -0.02 | -0.01 | +8.84 | -0.18 | -2.10 | +0.42 | – | – | – |
| K of L3H0@10 (query 20) | 0.00 ± 0.00 | +0.90 | +4.49 | +3.59 | +0.02 | +0.01 | +0.00 | -0.01 | +0.22 | -0.25 | +0.91 | +0.56 | -0.01 | +2.12 |
| K of L3H1@10 (query 20) | 0.03 ± 0.04 | +3.03 | +18.02 | +14.99 | +0.10 | +0.01 | +0.00 | +6.45 | +0.29 | -1.30 | +0.42 | +1.68 | -0.10 | +7.89 |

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
| L2H0 | 0.23 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.36 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.05 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.29 ± 0.07 | partial | 0.98 / 0.02 / 0.00 |

The recursion (depth at most 4) reached 60 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@20: 0.99 ± 0.00
  - edge from L2H0: 0.23 ± 0.04; it becomes 39 receivers (20 new, 19 already in the exploration), 39 below 0.2
  - edge from L2H1: 0.36 ± 0.04; it becomes 39 receivers (20 new, 19 already in the exploration), 39 below 0.2
  - edge from L3H1: 0.29 ± 0.07; it becomes 39 receivers (20 new, 19 already in the exploration), 39 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.93 ± 2.08 in the original, -15.62 ± 2.03 in the counterfactual. Source positions: 10 (swapped word), 11, 12 (shared verb), 13 (`<sep>`), 14 (head-final word), 15 (head-final word), 16 (head-final word), 17 (head-final word), 18 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@18 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 12) | 0.08 ± 0.03 | 0.16 ± 0.04 | 0.32 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.33 ± 0.09 |
| 2 | the swapped word (position 10) | 0.02 ± 0.02 | 0.08 ± 0.03 | 0.14 ± 0.06 | 0.04 ± 0.05 | 0.11 ± 0.08 | 0.34 ± 0.11 | 0.30 ± 0.09 |
| 3 | the shared verb (position 12) | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 |
| 3 | the swapped word (position 10) | 0.00 ± 0.00 | 0.09 ± 0.04 | 0.10 ± 0.04 | 0.00 ± 0.00 | 0.11 ± 0.06 | 0.11 ± 0.06 | 0.10 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.43 ± 0.15 | partial | 0.80 / 0.20 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.78 ± 0.13 | carries | 0.02 / 0.78 / 0.20 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 64 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.19 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.31 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.25 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 12) and to the swapped word (position 10), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@12 (query 18) | 0.00 ± 0.00 | -0.06 | -0.06 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@12 (query 18) | 0.00 ± 0.00 | +0.24 | +0.24 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@12 (query 18) | 0.00 ± 0.00 | +0.97 | -0.24 | -1.21 | +0.00 | -0.02 | -0.02 | -1.17 | – | – | – | – | – | – |
| K of L1H1@12 (query 18) | 0.00 ± 0.00 | -0.09 | +0.07 | +0.16 | +0.00 | +0.00 | +0.00 | +0.16 | – | – | – | – | – | – |
| K of L2H0@12 (query 18) | 0.08 ± 0.03 | +6.83 | +14.90 | +8.07 | -0.00 | +0.01 | +0.00 | +4.03 | +0.04 | +0.71 | +3.36 | – | – | – |
| K of L2H1@12 (query 18) | 0.16 ± 0.04 | +6.78 | +13.29 | +6.51 | -0.00 | +0.03 | +0.03 | +3.54 | +0.00 | +0.69 | +2.32 | – | – | – |
| K of L3H0@12 (query 18) | 0.00 ± 0.00 | +0.95 | +3.24 | +2.29 | +0.00 | +0.00 | -0.00 | +0.56 | -0.01 | +0.01 | -0.41 | +0.52 | +0.27 | +1.27 |
| K of L3H1@12 (query 18) | 0.01 ± 0.01 | +6.29 | +16.21 | +9.93 | +0.00 | +0.00 | +0.00 | +2.29 | -0.02 | +0.19 | +0.10 | +2.33 | +1.59 | +2.92 |
| K of L0H0@10 (query 18) | 0.00 ± 0.00 | -0.04 | -0.35 | -0.30 | -0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 18) | 0.00 ± 0.00 | +0.27 | -0.05 | -0.32 | -0.32 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 18) | 0.00 ± 0.00 | -1.12 | -0.60 | +0.53 | +0.01 | -0.02 | +0.00 | +0.55 | – | – | – | – | – | – |
| K of L1H1@10 (query 18) | 0.00 ± 0.00 | +0.17 | -0.50 | -0.67 | +0.00 | +0.00 | +0.00 | -0.67 | – | – | – | – | – | – |
| K of L2H0@10 (query 18) | 0.02 ± 0.02 | +14.74 | +8.26 | -6.48 | -0.06 | -0.00 | -0.00 | -8.79 | +0.96 | +0.56 | +1.04 | – | – | – |
| K of L2H1@10 (query 18) | 0.08 ± 0.03 | +12.68 | +6.12 | -6.56 | -0.07 | +0.03 | +0.02 | -8.12 | +0.34 | +1.65 | -0.30 | – | – | – |
| K of L3H0@10 (query 18) | 0.00 ± 0.00 | +4.06 | +1.27 | -2.78 | -0.01 | +0.00 | +0.00 | -0.00 | -0.23 | +0.26 | -0.72 | -0.39 | +0.01 | -1.72 |
| K of L3H1@10 (query 18) | 0.09 ± 0.04 | +18.62 | +2.87 | -15.75 | -0.09 | -0.00 | +0.00 | -6.76 | -0.16 | +0.95 | +0.13 | -1.82 | +0.08 | -7.83 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@18**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.18 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.30 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.06 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.24 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 40 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@18: 0.98 ± 0.00
  - edge from L2H1: 0.30 ± 0.05; it becomes 39 receivers (20 new, 19 already in the exploration), 39 below 0.2
  - edge from L3H1: 0.24 ± 0.05; it becomes 39 receivers (20 new, 19 already in the exploration), 39 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.6e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.82 ± 1.94 in the original, +15.77 ± 2.19 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 13 (`<sep>`), 15 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.03 ± 0.03 | 0.08 ± 0.06 | 0.27 ± 0.10 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.01 ± 0.03 | 0.27 ± 0.10 |
| 2 | the swapped word (position 3) | 0.02 ± 0.03 | 0.03 ± 0.03 | 0.14 ± 0.08 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.49 ± 0.08 |
| 3 | the shared verb (position 5) | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.01 ± 0.03 | 0.02 ± 0.02 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.04 ± 0.04 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.05 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.48 ± 0.12 | partial | 0.11 / 0.02 / 0.88 |
| All layers: K and V of all heads at the swapped word | 16 | 0.77 ± 0.08 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.20 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.35 ± 0.04 | partial | 0.98 / 0.02 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.21 ± 0.06 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 15) | 0.00 ± 0.00 | -0.01 | -0.01 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 15) | 0.00 ± 0.00 | +0.31 | +0.31 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 15) | 0.00 ± 0.00 | -0.58 | +0.63 | +1.21 | +0.00 | +0.04 | +0.03 | +1.15 | – | – | – | – | – | – |
| K of L1H1@5 (query 15) | 0.00 ± 0.00 | +0.44 | +0.47 | +0.03 | -0.00 | -0.00 | -0.01 | +0.05 | – | – | – | – | – | – |
| K of L2H0@5 (query 15) | 0.03 ± 0.03 | +14.04 | +1.43 | -12.60 | -0.00 | +0.03 | -0.01 | -3.53 | -6.05 | -1.37 | -2.25 | – | – | – |
| K of L2H1@5 (query 15) | 0.08 ± 0.06 | +15.78 | +6.52 | -9.26 | -0.00 | +0.04 | +0.01 | -3.86 | -4.43 | -0.68 | -0.81 | – | – | – |
| K of L3H0@5 (query 15) | 0.00 ± 0.00 | -0.84 | -2.22 | -1.37 | -0.00 | -0.01 | -0.01 | +0.36 | +0.39 | -0.67 | +0.56 | -1.13 | -0.00 | -1.05 |
| K of L3H1@5 (query 15) | 0.02 ± 0.02 | +15.04 | +7.36 | -7.68 | +0.00 | +0.01 | -0.02 | -0.48 | -3.89 | -1.74 | +0.19 | -0.44 | +0.02 | -1.34 |
| K of L0H0@3 (query 15) | 0.00 ± 0.00 | -0.34 | -0.04 | +0.30 | +0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 15) | 0.00 ± 0.00 | -0.09 | +0.26 | +0.35 | +0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 15) | 0.00 ± 0.00 | -1.85 | -1.50 | +0.35 | -0.00 | +0.05 | +0.01 | +0.30 | – | – | – | – | – | – |
| K of L1H1@3 (query 15) | 0.00 ± 0.00 | -0.05 | +0.46 | +0.51 | +0.00 | -0.00 | -0.00 | +0.52 | – | – | – | – | – | – |
| K of L2H0@3 (query 15) | 0.02 ± 0.03 | +10.98 | +15.78 | +4.80 | +0.03 | +0.08 | +0.01 | +1.23 | +0.07 | +0.96 | +1.52 | – | – | – |
| K of L2H1@3 (query 15) | 0.03 ± 0.03 | +9.15 | +16.48 | +7.33 | +0.03 | +0.08 | +0.02 | +5.24 | +0.02 | -0.37 | +1.75 | – | – | – |
| K of L3H0@3 (query 15) | 0.00 ± 0.00 | -0.45 | -0.37 | +0.08 | +0.01 | -0.02 | +0.00 | -1.58 | +0.02 | +0.23 | -0.61 | -0.00 | +0.00 | +2.17 |
| K of L3H1@3 (query 15) | 0.04 ± 0.04 | +3.71 | +16.85 | +13.14 | +0.06 | +0.01 | -0.01 | +4.55 | -0.02 | +0.45 | -0.46 | -0.00 | -0.01 | +8.80 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@15**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.15 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.25 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.20 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@15: 0.98 ± 0.00
  - edge from L2H1: 0.25 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2
  - edge from L3H1: 0.20 ± 0.05; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): L3H1 → MLP3@15 0.201 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.3e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_bare_verb_into_adj_offset0_m2](paths_C1-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C1-trained_bare_verb_into_adj_offset0_m2_edges](paths_C1-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: +10.13 ± 0.08 in the original, -8.94 ± 0.03 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@5 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@5 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP2@5 | 0 | initial | 0.43 ± 0.06 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.03 | 0.01 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.70 ± 0.03 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.36 ± 0.34 | partial | – |
| L0H1: Q, and K and V at every source position | 7 | 0.06 ± 0.12 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.04 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.03 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.06 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.24 ± 0.02 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | -0.33 | -0.04 | +0.30 | +0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | -0.14 | +0.32 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | 0.00 ± 0.00 | -7.17 | -2.06 | +5.11 | -0.00 | +0.09 | +0.01 | +4.95 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | -0.72 | +0.19 | +0.91 | +0.01 | +0.00 | -0.00 | +0.89 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | +7.09 | +10.10 | +3.01 | +0.14 | -0.13 | -0.06 | +10.81 | -0.11 | -2.45 | -4.51 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | -5.13 | -3.54 | +1.59 | -0.08 | -0.01 | +0.06 | +4.82 | -0.05 | -0.11 | -2.40 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | -0.06 | -1.32 | -1.26 | -0.03 | -0.01 | -0.03 | -1.16 | -0.01 | +0.28 | -1.78 | +0.01 | +0.00 | +1.82 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | +2.00 | +16.47 | +14.47 | +0.04 | +0.02 | +0.00 | +4.27 | -0.15 | -0.13 | -2.13 | +0.02 | -0.01 | +13.12 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@5**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.34 ± 0.33 | partial | – |
| L0H1 | 0.06 ± 0.11 | none | – |

**MLP2@5**: node patch 0.43 ± 0.06.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.02 ± 0.02 | none | – |
| L1H0 | 0.05 ± 0.01 | none | – |
| L1H1 | -0.02 ± 0.00 | none | – |
| MLP1 | -0.01 ± 0.01 | none | – |
| L2H0 | 0.02 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@5**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.05 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | -0.05 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.40 ± 0.05 | partial | – |
| L3H0 | 0.06 ± 0.00 | none | – |
| L3H1 | 0.24 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@5: 1.00 ± 0.00
  - edge from L0H0: 0.34 ± 0.33; it becomes 13 receivers (6 new, 7 already in the exploration), 13 below 0.2
- MLP2@5: 0.43 ± 0.06
- MLP3@5: 1.00 ± 0.00
  - edge from MLP2: 0.40 ± 0.05; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@5: 0.43 ± 0.06 (already in the exploration: an initial receiver)
  - edge from L3H1: 0.24 ± 0.02; it becomes 13 receivers (6 new, 7 already in the exploration), 13 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.2e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.77 ± 2.19 in the original, -15.82 ± 1.94 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 12 (`<sep>`), 13 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@13 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.03 ± 0.01 | 0.10 ± 0.03 | 0.15 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.05 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.04 ± 0.04 | 0.04 ± 0.05 | 0.04 ± 0.05 | 0.09 ± 0.09 | 0.31 ± 0.15 | 0.26 ± 0.13 |
| 3 | the shared verb (position 5) | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.04 ± 0.03 | 0.04 ± 0.03 | 0.00 ± 0.00 | 0.06 ± 0.05 | 0.06 ± 0.05 | 0.04 ± 0.03 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.22 ± 0.08 | partial | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.50 ± 0.11 | carries | 0.03 / 0.05 / 0.92 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.24 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.42 ± 0.06 | partial | 0.86 / 0.14 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.25 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 13) | 0.00 ± 0.00 | -0.01 | -0.01 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 13) | 0.00 ± 0.00 | +0.31 | +0.31 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 13) | 0.00 ± 0.00 | +0.61 | -0.55 | -1.15 | -0.00 | -0.04 | -0.03 | -1.08 | – | – | – | – | – | – |
| K of L1H1@5 (query 13) | 0.00 ± 0.00 | +0.46 | +0.44 | -0.03 | -0.00 | +0.01 | +0.01 | -0.04 | – | – | – | – | – | – |
| K of L2H0@5 (query 13) | 0.03 ± 0.01 | +0.82 | +14.53 | +13.71 | +0.00 | -0.00 | +0.01 | +3.63 | +5.75 | +1.65 | +2.06 | – | – | – |
| K of L2H1@5 (query 13) | 0.10 ± 0.03 | +6.03 | +15.94 | +9.91 | -0.00 | -0.02 | -0.02 | +3.14 | +4.13 | +1.18 | +1.00 | – | – | – |
| K of L3H0@5 (query 13) | 0.00 ± 0.00 | -2.68 | -0.41 | +2.27 | -0.00 | +0.01 | +0.01 | +0.12 | +0.20 | +0.55 | -0.68 | +0.89 | +0.00 | +0.86 |
| K of L3H1@5 (query 13) | 0.01 ± 0.00 | +7.90 | +13.98 | +6.08 | +0.00 | -0.00 | +0.01 | +0.17 | +3.26 | +1.43 | -0.48 | +0.78 | -0.02 | +0.72 |
| K of L0H0@3 (query 13) | 0.00 ± 0.00 | -0.05 | -0.35 | -0.30 | -0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 13) | 0.00 ± 0.00 | +0.26 | -0.09 | -0.35 | -0.35 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 13) | 0.00 ± 0.00 | -1.47 | -1.81 | -0.34 | +0.01 | -0.06 | -0.01 | -0.29 | – | – | – | – | – | – |
| K of L1H1@3 (query 13) | 0.00 ± 0.00 | +0.46 | -0.06 | -0.52 | +0.00 | +0.00 | +0.01 | -0.52 | – | – | – | – | – | – |
| K of L2H0@3 (query 13) | 0.00 ± 0.00 | +16.15 | +12.45 | -3.70 | +0.02 | -0.02 | +0.03 | -1.42 | -0.11 | -1.71 | -1.43 | – | – | – |
| K of L2H1@3 (query 13) | 0.04 ± 0.04 | +16.40 | +10.13 | -6.27 | +0.01 | -0.05 | -0.01 | -5.28 | -0.04 | -0.39 | -1.11 | – | – | – |
| K of L3H0@3 (query 13) | 0.00 ± 0.00 | -0.22 | -0.05 | +0.18 | -0.00 | +0.03 | +0.00 | +1.25 | -0.00 | -0.10 | +0.82 | +0.00 | +0.00 | -1.69 |
| K of L3H1@3 (query 13) | 0.04 ± 0.03 | +16.86 | +2.21 | -14.65 | -0.05 | -0.02 | +0.02 | -5.53 | +0.02 | -0.96 | +1.41 | -0.00 | +0.01 | -9.61 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@13**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.17 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.30 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.09 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.25 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@13: 0.98 ± 0.00
  - edge from L2H1: 0.30 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2
  - edge from L3H1: 0.25 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_bare_adj_into_verb_offset0_m2](paths_C1-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C1-trained_bare_adj_into_verb_offset0_m2_edges](paths_C1-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: -8.94 ± 0.03 in the original, +10.13 ± 0.08 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@5 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@5 | 0 | initial | 0.99 ± 0.01 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.12 | 0.03 ± 0.02 | 0.99 ± 0.01 | 0.99 ± 0.01 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.10 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.13 ± 0.14 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.03 ± 0.02 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.10 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | -0.04 | -0.33 | -0.30 | -0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | +0.32 | -0.14 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | 0.00 ± 0.00 | -2.87 | -8.03 | -5.16 | -0.01 | -0.16 | -0.02 | -5.04 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | +0.08 | -0.53 | -0.61 | -0.01 | -0.01 | +0.00 | -0.60 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | -3.19 | -11.37 | -8.18 | +0.08 | -0.40 | -0.18 | -2.32 | -0.03 | -4.30 | -1.12 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | -1.02 | -0.58 | +0.44 | +0.07 | -0.05 | -0.08 | -0.81 | -0.00 | -1.37 | +2.94 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | +1.70 | -8.69 | -10.39 | -0.01 | -0.08 | -0.04 | -2.88 | +0.00 | +0.08 | -2.32 | +0.00 | +0.02 | -5.94 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | -10.30 | -17.09 | -6.79 | -0.00 | -0.14 | -0.03 | +0.20 | +0.02 | +1.69 | -6.13 | -0.00 | -0.03 | -3.67 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@5**: node patch 0.99 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.12 ± 0.13 | none | – |
| L0H1 | 0.03 ± 0.02 | none | – |

**MLP3@5**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.11 ± 0.02 | none | – |
| L3H0 | -0.01 ± 0.00 | none | – |
| L3H1 | 0.09 ± 0.01 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@5: 0.99 ± 0.01
- MLP3@5: 0.99 ± 0.00

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 9.8e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.96 ± 1.99 in the original, +15.85 ± 2.17 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 16 (`<sep>`), 17 (head-final word), 19 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@19 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.02 ± 0.03 | 0.06 ± 0.05 | 0.23 ± 0.11 | 0.00 ± 0.02 | 0.01 ± 0.02 | 0.01 ± 0.03 | 0.24 ± 0.11 |
| 2 | the swapped word (position 4) | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.26 ± 0.07 |
| 3 | the shared verb (position 6) | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.01 ± 0.02 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.11 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.48 ± 0.14 | partial | 0.03 / 0.05 / 0.92 |
| All layers: K and V of all heads at the swapped word | 16 | 0.47 ± 0.09 | partial | 0.64 / 0.36 / 0.00 |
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
| L2H0: Q, and K and V at every source position | 13 | 0.20 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.34 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.19 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 19) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 19) | 0.00 ± 0.00 | +0.23 | +0.23 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 19) | 0.00 ± 0.00 | -0.89 | +0.28 | +1.17 | +0.00 | +0.04 | +0.03 | +1.10 | – | – | – | – | – | – |
| K of L1H1@6 (query 19) | 0.00 ± 0.00 | +0.48 | +0.50 | +0.01 | -0.00 | -0.00 | -0.01 | +0.03 | – | – | – | – | – | – |
| K of L2H0@6 (query 19) | 0.02 ± 0.03 | +18.31 | +3.24 | -15.08 | -0.00 | +0.00 | -0.01 | -4.46 | -6.96 | -1.93 | -2.37 | – | – | – |
| K of L2H1@6 (query 19) | 0.06 ± 0.05 | +15.92 | +6.23 | -9.69 | -0.00 | +0.03 | +0.00 | -2.92 | -4.92 | -0.91 | -1.39 | – | – | – |
| K of L3H0@6 (query 19) | 0.00 ± 0.00 | +0.79 | -1.36 | -2.14 | +0.00 | -0.01 | -0.01 | +0.35 | +0.74 | -0.85 | +0.52 | -1.27 | +0.04 | -1.85 |
| K of L3H1@6 (query 19) | 0.01 ± 0.02 | +18.29 | +8.91 | -9.38 | +0.00 | +0.01 | -0.02 | -0.56 | -3.92 | -2.12 | -0.38 | -0.67 | +0.01 | -1.66 |
| K of L0H0@4 (query 19) | 0.00 ± 0.00 | -0.36 | -0.05 | +0.31 | +0.31 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 19) | 0.00 ± 0.00 | -0.06 | +0.23 | +0.30 | +0.30 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 19) | 0.00 ± 0.00 | -2.02 | -1.74 | +0.28 | -0.01 | +0.04 | +0.01 | +0.22 | – | – | – | – | – | – |
| K of L1H1@4 (query 19) | 0.00 ± 0.00 | -0.02 | +0.53 | +0.55 | +0.00 | -0.00 | -0.00 | +0.56 | – | – | – | – | – | – |
| K of L2H0@4 (query 19) | 0.01 ± 0.02 | +10.84 | +18.43 | +7.59 | +0.08 | +0.03 | +0.00 | +7.09 | +0.03 | -0.10 | +0.10 | – | – | – |
| K of L2H1@4 (query 19) | 0.01 ± 0.02 | +8.17 | +15.75 | +7.58 | +0.03 | +0.06 | +0.01 | +6.85 | +0.00 | -0.55 | +0.93 | – | – | – |
| K of L3H0@4 (query 19) | 0.00 ± 0.00 | +0.11 | +0.42 | +0.31 | +0.01 | -0.02 | +0.00 | -1.80 | +0.01 | +0.29 | -0.83 | -0.01 | -0.02 | +2.85 |
| K of L3H1@4 (query 19) | 0.02 ± 0.03 | +5.61 | +18.91 | +13.30 | +0.07 | +0.01 | -0.01 | +4.52 | -0.01 | +0.22 | -0.87 | -0.00 | -0.03 | +10.32 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@19**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.15 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.24 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.19 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@19: 0.98 ± 0.00
  - edge from L2H1: 0.24 ± 0.03; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.8e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_det_verb_into_adj_offset0_m2](paths_C1-trained_det_verb_into_adj_offset0_m2.png)

![paths_C1-trained_det_verb_into_adj_offset0_m2_edges](paths_C1-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: +10.25 ± 0.07 in the original, -9.00 ± 0.03 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP2@6 | 0 | initial | 0.37 ± 0.06 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.97 ± 0.13 | 1.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.66 ± 0.04 | carries | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.17 ± 0.22 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.02 ± 0.12 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.02 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.03 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.05 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.24 ± 0.02 | partial | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | -0.35 | -0.04 | +0.31 | +0.31 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | -0.12 | +0.32 | +0.45 | +0.45 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | 0.00 ± 0.00 | -7.54 | -2.40 | +5.14 | -0.01 | +0.08 | +0.02 | +5.00 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | -0.82 | +0.18 | +1.00 | +0.01 | +0.00 | -0.00 | +0.99 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | +7.83 | +11.10 | +3.27 | +0.15 | -0.14 | -0.04 | +11.47 | -0.06 | -2.50 | -5.07 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | -4.81 | -3.39 | +1.42 | -0.06 | -0.01 | +0.07 | +5.01 | -0.02 | -0.20 | -2.86 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | +0.25 | -1.68 | -1.92 | -0.03 | -0.01 | -0.01 | -1.01 | -0.01 | +0.13 | -1.84 | +0.03 | +0.04 | +1.10 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | +2.83 | +16.47 | +13.64 | +0.04 | +0.04 | +0.01 | +4.98 | -0.08 | +0.11 | -2.36 | +0.04 | -0.06 | +11.86 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.16 ± 0.22 | none | – |
| L0H1 | 0.02 ± 0.12 | none | – |

**MLP2@6**: node patch 0.37 ± 0.06.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.01 ± 0.02 | none | – |
| L1H0 | 0.03 ± 0.00 | none | – |
| L1H1 | -0.03 ± 0.00 | none | – |
| MLP1 | -0.02 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.02 ± 0.00 | none | – |
| L2H0 | -0.03 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.35 ± 0.05 | partial | – |
| L3H0 | 0.05 ± 0.00 | none | – |
| L3H1 | 0.24 ± 0.02 | partial | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@6: 1.00 ± 0.00
- MLP2@6: 0.37 ± 0.06
- MLP3@6: 1.00 ± 0.00
  - edge from MLP2: 0.35 ± 0.05; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@6: 0.37 ± 0.06 (already in the exploration: an initial receiver)
  - edge from L3H1: 0.24 ± 0.02; it becomes 15 receivers (8 new, 7 already in the exploration), 15 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.85 ± 2.17 in the original, -15.96 ± 1.99 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 15 (`<sep>`), 16 (head-final word), 17 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@17 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.08 ± 0.03 | 0.16 ± 0.04 | 0.31 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.36 ± 0.08 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.05 ± 0.05 | 0.06 ± 0.06 | 0.03 ± 0.05 | 0.08 ± 0.08 | 0.28 ± 0.15 | 0.25 ± 0.13 |
| 3 | the shared verb (position 6) | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.02 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.04 ± 0.02 | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.06 ± 0.04 | 0.06 ± 0.04 | 0.04 ± 0.02 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.51 ± 0.12 | carries | 0.47 / 0.53 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.50 ± 0.14 | partial | 0.02 / 0.05 / 0.94 |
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
| L2H0: Q, and K and V at every source position | 13 | 0.25 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.41 ± 0.05 | partial | 0.95 / 0.05 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.26 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 17) | 0.00 ± 0.00 | -0.06 | -0.06 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 17) | 0.00 ± 0.00 | +0.23 | +0.23 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 17) | 0.00 ± 0.00 | +0.44 | -0.92 | -1.36 | +0.00 | -0.03 | -0.03 | -1.28 | – | – | – | – | – | – |
| K of L1H1@6 (query 17) | 0.00 ± 0.00 | +0.48 | +0.48 | +0.00 | +0.00 | +0.01 | +0.01 | -0.01 | – | – | – | – | – | – |
| K of L2H0@6 (query 17) | 0.08 ± 0.03 | +2.87 | +18.81 | +15.94 | +0.00 | +0.01 | +0.01 | +4.36 | +6.57 | +2.22 | +2.04 | – | – | – |
| K of L2H1@6 (query 17) | 0.16 ± 0.04 | +6.36 | +16.71 | +10.35 | -0.00 | -0.02 | -0.01 | +2.46 | +4.74 | +1.29 | +1.44 | – | – | – |
| K of L3H0@6 (query 17) | 0.00 ± 0.00 | -1.27 | +1.36 | +2.63 | +0.00 | +0.01 | +0.01 | +0.19 | -0.19 | +0.73 | -0.70 | +0.93 | -0.01 | +1.45 |
| K of L3H1@6 (query 17) | 0.02 ± 0.01 | +10.15 | +17.88 | +7.73 | +0.00 | -0.00 | +0.01 | +0.45 | +3.00 | +1.89 | +0.02 | +0.89 | +0.03 | +1.29 |
| K of L0H0@4 (query 17) | 0.00 ± 0.00 | -0.06 | -0.37 | -0.32 | -0.32 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 17) | 0.00 ± 0.00 | +0.23 | -0.06 | -0.29 | -0.29 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 17) | 0.00 ± 0.00 | -1.95 | -2.30 | -0.34 | +0.01 | -0.05 | -0.02 | -0.29 | – | – | – | – | – | – |
| K of L1H1@4 (query 17) | 0.00 ± 0.00 | +0.49 | -0.08 | -0.57 | +0.00 | +0.00 | +0.00 | -0.58 | – | – | – | – | – | – |
| K of L2H0@4 (query 17) | 0.00 ± 0.00 | +18.83 | +11.04 | -7.79 | -0.04 | +0.00 | +0.01 | -8.00 | -0.05 | -0.29 | +0.24 | – | – | – |
| K of L2H1@4 (query 17) | 0.05 ± 0.05 | +16.49 | +8.78 | -7.71 | -0.01 | -0.05 | -0.00 | -7.61 | -0.01 | +0.24 | -0.52 | – | – | – |
| K of L3H0@4 (query 17) | 0.00 ± 0.00 | +0.93 | +0.30 | -0.63 | -0.01 | +0.02 | +0.00 | +1.28 | -0.01 | -0.20 | +1.09 | +0.00 | +0.02 | -2.68 |
| K of L3H1@4 (query 17) | 0.04 ± 0.02 | +19.57 | +3.48 | -16.08 | -0.07 | -0.01 | +0.01 | -5.66 | +0.01 | -0.50 | +1.95 | -0.01 | +0.05 | -11.28 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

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
| L2H0 | 0.19 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.30 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.09 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.25 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@17: 0.99 ± 0.00
  - edge from L2H1: 0.30 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2
  - edge from L3H1: 0.25 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.1e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_det_adj_into_verb_offset0_m2](paths_C1-trained_det_adj_into_verb_offset0_m2.png)

![paths_C1-trained_det_adj_into_verb_offset0_m2_edges](paths_C1-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: -9.00 ± 0.03 in the original, +10.25 ± 0.07 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@6 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@6 | 0 | initial | 0.98 ± 0.01 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.10 | 0.04 ± 0.03 | 0.98 ± 0.01 | 0.98 ± 0.01 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.11 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.17 ± 0.12 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.04 ± 0.03 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.11 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | -0.04 | -0.35 | -0.31 | -0.31 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | +0.32 | -0.12 | -0.45 | -0.45 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | 0.00 ± 0.00 | -3.60 | -8.85 | -5.25 | -0.01 | -0.14 | -0.04 | -5.12 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | +0.06 | -0.62 | -0.69 | -0.01 | -0.01 | +0.00 | -0.67 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | -4.07 | -11.32 | -7.25 | +0.07 | -0.34 | -0.16 | -1.74 | -0.02 | -3.87 | -1.21 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | -1.19 | -0.93 | +0.25 | +0.06 | -0.05 | -0.09 | -1.22 | -0.00 | -1.09 | +2.86 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | +1.43 | -9.55 | -10.99 | -0.00 | -0.07 | -0.02 | -2.98 | -0.00 | -0.25 | -2.07 | +0.01 | +0.09 | -6.21 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | -8.70 | -17.61 | -8.91 | -0.01 | -0.12 | -0.01 | -0.59 | +0.01 | +1.03 | -5.40 | -0.01 | -0.19 | -4.78 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@6**: node patch 0.98 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.16 ± 0.11 | none | – |
| L0H1 | 0.04 ± 0.03 | none | – |

**MLP3@6**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.16 ± 0.02 | none | – |
| L3H0 | -0.01 ± 0.00 | none | – |
| L3H1 | 0.10 ± 0.01 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@6: 0.98 ± 0.01
- MLP3@6: 0.99 ± 0.00

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 7.8e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 7.8e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.92 ± 2.10 in the original, +15.96 ± 2.20 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 12 (`<sep>`), 13 (head-final word), 14 (head-final word), 16 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.03 ± 0.03 | 0.08 ± 0.05 | 0.27 ± 0.10 | 0.01 ± 0.02 | 0.01 ± 0.03 | 0.01 ± 0.03 | 0.27 ± 0.10 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.04 ± 0.04 | 0.05 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.26 ± 0.07 |
| 3 | the shared verb (position 7) | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.03 | 0.00 ± 0.03 | 0.02 ± 0.02 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.11 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.47 ± 0.13 | partial | 0.06 / 0.08 / 0.86 |
| All layers: K and V of all heads at the swapped word | 16 | 0.46 ± 0.10 | partial | 0.59 / 0.41 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.20 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.34 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.19 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 16) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 16) | 0.00 ± 0.00 | +0.27 | +0.27 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 16) | 0.00 ± 0.00 | -0.57 | +1.30 | +1.87 | +0.00 | +0.03 | +0.02 | +1.82 | – | – | – | – | – | – |
| K of L1H1@7 (query 16) | 0.00 ± 0.00 | +0.32 | +0.29 | -0.03 | +0.00 | -0.00 | -0.00 | -0.02 | – | – | – | – | – | – |
| K of L2H0@7 (query 16) | 0.03 ± 0.03 | +22.17 | +6.96 | -15.21 | +0.00 | +0.03 | -0.01 | -2.52 | -6.03 | -0.86 | -4.51 | – | – | – |
| K of L2H1@7 (query 16) | 0.08 ± 0.05 | +21.41 | +9.29 | -12.12 | -0.00 | +0.02 | -0.01 | -4.64 | -6.03 | +1.43 | -1.60 | – | – | – |
| K of L3H0@7 (query 16) | 0.00 ± 0.00 | +0.54 | +0.36 | -0.18 | +0.00 | -0.00 | -0.01 | +0.75 | +0.43 | -1.05 | +0.27 | -0.37 | -0.01 | +0.12 |
| K of L3H1@7 (query 16) | 0.02 ± 0.02 | +17.21 | +5.32 | -11.88 | -0.00 | +0.01 | -0.02 | -0.06 | -4.34 | -2.59 | -0.28 | +0.74 | -0.00 | -2.29 |
| K of L0H0@3 (query 16) | 0.00 ± 0.00 | -0.35 | -0.05 | +0.31 | +0.31 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 16) | 0.00 ± 0.00 | -0.07 | +0.23 | +0.30 | +0.30 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 16) | 0.00 ± 0.00 | -1.98 | -1.58 | +0.41 | -0.01 | +0.05 | +0.01 | +0.35 | – | – | – | – | – | – |
| K of L1H1@3 (query 16) | 0.00 ± 0.00 | -0.15 | +0.47 | +0.62 | +0.00 | -0.00 | -0.00 | +0.62 | – | – | – | – | – | – |
| K of L2H0@3 (query 16) | 0.00 ± 0.00 | +13.69 | +19.92 | +6.24 | +0.03 | +0.12 | +0.02 | +2.77 | -0.03 | +0.84 | +1.59 | – | – | – |
| K of L2H1@3 (query 16) | 0.04 ± 0.04 | +14.26 | +22.59 | +8.34 | -0.00 | +0.10 | -0.02 | +4.91 | -0.06 | +0.06 | +2.48 | – | – | – |
| K of L3H0@3 (query 16) | 0.00 ± 0.00 | +0.58 | +1.58 | +1.00 | -0.00 | -0.01 | -0.01 | -1.87 | +0.01 | +0.35 | -0.67 | -0.00 | -0.01 | +3.49 |
| K of L3H1@3 (query 16) | 0.02 ± 0.03 | +4.42 | +18.07 | +13.65 | +0.06 | +0.04 | -0.01 | +4.50 | -0.06 | +0.79 | -0.69 | +0.00 | -0.02 | +9.40 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@16**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.16 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.25 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.19 ± 0.05 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@16: 0.98 ± 0.00
  - edge from L2H1: 0.25 ± 0.04; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_bare_verb_into_adj_offset0_m2](paths_C2-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C2-trained_bare_verb_into_adj_offset0_m2_edges](paths_C2-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: +8.42 ± 0.05 in the original, -8.86 ± 0.03 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@7 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP2@7 | 0 | initial | 0.28 ± 0.07 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.43 ± 0.45 | 1.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.01 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.17 ± 0.14 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.02 ± 0.02 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.01 ± 0.02 | none | – |
| L2H0: Q, and K and V at every source position | 11 | -0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | -0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.13 ± 0.01 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | -0.32 | -0.03 | +0.29 | +0.29 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.00 | -0.14 | +0.33 | +0.46 | +0.46 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | -7.24 | -2.49 | +4.76 | -0.01 | +0.10 | +0.01 | +4.60 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | -1.13 | +0.06 | +1.19 | +0.01 | +0.01 | -0.00 | +1.17 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | +2.43 | +5.18 | +2.75 | +0.13 | -0.09 | -0.04 | +12.14 | -0.18 | -2.54 | -5.57 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -9.51 | -4.10 | +5.40 | -0.06 | +0.03 | +0.11 | +8.85 | -0.09 | -0.14 | -2.37 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | -2.91 | +6.14 | +9.05 | -0.02 | +0.04 | -0.01 | +1.45 | -0.02 | +0.62 | -1.07 | +0.02 | +0.01 | +8.05 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | +1.10 | +13.69 | +12.59 | +0.07 | -0.05 | -0.02 | +4.57 | -0.15 | -1.93 | -2.40 | +0.03 | -0.01 | +13.31 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@7**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.02 ± 0.02 | none | – |
| L0H1 | 0.00 ± 0.01 | none | – |

**MLP2@7**: node patch 0.28 ± 0.07.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.04 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | -0.01 ± 0.00 | none | – |
| MLP1 | -0.02 ± 0.01 | none | – |
| L2H0 | 0.02 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.03 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.08 ± 0.00 | none | – |
| L2H0 | -0.03 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.27 ± 0.06 | partial | – |
| L3H0 | -0.01 ± 0.00 | none | – |
| L3H1 | 0.13 ± 0.01 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@7: 1.00 ± 0.00
- MLP2@7: 0.28 ± 0.07
- MLP3@7: 0.99 ± 0.00
  - edge from MLP2: 0.27 ± 0.06; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@7: 0.28 ± 0.07 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 8.5e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 8.5e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.96 ± 2.20 in the original, -15.92 ± 2.10 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 11 (`<sep>`), 12 (head-final word), 13 (head-final word), 14 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@14 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.18 ± 0.04 | 0.06 ± 0.03 | 0.28 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.34 ± 0.08 |
| 2 | the swapped word (position 3) | 0.01 ± 0.01 | 0.10 ± 0.07 | 0.15 ± 0.09 | 0.04 ± 0.05 | 0.09 ± 0.09 | 0.31 ± 0.15 | 0.28 ± 0.13 |
| 3 | the shared verb (position 7) | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.03 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.06 ± 0.06 | 0.06 ± 0.06 | 0.00 ± 0.00 | 0.05 ± 0.05 | 0.05 ± 0.05 | 0.06 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.39 ± 0.10 | partial | 0.84 / 0.16 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.51 ± 0.14 | carries | 0.06 / 0.08 / 0.86 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.26 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.43 ± 0.05 | partial | 0.89 / 0.11 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.25 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | -0.04 | -0.04 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | +0.31 | +0.31 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | +1.26 | -0.50 | -1.76 | -0.00 | -0.03 | -0.02 | -1.70 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | +0.23 | +0.27 | +0.04 | +0.00 | +0.00 | +0.00 | +0.04 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.18 ± 0.04 | +6.57 | +21.18 | +14.61 | +0.00 | -0.05 | -0.00 | +0.57 | +6.85 | +1.66 | +6.77 | – | – | – |
| K of L2H1@7 (query 14) | 0.06 ± 0.03 | +9.57 | +21.09 | +11.53 | -0.00 | -0.03 | +0.01 | +4.09 | +6.54 | -1.14 | +3.15 | – | – | – |
| K of L3H0@7 (query 14) | 0.00 ± 0.00 | -1.17 | -0.08 | +1.09 | -0.00 | +0.00 | +0.01 | -0.52 | +0.29 | +0.90 | -0.17 | +0.28 | +0.00 | +0.51 |
| K of L3H1@7 (query 14) | 0.03 ± 0.03 | +5.36 | +15.01 | +9.64 | -0.00 | -0.02 | +0.00 | -1.61 | +4.81 | +2.46 | +2.26 | +0.16 | +0.00 | +3.69 |
| K of L0H0@3 (query 14) | 0.00 ± 0.00 | -0.04 | -0.34 | -0.30 | -0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 14) | 0.00 ± 0.00 | +0.26 | -0.08 | -0.34 | -0.34 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 14) | 0.00 ± 0.00 | -1.47 | -1.85 | -0.37 | +0.01 | -0.06 | -0.01 | -0.32 | – | – | – | – | – | – |
| K of L1H1@3 (query 14) | 0.00 ± 0.00 | +0.44 | -0.14 | -0.58 | -0.00 | +0.00 | +0.01 | -0.58 | – | – | – | – | – | – |
| K of L2H0@3 (query 14) | 0.01 ± 0.01 | +18.80 | +13.98 | -4.82 | +0.05 | -0.12 | +0.01 | -0.95 | +0.02 | -2.74 | -2.20 | – | – | – |
| K of L2H1@3 (query 14) | 0.10 ± 0.07 | +22.44 | +15.12 | -7.32 | +0.06 | -0.07 | +0.06 | -4.19 | +0.04 | -1.42 | -2.84 | – | – | – |
| K of L3H0@3 (query 14) | 0.00 ± 0.00 | +0.84 | +0.46 | -0.39 | +0.01 | +0.01 | +0.01 | +1.20 | +0.01 | -0.22 | +0.76 | +0.00 | +0.01 | -2.00 |
| K of L3H1@3 (query 14) | 0.06 ± 0.06 | +16.71 | +1.86 | -14.85 | -0.02 | -0.06 | +0.01 | -5.27 | +0.07 | -1.89 | +1.24 | -0.01 | +0.03 | -9.01 |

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
| L2H0 | 0.19 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.30 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.09 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.24 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@14: 0.99 ± 0.00
  - edge from L2H1: 0.30 ± 0.04; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2
  - edge from L3H1: 0.24 ± 0.05; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): L2H0 → MLP3@14 0.190 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.5e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_bare_adj_into_verb_offset0_m2](paths_C2-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C2-trained_bare_adj_into_verb_offset0_m2_edges](paths_C2-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: -8.86 ± 0.03 in the original, +8.42 ± 0.05 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@7 | 0 | initial | 0.99 ± 0.01 | carries | – |
| V of L0H0@3 (query 7) | 0 | initial | 0.63 ± 0.34 | carries | – |
| V of L0H1@3 (query 7) | 0 | initial | 0.23 ± 0.29 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.03 ± 0.06 | 0.63 ± 0.34 | 0.23 ± 0.29 | 0.99 ± 0.01 | 0.99 ± 0.01 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.08 ± 0.03 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.66 ± 0.33 | carries | – |
| L0H1: Q, and K and V at every source position | 11 | 0.24 ± 0.29 | partial | – |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 11 | -0.01 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.12 ± 0.02 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | -0.03 | -0.32 | -0.29 | -0.29 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.01 | +0.33 | -0.14 | -0.46 | -0.46 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | -3.48 | -8.63 | -5.14 | -0.01 | -0.17 | -0.02 | -5.02 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | -0.09 | -1.02 | -0.92 | -0.01 | -0.02 | +0.00 | -0.90 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | -4.71 | -14.42 | -9.71 | +0.08 | -0.44 | -0.19 | -2.61 | -0.00 | -4.56 | -2.11 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -1.74 | -4.21 | -2.46 | +0.05 | -0.04 | -0.07 | -2.81 | -0.01 | -0.93 | +1.64 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | +1.14 | -8.84 | -9.97 | +0.00 | -0.08 | -0.05 | -2.41 | -0.00 | +0.14 | -3.03 | +0.00 | +0.02 | -5.43 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | -10.67 | -18.13 | -7.46 | -0.01 | -0.12 | -0.03 | -0.53 | +0.05 | +2.21 | -6.20 | -0.00 | -0.03 | -4.13 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@3 (query 7)**: node patch 0.63 ± 0.34.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.63 ± 0.34 | carries | – |

**V of L0H1@3 (query 7)**: node patch 0.23 ± 0.29.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.23 ± 0.29 | partial | – |

**MLP0@7**: node patch 0.99 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.64 ± 0.34 | carries | – |
| L0H1 | 0.23 ± 0.29 | partial | – |

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.02 ± 0.01 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.17 ± 0.06 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.12 ± 0.02 | none | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@3 (query 7): 0.63 ± 0.34
  - edge from emb: 0.63 ± 0.34; a path ends here
- V of L0H1@3 (query 7): 0.23 ± 0.29
  - edge from emb: 0.23 ± 0.29; a path ends here
- MLP0@7: 0.99 ± 0.01
  - edge from L0H0: 0.64 ± 0.34; it becomes 17 receivers (6 new, 11 already in the exploration), 16 below 0.2
    - V of L0H0@3 (query 7): 0.63 ± 0.34 (already in the exploration: an initial receiver)
  - edge from L0H1: 0.23 ± 0.29; it becomes 17 receivers (6 new, 11 already in the exploration), 16 below 0.2
    - V of L0H1@3 (query 7): 0.23 ± 0.29 (already in the exploration: an initial receiver)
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

Unpatched value of the measurement before it is normalized: -15.84 ± 2.12 in the original, +15.98 ± 2.17 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 14 (`<sep>`), 15 (head-final word), 16 (head-final word), 17 (head-final word), 19 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@19 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.03 ± 0.04 | 0.08 ± 0.06 | 0.24 ± 0.12 | 0.01 ± 0.02 | 0.01 ± 0.03 | 0.01 ± 0.03 | 0.24 ± 0.12 |
| 2 | the swapped word (position 4) | 0.00 ± 0.01 | 0.03 ± 0.03 | 0.05 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.28 ± 0.09 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.03 | 0.00 ± 0.03 | 0.02 ± 0.02 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.46 ± 0.16 | partial | 0.06 / 0.08 / 0.86 |
| All layers: K and V of all heads at the swapped word | 16 | 0.45 ± 0.11 | partial | 0.58 / 0.42 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.22 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.37 ± 0.04 | partial | 0.98 / 0.02 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | 0.20 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 19) | 0.00 ± 0.00 | -0.06 | -0.06 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 19) | 0.00 ± 0.00 | +0.27 | +0.27 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 19) | 0.00 ± 0.00 | -0.74 | +1.02 | +1.76 | +0.00 | +0.03 | +0.03 | +1.71 | – | – | – | – | – | – |
| K of L1H1@8 (query 19) | 0.00 ± 0.00 | +0.35 | +0.27 | -0.07 | +0.00 | -0.00 | -0.00 | -0.07 | – | – | – | – | – | – |
| K of L2H0@8 (query 19) | 0.03 ± 0.04 | +24.97 | +10.02 | -14.95 | +0.00 | +0.01 | -0.01 | -3.02 | -5.82 | -0.80 | -3.82 | – | – | – |
| K of L2H1@8 (query 19) | 0.08 ± 0.06 | +21.06 | +9.78 | -11.28 | -0.00 | +0.03 | -0.01 | -3.32 | -5.87 | +0.66 | -1.53 | – | – | – |
| K of L3H0@8 (query 19) | 0.00 ± 0.00 | +1.40 | +0.73 | -0.68 | +0.00 | -0.01 | -0.01 | +0.53 | +0.33 | -1.17 | +0.52 | -0.53 | +0.06 | +0.08 |
| K of L3H1@8 (query 19) | 0.02 ± 0.02 | +18.65 | +7.02 | -11.63 | -0.00 | +0.00 | -0.02 | -0.43 | -4.12 | -2.85 | -0.15 | +0.58 | +0.03 | -1.44 |
| K of L0H0@4 (query 19) | 0.00 ± 0.00 | -0.36 | -0.05 | +0.31 | +0.31 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 19) | 0.00 ± 0.00 | -0.06 | +0.23 | +0.30 | +0.30 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 19) | 0.00 ± 0.00 | -2.36 | -1.94 | +0.43 | -0.01 | +0.05 | +0.01 | +0.37 | – | – | – | – | – | – |
| K of L1H1@4 (query 19) | 0.00 ± 0.00 | -0.16 | +0.50 | +0.66 | +0.00 | -0.00 | -0.00 | +0.66 | – | – | – | – | – | – |
| K of L2H0@4 (query 19) | 0.00 ± 0.01 | +14.10 | +23.31 | +9.21 | +0.10 | +0.08 | +0.02 | +8.71 | -0.02 | -0.21 | +0.17 | – | – | – |
| K of L2H1@4 (query 19) | 0.03 ± 0.03 | +12.92 | +21.97 | +9.05 | +0.02 | +0.10 | -0.00 | +7.23 | -0.04 | -0.08 | +1.39 | – | – | – |
| K of L3H0@4 (query 19) | 0.00 ± 0.00 | +1.57 | +2.29 | +0.72 | +0.00 | -0.01 | -0.01 | -1.96 | +0.01 | +0.29 | -0.91 | -0.00 | -0.07 | +3.79 |
| K of L3H1@4 (query 19) | 0.03 ± 0.04 | +6.66 | +20.06 | +13.40 | +0.07 | +0.03 | -0.01 | +4.50 | -0.03 | +0.45 | -1.14 | +0.00 | -0.12 | +10.75 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@19**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.17 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.27 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.07 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.20 ± 0.05 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@19: 0.98 ± 0.00
  - edge from L2H1: 0.27 ± 0.04; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): L3H1 → MLP3@19 0.200 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_det_verb_into_adj_offset0_m2](paths_C2-trained_det_verb_into_adj_offset0_m2.png)

![paths_C2-trained_det_verb_into_adj_offset0_m2_edges](paths_C2-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.46 ± 0.05 in the original, -8.88 ± 0.03 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 1.00 ± 0.01 | carries | – |
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP2@8 | 0 | initial | 0.29 ± 0.07 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.30 ± 0.41 | 1.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.02 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.23 ± 0.12 | partial | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | – |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 11 | -0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.15 ± 0.02 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | -0.34 | -0.04 | +0.30 | +0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | -0.12 | +0.31 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -7.52 | -2.80 | +4.72 | -0.01 | +0.09 | +0.02 | +4.57 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | -1.26 | +0.09 | +1.35 | +0.01 | +0.01 | -0.00 | +1.33 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | +2.33 | +4.57 | +2.24 | +0.13 | -0.08 | -0.00 | +10.94 | -0.10 | -2.11 | -5.74 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -9.77 | -4.44 | +5.34 | -0.06 | +0.03 | +0.12 | +8.85 | -0.04 | -0.10 | -2.73 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | -3.01 | +6.71 | +9.72 | -0.02 | +0.04 | -0.01 | +2.20 | -0.01 | +0.39 | -1.01 | +0.04 | +0.12 | +8.16 |
| K of L3H1@4 (query 8) | 0.00 ± 0.00 | +1.45 | +14.21 | +12.76 | +0.07 | -0.04 | -0.02 | +5.41 | -0.09 | -1.72 | -2.40 | +0.05 | -0.01 | +12.48 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@8**: node patch 1.00 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.01 ± 0.01 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@8**: node patch 0.29 ± 0.07.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.04 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | -0.01 ± 0.00 | none | – |
| MLP1 | -0.01 ± 0.02 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.08 ± 0.01 | none | – |
| L2H0 | -0.02 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.28 ± 0.07 | partial | – |
| L3H0 | -0.01 ± 0.01 | none | – |
| L3H1 | 0.15 ± 0.02 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@8: 1.00 ± 0.01
- MLP2@8: 0.29 ± 0.07
- MLP3@8: 0.99 ± 0.00
  - edge from MLP2: 0.28 ± 0.07; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.29 ± 0.07 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.98 ± 2.17 in the original, -15.84 ± 2.12 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 13 (`<sep>`), 14 (head-final word), 15 (head-final word), 16 (head-final word), 17 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@17 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.18 ± 0.04 | 0.06 ± 0.03 | 0.30 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.34 ± 0.09 |
| 2 | the swapped word (position 4) | 0.04 ± 0.04 | 0.09 ± 0.07 | 0.22 ± 0.12 | 0.03 ± 0.05 | 0.07 ± 0.08 | 0.29 ± 0.15 | 0.28 ± 0.14 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.03 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.05 ± 0.05 | 0.05 ± 0.05 | 0.00 ± 0.00 | 0.05 ± 0.05 | 0.05 ± 0.05 | 0.05 ± 0.05 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.37 ± 0.11 | partial | 0.88 / 0.12 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.52 ± 0.17 | carries | 0.06 / 0.08 / 0.86 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.24 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.39 ± 0.05 | partial | 0.98 / 0.02 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | 0.23 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 17) | 0.00 ± 0.00 | -0.06 | -0.06 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 17) | 0.00 ± 0.00 | +0.26 | +0.26 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 17) | 0.00 ± 0.00 | +0.93 | -0.73 | -1.66 | +0.00 | -0.03 | -0.02 | -1.60 | – | – | – | – | – | – |
| K of L1H1@8 (query 17) | 0.00 ± 0.00 | +0.24 | +0.32 | +0.08 | +0.00 | +0.00 | +0.00 | +0.07 | – | – | – | – | – | – |
| K of L2H0@8 (query 17) | 0.18 ± 0.04 | +9.19 | +24.24 | +15.04 | -0.00 | -0.03 | +0.00 | +2.04 | +6.94 | +1.51 | +5.97 | – | – | – |
| K of L2H1@8 (query 17) | 0.06 ± 0.03 | +10.51 | +21.51 | +11.00 | -0.00 | -0.04 | +0.00 | +3.19 | +6.73 | -0.57 | +2.83 | – | – | – |
| K of L3H0@8 (query 17) | 0.00 ± 0.00 | -0.13 | +1.17 | +1.31 | -0.00 | +0.01 | +0.01 | -0.43 | +0.06 | +1.13 | -0.17 | +0.45 | -0.05 | +0.66 |
| K of L3H1@8 (query 17) | 0.02 ± 0.02 | +7.38 | +17.31 | +9.94 | +0.00 | -0.02 | +0.00 | -1.25 | +4.68 | +2.89 | +2.52 | +0.15 | -0.06 | +3.38 |
| K of L0H0@4 (query 17) | 0.00 ± 0.00 | -0.06 | -0.37 | -0.32 | -0.32 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 17) | 0.00 ± 0.00 | +0.23 | -0.06 | -0.29 | -0.29 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 17) | 0.00 ± 0.00 | -2.00 | -2.30 | -0.30 | +0.01 | -0.05 | -0.01 | -0.24 | – | – | – | – | – | – |
| K of L1H1@4 (query 17) | 0.00 ± 0.00 | +0.49 | -0.13 | -0.62 | +0.00 | +0.00 | +0.00 | -0.63 | – | – | – | – | – | – |
| K of L2H0@4 (query 17) | 0.04 ± 0.04 | +21.92 | +13.89 | -8.03 | -0.02 | -0.07 | +0.01 | -6.38 | +0.01 | -1.13 | -0.98 | – | – | – |
| K of L2H1@4 (query 17) | 0.09 ± 0.07 | +22.65 | +14.05 | -8.59 | +0.04 | -0.08 | +0.03 | -6.42 | +0.03 | -0.95 | -1.82 | – | – | – |
| K of L3H0@4 (query 17) | 0.00 ± 0.00 | +1.92 | +1.12 | -0.80 | +0.01 | +0.01 | +0.01 | +1.43 | -0.00 | -0.29 | +0.97 | -0.00 | +0.08 | -2.77 |
| K of L3H1@4 (query 17) | 0.05 ± 0.05 | +19.36 | +4.12 | -15.23 | -0.04 | -0.05 | +0.01 | -4.99 | +0.03 | -1.39 | +1.79 | -0.01 | +0.21 | -10.11 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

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
| L2H0 | 0.17 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.28 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.23 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@17: 0.99 ± 0.00
  - edge from L2H1: 0.28 ± 0.04; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2
  - edge from L3H1: 0.23 ± 0.05; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_det_adj_into_verb_offset0_m2](paths_C2-trained_det_adj_into_verb_offset0_m2.png)

![paths_C2-trained_det_adj_into_verb_offset0_m2_edges](paths_C2-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.88 ± 0.03 in the original, +8.46 ± 0.05 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.98 ± 0.01 | carries | – |
| V of L0H0@4 (query 8) | 0 | initial | 0.49 ± 0.36 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.49 ± 0.36 | 0.15 ± 0.22 | 0.98 ± 0.01 | 0.98 ± 0.01 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.98 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.08 ± 0.03 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.52 ± 0.36 | carries | – |
| L0H1: Q, and K and V at every source position | 11 | 0.15 ± 0.22 | none | – |
| L1H0: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 11 | -0.01 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | 0.13 ± 0.04 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | -0.04 | -0.34 | -0.30 | -0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | +0.31 | -0.12 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -4.18 | -9.32 | -5.14 | -0.00 | -0.15 | -0.04 | -5.01 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | -0.07 | -1.14 | -1.07 | -0.01 | -0.02 | +0.00 | -1.05 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | -6.89 | -14.51 | -7.62 | +0.08 | -0.37 | -0.16 | -0.61 | -0.01 | -4.26 | -2.36 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -2.20 | -4.63 | -2.43 | +0.05 | -0.04 | -0.07 | -2.94 | -0.01 | -0.78 | +1.62 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | +0.92 | -9.85 | -10.77 | +0.00 | -0.07 | -0.02 | -2.59 | -0.01 | -0.16 | -2.81 | +0.01 | +0.07 | -5.80 |
| K of L3H1@4 (query 8) | 0.00 ± 0.00 | -9.19 | -19.05 | -9.87 | -0.02 | -0.10 | -0.01 | -1.34 | +0.02 | +1.55 | -5.76 | -0.01 | -0.19 | -5.25 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@4 (query 8)**: node patch 0.49 ± 0.36.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.49 ± 0.36 | partial | – |

**MLP0@8**: node patch 0.98 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.50 ± 0.36 | carries | – |
| L0H1 | 0.15 ± 0.21 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.01 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.19 ± 0.06 | none | – |
| L3H0 | 0.00 ± 0.00 | none | – |
| L3H1 | 0.13 ± 0.04 | none | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@4 (query 8): 0.49 ± 0.36
  - edge from emb: 0.49 ± 0.36; a path ends here
- MLP0@8: 0.98 ± 0.01
  - edge from L0H0: 0.50 ± 0.36; it becomes 19 receivers (8 new, 11 already in the exploration), 18 below 0.2
    - V of L0H0@4 (query 8): 0.49 ± 0.36 (already in the exploration: an initial receiver)
- MLP3@8: 0.99 ± 0.00

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): MLP2 → MLP3@8 0.191 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.4e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.57 ± 1.93 in the original, +15.79 ± 2.06 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 13 (`<sep>`), 15 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.01 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.11 ± 0.04 | 0.08 ± 0.05 | 0.37 ± 0.06 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.01 ± 0.03 | 0.37 ± 0.06 |
| 2 | the swapped word (position 6) | 0.01 ± 0.01 | 0.02 ± 0.02 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.13 ± 0.06 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.03 | 0.00 ± 0.03 | 0.01 ± 0.03 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.02 ± 0.04 | 0.02 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.47 ± 0.12 | partial | 0.03 / 0.02 / 0.95 |
| All layers: K and V of all heads at the swapped word | 16 | 0.39 ± 0.14 | partial | 0.75 / 0.25 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.20 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.33 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.19 ± 0.06 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 15) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 15) | 0.00 ± 0.00 | +0.30 | +0.30 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 15) | 0.00 ± 0.00 | -0.14 | +1.44 | +1.57 | +0.00 | +0.03 | +0.02 | +1.53 | – | – | – | – | – | – |
| K of L1H1@8 (query 15) | 0.00 ± 0.00 | +0.15 | +0.10 | -0.05 | -0.00 | -0.00 | -0.00 | -0.04 | – | – | – | – | – | – |
| K of L2H0@8 (query 15) | 0.11 ± 0.04 | +31.66 | +9.26 | -22.40 | +0.00 | +0.00 | -0.01 | -4.40 | -7.58 | -1.77 | -8.35 | – | – | – |
| K of L2H1@8 (query 15) | 0.08 ± 0.05 | +27.75 | +9.46 | -18.29 | -0.00 | +0.03 | +0.03 | -1.46 | -6.89 | -2.36 | -7.34 | – | – | – |
| K of L3H0@8 (query 15) | 0.00 ± 0.00 | +0.17 | -4.13 | -4.30 | +0.00 | -0.00 | -0.00 | -0.55 | -0.94 | -0.42 | -0.87 | -1.48 | -0.01 | -0.32 |
| K of L3H1@8 (query 15) | 0.01 ± 0.03 | +17.13 | +8.82 | -8.30 | +0.00 | -0.02 | -0.02 | -2.33 | -1.58 | -1.11 | -1.71 | -0.59 | +0.01 | +1.39 |
| K of L0H0@6 (query 15) | 0.00 ± 0.00 | -0.34 | -0.05 | +0.29 | +0.29 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 15) | 0.00 ± 0.00 | -0.09 | +0.26 | +0.36 | +0.36 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 15) | 0.00 ± 0.00 | -0.70 | -1.19 | -0.49 | -0.00 | +0.04 | -0.01 | -0.50 | – | – | – | – | – | – |
| K of L1H1@6 (query 15) | 0.00 ± 0.00 | -0.30 | +0.21 | +0.51 | +0.00 | -0.00 | -0.00 | +0.52 | – | – | – | – | – | – |
| K of L2H0@6 (query 15) | 0.01 ± 0.01 | +19.96 | +29.55 | +9.60 | +0.13 | +0.02 | +0.06 | +9.40 | -0.12 | -0.20 | +0.51 | – | – | – |
| K of L2H1@6 (query 15) | 0.02 ± 0.02 | +14.82 | +27.50 | +12.68 | +0.12 | +0.05 | +0.10 | +11.63 | -0.16 | -0.64 | +1.91 | – | – | – |
| K of L3H0@6 (query 15) | 0.00 ± 0.00 | +1.49 | +0.31 | -1.19 | +0.01 | -0.01 | +0.01 | -1.52 | -0.03 | +0.17 | -0.31 | +1.18 | +0.00 | -0.79 |
| K of L3H1@6 (query 15) | 0.02 ± 0.04 | +4.24 | +18.81 | +14.56 | +0.10 | -0.02 | +0.00 | +5.37 | -0.03 | -0.51 | -0.04 | +2.18 | +0.01 | +7.82 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@15**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.18 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.28 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.19 ± 0.06 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@15: 0.98 ± 0.00
  - edge from L2H1: 0.28 ± 0.04; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.4e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_bare_verb_into_adj_offset0_m2](paths_C3-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C3-trained_bare_verb_into_adj_offset0_m2_edges](paths_C3-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.32 ± 0.05 in the original, -8.94 ± 0.03 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP2@8 | 0 | initial | 0.56 ± 0.09 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.07 | 0.01 ± 0.00 | 0.90 ± 0.22 | 1.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.18 ± 0.13 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.21 ± 0.30 | partial | – |
| L0H1: Q, and K and V at every source position | 7 | 0.02 ± 0.02 | none | – |
| L1H0: Q, and K and V at every source position | 7 | -0.01 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.10 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | -0.33 | -0.04 | +0.29 | +0.29 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | -0.14 | +0.30 | +0.44 | +0.44 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | -6.65 | -2.42 | +4.23 | -0.01 | +0.08 | +0.00 | +4.14 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | -0.33 | +1.04 | +1.37 | +0.02 | +0.01 | -0.00 | +1.35 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -0.63 | -2.55 | -1.93 | +0.12 | -0.21 | -0.15 | +7.15 | +0.11 | -5.63 | -2.82 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | -0.58 | -0.04 | +0.54 | -0.07 | -0.02 | +0.02 | +3.27 | +0.08 | +0.04 | -2.53 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | +1.96 | +7.13 | +5.16 | -0.03 | +0.01 | -0.02 | +1.21 | -0.08 | +0.60 | -0.91 | +0.73 | +0.01 | +3.84 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | +3.74 | +6.57 | +2.82 | +0.03 | -0.06 | -0.01 | +1.18 | -0.02 | -1.73 | -1.60 | -1.46 | +0.02 | +7.19 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@8**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.19 ± 0.28 | none | – |
| L0H1 | 0.02 ± 0.02 | none | – |

**MLP2@8**: node patch 0.56 ± 0.09.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.02 ± 0.01 | none | – |
| L1H0 | 0.02 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.03 ± 0.01 | none | – |
| L2H0 | 0.03 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.02 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.05 ± 0.00 | none | – |
| L2H0 | -0.03 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.32 ± 0.06 | partial | – |
| L3H0 | -0.01 ± 0.00 | none | – |
| L3H1 | 0.10 ± 0.01 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@8: 1.00 ± 0.00
- MLP2@8: 0.56 ± 0.09
- MLP3@8: 0.99 ± 0.00
  - edge from MLP2: 0.32 ± 0.06; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.56 ± 0.09 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.79 ± 2.06 in the original, -15.57 ± 1.93 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 12 (`<sep>`), 13 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@13 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.20 ± 0.04 | 0.18 ± 0.07 | 0.49 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.54 ± 0.13 |
| 2 | the swapped word (position 6) | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.12 ± 0.08 | 0.04 ± 0.06 | 0.10 ± 0.09 | 0.31 ± 0.15 | 0.18 ± 0.09 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.04 ± 0.03 | 0.04 ± 0.03 | 0.00 ± 0.00 | 0.06 ± 0.06 | 0.06 ± 0.06 | 0.04 ± 0.03 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.55 ± 0.14 | carries | 0.39 / 0.61 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.50 ± 0.08 | carries | 0.02 / 0.03 / 0.95 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.05 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.26 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.42 ± 0.06 | partial | 0.86 / 0.14 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | -0.05 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.27 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 13) | 0.00 ± 0.00 | -0.06 | -0.06 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 13) | 0.00 ± 0.00 | +0.30 | +0.30 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 13) | 0.00 ± 0.00 | +1.43 | -0.10 | -1.53 | -0.00 | -0.03 | -0.02 | -1.47 | – | – | – | – | – | – |
| K of L1H1@8 (query 13) | 0.00 ± 0.00 | +0.09 | +0.14 | +0.05 | +0.00 | +0.00 | +0.00 | +0.05 | – | – | – | – | – | – |
| K of L2H0@8 (query 13) | 0.20 ± 0.04 | +8.62 | +31.30 | +22.68 | +0.00 | +0.03 | +0.01 | +5.15 | +5.97 | +2.30 | +9.21 | – | – | – |
| K of L2H1@8 (query 13) | 0.18 ± 0.07 | +9.02 | +27.63 | +18.61 | -0.00 | -0.01 | -0.03 | +1.66 | +5.68 | +2.90 | +8.43 | – | – | – |
| K of L3H0@8 (query 13) | 0.00 ± 0.00 | -3.97 | +0.22 | +4.18 | +0.00 | +0.00 | -0.00 | +0.74 | +0.96 | +0.37 | +0.26 | +1.02 | +0.00 | +0.01 |
| K of L3H1@8 (query 13) | 0.01 ± 0.01 | +8.40 | +14.46 | +6.06 | +0.00 | +0.02 | +0.02 | +2.14 | +0.96 | +1.12 | +2.62 | +1.24 | -0.00 | -0.83 |
| K of L0H0@6 (query 13) | 0.00 ± 0.00 | -0.05 | -0.35 | -0.30 | -0.30 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 13) | 0.00 ± 0.00 | +0.26 | -0.10 | -0.36 | -0.36 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 13) | 0.00 ± 0.00 | -1.15 | -0.67 | +0.48 | +0.01 | -0.03 | +0.01 | +0.50 | – | – | – | – | – | – |
| K of L1H1@6 (query 13) | 0.00 ± 0.00 | +0.20 | -0.31 | -0.51 | +0.00 | +0.00 | +0.00 | -0.52 | – | – | – | – | – | – |
| K of L2H0@6 (query 13) | 0.02 ± 0.03 | +29.07 | +20.21 | -8.86 | -0.06 | +0.00 | -0.02 | -8.41 | +0.16 | -0.36 | -0.07 | – | – | – |
| K of L2H1@6 (query 13) | 0.02 ± 0.03 | +27.37 | +15.20 | -12.17 | -0.09 | -0.04 | -0.08 | -10.93 | +0.20 | +0.18 | -1.18 | – | – | – |
| K of L3H0@6 (query 13) | 0.00 ± 0.00 | +0.20 | +1.49 | +1.29 | -0.01 | +0.01 | -0.01 | +1.19 | +0.02 | -0.12 | +0.55 | -0.89 | +0.00 | +0.61 |
| K of L3H1@6 (query 13) | 0.04 ± 0.03 | +17.57 | +2.14 | -15.44 | -0.09 | +0.01 | -0.00 | -5.69 | +0.02 | +0.32 | +1.09 | -2.31 | -0.01 | -8.65 |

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
| L2H0 | 0.23 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.36 ± 0.05 | partial | 0.98 / 0.02 / 0.00 |
| MLP2 | 0.11 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.05 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.26 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 36 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@13: 0.99 ± 0.00
  - edge from L2H0: 0.23 ± 0.03; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2
  - edge from L2H1: 0.36 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2
  - edge from L3H1: 0.26 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): K of L2H0@8 (query 13) 0.196 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_bare_adj_into_verb_offset0_m2](paths_C3-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C3-trained_bare_adj_into_verb_offset0_m2_edges](paths_C3-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.94 ± 0.03 in the original, +8.32 ± 0.05 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| V of L0H0@6 (query 8) | 0 | initial | 0.83 ± 0.23 | carries | – |
| MLP1@8 | 0 | initial | 0.41 ± 0.33 | partial | – |
| MLP2@8 | 0 | initial | 0.32 ± 0.16 | partial | – |
| V of L0H1@6 (query 8) | 0 | initial | 0.21 ± 0.23 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.83 ± 0.23 | 0.21 ± 0.23 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.10 ± 0.03 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.84 ± 0.21 | carries | – |
| L0H1: Q, and K and V at every source position | 7 | 0.17 ± 0.19 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.03 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.14 ± 0.02 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | -0.04 | -0.33 | -0.29 | -0.29 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | +0.30 | -0.14 | -0.44 | -0.44 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | -5.00 | -8.73 | -3.73 | -0.01 | -0.11 | +0.00 | -3.66 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | +0.82 | -0.26 | -1.07 | -0.01 | -0.01 | +0.01 | -1.05 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -6.68 | -11.73 | -5.05 | +0.07 | -0.27 | -0.09 | +0.58 | -0.12 | -5.04 | -0.11 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | +0.14 | -3.35 | -3.49 | +0.04 | -0.03 | -0.05 | -3.72 | -0.02 | -0.75 | +1.28 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | +0.57 | -9.04 | -9.60 | -0.00 | -0.05 | -0.03 | -2.65 | +0.03 | +0.12 | -1.91 | +0.91 | +0.00 | -6.25 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | -10.99 | -10.29 | +0.70 | -0.01 | -0.07 | -0.01 | +1.08 | +0.03 | +1.17 | -3.35 | +2.29 | +0.00 | -0.74 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@6 (query 8)**: node patch 0.83 ± 0.23.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.83 ± 0.23 | carries | – |

**V of L0H1@6 (query 8)**: node patch 0.21 ± 0.23.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.21 ± 0.23 | partial | – |

**MLP0@8**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.83 ± 0.22 | carries | – |
| L0H1 | 0.16 ± 0.18 | none | – |

**MLP1@8**: node patch 0.41 ± 0.33.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.03 ± 0.01 | none | – |
| L1H0 | 0.03 ± 0.01 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |

**MLP2@8**: node patch 0.32 ± 0.16.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.01 ± 0.01 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.31 ± 0.05 | partial | – |
| L3H0 | -0.01 ± 0.00 | none | – |
| L3H1 | 0.13 ± 0.02 | none | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@6 (query 8): 0.83 ± 0.23
  - edge from emb: 0.83 ± 0.23; a path ends here
- V of L0H1@6 (query 8): 0.21 ± 0.23
  - edge from emb: 0.21 ± 0.23; a path ends here
- MLP0@8: 1.00 ± 0.00
  - edge from L0H0: 0.83 ± 0.22; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - V of L0H0@6 (query 8): 0.83 ± 0.23 (already in the exploration: an initial receiver)
- MLP1@8: 0.41 ± 0.33
- MLP2@8: 0.32 ± 0.16
- MLP3@8: 0.99 ± 0.00
  - edge from MLP2: 0.31 ± 0.05; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.32 ± 0.16 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): V of L0H1@6 (query 8) 0.209 (reaches it); emb → V of L0H1@6 (query 8) 0.209 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.6e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.77 ± 1.95 in the original, +16.04 ± 2.15 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 16 (`<sep>`), 17 (head-final word), 18 (head-final word), 20 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@20 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.01 ± 0.01 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.08 ± 0.04 | 0.07 ± 0.05 | 0.31 ± 0.07 | 0.02 ± 0.02 | 0.02 ± 0.02 | 0.02 ± 0.03 | 0.31 ± 0.07 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.04 |
| 3 | the shared verb (position 10) | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.02 | 0.02 ± 0.03 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.03 ± 0.04 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.06 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.48 ± 0.12 | partial | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.34 ± 0.12 | partial | 0.88 / 0.12 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.19 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.32 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.20 ± 0.05 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 20) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 20) | 0.00 ± 0.00 | +0.29 | +0.29 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 20) | 0.00 ± 0.00 | -1.18 | +0.44 | +1.62 | +0.00 | +0.03 | +0.02 | +1.58 | – | – | – | – | – | – |
| K of L1H1@10 (query 20) | 0.00 ± 0.00 | +0.20 | +0.12 | -0.08 | +0.00 | -0.00 | -0.00 | -0.07 | – | – | – | – | – | – |
| K of L2H0@10 (query 20) | 0.08 ± 0.04 | +34.50 | +8.75 | -25.75 | +0.00 | -0.02 | -0.02 | -8.40 | -7.40 | -2.58 | -7.89 | – | – | – |
| K of L2H1@10 (query 20) | 0.07 ± 0.05 | +29.49 | +8.49 | -21.00 | -0.00 | +0.02 | +0.02 | -2.08 | -8.12 | -2.79 | -8.28 | – | – | – |
| K of L3H0@10 (query 20) | 0.00 ± 0.00 | +1.38 | -4.35 | -5.72 | +0.00 | -0.01 | -0.00 | -1.02 | -0.38 | -0.55 | -1.41 | -1.58 | -0.05 | -1.15 |
| K of L3H1@10 (query 20) | 0.02 ± 0.03 | +18.75 | +8.69 | -10.05 | -0.00 | -0.03 | -0.03 | -3.82 | -1.18 | -1.26 | -2.14 | -1.25 | -0.20 | +1.65 |
| K of L0H0@8 (query 20) | 0.00 ± 0.00 | -0.33 | -0.05 | +0.28 | +0.28 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 20) | 0.00 ± 0.00 | -0.06 | +0.30 | +0.36 | +0.36 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 20) | 0.00 ± 0.00 | -0.99 | -1.66 | -0.67 | -0.00 | +0.03 | +0.00 | -0.69 | – | – | – | – | – | – |
| K of L1H1@8 (query 20) | 0.00 ± 0.00 | -0.33 | +0.34 | +0.67 | +0.00 | -0.00 | -0.00 | +0.67 | – | – | – | – | – | – |
| K of L2H0@8 (query 20) | 0.00 ± 0.00 | +18.59 | +31.39 | +12.79 | +0.17 | -0.01 | +0.02 | +15.55 | -0.17 | -1.39 | -1.04 | – | – | – |
| K of L2H1@8 (query 20) | 0.01 ± 0.01 | +14.20 | +28.57 | +14.37 | +0.14 | +0.03 | +0.07 | +14.45 | -0.23 | -0.66 | +0.86 | – | – | – |
| K of L3H0@8 (query 20) | 0.00 ± 0.00 | +2.40 | +0.79 | -1.61 | +0.02 | -0.01 | +0.00 | -2.25 | -0.04 | +0.18 | -0.35 | +1.22 | -0.00 | -0.50 |
| K of L3H1@8 (query 20) | 0.03 ± 0.04 | +5.42 | +20.54 | +15.11 | +0.11 | -0.02 | -0.01 | +5.79 | -0.05 | -0.55 | -0.36 | +2.46 | -0.00 | +8.30 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP3@20**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.18 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.29 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.04 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.19 ± 0.05 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@20: 0.98 ± 0.00
  - edge from L2H1: 0.29 ± 0.04; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): L3H1 → MLP3@20 0.193 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_det_verb_into_adj_offset0_m2](paths_C3-trained_det_verb_into_adj_offset0_m2.png)

![paths_C3-trained_det_verb_into_adj_offset0_m2_edges](paths_C3-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: +8.40 ± 0.05 in the original, -8.89 ± 0.03 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@10 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP2@10 | 0 | initial | 0.71 ± 0.05 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.08 | 0.01 ± 0.00 | 0.92 ± 0.09 | 1.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.11 ± 0.11 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.34 ± 0.34 | partial | – |
| L0H1: Q, and K and V at every source position | 7 | 0.04 ± 0.11 | none | – |
| L1H0: Q, and K and V at every source position | 7 | -0.01 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | -0.02 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.14 ± 0.02 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | -0.31 | -0.03 | +0.28 | +0.28 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | -0.11 | +0.41 | +0.52 | +0.52 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.00 ± 0.00 | -7.00 | -3.09 | +3.91 | -0.01 | +0.07 | +0.02 | +3.81 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | -0.48 | +1.04 | +1.52 | +0.02 | +0.01 | -0.00 | +1.50 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | +0.19 | -1.21 | -1.41 | +0.10 | -0.19 | -0.10 | +6.44 | +0.16 | -5.20 | -2.20 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | +0.04 | +0.07 | +0.04 | -0.06 | -0.02 | +0.02 | +2.56 | +0.10 | -0.00 | -2.36 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | +1.27 | +6.07 | +4.80 | -0.03 | +0.00 | -0.02 | +2.64 | -0.10 | +0.23 | -1.18 | +0.10 | +0.00 | +3.45 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | +4.64 | +6.68 | +2.04 | +0.01 | -0.05 | -0.01 | +2.40 | -0.03 | -1.95 | -1.38 | -2.12 | +0.00 | +5.73 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@10**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.32 ± 0.33 | partial | – |
| L0H1 | 0.04 ± 0.11 | none | – |

**MLP2@10**: node patch 0.71 ± 0.05.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.01 | none | – |
| L1H0 | 0.03 ± 0.01 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.01 ± 0.01 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.03 ± 0.00 | none | – |
| L1H0 | 0.02 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.05 ± 0.00 | none | – |
| L2H0 | -0.01 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.46 ± 0.05 | partial | – |
| L3H0 | -0.02 ± 0.00 | none | – |
| L3H1 | 0.14 ± 0.02 | none | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@10: 1.00 ± 0.00
  - edge from L0H0: 0.32 ± 0.33; it becomes 23 receivers (16 new, 7 already in the exploration), 23 below 0.2
- MLP2@10: 0.71 ± 0.05
- MLP3@10: 0.99 ± 0.00
  - edge from MLP2: 0.46 ± 0.05; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@10: 0.71 ± 0.05 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +16.04 ± 2.15 in the original, -15.77 ± 1.95 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 15 (`<sep>`), 16 (head-final word), 17 (head-final word), 18 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@18 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H1@10 (query 18) | 0 | initial | 0.25 ± 0.08 | partial | 1.00 / 0.00 / 0.00 |
| K of L2H0@10 (query 18) | 0 | initial | 0.21 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.21 ± 0.04 | 0.25 ± 0.08 | 0.61 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.65 ± 0.11 |
| 2 | the swapped word (position 8) | 0.02 ± 0.03 | 0.01 ± 0.02 | 0.08 ± 0.06 | 0.03 ± 0.05 | 0.08 ± 0.08 | 0.29 ± 0.14 | 0.14 ± 0.08 |
| 3 | the shared verb (position 10) | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.04 ± 0.04 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.07 ± 0.05 | 0.07 ± 0.05 | 0.04 ± 0.04 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.68 ± 0.13 | carries | 0.12 / 0.88 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.50 ± 0.10 | partial | 0.03 / 0.05 / 0.92 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 15 | 0.26 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.42 ± 0.05 | partial | 0.95 / 0.05 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.28 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 18) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 18) | 0.00 ± 0.00 | +0.26 | +0.26 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 18) | 0.00 ± 0.00 | +0.40 | -1.14 | -1.54 | +0.00 | -0.02 | -0.02 | -1.49 | – | – | – | – | – | – |
| K of L1H1@10 (query 18) | 0.00 ± 0.00 | +0.09 | +0.19 | +0.10 | -0.00 | +0.00 | +0.00 | +0.09 | – | – | – | – | – | – |
| K of L2H0@10 (query 18) | 0.21 ± 0.04 | +8.52 | +34.46 | +25.94 | +0.00 | +0.04 | +0.01 | +8.28 | +5.31 | +3.17 | +8.41 | – | – | – |
| K of L2H1@10 (query 18) | 0.25 ± 0.08 | +8.13 | +29.63 | +21.50 | -0.00 | -0.00 | -0.03 | +2.11 | +6.67 | +3.31 | +9.01 | – | – | – |
| K of L3H0@10 (query 18) | 0.00 ± 0.00 | -4.00 | +1.32 | +5.31 | +0.00 | +0.01 | -0.00 | +1.18 | +0.44 | +0.46 | +0.66 | +1.14 | +0.07 | +0.49 |
| K of L3H1@10 (query 18) | 0.01 ± 0.01 | +8.42 | +16.74 | +8.32 | +0.00 | +0.02 | +0.02 | +3.49 | +0.56 | +1.21 | +3.09 | +1.53 | +0.19 | -1.09 |
| K of L0H0@8 (query 18) | 0.00 ± 0.00 | -0.05 | -0.34 | -0.29 | -0.29 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 18) | 0.00 ± 0.00 | +0.27 | -0.06 | -0.32 | -0.32 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 18) | 0.00 ± 0.00 | -1.64 | -0.94 | +0.70 | +0.01 | -0.03 | -0.00 | +0.73 | – | – | – | – | – | – |
| K of L1H1@8 (query 18) | 0.00 ± 0.00 | +0.33 | -0.35 | -0.68 | +0.00 | +0.00 | +0.00 | -0.68 | – | – | – | – | – | – |
| K of L2H0@8 (query 18) | 0.02 ± 0.03 | +31.24 | +18.45 | -12.79 | -0.11 | +0.03 | -0.00 | -15.25 | +0.23 | +0.96 | +1.61 | – | – | – |
| K of L2H1@8 (query 18) | 0.01 ± 0.02 | +28.64 | +14.47 | -14.17 | -0.10 | -0.02 | -0.05 | -14.16 | +0.29 | +0.31 | -0.24 | – | – | – |
| K of L3H0@8 (query 18) | 0.00 ± 0.00 | +0.71 | +1.99 | +1.28 | -0.01 | +0.01 | -0.00 | +1.77 | +0.03 | -0.11 | +0.43 | -0.91 | +0.00 | +0.10 |
| K of L3H1@8 (query 18) | 0.04 ± 0.04 | +19.65 | +3.39 | -16.26 | -0.10 | +0.02 | +0.01 | -6.15 | +0.04 | +0.42 | +1.26 | -2.59 | -0.00 | -8.85 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@10 (query 18)**: node patch 0.21 ± 0.04; attention score +8.52 in the original, +34.46 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +8.28 ± 0.51 | +32% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.31 ± 0.60 | +20% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.17 ± 0.18 | +12% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +8.41 ± 0.54 | +32% |

**K of L2H1@10 (query 18)**: node patch 0.25 ± 0.08; attention score +8.13 in the original, +29.63 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.00 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.11 ± 0.30 | +10% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.67 ± 0.60 | +31% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.31 ± 0.19 | +15% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +9.01 ± 0.47 | +42% |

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
| L2H0 | 0.23 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.38 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.11 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | -0.06 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.27 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 48 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@10 (query 18): 0.21 ± 0.04
- K of L2H1@10 (query 18): 0.25 ± 0.08
- MLP3@18: 0.99 ± 0.00
  - edge from L2H0: 0.23 ± 0.03; it becomes 31 receivers (16 new, 15 already in the exploration), 30 below 0.2
    - K of L2H0@10 (query 18): 0.21 ± 0.04 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.38 ± 0.04; it becomes 31 receivers (16 new, 15 already in the exploration), 30 below 0.2
    - K of L2H1@10 (query 18): 0.25 ± 0.08 (already in the exploration: an initial receiver)
  - edge from L3H1: 0.27 ± 0.05; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.2e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_det_adj_into_verb_offset0_m2](paths_C3-trained_det_adj_into_verb_offset0_m2.png)

![paths_C3-trained_det_adj_into_verb_offset0_m2_edges](paths_C3-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: -8.89 ± 0.03 in the original, +8.40 ± 0.05 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@10 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| V of L0H0@8 (query 10) | 0 | initial | 0.68 ± 0.33 | carries | – |
| MLP2@10 | 0 | initial | 0.23 ± 0.06 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.68 ± 0.33 | 0.14 ± 0.15 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.08 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.73 ± 0.31 | carries | – |
| L0H1: Q, and K and V at every source position | 7 | 0.12 ± 0.12 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.01 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | 0.12 ± 0.02 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | -0.03 | -0.31 | -0.28 | -0.28 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | +0.41 | -0.11 | -0.52 | -0.52 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.00 ± 0.00 | -6.67 | -9.88 | -3.21 | -0.00 | -0.10 | -0.02 | -3.13 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | +0.82 | -0.32 | -1.14 | -0.01 | -0.01 | +0.00 | -1.12 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -9.81 | -12.09 | -2.28 | +0.08 | -0.24 | -0.10 | +3.84 | -0.17 | -5.06 | -0.75 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | -1.86 | -3.59 | -1.73 | +0.05 | -0.03 | -0.04 | -1.86 | -0.04 | -0.90 | +1.23 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | +1.23 | -9.36 | -10.59 | -0.00 | -0.04 | -0.02 | -2.81 | +0.06 | -0.05 | -1.64 | +0.95 | -0.00 | -7.21 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | -11.36 | -11.05 | +0.31 | -0.02 | -0.06 | -0.00 | +1.02 | +0.06 | +1.05 | -2.92 | +2.68 | +0.01 | -1.85 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@8 (query 10)**: node patch 0.68 ± 0.33.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.68 ± 0.33 | carries | – |

**MLP0@10**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.71 ± 0.32 | carries | – |
| L0H1 | 0.11 ± 0.11 | none | – |

**MLP2@10**: node patch 0.23 ± 0.06.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.02 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.02 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.32 ± 0.04 | partial | – |
| L3H0 | -0.01 ± 0.00 | none | – |
| L3H1 | 0.12 ± 0.02 | none | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@8 (query 10): 0.68 ± 0.33
  - edge from emb: 0.68 ± 0.33; a path ends here
- MLP0@10: 1.00 ± 0.00
  - edge from L0H0: 0.71 ± 0.32; it becomes 23 receivers (16 new, 7 already in the exploration), 22 below 0.2
    - V of L0H0@8 (query 10): 0.68 ± 0.33 (already in the exploration: an initial receiver)
- MLP2@10: 0.23 ± 0.06
- MLP3@10: 0.99 ± 0.00
  - edge from MLP2: 0.32 ± 0.04; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@10: 0.23 ± 0.06 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 9.7e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C3-trained_det_adj_into_verb_offset0_m1](paths_C3-trained_det_adj_into_verb_offset0_m1.png)

![paths_C3-trained_det_adj_into_verb_offset0_m1_edges](paths_C3-trained_det_adj_into_verb_offset0_m1_edges.png)

## Other offsets against offset 0

Node and joint patches only. One row per patch of an initial receiver or joint set whose mean reaches 0.2 at some offset of the grid; a dash where the grid is not reported or was not run at that offset.

| Grid | Exploration | Patch | Offset 0 | Offset 50 | Offset 99 |
|---|---|---|---|---|---|
| C1 bare verb_into_adj | P-M2 | MLP3@9 | 0.98 | 0.98 | 0.98 |
| C1 bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.19 | 0.29 | 0.34 |
| C1 bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.19 | 0.29 | 0.35 |
| C1 bare verb_into_adj | P-M2 | L2: K of both heads at the swapped word | 0.19 | 0.25 | 0.23 |
| C1 bare verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.54 | 0.62 | 0.60 |
| C1 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.32 | 0.44 | 0.48 |
| C1 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.81 | 0.90 | 0.84 |
| C1 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.93 | 0.96 | 0.96 |
| C1 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1 bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.22 | 0.21 | 0.22 |
| C1 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.34 | 0.32 | 0.34 |
| C1 bare verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.20 | 0.18 | 0.18 |
| C1 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | V of L0H0@3 (query 5) | 0.05 | 0.18 | 0.73 |
| C1 bare verb_into_adj | P-M1 | MLP0@5 | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | MLP2@5 | 0.43 | 0.42 | 0.57 |
| C1 bare verb_into_adj | P-M1 | MLP3@5 | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.70 | 0.67 | 0.71 |
| C1 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.36 | 0.93 | 1.00 |
| C1 bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.06 | 0.46 | 0.98 |
| C1 bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.24 | 0.17 | 0.23 |
| C1 bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M2 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C1 bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.35 | 0.35 | 0.34 |
| C1 bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.33 | 0.33 | 0.32 |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.23 | 0.17 | 0.19 |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.59 | 0.59 | 0.56 |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1 bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.25 | 0.28 | 0.27 |
| C1 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.40 | 0.43 | 0.43 |
| C1 bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.26 | 0.28 | 0.26 |
| C1 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M1 | MLP0@5 | 0.99 | 0.99 | 0.99 |
| C1 bare adj_into_verb | P-M1 | MLP3@5 | 0.99 | 0.99 | 0.99 |
| C1 bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C1 bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C1 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.01 |
| C1 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M2 | MLP3@11 | 0.99 | 0.98 | 0.98 |
| C1 det verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.27 | 0.30 | 0.24 |
| C1 det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.27 | 0.30 | 0.25 |
| C1 det verb_into_adj | P-M2 | L2: K of both heads at the swapped word | 0.17 | 0.25 | 0.19 |
| C1 det verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.53 | 0.65 | 0.53 |
| C1 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.43 | 0.46 | 0.39 |
| C1 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.81 | 0.91 | 0.81 |
| C1 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.98 | 0.98 | 0.97 |
| C1 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1 det verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.22 | 0.22 | 0.20 |
| C1 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.36 | 0.35 | 0.32 |
| C1 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | V of L0H0@4 (query 6) | 0.03 | 0.04 | 0.49 |
| C1 det verb_into_adj | P-M1 | MLP0@6 | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | MLP2@6 | 0.37 | 0.40 | 0.58 |
| C1 det verb_into_adj | P-M1 | MLP3@6 | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.97 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.66 | 0.66 | 0.70 |
| C1 det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.17 | 0.54 | 1.00 |
| C1 det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.02 | 0.20 | 0.92 |
| C1 det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.24 | 0.20 | 0.26 |
| C1 det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M2 | MLP3@11 | 0.98 | 0.98 | 0.99 |
| C1 det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.25 | 0.15 | 0.22 |
| C1 det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.28 | 0.18 | 0.26 |
| C1 det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.32 | 0.31 | 0.33 |
| C1 det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.32 | 0.28 | 0.29 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.40 | 0.28 | 0.32 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.58 | 0.54 | 0.56 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1 det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.24 | 0.25 | 0.29 |
| C1 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.40 | 0.40 | 0.45 |
| C1 det adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.24 | 0.24 | 0.26 |
| C1 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | MLP0@6 | 0.98 | 0.99 | 0.98 |
| C1 det adj_into_verb | P-M1 | MLP3@6 | 0.99 | 0.99 | 0.99 |
| C1 det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.98 | 0.99 | 0.98 |
| C1 det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.98 | 0.99 | 0.98 |
| C1 det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M2 | MLP3@13 | 0.98 | 0.98 | 0.98 |
| C2 bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.21 | 0.28 | 0.28 |
| C2 bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.21 | 0.28 | 0.28 |
| C2 bare verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.29 | 0.36 | 0.26 |
| C2 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.38 | 0.43 | 0.47 |
| C2 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.56 | 0.65 | 0.55 |
| C2 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.98 | 1.00 | 0.99 |
| C2 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.20 | 0.21 | 0.22 |
| C2 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.34 | 0.34 | 0.35 |
| C2 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | V of L0H0@3 (query 7) | 0.00 | 0.00 | 0.25 |
| C2 bare verb_into_adj | P-M1 | MLP0@7 | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | MLP1@7 | 0.05 | 0.04 | 0.23 |
| C2 bare verb_into_adj | P-M1 | MLP2@7 | 0.28 | 0.27 | 0.43 |
| C2 bare verb_into_adj | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2 bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.43 | 0.36 | 0.99 |
| C2 bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.02 | 0.02 | 0.70 |
| C2 bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.00 | 0.00 | 0.43 |
| C2 bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M2 | MLP3@12 | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.31 | 0.22 | 0.37 |
| C2 bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.38 | 0.26 | 0.45 |
| C2 bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.31 | 0.32 | 0.32 |
| C2 bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.27 | 0.29 | 0.29 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.44 | 0.36 | 0.41 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.51 | 0.52 | 0.51 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 0.99 | 1.00 |
| C2 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.25 | 0.27 | 0.25 |
| C2 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.42 | 0.44 | 0.41 |
| C2 bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.25 | 0.25 | 0.25 |
| C2 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | V of L0H0@3 (query 7) | 0.63 | 0.76 | 0.08 |
| C2 bare adj_into_verb | P-M1 | V of L0H1@3 (query 7) | 0.23 | 0.37 | 0.01 |
| C2 bare adj_into_verb | P-M1 | MLP0@7 | 0.99 | 0.99 | 0.97 |
| C2 bare adj_into_verb | P-M1 | MLP1@7 | 0.17 | 0.39 | 0.02 |
| C2 bare adj_into_verb | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.99 | 0.99 | 0.97 |
| C2 bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.99 | 0.99 | 0.97 |
| C2 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.98 |
| C2 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.66 | 0.80 | 0.09 |
| C2 bare adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.24 | 0.40 | 0.01 |
| C2 bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M2 | MLP3@15 | 0.98 | 0.98 | 0.98 |
| C2 det verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.21 | 0.24 | 0.24 |
| C2 det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.21 | 0.24 | 0.23 |
| C2 det verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.22 | 0.26 | 0.23 |
| C2 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.39 | 0.41 | 0.44 |
| C2 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.42 | 0.48 | 0.48 |
| C2 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 det verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.22 | 0.22 | 0.22 |
| C2 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.37 | 0.37 | 0.36 |
| C2 det verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.20 | 0.20 | 0.20 |
| C2 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | MLP0@8 | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | MLP2@8 | 0.29 | 0.33 | 0.42 |
| C2 det verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C2 det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.30 | 0.67 | 0.97 |
| C2 det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.23 | 0.13 | 0.05 |
| C2 det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.01 | 0.09 | 0.57 |
| C2 det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.00 | 0.01 | 0.33 |
| C2 det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M2 | MLP3@15 | 0.98 | 0.98 | 0.99 |
| C2 det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.37 | 0.27 | 0.35 |
| C2 det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.40 | 0.29 | 0.38 |
| C2 det adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.26 | 0.25 | 0.25 |
| C2 det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.29 | 0.30 | 0.32 |
| C2 det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.32 | 0.30 | 0.31 |
| C2 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.42 | 0.35 | 0.36 |
| C2 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.52 | 0.52 | 0.52 |
| C2 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 0.99 | 1.00 |
| C2 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.24 | 0.25 | 0.25 |
| C2 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.39 | 0.40 | 0.40 |
| C2 det adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.23 | 0.22 | 0.23 |
| C2 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M1 | V of L0H0@4 (query 8) | 0.49 | 0.28 | 0.19 |
| C2 det adj_into_verb | P-M1 | MLP0@8 | 0.98 | 0.98 | 0.98 |
| C2 det adj_into_verb | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C2 det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.98 | 0.98 | 0.98 |
| C2 det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.98 | 0.98 | 0.98 |
| C2 det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.98 | 0.99 | 0.99 |
| C2 det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.52 | 0.31 | 0.23 |
| C2 det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M2 | MLP3@12 | 0.98 | 0.98 | 0.98 |
| C3 bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.39 | 0.37 | 0.35 |
| C3 bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.39 | 0.37 | 0.35 |
| C3 bare verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.21 | 0.13 | 0.10 |
| C3 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.48 | 0.49 | 0.49 |
| C3 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.53 | 0.38 | 0.29 |
| C3 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 0.99 |
| C3 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.21 | 0.20 | 0.21 |
| C3 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.33 | 0.34 | 0.35 |
| C3 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | MLP0@8 | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | MLP2@8 | 0.56 | 0.61 | 0.66 |
| C3 bare verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3 bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.90 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.18 | 0.11 | 0.21 |
| C3 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.21 | 0.60 | 0.93 |
| C3 bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.02 | 0.05 | 0.30 |
| C3 bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M2 | K of L2H0@8 (query 11) | 0.17 | 0.21 | 0.21 |
| C3 bare adj_into_verb | P-M2 | K of L2H1@8 (query 11) | 0.14 | 0.22 | 0.25 |
| C3 bare adj_into_verb | P-M2 | MLP3@11 | 0.99 | 0.99 | 0.99 |
| C3 bare adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.41 | 0.56 | 0.61 |
| C3 bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.45 | 0.60 | 0.65 |
| C3 bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.31 | 0.32 | 0.33 |
| C3 bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.16 | 0.20 | 0.19 |
| C3 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.48 | 0.67 | 0.73 |
| C3 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.50 | 0.51 | 0.50 |
| C3 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.26 | 0.27 | 0.26 |
| C3 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.42 | 0.44 | 0.43 |
| C3 bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.28 | 0.26 | 0.26 |
| C3 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M1 | V of L0H0@6 (query 8) | 0.83 | 0.46 | 0.15 |
| C3 bare adj_into_verb | P-M1 | V of L0H1@6 (query 8) | 0.21 | 0.03 | 0.01 |
| C3 bare adj_into_verb | P-M1 | MLP0@8 | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M1 | MLP1@8 | 0.41 | 0.36 | 0.12 |
| C3 bare adj_into_verb | P-M1 | MLP2@8 | 0.32 | 0.24 | 0.20 |
| C3 bare adj_into_verb | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3 bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 1.00 | 1.00 | 0.99 |
| C3 bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3 bare adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.84 | 0.54 | 0.22 |
| C3 bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M2 | MLP3@16 | 0.98 | 0.98 | 0.98 |
| C3 det verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.33 | 0.30 | 0.33 |
| C3 det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.33 | 0.30 | 0.33 |
| C3 det verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.13 | 0.23 | 0.08 |
| C3 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.48 | 0.49 | 0.48 |
| C3 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.52 | 0.59 | 0.30 |
| C3 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 0.99 |
| C3 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 det verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.20 | 0.21 | 0.21 |
| C3 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.33 | 0.35 | 0.35 |
| C3 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | MLP0@10 | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | MLP2@10 | 0.71 | 0.66 | 0.70 |
| C3 det verb_into_adj | P-M1 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C3 det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.92 | 1.00 | 0.99 |
| C3 det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3 det verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.34 | 0.89 | 0.60 |
| C3 det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.04 | 0.30 | 0.06 |
| C3 det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M2 | K of L2H0@10 (query 16) | 0.19 | 0.14 | 0.21 |
| C3 det adj_into_verb | P-M2 | K of L2H1@10 (query 16) | 0.20 | 0.13 | 0.29 |
| C3 det adj_into_verb | P-M2 | MLP3@16 | 0.99 | 0.99 | 0.99 |
| C3 det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.53 | 0.38 | 0.66 |
| C3 det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.56 | 0.43 | 0.70 |
| C3 det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.30 | 0.31 | 0.31 |
| C3 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.59 | 0.43 | 0.74 |
| C3 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.51 | 0.50 | 0.51 |
| C3 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3 det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.26 | 0.25 | 0.26 |
| C3 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.42 | 0.41 | 0.43 |
| C3 det adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.27 | 0.24 | 0.25 |
| C3 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M1 | V of L0H0@8 (query 10) | 0.68 | 0.16 | 0.62 |
| C3 det adj_into_verb | P-M1 | MLP0@10 | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M1 | MLP2@10 | 0.23 | 0.15 | 0.24 |
| C3 det adj_into_verb | P-M1 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C3 det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3 det adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.73 | 0.24 | 0.64 |
| C3 det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 bare verb_into_adj | P-M2 | MLP3@12 | 0.98 | 0.98 | 0.98 |
| C4 bare verb_into_adj | P-M2 | L2: K of both heads at the swapped word | 0.16 | 0.12 | 0.23 |
| C4 bare verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.50 | 0.43 | 0.60 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.38 | 0.38 | 0.42 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.87 | 0.78 | 0.89 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 0.99 |
| C4 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.31 | 0.33 | 0.32 |
| C4 bare verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.22 | 0.23 | 0.22 |
| C4 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 bare adj_into_verb | P-M2 | MLP3@10 | 0.99 | 0.98 | 0.99 |
| C4 bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.27 | 0.28 | 0.29 |
| C4 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.12 | 0.23 | 0.08 |
| C4 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.64 | 0.63 | 0.51 |
| C4 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.27 | 0.26 | 0.26 |
| C4 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.42 | 0.41 | 0.42 |
| C4 bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.30 | 0.28 | 0.28 |
| C4 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 det verb_into_adj | P-M2 | MLP3@16 | 0.98 | 0.98 | 0.98 |
| C4 det verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.36 | 0.58 | 0.50 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.32 | 0.29 | 0.29 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.77 | 0.92 | 0.88 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.34 | 0.34 | 0.34 |
| C4 det verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.24 | 0.23 | 0.22 |
| C4 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 det adj_into_verb | P-M2 | MLP3@14 | 0.98 | 0.99 | 0.99 |
| C4 det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.28 | 0.27 | 0.28 |
| C4 det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.18 | 0.16 | 0.22 |
| C4 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.24 | 0.08 | 0.15 |
| C4 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.73 | 0.70 | 0.62 |
| C4 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.24 | 0.24 | 0.25 |
| C4 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.38 | 0.39 | 0.40 |
| C4 det adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.26 | 0.27 | 0.27 |
| C4 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 bare verb_into_adj | P-M2 | MLP3@14 | 0.99 | 0.99 | 0.99 |
| C5 bare verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.18 | 0.28 | 0.24 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.31 | 0.35 | 0.34 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.20 | 0.27 | 0.27 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.78 | 0.73 | 0.82 |
| C5 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.20 | 0.20 | 0.20 |
| C5 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.35 | 0.40 | 0.33 |
| C5 bare verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.30 | 0.35 | 0.30 |
| C5 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 bare adj_into_verb | P-M2 | MLP3@12 | 0.99 | 0.99 | 0.99 |
| C5 bare adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.33 | 0.24 | 0.28 |
| C5 bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.35 | 0.26 | 0.31 |
| C5 bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.30 | 0.29 | 0.29 |
| C5 bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.29 | 0.26 | 0.22 |
| C5 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.55 | 0.43 | 0.53 |
| C5 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.86 | 0.77 | 0.67 |
| C5 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.01 | 1.00 |
| C5 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.33 | 0.32 | 0.33 |
| C5 bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.30 | 0.31 | 0.32 |
| C5 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 det verb_into_adj | P-M2 | MLP3@20 | 0.99 | 0.99 | 0.99 |
| C5 det verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.21 | 0.21 | 0.29 |
| C5 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.33 | 0.36 | 0.35 |
| C5 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.39 | 0.26 | 0.53 |
| C5 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.98 | 0.96 | 0.98 |
| C5 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 det verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.23 | 0.23 | 0.21 |
| C5 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.38 | 0.36 | 0.34 |
| C5 det verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.30 | 0.28 | 0.26 |
| C5 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 det adj_into_verb | P-M2 | MLP3@18 | 0.98 | 0.98 | 0.99 |
| C5 det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.32 | 0.31 | 0.25 |
| C5 det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.33 | 0.33 | 0.27 |
| C5 det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.34 | 0.31 | 0.31 |
| C5 det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.30 | 0.25 | 0.26 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.43 | 0.51 | 0.32 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.78 | 0.68 | 0.67 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C5 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.19 | 0.19 | 0.21 |
| C5 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.31 | 0.31 | 0.34 |
| C5 det adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.25 | 0.27 | 0.28 |
| C5 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M2 | MLP3@15 | 0.98 | 0.98 | 0.98 |
| C1-trained bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.27 | 0.27 | 0.26 |
| C1-trained bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.27 | 0.27 | 0.26 |
| C1-trained bare verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.49 | 0.45 | 0.48 |
| C1-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.48 | 0.49 | 0.49 |
| C1-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.77 | 0.78 | 0.79 |
| C1-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.20 | 0.18 | 0.18 |
| C1-trained bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.35 | 0.31 | 0.32 |
| C1-trained bare verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.21 | 0.17 | 0.17 |
| C1-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | V of L0H0@3 (query 5) | 0.05 | 0.18 | 0.73 |
| C1-trained bare verb_into_adj | P-M1 | MLP0@5 | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | MLP2@5 | 0.43 | 0.42 | 0.57 |
| C1-trained bare verb_into_adj | P-M1 | MLP3@5 | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.70 | 0.67 | 0.71 |
| C1-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.36 | 0.93 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.06 | 0.46 | 0.98 |
| C1-trained bare verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.24 | 0.17 | 0.23 |
| C1-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M2 | MLP3@13 | 0.98 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.16 | 0.19 | 0.24 |
| C1-trained bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.31 | 0.32 | 0.33 |
| C1-trained bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.26 | 0.29 | 0.28 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.22 | 0.28 | 0.29 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.50 | 0.50 | 0.49 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.24 | 0.29 | 0.26 |
| C1-trained bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.42 | 0.46 | 0.46 |
| C1-trained bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.25 | 0.28 | 0.28 |
| C1-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | MLP0@5 | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M1 | MLP3@5 | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.01 |
| C1-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M2 | MLP3@19 | 0.98 | 0.98 | 0.98 |
| C1-trained det verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.23 | 0.25 | 0.23 |
| C1-trained det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.24 | 0.25 | 0.23 |
| C1-trained det verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.26 | 0.30 | 0.24 |
| C1-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.48 | 0.50 | 0.48 |
| C1-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.47 | 0.51 | 0.51 |
| C1-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained det verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.20 | 0.20 | 0.18 |
| C1-trained det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.34 | 0.34 | 0.31 |
| C1-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | V of L0H0@4 (query 6) | 0.03 | 0.04 | 0.49 |
| C1-trained det verb_into_adj | P-M1 | MLP0@6 | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | MLP2@6 | 0.37 | 0.40 | 0.58 |
| C1-trained det verb_into_adj | P-M1 | MLP3@6 | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.97 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.66 | 0.66 | 0.70 |
| C1-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.17 | 0.54 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.02 | 0.20 | 0.92 |
| C1-trained det verb_into_adj | P-M1 | L3H1: Q, and K and V at every source position | 0.24 | 0.20 | 0.26 |
| C1-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M2 | MLP3@17 | 0.99 | 0.99 | 0.99 |
| C1-trained det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.31 | 0.27 | 0.32 |
| C1-trained det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.36 | 0.32 | 0.40 |
| C1-trained det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.28 | 0.29 | 0.31 |
| C1-trained det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.25 | 0.25 | 0.26 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.51 | 0.52 | 0.49 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.50 | 0.49 | 0.49 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.25 | 0.26 | 0.28 |
| C1-trained det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.41 | 0.42 | 0.46 |
| C1-trained det adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.26 | 0.25 | 0.28 |
| C1-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | MLP0@6 | 0.98 | 0.99 | 0.98 |
| C1-trained det adj_into_verb | P-M1 | MLP3@6 | 0.99 | 0.99 | 0.99 |
| C1-trained det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.98 | 0.99 | 0.98 |
| C1-trained det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.98 | 0.99 | 0.98 |
| C1-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M2 | MLP3@16 | 0.98 | 0.98 | 0.98 |
| C2-trained bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.27 | 0.29 | 0.28 |
| C2-trained bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.27 | 0.29 | 0.28 |
| C2-trained bare verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.26 | 0.33 | 0.27 |
| C2-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.47 | 0.47 | 0.48 |
| C2-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.46 | 0.56 | 0.51 |
| C2-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.20 | 0.21 | 0.21 |
| C2-trained bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.34 | 0.35 | 0.35 |
| C2-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | V of L0H0@3 (query 7) | 0.00 | 0.00 | 0.25 |
| C2-trained bare verb_into_adj | P-M1 | MLP0@7 | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | MLP1@7 | 0.05 | 0.04 | 0.23 |
| C2-trained bare verb_into_adj | P-M1 | MLP2@7 | 0.28 | 0.27 | 0.43 |
| C2-trained bare verb_into_adj | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2-trained bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.43 | 0.36 | 0.99 |
| C2-trained bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.02 | 0.02 | 0.70 |
| C2-trained bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.00 | 0.00 | 0.43 |
| C2-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M2 | MLP3@14 | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.28 | 0.21 | 0.24 |
| C2-trained bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.34 | 0.25 | 0.29 |
| C2-trained bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.31 | 0.32 | 0.32 |
| C2-trained bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.28 | 0.29 | 0.29 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.39 | 0.34 | 0.25 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.51 | 0.53 | 0.52 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.26 | 0.27 | 0.25 |
| C2-trained bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.43 | 0.45 | 0.42 |
| C2-trained bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.25 | 0.25 | 0.24 |
| C2-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | V of L0H0@3 (query 7) | 0.63 | 0.76 | 0.08 |
| C2-trained bare adj_into_verb | P-M1 | V of L0H1@3 (query 7) | 0.23 | 0.37 | 0.01 |
| C2-trained bare adj_into_verb | P-M1 | MLP0@7 | 0.99 | 0.99 | 0.97 |
| C2-trained bare adj_into_verb | P-M1 | MLP1@7 | 0.17 | 0.39 | 0.02 |
| C2-trained bare adj_into_verb | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.99 | 0.99 | 0.97 |
| C2-trained bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.99 | 0.99 | 0.97 |
| C2-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 0.99 | 0.98 |
| C2-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.66 | 0.80 | 0.09 |
| C2-trained bare adj_into_verb | P-M1 | L0H1: Q, and K and V at every source position | 0.24 | 0.40 | 0.01 |
| C2-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M2 | MLP3@19 | 0.98 | 0.98 | 0.98 |
| C2-trained det verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.24 | 0.26 | 0.25 |
| C2-trained det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.24 | 0.26 | 0.25 |
| C2-trained det verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.28 | 0.36 | 0.31 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.46 | 0.48 | 0.47 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.45 | 0.55 | 0.52 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained det verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.22 | 0.22 | 0.22 |
| C2-trained det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.37 | 0.37 | 0.36 |
| C2-trained det verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.20 | 0.20 | 0.19 |
| C2-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | MLP0@8 | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | MLP2@8 | 0.29 | 0.33 | 0.42 |
| C2-trained det verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C2-trained det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.30 | 0.67 | 0.97 |
| C2-trained det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.23 | 0.13 | 0.05 |
| C2-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.01 | 0.09 | 0.57 |
| C2-trained det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.00 | 0.01 | 0.33 |
| C2-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M2 | MLP3@17 | 0.99 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.30 | 0.21 | 0.32 |
| C2-trained det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.34 | 0.23 | 0.36 |
| C2-trained det adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.22 | 0.20 | 0.23 |
| C2-trained det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.29 | 0.30 | 0.32 |
| C2-trained det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.28 | 0.28 | 0.30 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.37 | 0.31 | 0.35 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.52 | 0.52 | 0.51 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.24 | 0.25 | 0.25 |
| C2-trained det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.39 | 0.41 | 0.41 |
| C2-trained det adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.23 | 0.22 | 0.23 |
| C2-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M1 | V of L0H0@4 (query 8) | 0.49 | 0.28 | 0.19 |
| C2-trained det adj_into_verb | P-M1 | MLP0@8 | 0.98 | 0.98 | 0.98 |
| C2-trained det adj_into_verb | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.98 | 0.98 | 0.98 |
| C2-trained det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.98 | 0.98 | 0.98 |
| C2-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.98 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.52 | 0.31 | 0.23 |
| C2-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M2 | MLP3@15 | 0.98 | 0.98 | 0.98 |
| C3-trained bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.37 | 0.30 | 0.33 |
| C3-trained bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.37 | 0.30 | 0.33 |
| C3-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.47 | 0.47 | 0.49 |
| C3-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.39 | 0.29 | 0.16 |
| C3-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.20 | 0.20 | 0.20 |
| C3-trained bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.33 | 0.33 | 0.34 |
| C3-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | MLP0@8 | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | MLP2@8 | 0.56 | 0.61 | 0.66 |
| C3-trained bare verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3-trained bare verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.90 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | All layers: Q of all heads at the reading position | 0.18 | 0.11 | 0.21 |
| C3-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.21 | 0.60 | 0.93 |
| C3-trained bare verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.02 | 0.05 | 0.30 |
| C3-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M2 | K of L2H0@8 (query 13) | 0.20 | 0.23 | 0.22 |
| C3-trained bare adj_into_verb | P-M2 | K of L2H1@8 (query 13) | 0.18 | 0.26 | 0.30 |
| C3-trained bare adj_into_verb | P-M2 | MLP3@13 | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.49 | 0.63 | 0.66 |
| C3-trained bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.54 | 0.66 | 0.71 |
| C3-trained bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.31 | 0.32 | 0.33 |
| C3-trained bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.18 | 0.23 | 0.22 |
| C3-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.55 | 0.72 | 0.79 |
| C3-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.50 | 0.53 | 0.52 |
| C3-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.26 | 0.27 | 0.26 |
| C3-trained bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.42 | 0.43 | 0.43 |
| C3-trained bare adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.27 | 0.27 | 0.26 |
| C3-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | V of L0H0@6 (query 8) | 0.83 | 0.46 | 0.15 |
| C3-trained bare adj_into_verb | P-M1 | V of L0H1@6 (query 8) | 0.21 | 0.03 | 0.01 |
| C3-trained bare adj_into_verb | P-M1 | MLP0@8 | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | MLP1@8 | 0.41 | 0.36 | 0.12 |
| C3-trained bare adj_into_verb | P-M1 | MLP2@8 | 0.32 | 0.24 | 0.20 |
| C3-trained bare adj_into_verb | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 1.00 | 1.00 | 0.99 |
| C3-trained bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.84 | 0.54 | 0.22 |
| C3-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M2 | MLP3@20 | 0.98 | 0.98 | 0.98 |
| C3-trained det verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.31 | 0.28 | 0.28 |
| C3-trained det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.31 | 0.28 | 0.28 |
| C3-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.48 | 0.48 | 0.48 |
| C3-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.34 | 0.47 | 0.21 |
| C3-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.32 | 0.34 | 0.33 |
| C3-trained det verb_into_adj | P-M2 | L3H1: Q, and K and V at every source position | 0.20 | 0.20 | 0.19 |
| C3-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | MLP0@10 | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | MLP2@10 | 0.71 | 0.66 | 0.70 |
| C3-trained det verb_into_adj | P-M1 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C3-trained det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.92 | 1.00 | 0.99 |
| C3-trained det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.34 | 0.89 | 0.60 |
| C3-trained det verb_into_adj | P-M1 | L0H1: Q, and K and V at every source position | 0.04 | 0.30 | 0.06 |
| C3-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M2 | K of L2H0@10 (query 18) | 0.21 | 0.16 | 0.22 |
| C3-trained det adj_into_verb | P-M2 | K of L2H1@10 (query 18) | 0.25 | 0.15 | 0.30 |
| C3-trained det adj_into_verb | P-M2 | MLP3@18 | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.61 | 0.43 | 0.68 |
| C3-trained det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.65 | 0.47 | 0.71 |
| C3-trained det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.29 | 0.31 | 0.30 |
| C3-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.68 | 0.49 | 0.76 |
| C3-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.50 | 0.49 | 0.51 |
| C3-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.26 | 0.25 | 0.26 |
| C3-trained det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.42 | 0.41 | 0.42 |
| C3-trained det adj_into_verb | P-M2 | L3H1: Q, and K and V at every source position | 0.28 | 0.26 | 0.26 |
| C3-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | V of L0H0@8 (query 10) | 0.68 | 0.16 | 0.62 |
| C3-trained det adj_into_verb | P-M1 | MLP0@10 | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | MLP2@10 | 0.23 | 0.15 | 0.24 |
| C3-trained det adj_into_verb | P-M1 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.73 | 0.24 | 0.64 |
| C3-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |

## Construction checks

All reported grids pass within 0.001.

| Grid | P-M2: own input (0) | P-M2: layer 0 K, V at the shared verb (0) | P-M1: own input (0) | P-M1: layer 0 K, V at the shared verb (0) | P-M1: everything together (1) |
|---|---|---|---|---|---|
| C1_bare_verb_into_adj_offset0 | 4.2e-07 | 2.8e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1_bare_verb_into_adj_offset50 | 1.8e-07 | 2e-07 | 1e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C1_bare_verb_into_adj_offset99 | 2.5e-07 | 2.6e-07 | 1.6e-07 | 1.6e-07 | 1.0000 to 1.0000 |
| C1_bare_adj_into_verb_offset0 | 1.8e-07 | 1.8e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C1_bare_adj_into_verb_offset50 | 2.1e-07 | 2.1e-07 | 8.3e-08 | 8.3e-08 | 1.0000 to 1.0000 |
| C1_bare_adj_into_verb_offset99 | 2.3e-07 | 2.3e-07 | 8.9e-08 | 8.9e-08 | 1.0000 to 1.0000 |
| C1_det_verb_into_adj_offset0 | 2.4e-07 | 2.5e-07 | 1.1e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C1_det_verb_into_adj_offset50 | 2.3e-07 | 2.1e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C1_det_verb_into_adj_offset99 | 3e-07 | 3e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C1_det_adj_into_verb_offset0 | 3.1e-07 | 3.1e-07 | 7.8e-08 | 7.8e-08 | 1.0000 to 1.0000 |
| C1_det_adj_into_verb_offset50 | 2.7e-07 | 2.7e-07 | 6.7e-08 | 6.8e-08 | 1.0000 to 1.0000 |
| C1_det_adj_into_verb_offset99 | 3.1e-07 | 3.1e-07 | 6.6e-08 | 9.8e-08 | 1.0000 to 1.0000 |
| C2_bare_verb_into_adj_offset0 | 2.9e-07 | 3.1e-07 | 8.5e-08 | 8.5e-08 | 1.0000 to 1.0000 |
| C2_bare_verb_into_adj_offset50 | 2.4e-07 | 2.4e-07 | 9.6e-08 | 9.6e-08 | 1.0000 to 1.0000 |
| C2_bare_verb_into_adj_offset99 | 3.7e-07 | 3.7e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2_bare_adj_into_verb_offset0 | 3.2e-07 | 3.2e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2_bare_adj_into_verb_offset50 | 4e-07 | 3.3e-07 | 8.2e-08 | 7.1e-08 | 1.0000 to 1.0000 |
| C2_bare_adj_into_verb_offset99 | 2.9e-07 | 2.9e-07 | 9.1e-08 | 8.9e-08 | 1.0000 to 1.0000 |
| C2_det_verb_into_adj_offset0 | 1.4e-07 | 1.8e-07 | 1.5e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C2_det_verb_into_adj_offset50 | 7.9e-08 | 1.4e-07 | 1.6e-07 | 1.6e-07 | 1.0000 to 1.0000 |
| C2_det_verb_into_adj_offset99 | 1.4e-07 | 1.6e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2_det_adj_into_verb_offset0 | 1.5e-07 | 1.8e-07 | 9.4e-08 | 1.1e-07 | 1.0000 to 1.0000 |
| C2_det_adj_into_verb_offset50 | 1.1e-07 | 1.3e-07 | 8.4e-08 | 8.4e-08 | 1.0000 to 1.0000 |
| C2_det_adj_into_verb_offset99 | 1.2e-07 | 2.2e-07 | 8.4e-08 | 8.4e-08 | 1.0000 to 1.0000 |
| C3_bare_verb_into_adj_offset0 | 2.8e-07 | 2.8e-07 | 1.2e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3_bare_verb_into_adj_offset50 | 2.1e-07 | 1.9e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C3_bare_verb_into_adj_offset99 | 2.5e-07 | 2.5e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C3_bare_adj_into_verb_offset0 | 2.8e-07 | 2.7e-07 | 9.6e-08 | 8e-08 | 1.0000 to 1.0000 |
| C3_bare_adj_into_verb_offset50 | 3.8e-07 | 3.8e-07 | 6.9e-08 | 6.9e-08 | 1.0000 to 1.0000 |
| C3_bare_adj_into_verb_offset99 | 2.7e-07 | 2.7e-07 | 7.4e-08 | 7.3e-08 | 1.0000 to 1.0000 |
| C3_det_verb_into_adj_offset0 | 1.4e-07 | 1.7e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3_det_verb_into_adj_offset50 | 2e-07 | 1.3e-07 | 1.4e-07 | 2.1e-07 | 1.0000 to 1.0000 |
| C3_det_verb_into_adj_offset99 | 1.4e-07 | 1.6e-07 | 1.1e-07 | 9.5e-08 | 1.0000 to 1.0000 |
| C3_det_adj_into_verb_offset0 | 8.2e-08 | 1.8e-07 | 9.7e-08 | 1.1e-07 | 1.0000 to 1.0000 |
| C3_det_adj_into_verb_offset50 | 1.7e-07 | 2.7e-07 | 9.7e-08 | 9.7e-08 | 1.0000 to 1.0000 |
| C3_det_adj_into_verb_offset99 | 1.4e-07 | 1.4e-07 | 9.5e-08 | 9.5e-08 | 1.0000 to 1.0000 |
| C4_bare_verb_into_adj_offset0 | 4.4e-07 | 4e-07 | – | – | – |
| C4_bare_verb_into_adj_offset50 | 4.3e-07 | 2.9e-07 | – | – | – |
| C4_bare_verb_into_adj_offset99 | 3e-07 | 3.5e-07 | – | – | – |
| C4_bare_adj_into_verb_offset0 | 2.8e-07 | 2.8e-07 | – | – | – |
| C4_bare_adj_into_verb_offset50 | 2.7e-07 | 2.7e-07 | – | – | – |
| C4_bare_adj_into_verb_offset99 | 2.3e-07 | 2.4e-07 | – | – | – |
| C4_det_verb_into_adj_offset0 | 2.2e-07 | 2.5e-07 | – | – | – |
| C4_det_verb_into_adj_offset50 | 2.1e-07 | 1.4e-07 | – | – | – |
| C4_det_verb_into_adj_offset99 | 1.4e-07 | 1.6e-07 | – | – | – |
| C4_det_adj_into_verb_offset0 | 1.3e-07 | 1.6e-07 | – | – | – |
| C4_det_adj_into_verb_offset50 | 1.4e-07 | 1.5e-07 | – | – | – |
| C4_det_adj_into_verb_offset99 | 1.5e-07 | 2.1e-07 | – | – | – |
| C5_bare_verb_into_adj_offset0 | 2.7e-07 | 2.3e-07 | – | – | – |
| C5_bare_verb_into_adj_offset50 | 1.9e-07 | 1.8e-07 | – | – | – |
| C5_bare_verb_into_adj_offset99 | 2.7e-07 | 2.8e-07 | – | – | – |
| C5_bare_adj_into_verb_offset0 | 3e-07 | 2.1e-07 | – | – | – |
| C5_bare_adj_into_verb_offset50 | 3.6e-07 | 3.6e-07 | – | – | – |
| C5_bare_adj_into_verb_offset99 | 3.3e-07 | 3.3e-07 | – | – | – |
| C5_det_verb_into_adj_offset0 | 2.2e-07 | 2.1e-07 | – | – | – |
| C5_det_verb_into_adj_offset50 | 2e-07 | 1.6e-07 | – | – | – |
| C5_det_verb_into_adj_offset99 | 1.7e-07 | 2e-07 | – | – | – |
| C5_det_adj_into_verb_offset0 | 1.3e-07 | 1.6e-07 | – | – | – |
| C5_det_adj_into_verb_offset50 | 1.4e-07 | 1.1e-07 | – | – | – |
| C5_det_adj_into_verb_offset99 | 1.7e-07 | 1.8e-07 | – | – | – |
| C1-trained_bare_verb_into_adj_offset0 | 3.5e-07 | 2.3e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_verb_into_adj_offset50 | 1.7e-07 | 1.3e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_verb_into_adj_offset99 | 1.6e-07 | 1.4e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset0 | 2.5e-07 | 2.9e-07 | 9e-08 | 9.8e-08 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset50 | 3.2e-07 | 3.2e-07 | 7.6e-08 | 7.6e-08 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset99 | 3.5e-07 | 3.5e-07 | 7.2e-08 | 7.2e-08 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset0 | 1.5e-07 | 1.8e-07 | 1.1e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset50 | 1.6e-07 | 1.9e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset99 | 1.5e-07 | 1.7e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset0 | 2.1e-07 | 2.1e-07 | 7.8e-08 | 7.8e-08 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset50 | 1.5e-07 | 2e-07 | 6.7e-08 | 6.8e-08 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset99 | 1.7e-07 | 1.4e-07 | 6.6e-08 | 9.8e-08 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset0 | 1.5e-07 | 1.9e-07 | 8.5e-08 | 8.5e-08 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset50 | 2.1e-07 | 1.9e-07 | 9.6e-08 | 9.6e-08 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset99 | 1.3e-07 | 1.6e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset0 | 1.4e-07 | 1.5e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset50 | 1.4e-07 | 2.4e-07 | 8.2e-08 | 7.1e-08 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset99 | 1.1e-07 | 1.8e-07 | 9.1e-08 | 8.9e-08 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset0 | 1.8e-07 | 1e-07 | 1.5e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset50 | 1.5e-07 | 2.4e-07 | 1.6e-07 | 1.6e-07 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset99 | 1.5e-07 | 2.7e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset0 | 1e-07 | 1.4e-07 | 9.4e-08 | 1.1e-07 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset50 | 1.4e-07 | 1.8e-07 | 8.4e-08 | 8.4e-08 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset99 | 1.1e-07 | 1.9e-07 | 8.4e-08 | 8.4e-08 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset0 | 1.4e-07 | 2.4e-07 | 1.2e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset50 | 1.8e-07 | 1.3e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset99 | 1.9e-07 | 1.6e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset0 | 3.3e-07 | 3e-07 | 9.6e-08 | 8e-08 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset50 | 3.5e-07 | 3.5e-07 | 6.9e-08 | 6.9e-08 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset99 | 2.3e-07 | 2.3e-07 | 7.4e-08 | 7.3e-08 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset0 | 2.2e-07 | 1.4e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset50 | 1.7e-07 | 1.2e-07 | 1.4e-07 | 2.1e-07 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset99 | 2e-07 | 1.7e-07 | 1.1e-07 | 9.5e-08 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset0 | 1.5e-07 | 1.2e-07 | 9.7e-08 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset50 | 1.7e-07 | 1.7e-07 | 9.7e-08 | 9.7e-08 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset99 | 9.6e-08 | 1.7e-07 | 9.5e-08 | 9.5e-08 | 1.0000 to 1.0000 |
