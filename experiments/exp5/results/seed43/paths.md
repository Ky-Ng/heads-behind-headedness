# Experiment 5, seed 43: path patching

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

30 of 32 grids are reported. Not reported: C2 bare verb_into_adj (8 of 64 pairs translated); C2 bare adj_into_verb (8 of 64 pairs translated).

### C1, bare, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 32 of 64 pairs translated.
- Pair 0, original (adjective sentence): `iguana who zany dog touches waits` -> `zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog touches tiger` -> `dog kicks who iguana tiger touches`.
- Swapped word at position 3, shared verb at position 5, `<sep>` at position 7 of the original (7 of the counterfactual), M2 reading position 9 of the original (8 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 9 → 8.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 6 (`waits`), 8 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 9 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 8)

Unpatched value of the measurement before it is normalized: -13.20 ± 3.88 in the original, +15.99 ± 2.97 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 7 (`<sep>`), 9 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@9 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H0@5 (query 9) | 0 | initial | 0.45 ± 0.18 | partial | 0.00 / 0.00 / 1.00 |
| MLP0@3 | 1 | MLP0 → V of L2H1@3 (query 9) | 0.37 ± 0.13 | partial | 0.66 / 0.34 / 0.00 |
| K of L2H0@3 (query 9) | 0 | initial | 0.34 ± 0.18 | partial | 0.09 / 0.00 / 0.91 |
| V of L2H1@3 (query 9) | 0 | initial | 0.24 ± 0.09 | partial | 1.00 / 0.00 / 0.00 |
| MLP2@9 | 0 | initial | 0.21 ± 0.05 | partial | 0.97 / 0.00 / 0.03 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.02 | -0.01 ± 0.01 | 0.02 ± 0.02 | 0.03 ± 0.03 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | -0.01 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the swapped word (position 3) | -0.01 ± 0.01 | 0.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.01 |
| 2 | the shared verb (position 5) | 0.45 ± 0.18 | 0.02 ± 0.03 | 0.48 ± 0.18 | 0.01 ± 0.04 | 0.00 ± 0.01 | 0.01 ± 0.04 | 0.48 ± 0.18 |
| 2 | the swapped word (position 3) | 0.34 ± 0.18 | 0.05 ± 0.04 | 0.39 ± 0.18 | 0.01 ± 0.01 | 0.24 ± 0.09 | 0.25 ± 0.10 | 0.88 ± 0.08 |
| 3 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.42 ± 0.17 | partial | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.92 ± 0.06 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | -0.02 ± 0.08 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | -0.03 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.03 | none | 0.97 / 0.00 / 0.03 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | -0.03 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.05 ± 0.04 | none | 0.91 / 0.00 / 0.09 |
| L0H1: Q, and K and V at every source position | 11 | -0.03 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | -0.04 ± 0.05 | none | 0.97 / 0.00 / 0.03 |
| L1H1: Q, and K and V at every source position | 11 | -0.04 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.82 ± 0.09 | carries | 0.00 / 1.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.30 ± 0.07 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 9) | 0.00 ± 0.00 | +0.01 | +0.01 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 9) | 0.00 ± 0.00 | -0.16 | -0.16 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 9) | 0.00 ± 0.00 | +0.21 | +0.45 | +0.24 | -0.00 | -0.01 | +0.00 | +0.26 | – | – | – | – | – | – |
| K of L1H1@5 (query 9) | 0.00 ± 0.00 | -0.42 | +0.00 | +0.42 | +0.00 | -0.02 | +0.00 | +0.44 | – | – | – | – | – | – |
| K of L2H0@5 (query 9) | 0.45 ± 0.18 | +15.66 | +3.41 | -12.25 | +0.00 | -0.03 | -0.00 | -2.53 | +0.90 | -6.84 | -1.79 | – | – | – |
| K of L2H1@5 (query 9) | 0.02 ± 0.03 | +6.50 | +5.64 | -0.86 | -0.00 | +0.06 | +0.01 | +0.51 | +1.05 | -1.58 | +0.32 | – | – | – |
| K of L3H0@5 (query 9) | 0.00 ± 0.00 | -4.14 | -2.35 | +1.79 | -0.00 | +0.01 | +0.01 | +0.53 | -0.02 | -0.42 | +0.23 | +0.26 | -0.12 | +0.66 |
| K of L3H1@5 (query 9) | 0.00 ± 0.00 | +1.05 | -0.65 | -1.69 | +0.00 | -0.01 | +0.00 | -1.18 | -0.15 | -0.39 | +0.45 | -0.01 | +0.00 | +0.19 |
| K of L0H0@3 (query 9) | 0.00 ± 0.00 | -0.39 | +0.02 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 9) | 0.00 ± 0.00 | -0.02 | -0.12 | -0.10 | -0.10 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 9) | -0.01 ± 0.01 | -0.89 | +0.18 | +1.07 | +0.00 | -0.01 | -0.00 | +1.09 | – | – | – | – | – | – |
| K of L1H1@3 (query 9) | 0.00 ± 0.00 | -1.15 | -0.69 | +0.47 | +0.01 | -0.02 | -0.00 | +0.48 | – | – | – | – | – | – |
| K of L2H0@3 (query 9) | 0.34 ± 0.18 | +11.86 | +16.65 | +4.80 | -0.13 | -0.02 | -0.05 | -1.63 | +2.57 | +1.53 | +0.77 | – | – | – |
| K of L2H1@3 (query 9) | 0.05 ± 0.04 | +8.48 | +10.98 | +2.51 | -0.08 | +0.10 | -0.05 | -4.25 | +4.20 | +0.32 | +0.57 | – | – | – |
| K of L3H0@3 (query 9) | 0.00 ± 0.00 | -1.31 | -3.85 | -2.54 | +0.00 | +0.01 | -0.03 | -0.17 | -0.03 | -0.17 | +0.06 | -0.00 | +0.14 | -2.06 |
| K of L3H1@3 (query 9) | 0.00 ± 0.00 | +3.03 | +2.62 | -0.41 | -0.01 | -0.01 | +0.01 | -1.02 | -0.40 | +0.02 | -0.05 | -0.00 | -0.10 | +1.56 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@3 (query 9)**: node patch 0.34 ± 0.18; attention score +11.86 in the original, +16.65 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.13 ± 0.05 | -3% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.05 ± 0.01 | -1% |
| MLP0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 | -1.63 ± 1.23 | -34% |
| L1H0 | 0.12 ± 0.13 | none | 0.59 / 0.00 / 0.41 | +2.57 ± 0.44 | +54% |
| L1H1 | 0.04 ± 0.05 | none | 0.81 / 0.00 / 0.19 | +1.53 ± 0.15 | +32% |
| MLP1 | 0.02 ± 0.02 | none | 0.97 / 0.00 / 0.03 | +0.77 ± 0.27 | +16% |

**K of L2H0@5 (query 9)**: node patch 0.45 ± 0.18; attention score +15.66 in the original, +3.41 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.03 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| MLP0 | 0.11 ± 0.11 | none | 0.56 / 0.00 / 0.44 | -2.53 ± 0.24 | +21% |
| L1H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 | +0.90 ± 0.20 | -7% |
| L1H1 | 0.43 ± 0.17 | partial | 0.00 / 0.00 / 1.00 | -6.84 ± 0.56 | +56% |
| MLP1 | 0.05 ± 0.06 | none | 0.81 / 0.00 / 0.19 | -1.79 ± 0.47 | +15% |

**V of L2H1@3 (query 9)**: node patch 0.24 ± 0.09.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.22 ± 0.09 | partial | 1.00 / 0.00 / 0.00 |
| L1H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.00 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

**MLP2@9**: node patch 0.21 ± 0.05.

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
| L2H0 | 0.14 ± 0.05 | none | 0.88 / 0.00 / 0.12 |
| L2H1 | 0.04 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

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
| MLP1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0 | 0.64 ± 0.12 | carries | 0.09 / 0.78 / 0.12 |
| L2H1 | 0.21 ± 0.06 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.21 ± 0.05 | partial | 0.97 / 0.00 / 0.03 |
| L3H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP0@3**: node patch 0.37 ± 0.13.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.03 ± 0.11 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.05 ± 0.04 | none | 0.97 / 0.00 / 0.03 |
| L0H1 | -0.02 ± 0.04 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 26 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@3 (query 9): 0.34 ± 0.18
- K of L2H0@5 (query 9): 0.45 ± 0.18
  - edge from L1H1: 0.43 ± 0.17; it becomes 13 receivers (13 new, 0 already in the exploration), 13 below 0.2
- V of L2H1@3 (query 9): 0.24 ± 0.09
  - edge from MLP0: 0.22 ± 0.09; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@3: 0.37 ± 0.13
- MLP2@9: 0.21 ± 0.05
- MLP3@9: 0.99 ± 0.00
  - edge from L2H0: 0.64 ± 0.12; it becomes 17 receivers (6 new, 11 already in the exploration), 15 below 0.2
    - K of L2H0@3 (query 9): 0.34 ± 0.18 (already in the exploration: an initial receiver)
    - K of L2H0@5 (query 9): 0.45 ± 0.18 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.21 ± 0.06; it becomes 17 receivers (6 new, 11 already in the exploration), 16 below 0.2
    - V of L2H1@3 (query 9): 0.24 ± 0.09 (already in the exploration: an initial receiver)
  - edge from MLP2: 0.21 ± 0.05; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@9: 0.21 ± 0.05 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): MLP2@9 0.210 (reaches it); MLP2 → MLP3@9 0.206 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-06 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.3e-06 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.01. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_bare_verb_into_adj_offset0_m2](paths_C1_bare_verb_into_adj_offset0_m2.png)

![paths_C1_bare_verb_into_adj_offset0_m2_edges](paths_C1_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: +9.67 ± 0.09 in the original, -8.97 ± 0.04 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@5 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP0@5 | 0 | initial | 1.00 ± 0.01 | carries | – |
| MLP2@5 | 0 | initial | 0.57 ± 0.03 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.04 ± 0.02 | 1.00 ± 0.00 |
| 1 | the swapped word (position 3) | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.02 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.43 ± 0.36 | partial | – |
| L0H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.05 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.05 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.03 ± 0.00 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | -0.40 | +0.02 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | -0.22 | +0.38 | +0.60 | +0.60 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | -0.01 ± 0.00 | -1.16 | +0.79 | +1.95 | +0.01 | +0.01 | -0.03 | +1.97 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | -5.19 | -1.13 | +4.06 | +0.02 | +0.05 | -0.02 | +3.98 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | +10.28 | +1.59 | -8.68 | +0.04 | -0.15 | +0.08 | -3.82 | -2.74 | -2.07 | +0.01 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | +2.23 | +4.34 | +2.11 | -0.03 | -0.02 | +0.06 | +0.83 | +2.86 | -0.40 | -1.61 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | +3.64 | +3.09 | -0.55 | +0.01 | +0.10 | -0.09 | -3.38 | +1.85 | -0.02 | -1.86 | +0.00 | +0.03 | +3.46 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | +3.24 | +4.06 | +0.82 | +0.03 | +0.01 | +0.02 | +0.12 | -0.33 | +0.11 | -1.28 | +0.00 | -0.10 | +2.69 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@5**: node patch 1.00 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.40 ± 0.35 | partial | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@5**: node patch 0.57 ± 0.03.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.04 ± 0.01 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | -0.01 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@5**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.06 ± 0.00 | none | – |
| L2H0 | -0.06 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.61 ± 0.02 | carries | – |
| L3H0 | 0.01 ± 0.00 | none | – |
| L3H1 | -0.03 ± 0.00 | none | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@5: 1.00 ± 0.01
  - edge from L0H0: 0.40 ± 0.35; it becomes 13 receivers (6 new, 7 already in the exploration), 13 below 0.2
- MLP2@5: 0.57 ± 0.03
- MLP3@5: 1.00 ± 0.00
  - edge from MLP2: 0.61 ± 0.02; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@5: 0.57 ± 0.03 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C1_bare_verb_into_adj_offset0_m1](paths_C1_bare_verb_into_adj_offset0_m1.png)

![paths_C1_bare_verb_into_adj_offset0_m1_edges](paths_C1_bare_verb_into_adj_offset0_m1_edges.png)

### C1, bare, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 32 of 64 pairs translated.
- Pair 0, original (verb sentence): `iguana who kicks dog touches tiger` -> `dog kicks who iguana tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog touches waits` -> `zany dog touches who iguana waits`.
- Swapped word at position 3, shared verb at position 5, `<sep>` at position 7 of the original (7 of the counterfactual), M2 reading position 8 of the original (9 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 8 → 9.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 6 (`tiger`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 8 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 9)

Unpatched value of the measurement before it is normalized: +15.99 ± 2.97 in the original, -13.20 ± 3.88 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 7 (`<sep>`), 8 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.98 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@3 | 1 | MLP0 → V of L2H0@3 (query 8) | 0.49 ± 0.18 | partial | 0.00 / 0.00 / 1.00 |
| V of L2H0@3 (query 8) | 0 | initial | 0.21 ± 0.15 | partial | 0.41 / 0.00 / 0.59 |
| K of L2H0@5 (query 8) | 0 | initial | 0.21 ± 0.12 | partial | 0.97 / 0.03 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.21 ± 0.12 | 0.01 ± 0.00 | 0.22 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.23 ± 0.13 |
| 2 | the swapped word (position 3) | 0.19 ± 0.11 | 0.06 ± 0.05 | 0.39 ± 0.19 | 0.21 ± 0.15 | 0.15 ± 0.09 | 0.51 ± 0.18 | 0.58 ± 0.17 |
| 3 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.36 ± 0.15 | partial | 0.88 / 0.12 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.57 ± 0.15 | carries | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.06 ± 0.06 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.03 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.70 ± 0.07 | carries | 0.00 / 1.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.18 ± 0.09 | none | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 8) | 0.00 ± 0.00 | +0.01 | +0.01 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 8) | 0.00 ± 0.00 | -0.13 | -0.13 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 8) | 0.00 ± 0.00 | +0.47 | +0.21 | -0.26 | -0.00 | +0.02 | +0.00 | -0.28 | – | – | – | – | – | – |
| K of L1H1@5 (query 8) | 0.00 ± 0.00 | -0.02 | -0.44 | -0.42 | -0.00 | +0.02 | -0.00 | -0.44 | – | – | – | – | – | – |
| K of L2H0@5 (query 8) | 0.21 ± 0.12 | +3.38 | +19.06 | +15.67 | -0.00 | +0.04 | +0.01 | +3.91 | -0.58 | +9.68 | +4.27 | – | – | – |
| K of L2H1@5 (query 8) | 0.01 ± 0.00 | +5.53 | +9.28 | +3.75 | +0.00 | -0.03 | +0.00 | +1.02 | -0.82 | +3.72 | +1.25 | – | – | – |
| K of L3H0@5 (query 8) | 0.00 ± 0.00 | -2.89 | -3.92 | -1.02 | -0.00 | -0.01 | -0.01 | -0.87 | +0.00 | +0.89 | -0.56 | -0.28 | +0.14 | -0.89 |
| K of L3H1@5 (query 8) | 0.00 ± 0.00 | +0.22 | +2.00 | +1.79 | -0.00 | +0.01 | -0.00 | +1.68 | +0.14 | +0.75 | +0.11 | +0.28 | +0.15 | -0.72 |
| K of L0H0@3 (query 8) | 0.00 ± 0.00 | +0.02 | -0.39 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 8) | 0.00 ± 0.00 | -0.09 | -0.04 | +0.06 | +0.06 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 8) | 0.00 ± 0.00 | +0.17 | -0.88 | -1.05 | -0.00 | +0.02 | +0.00 | -1.06 | – | – | – | – | – | – |
| K of L1H1@3 (query 8) | 0.00 ± 0.00 | -0.68 | -1.10 | -0.42 | -0.01 | +0.03 | +0.00 | -0.43 | – | – | – | – | – | – |
| K of L2H0@3 (query 8) | 0.19 ± 0.11 | +19.41 | +14.26 | -5.15 | +0.17 | +0.08 | +0.02 | -0.48 | -3.77 | -2.37 | -0.85 | – | – | – |
| K of L2H1@3 (query 8) | 0.06 ± 0.05 | +13.06 | +10.58 | -2.48 | +0.12 | -0.06 | +0.03 | +2.14 | -5.38 | -0.54 | -0.60 | – | – | – |
| K of L3H0@3 (query 8) | 0.00 ± 0.00 | -4.02 | -1.34 | +2.68 | -0.01 | -0.01 | +0.04 | +0.57 | +0.11 | +0.24 | +0.09 | +0.00 | -0.23 | +2.39 |
| K of L3H1@3 (query 8) | 0.00 ± 0.00 | +3.82 | +3.05 | -0.77 | +0.01 | +0.03 | -0.01 | +0.80 | +0.19 | -0.02 | +0.15 | -0.00 | -0.19 | -1.75 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@5 (query 8)**: node patch 0.21 ± 0.12; attention score +3.38 in the original, +19.06 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.91 ± 0.32 | +25% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.58 ± 0.19 | -4% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +9.68 ± 0.58 | +62% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.27 ± 0.48 | +27% |

**V of L2H0@3 (query 8)**: node patch 0.21 ± 0.15.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.20 ± 0.15 | partial | 0.53 / 0.00 / 0.47 |
| L1H0 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP3@8**: node patch 0.98 ± 0.01.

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
| L2H0 | 0.49 ± 0.07 | partial | 0.78 / 0.22 / 0.00 |
| L2H1 | 0.11 ± 0.07 | none | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.11 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP0@3**: node patch 0.49 ± 0.18.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.48 ± 0.19 | partial | 0.00 / 0.00 / 1.00 |
| L0H0 | 0.08 ± 0.07 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.02 ± 0.03 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 7 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@5 (query 8): 0.21 ± 0.12
- V of L2H0@3 (query 8): 0.21 ± 0.15
  - edge from MLP0: 0.20 ± 0.15; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@3: 0.49 ± 0.18
      - edge from emb: 0.48 ± 0.19; a path ends here
- MLP3@8: 0.98 ± 0.01
  - edge from L2H0: 0.49 ± 0.07; it becomes 17 receivers (6 new, 11 already in the exploration), 15 below 0.2
    - K of L2H0@5 (query 8): 0.21 ± 0.12 (already in the exploration: an initial receiver)
    - V of L2H0@3 (query 8): 0.21 ± 0.15 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): K of L2H0@3 (query 8) 0.191 (below); MLP0 → V of L2H0@3 (query 8) 0.201 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.5e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.01 ± 0.01. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_bare_adj_into_verb_offset0_m2](paths_C1_bare_adj_into_verb_offset0_m2.png)

![paths_C1_bare_adj_into_verb_offset0_m2_edges](paths_C1_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: -8.97 ± 0.04 in the original, +9.67 ± 0.09 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@5 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@5 | 0 | initial | 0.97 ± 0.01 | carries | – |
| V of L0H0@3 (query 5) | 0 | initial | 0.96 ± 0.01 | carries | – |
| MLP2@5 | 0 | initial | 0.75 ± 0.02 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.14 ± 0.17 | 0.96 ± 0.01 | 0.00 ± 0.00 | 0.97 ± 0.01 | 0.97 ± 0.01 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.05 | 0.00 ± 0.00 | 0.03 ± 0.05 | 0.00 ± 0.01 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.08 ± 0.01 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.96 ± 0.01 | carries | – |
| L0H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.03 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.04 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.01 ± 0.01 | +0.02 | -0.40 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | +0.38 | -0.22 | -0.60 | -0.60 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | 0.00 ± 0.00 | -0.13 | -1.54 | -1.42 | -0.01 | -0.02 | +0.04 | -1.42 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | -2.19 | -5.35 | -3.16 | -0.03 | -0.02 | +0.01 | -3.14 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | -2.42 | -11.12 | -8.69 | +0.02 | -0.34 | -0.08 | -3.80 | -4.02 | -0.01 | -1.04 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | +1.56 | -3.54 | -5.10 | +0.05 | +0.00 | +0.06 | -0.71 | -2.70 | +0.07 | -3.11 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | +8.37 | -3.77 | -12.14 | +0.01 | -0.10 | +0.06 | -3.26 | -1.83 | +0.22 | -1.36 | -0.00 | +0.01 | -8.71 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | +1.13 | -3.98 | -5.12 | -0.03 | -0.05 | -0.00 | -1.16 | +1.11 | +0.16 | -0.51 | -0.00 | +0.13 | -5.33 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@3 (query 5)**: node patch 0.96 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.96 ± 0.01 | carries | – |

**MLP0@5**: node patch 0.97 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.96 ± 0.01 | carries | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@5**: node patch 0.75 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.07 ± 0.03 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.02 ± 0.01 | none | – |
| L2H0 | 0.02 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@5**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.06 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.84 ± 0.03 | carries | – |
| L3H0 | 0.04 ± 0.01 | none | – |
| L3H1 | -0.01 ± 0.00 | none | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@3 (query 5): 0.96 ± 0.01
  - edge from emb: 0.96 ± 0.01; a path ends here
- MLP0@5: 0.97 ± 0.01
  - edge from L0H0: 0.96 ± 0.01; it becomes 13 receivers (6 new, 7 already in the exploration), 12 below 0.2
    - V of L0H0@3 (query 5): 0.96 ± 0.01 (already in the exploration: an initial receiver)
- MLP2@5: 0.75 ± 0.02
- MLP3@5: 0.98 ± 0.00
  - edge from MLP2: 0.84 ± 0.03; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@5: 0.75 ± 0.02 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.60 ± 2.82 in the original, +15.72 ± 2.80 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 8 (`<sep>`), 9 (head-final word), 11 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@11 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H0@6 (query 11) | 0 | initial | 0.28 ± 0.16 | partial | 0.50 / 0.00 / 0.50 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.03 ± 0.03 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.28 ± 0.16 | 0.10 ± 0.06 | 0.51 ± 0.18 | 0.01 ± 0.02 | 0.00 ± 0.01 | 0.00 ± 0.03 | 0.51 ± 0.18 |
| 2 | the swapped word (position 4) | 0.03 ± 0.04 | 0.08 ± 0.06 | 0.16 ± 0.12 | 0.00 ± 0.00 | 0.09 ± 0.08 | 0.09 ± 0.08 | 0.52 ± 0.15 |
| 3 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.49 ± 0.18 | partial | 0.00 / 0.00 / 1.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.66 ± 0.14 | carries | 0.20 / 0.80 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.03 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.01 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.66 ± 0.09 | carries | 0.00 / 1.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.37 ± 0.06 | partial | 0.95 / 0.05 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 11) | 0.00 ± 0.00 | +0.01 | +0.01 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 11) | 0.00 ± 0.00 | -0.15 | -0.15 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 11) | 0.00 ± 0.00 | +0.18 | +0.42 | +0.24 | +0.00 | -0.01 | +0.00 | +0.26 | – | – | – | – | – | – |
| K of L1H1@6 (query 11) | 0.00 ± 0.00 | -0.24 | +0.27 | +0.51 | -0.00 | -0.02 | +0.00 | +0.52 | – | – | – | – | – | – |
| K of L2H0@6 (query 11) | 0.28 ± 0.16 | +19.84 | +3.26 | -16.58 | +0.00 | -0.04 | -0.01 | -3.47 | +0.35 | -8.96 | -2.53 | – | – | – |
| K of L2H1@6 (query 11) | 0.10 ± 0.06 | +9.75 | +5.30 | -4.45 | -0.00 | +0.04 | +0.00 | -0.03 | +0.26 | -2.76 | -0.60 | – | – | – |
| K of L3H0@6 (query 11) | 0.00 ± 0.00 | -3.63 | -2.05 | +1.57 | +0.00 | +0.01 | +0.01 | +0.54 | -0.01 | -0.30 | +0.35 | +0.36 | -0.24 | +0.22 |
| K of L3H1@6 (query 11) | 0.00 ± 0.00 | +1.85 | -0.85 | -2.71 | +0.00 | +0.01 | +0.00 | -1.37 | -0.19 | -0.50 | -0.06 | +0.04 | -0.04 | +0.02 |
| K of L0H0@4 (query 11) | 0.00 ± 0.00 | -0.37 | +0.02 | +0.40 | +0.40 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 11) | 0.00 ± 0.00 | -0.07 | -0.14 | -0.07 | -0.07 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 11) | 0.00 ± 0.00 | -1.02 | +0.25 | +1.26 | +0.01 | -0.01 | -0.00 | +1.28 | – | – | – | – | – | – |
| K of L1H1@4 (query 11) | 0.00 ± 0.00 | -1.35 | -0.65 | +0.70 | +0.01 | -0.02 | -0.01 | +0.72 | – | – | – | – | – | – |
| K of L2H0@4 (query 11) | 0.03 ± 0.04 | +13.96 | +18.54 | +4.58 | -0.11 | -0.03 | -0.04 | +1.55 | +1.02 | +1.22 | +0.01 | – | – | – |
| K of L2H1@4 (query 11) | 0.08 ± 0.06 | +8.95 | +11.66 | +2.71 | -0.06 | +0.08 | -0.03 | -1.62 | +2.33 | +0.53 | +0.52 | – | – | – |
| K of L3H0@4 (query 11) | 0.00 ± 0.00 | -1.28 | -3.35 | -2.07 | +0.00 | +0.01 | -0.02 | -0.01 | +0.12 | -0.09 | +0.06 | -0.00 | +0.08 | -2.06 |
| K of L3H1@4 (query 11) | 0.00 ± 0.00 | +3.43 | +2.57 | -0.86 | -0.02 | +0.01 | +0.02 | -0.96 | -0.30 | -0.08 | -0.19 | +0.00 | -0.04 | +1.11 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@6 (query 11)**: node patch 0.28 ± 0.16; attention score +19.84 in the original, +3.26 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.04 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | +0% |
| MLP0 | 0.02 ± 0.03 | none | 0.98 / 0.00 / 0.02 | -3.47 ± 0.27 | +21% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.35 ± 0.18 | -2% |
| L1H1 | 0.25 ± 0.16 | partial | 0.56 / 0.02 / 0.42 | -8.96 ± 0.68 | +54% |
| MLP1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 | -2.53 ± 0.42 | +15% |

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
| L2H0 | 0.43 ± 0.09 | partial | 0.73 / 0.27 / 0.00 |
| L2H1 | 0.24 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.16 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 31 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@6 (query 11): 0.28 ± 0.16
  - edge from L1H1: 0.25 ± 0.16; it becomes 15 receivers (15 new, 0 already in the exploration), 15 below 0.2
- MLP3@11: 0.98 ± 0.00
  - edge from L2H0: 0.43 ± 0.09; it becomes 21 receivers (8 new, 13 already in the exploration), 20 below 0.2
    - K of L2H0@6 (query 11): 0.28 ± 0.16 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.24 ± 0.05; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 6.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 6.1e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_det_verb_into_adj_offset0_m2](paths_C1_det_verb_into_adj_offset0_m2.png)

![paths_C1_det_verb_into_adj_offset0_m2_edges](paths_C1_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: +9.69 ± 0.08 in the original, -9.01 ± 0.05 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP2@6 | 0 | initial | 0.61 ± 0.03 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.31 ± 0.35 | 1.00 ± 0.00 |
| 1 | the swapped word (position 4) | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.03 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.85 ± 0.28 | carries | – |
| L0H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.05 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.04 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.02 ± 0.00 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | -0.39 | +0.03 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | -0.13 | +0.40 | +0.53 | +0.53 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | -0.01 ± 0.00 | -1.54 | +0.45 | +2.00 | +0.01 | +0.01 | -0.03 | +2.01 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | -5.25 | -1.08 | +4.17 | +0.02 | +0.04 | -0.01 | +4.10 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | +8.76 | +3.60 | -5.15 | +0.04 | -0.11 | +0.07 | -2.34 | -2.20 | -1.20 | +0.57 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | +2.89 | +4.56 | +1.67 | -0.04 | -0.04 | +0.07 | +0.11 | +2.37 | -0.34 | -0.82 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | +4.76 | +4.87 | +0.11 | +0.02 | +0.09 | -0.09 | -2.90 | +1.51 | -0.07 | -1.80 | +0.00 | +0.01 | +3.79 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | +3.42 | +4.51 | +1.09 | +0.03 | +0.01 | +0.02 | +0.61 | -0.37 | +0.02 | -1.39 | +0.00 | -0.03 | +2.49 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.84 ± 0.29 | carries | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@6**: node patch 0.61 ± 0.03.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.03 ± 0.01 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.06 ± 0.00 | none | – |
| L2H0 | -0.06 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.61 ± 0.02 | carries | – |
| L3H0 | 0.01 ± 0.00 | none | – |
| L3H1 | -0.02 ± 0.00 | none | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@6: 1.00 ± 0.00
  - edge from L0H0: 0.84 ± 0.29; it becomes 15 receivers (8 new, 7 already in the exploration), 15 below 0.2
- MLP2@6: 0.61 ± 0.03
- MLP3@6: 1.00 ± 0.00
  - edge from MLP2: 0.61 ± 0.02; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@6: 0.61 ± 0.03 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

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

Unpatched value of the measurement before it is normalized: +15.72 ± 2.80 in the original, -15.60 ± 2.82 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 9 (`<sep>`), 10 (head-final word), 11 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@11 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H0@6 (query 11) | 0 | initial | 0.46 ± 0.12 | partial | 0.61 / 0.39 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.46 ± 0.12 | 0.05 ± 0.03 | 0.59 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.61 ± 0.15 |
| 2 | the swapped word (position 4) | 0.14 ± 0.09 | 0.04 ± 0.04 | 0.30 ± 0.15 | 0.19 ± 0.14 | 0.10 ± 0.08 | 0.49 ± 0.19 | 0.51 ± 0.15 |
| 3 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.67 ± 0.13 | carries | 0.09 / 0.91 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.51 ± 0.14 | carries | 0.00 / 0.02 / 0.98 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.01 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.63 ± 0.06 | carries | 0.03 / 0.97 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.34 ± 0.09 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 11) | 0.00 ± 0.00 | +0.01 | +0.01 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 11) | 0.00 ± 0.00 | -0.15 | -0.15 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 11) | 0.00 ± 0.00 | +0.43 | +0.18 | -0.25 | +0.00 | +0.02 | +0.00 | -0.26 | – | – | – | – | – | – |
| K of L1H1@6 (query 11) | 0.00 ± 0.00 | +0.24 | -0.26 | -0.49 | -0.00 | +0.02 | -0.00 | -0.51 | – | – | – | – | – | – |
| K of L2H0@6 (query 11) | 0.46 ± 0.12 | +3.78 | +22.02 | +18.24 | -0.00 | +0.04 | +0.01 | +4.17 | -0.02 | +10.49 | +4.87 | – | – | – |
| K of L2H1@6 (query 11) | 0.05 ± 0.03 | +5.31 | +11.45 | +6.14 | +0.00 | -0.02 | +0.00 | +1.05 | -0.12 | +4.21 | +2.24 | – | – | – |
| K of L3H0@6 (query 11) | 0.00 ± 0.00 | -2.69 | -3.27 | -0.58 | +0.00 | -0.02 | -0.01 | -0.85 | +0.04 | +0.49 | -0.62 | -0.41 | +0.28 | -0.04 |
| K of L3H1@6 (query 11) | 0.00 ± 0.00 | -0.87 | +2.03 | +2.91 | -0.00 | -0.01 | -0.01 | +1.52 | +0.21 | +0.70 | +0.47 | +0.21 | +0.29 | -0.11 |
| K of L0H0@4 (query 11) | 0.00 ± 0.00 | +0.02 | -0.37 | -0.40 | -0.40 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 11) | 0.00 ± 0.00 | -0.14 | -0.07 | +0.07 | +0.07 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 11) | 0.00 ± 0.00 | +0.25 | -0.98 | -1.24 | -0.00 | +0.02 | +0.00 | -1.24 | – | – | – | – | – | – |
| K of L1H1@4 (query 11) | 0.00 ± 0.00 | -0.65 | -1.30 | -0.65 | -0.01 | +0.02 | +0.01 | -0.67 | – | – | – | – | – | – |
| K of L2H0@4 (query 11) | 0.14 ± 0.09 | +20.29 | +15.49 | -4.81 | +0.16 | +0.08 | +0.04 | -2.86 | -1.96 | -1.51 | +0.16 | – | – | – |
| K of L2H1@4 (query 11) | 0.04 ± 0.04 | +12.84 | +10.67 | -2.17 | +0.11 | -0.04 | +0.03 | +1.07 | -3.28 | -0.71 | -0.39 | – | – | – |
| K of L3H0@4 (query 11) | 0.00 ± 0.00 | -3.79 | -1.36 | +2.43 | -0.01 | -0.02 | +0.02 | +0.27 | -0.10 | +0.08 | +0.08 | +0.00 | -0.09 | +2.49 |
| K of L3H1@4 (query 11) | 0.00 ± 0.00 | +2.75 | +3.04 | +0.29 | +0.02 | -0.00 | -0.02 | +1.11 | +0.10 | +0.10 | +0.34 | +0.00 | -0.24 | -0.90 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@6 (query 11)**: node patch 0.46 ± 0.12; attention score +3.78 in the original, +22.02 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.17 ± 0.35 | +23% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.17 | -0% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +10.49 ± 0.70 | +58% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.87 ± 0.45 | +27% |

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
| L2H0 | 0.43 ± 0.06 | partial | 0.89 / 0.11 / 0.00 |
| L2H1 | 0.22 ± 0.06 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.15 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@6 (query 11): 0.46 ± 0.12
- MLP3@11: 0.98 ± 0.00
  - edge from L2H0: 0.43 ± 0.06; it becomes 21 receivers (8 new, 13 already in the exploration), 20 below 0.2
    - K of L2H0@6 (query 11): 0.46 ± 0.12 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.22 ± 0.06; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): V of L2H0@4 (query 11) 0.192 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 6.9e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 6.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.01. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1_det_adj_into_verb_offset0_m2](paths_C1_det_adj_into_verb_offset0_m2.png)

![paths_C1_det_adj_into_verb_offset0_m2_edges](paths_C1_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: -9.01 ± 0.05 in the original, +9.69 ± 0.08 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@6 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@6 | 0 | initial | 0.98 ± 0.01 | carries | – |
| V of L0H0@4 (query 6) | 0 | initial | 0.96 ± 0.02 | carries | – |
| MLP2@6 | 0 | initial | 0.70 ± 0.03 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.03 | 0.96 ± 0.02 | 0.00 ± 0.00 | 0.98 ± 0.01 | 0.98 ± 0.01 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.07 ± 0.01 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.97 ± 0.02 | carries | – |
| L0H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.03 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.04 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | +0.03 | -0.39 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | +0.40 | -0.13 | -0.53 | -0.53 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | 0.00 ± 0.00 | -0.27 | -1.66 | -1.39 | -0.02 | -0.02 | +0.04 | -1.40 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | -1.90 | -5.11 | -3.21 | -0.03 | -0.01 | +0.01 | -3.19 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | -1.88 | -11.39 | -9.51 | +0.03 | -0.32 | -0.10 | -4.85 | -3.17 | -0.36 | -1.27 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | +1.57 | -4.02 | -5.59 | +0.05 | +0.00 | +0.04 | -0.65 | -2.24 | -0.04 | -3.71 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | +8.15 | -4.21 | -12.36 | +0.01 | -0.09 | +0.03 | -3.24 | -1.48 | +0.19 | -1.54 | +0.00 | +0.10 | -8.66 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | +2.01 | -4.29 | -6.30 | -0.03 | -0.05 | +0.00 | -1.26 | +0.86 | +0.08 | -0.64 | -0.00 | +0.22 | -6.24 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@4 (query 6)**: node patch 0.96 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.96 ± 0.02 | carries | – |

**MLP0@6**: node patch 0.98 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.96 ± 0.02 | carries | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@6**: node patch 0.70 ± 0.03.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.05 ± 0.02 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.01 | none | – |
| L2H0 | 0.02 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@6**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.04 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.77 ± 0.03 | carries | – |
| L3H0 | 0.03 ± 0.01 | none | – |
| L3H1 | 0.00 ± 0.00 | none | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@4 (query 6): 0.96 ± 0.02
  - edge from emb: 0.96 ± 0.02; a path ends here
- MLP0@6: 0.98 ± 0.01
  - edge from L0H0: 0.96 ± 0.02; it becomes 15 receivers (8 new, 7 already in the exploration), 14 below 0.2
    - V of L0H0@4 (query 6): 0.96 ± 0.02 (already in the exploration: an initial receiver)
- MLP2@6: 0.70 ± 0.03
- MLP3@6: 0.98 ± 0.00
  - edge from MLP2: 0.77 ± 0.03; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@6: 0.70 ± 0.03 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C1_det_adj_into_verb_offset0_m1](paths_C1_det_adj_into_verb_offset0_m1.png)

![paths_C1_det_adj_into_verb_offset0_m1_edges](paths_C1_det_adj_into_verb_offset0_m1_edges.png)

### C2, bare, verb_into_adj (verb sentence copied into adjective sentence)

Not reported: 8 of 64 pairs translated, fewer than 16.

### C2, bare, adj_into_verb (adjective sentence copied into verb sentence)

Not reported: 8 of 64 pairs translated, fewer than 16.

### C2, det, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 64 of 64 pairs translated.
- Pair 0, original (adjective sentence): `this iguana who zany dog which pauses touches waits` -> `this pauses which zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog which pauses touches this tiger` -> `this pauses which dog kicks who iguana this tiger touches`.
- Swapped word at position 4, shared verb at position 8, `<sep>` at position 10 of the original (11 of the counterfactual), M2 reading position 15 of the original (15 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 10 → 11, 11 → 12, 12 → 13, 13 → 14.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 9 (`waits`), 14 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 15 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 15)

Unpatched value of the measurement before it is normalized: -16.01 ± 2.74 in the original, +15.89 ± 2.82 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 10 (`<sep>`), 11 (head-final word), 12 (head-final word), 13 (head-final word), 15 (reading position). 172 initial receivers.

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
| 2 | the shared verb (position 8) | 0.12 ± 0.10 | 0.04 ± 0.05 | 0.37 ± 0.19 | 0.01 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.02 | 0.36 ± 0.19 |
| 2 | the swapped word (position 4) | 0.01 ± 0.04 | 0.10 ± 0.09 | 0.23 ± 0.18 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.63 ± 0.15 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.27 ± 0.18 | partial | 0.59 / 0.02 / 0.39 |
| All layers: K and V of all heads at the swapped word | 16 | 0.78 ± 0.12 | carries | 0.03 / 0.97 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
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
| L2H0: Q, and K and V at every source position | 21 | 0.53 ± 0.05 | carries | 0.33 / 0.67 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.42 ± 0.05 | partial | 0.95 / 0.05 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 15) | 0.00 ± 0.00 | -0.01 | -0.01 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 15) | 0.00 ± 0.00 | -0.12 | -0.12 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 15) | 0.00 ± 0.00 | -0.05 | -0.11 | -0.06 | +0.00 | -0.01 | -0.00 | -0.05 | – | – | – | – | – | – |
| K of L1H1@8 (query 15) | 0.00 ± 0.00 | -0.23 | +0.42 | +0.65 | -0.00 | -0.01 | +0.00 | +0.67 | – | – | – | – | – | – |
| K of L2H0@8 (query 15) | 0.12 ± 0.10 | +27.05 | +12.04 | -15.01 | +0.00 | -0.00 | -0.02 | -2.30 | +0.27 | -6.22 | -4.83 | – | – | – |
| K of L2H1@8 (query 15) | 0.04 ± 0.05 | +16.36 | +11.81 | -4.55 | +0.00 | +0.05 | -0.00 | +2.67 | -0.93 | -2.46 | -2.90 | – | – | – |
| K of L3H0@8 (query 15) | 0.00 ± 0.00 | -1.37 | -3.63 | -2.26 | -0.00 | +0.00 | +0.01 | +0.70 | -0.18 | +0.05 | -0.11 | -0.07 | -0.87 | -1.65 |
| K of L3H1@8 (query 15) | 0.00 ± 0.00 | +0.26 | +1.64 | +1.38 | -0.00 | +0.00 | +0.01 | -0.52 | -0.43 | -0.09 | +0.16 | +0.35 | -0.09 | +2.05 |
| K of L0H0@4 (query 15) | 0.00 ± 0.00 | -0.40 | +0.02 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 15) | 0.00 ± 0.00 | -0.07 | -0.14 | -0.08 | -0.08 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 15) | 0.00 ± 0.00 | -1.32 | +0.17 | +1.49 | +0.01 | -0.01 | -0.01 | +1.50 | – | – | – | – | – | – |
| K of L1H1@4 (query 15) | 0.00 ± 0.00 | -1.99 | -0.81 | +1.18 | +0.01 | -0.02 | -0.01 | +1.20 | – | – | – | – | – | – |
| K of L2H0@4 (query 15) | 0.01 ± 0.04 | +19.04 | +26.15 | +7.11 | -0.11 | +0.04 | -0.05 | +4.87 | +0.71 | +0.67 | -0.17 | – | – | – |
| K of L2H1@4 (query 15) | 0.10 ± 0.09 | +12.31 | +19.29 | +6.98 | -0.04 | +0.14 | -0.02 | +2.76 | +2.45 | +0.25 | +0.23 | – | – | – |
| K of L3H0@4 (query 15) | 0.00 ± 0.00 | -2.16 | -3.27 | -1.11 | +0.00 | -0.00 | -0.01 | +1.07 | -0.12 | -0.03 | +0.25 | -0.00 | +0.08 | -2.42 |
| K of L3H1@4 (query 15) | 0.00 ± 0.00 | +2.27 | +2.98 | +0.71 | -0.01 | -0.00 | +0.00 | -1.37 | -0.20 | +0.13 | -0.20 | +0.00 | -0.05 | +2.63 |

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
| L2H0 | 0.38 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.29 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.12 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@15: 0.98 ± 0.00
  - edge from L2H0: 0.38 ± 0.04; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2
  - edge from L2H1: 0.29 ± 0.04; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.6e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_det_verb_into_adj_offset0_m2](paths_C2_det_verb_into_adj_offset0_m2.png)

![paths_C2_det_verb_into_adj_offset0_m2_edges](paths_C2_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.25 ± 0.07 in the original, -8.99 ± 0.09 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.90 ± 0.20 | carries | – |
| MLP2@8 | 0 | initial | 0.36 ± 0.10 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.09 ± 0.22 | 0.91 ± 0.19 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.01 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | -0.02 ± 0.09 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.35 ± 0.38 | partial | – |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | -0.03 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.02 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | -0.03 ± 0.01 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | -0.38 | +0.02 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | -0.15 | +0.39 | +0.55 | +0.55 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -1.96 | +0.51 | +2.47 | +0.01 | +0.01 | -0.04 | +2.49 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | -5.20 | -0.83 | +4.37 | +0.02 | +0.05 | -0.02 | +4.29 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | -3.30 | -10.81 | -7.52 | +0.01 | -0.12 | +0.05 | -6.57 | -1.38 | -1.73 | +2.52 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -6.68 | -1.06 | +5.62 | -0.07 | -0.03 | +0.07 | -0.14 | +3.52 | -0.17 | +1.85 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | +4.64 | +7.34 | +2.70 | -0.01 | -0.01 | -0.06 | +0.00 | +0.51 | +0.13 | +0.25 | -0.00 | -0.02 | +1.44 |
| K of L3H1@4 (query 8) | 0.00 ± 0.00 | +5.20 | +4.76 | -0.43 | +0.03 | -0.01 | +0.04 | +1.62 | -0.38 | -0.03 | -1.71 | +0.00 | +0.24 | +0.11 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@8**: node patch 0.90 ± 0.20.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.34 ± 0.37 | partial | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@8**: node patch 0.36 ± 0.10.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.06 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | -0.03 ± 0.01 | none | – |
| L2H0 | -0.04 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.04 ± 0.01 | none | – |
| L2H0 | -0.05 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.54 ± 0.04 | carries | – |
| L3H0 | 0.02 ± 0.00 | none | – |
| L3H1 | -0.03 ± 0.01 | none | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@8: 0.90 ± 0.20
  - edge from L0H0: 0.34 ± 0.37; it becomes 19 receivers (8 new, 11 already in the exploration), 19 below 0.2
- MLP2@8: 0.36 ± 0.10
- MLP3@8: 0.99 ± 0.00
  - edge from MLP2: 0.54 ± 0.04; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.36 ± 0.10 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.89 ± 2.82 in the original, -16.01 ± 2.74 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 11 (`<sep>`), 12 (head-final word), 13 (head-final word), 14 (head-final word), 15 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H0@8 (query 15) | 0 | initial | 0.38 ± 0.12 | partial | 0.86 / 0.14 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.38 ± 0.12 | 0.02 ± 0.01 | 0.42 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.42 ± 0.14 |
| 2 | the swapped word (position 4) | 0.05 ± 0.05 | 0.11 ± 0.07 | 0.30 ± 0.15 | 0.17 ± 0.13 | 0.11 ± 0.09 | 0.49 ± 0.19 | 0.59 ± 0.16 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.42 ± 0.14 | partial | 0.70 / 0.30 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.63 ± 0.16 | carries | 0.02 / 0.39 / 0.59 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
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
| L2H0: Q, and K and V at every source position | 21 | 0.58 ± 0.05 | carries | 0.03 / 0.97 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.47 ± 0.05 | partial | 0.69 / 0.31 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 15) | 0.00 ± 0.00 | -0.01 | -0.01 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 15) | 0.00 ± 0.00 | -0.12 | -0.12 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 15) | 0.00 ± 0.00 | -0.13 | -0.06 | +0.07 | -0.00 | +0.01 | +0.00 | +0.06 | – | – | – | – | – | – |
| K of L1H1@8 (query 15) | 0.00 ± 0.00 | +0.43 | -0.21 | -0.64 | +0.00 | +0.02 | -0.00 | -0.65 | – | – | – | – | – | – |
| K of L2H0@8 (query 15) | 0.38 ± 0.12 | +11.83 | +26.57 | +14.74 | -0.00 | +0.02 | +0.02 | +3.48 | -0.51 | +7.07 | +6.51 | – | – | – |
| K of L2H1@8 (query 15) | 0.02 ± 0.01 | +11.11 | +15.56 | +4.45 | +0.00 | -0.05 | +0.01 | -1.97 | +0.49 | +3.07 | +3.86 | – | – | – |
| K of L3H0@8 (query 15) | 0.00 ± 0.00 | -3.27 | -1.39 | +1.88 | -0.00 | -0.01 | -0.01 | -0.97 | +0.22 | +0.02 | -0.01 | +0.30 | +1.07 | +1.22 |
| K of L3H1@8 (query 15) | 0.00 ± 0.00 | +1.60 | +1.70 | +0.11 | -0.00 | -0.01 | -0.01 | +0.87 | +0.62 | +0.26 | +0.52 | +0.08 | +0.30 | -2.32 |
| K of L0H0@4 (query 15) | 0.00 ± 0.00 | +0.02 | -0.40 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 15) | 0.00 ± 0.00 | -0.14 | -0.07 | +0.08 | +0.08 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 15) | 0.00 ± 0.00 | +0.17 | -1.32 | -1.50 | -0.01 | +0.01 | +0.01 | -1.50 | – | – | – | – | – | – |
| K of L1H1@4 (query 15) | 0.00 ± 0.00 | -0.80 | -2.00 | -1.20 | -0.02 | +0.02 | +0.01 | -1.21 | – | – | – | – | – | – |
| K of L2H0@4 (query 15) | 0.05 ± 0.05 | +25.36 | +18.49 | -6.88 | +0.19 | +0.03 | +0.05 | -5.08 | -2.20 | -0.66 | -0.48 | – | – | – |
| K of L2H1@4 (query 15) | 0.11 ± 0.07 | +18.37 | +11.71 | -6.67 | +0.10 | -0.10 | +0.01 | -3.14 | -3.83 | -0.15 | -0.82 | – | – | – |
| K of L3H0@4 (query 15) | 0.00 ± 0.00 | -2.39 | -2.02 | +0.37 | -0.01 | -0.01 | +0.01 | -1.21 | -0.11 | +0.03 | -0.54 | +0.00 | -0.05 | +2.02 |
| K of L3H1@4 (query 15) | 0.00 ± 0.00 | +3.89 | +2.82 | -1.07 | +0.01 | -0.01 | -0.02 | +0.99 | -0.15 | -0.06 | +0.39 | -0.00 | -0.16 | -2.09 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@8 (query 15)**: node patch 0.38 ± 0.12; attention score +11.83 in the original, +26.57 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +3.48 ± 0.45 | +24% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.51 ± 0.24 | -3% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +7.07 ± 1.03 | +48% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.51 ± 0.66 | +44% |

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
| L2H0 | 0.40 ± 0.04 | partial | 0.98 / 0.02 / 0.00 |
| L2H1 | 0.31 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.11 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@8 (query 15): 0.38 ± 0.12
- MLP3@15: 0.98 ± 0.00
  - edge from L2H0: 0.40 ± 0.04; it becomes 29 receivers (8 new, 21 already in the exploration), 28 below 0.2
    - K of L2H0@8 (query 15): 0.38 ± 0.12 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.31 ± 0.05; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.5e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2_det_adj_into_verb_offset0_m2](paths_C2_det_adj_into_verb_offset0_m2.png)

![paths_C2_det_adj_into_verb_offset0_m2_edges](paths_C2_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.99 ± 0.09 in the original, +8.25 ± 0.07 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 0.99 ± 0.01 | carries | – |
| MLP3@8 | 0 | initial | 0.98 ± 0.00 | carries | – |
| V of L0H0@4 (query 8) | 0 | initial | 0.97 ± 0.01 | carries | – |
| MLP2@8 | 0 | initial | 0.59 ± 0.21 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.04 ± 0.12 | 0.00 ± 0.00 | 0.21 ± 0.29 | 0.97 ± 0.01 | 0.01 ± 0.05 | 0.99 ± 0.01 | 0.99 ± 0.01 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | -0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.01 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.09 ± 0.03 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.96 ± 0.01 | carries | – |
| L0H1: Q, and K and V at every source position | 11 | 0.01 ± 0.04 | none | – |
| L1H0: Q, and K and V at every source position | 11 | -0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | -0.02 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 11 | -0.02 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.08 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.04 ± 0.12 | +0.02 | -0.38 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | +0.39 | -0.15 | -0.55 | -0.55 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -0.18 | -2.17 | -1.99 | -0.02 | -0.02 | +0.05 | -2.00 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | -1.76 | -5.59 | -3.83 | -0.04 | -0.03 | +0.01 | -3.80 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | -9.95 | -16.91 | -6.96 | +0.03 | -0.29 | -0.09 | -2.81 | -2.01 | +0.56 | -2.50 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -0.81 | -10.45 | -9.64 | +0.04 | -0.01 | +0.01 | -3.11 | -2.51 | +0.13 | -5.20 | – | – | – |
| K of L3H0@4 (query 8) | -0.01 ± 0.01 | +13.18 | -1.74 | -14.91 | +0.02 | -0.10 | +0.04 | -3.24 | -2.19 | +0.24 | -2.10 | +0.00 | +0.13 | -10.57 |
| K of L3H1@4 (query 8) | 0.01 ± 0.01 | +4.23 | -3.10 | -7.33 | -0.04 | -0.03 | -0.01 | -1.57 | +0.75 | -0.09 | -0.22 | -0.00 | +0.06 | -7.10 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@4 (query 8)**: node patch 0.97 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.97 ± 0.01 | carries | – |

**MLP0@8**: node patch 0.99 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.96 ± 0.02 | carries | – |
| L0H1 | 0.01 ± 0.04 | none | – |

**MLP2@8**: node patch 0.59 ± 0.21.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.06 ± 0.01 | none | – |
| L2H0 | 0.00 ± 0.02 | none | – |
| L2H1 | -0.03 ± 0.01 | none | – |

**MLP3@8**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.02 ± 0.00 | none | – |
| L2H0 | 0.08 ± 0.01 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.79 ± 0.07 | carries | – |
| L3H0 | 0.07 ± 0.01 | none | – |
| L3H1 | -0.01 ± 0.01 | none | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@4 (query 8): 0.97 ± 0.01
  - edge from emb: 0.97 ± 0.01; a path ends here
- MLP0@8: 0.99 ± 0.01
  - edge from L0H0: 0.96 ± 0.02; it becomes 19 receivers (8 new, 11 already in the exploration), 18 below 0.2
    - V of L0H0@4 (query 8): 0.97 ± 0.01 (already in the exploration: an initial receiver)
- MLP2@8: 0.59 ± 0.21
- MLP3@8: 0.98 ± 0.00
  - edge from MLP2: 0.79 ± 0.07; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.59 ± 0.21 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.6e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.6e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C2_det_adj_into_verb_offset0_m1](paths_C2_det_adj_into_verb_offset0_m1.png)

![paths_C2_det_adj_into_verb_offset0_m1_edges](paths_C2_det_adj_into_verb_offset0_m1_edges.png)

### C3, bare, verb_into_adj (verb sentence copied into adjective sentence)

- Kept: 42 of 64 pairs translated.
- Pair 0, original (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- Swapped word at position 6, shared verb at position 8, `<sep>` at position 10 of the original (10 of the counterfactual), M2 reading position 12 of the original (11 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 12 → 11.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 9 (`waits`), 11 (`zany`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 12 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 11)

Unpatched value of the measurement before it is normalized: -16.39 ± 3.24 in the original, +16.22 ± 3.15 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 10 (`<sep>`), 12 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.12 ± 0.08 | 0.03 ± 0.03 | 0.35 ± 0.17 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.34 ± 0.18 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.01 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.29 ± 0.17 | partial | 0.48 / 0.02 / 0.50 |
| All layers: K and V of all heads at the swapped word | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.53 ± 0.05 | carries | 0.24 / 0.76 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.43 ± 0.05 | partial | 0.86 / 0.14 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 12) | 0.00 ± 0.00 | -0.01 | -0.01 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 12) | 0.00 ± 0.00 | -0.09 | -0.09 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 12) | 0.00 ± 0.00 | -0.07 | -0.17 | -0.10 | -0.00 | -0.01 | -0.00 | -0.09 | – | – | – | – | – | – |
| K of L1H1@8 (query 12) | 0.00 ± 0.00 | -0.33 | +0.01 | +0.34 | -0.00 | -0.02 | +0.00 | +0.36 | – | – | – | – | – | – |
| K of L2H0@8 (query 12) | 0.12 ± 0.08 | +44.38 | +10.63 | -33.75 | -0.00 | -0.09 | -0.01 | -4.16 | -0.75 | -15.11 | -8.91 | – | – | – |
| K of L2H1@8 (query 12) | 0.03 ± 0.03 | +31.90 | +14.46 | -17.44 | -0.00 | +0.03 | +0.00 | +0.97 | -2.09 | -3.82 | -9.74 | – | – | – |
| K of L3H0@8 (query 12) | 0.00 ± 0.00 | -0.08 | -4.76 | -4.68 | +0.00 | -0.00 | +0.00 | -0.38 | -0.13 | -0.23 | -0.86 | +0.32 | +0.20 | -3.03 |
| K of L3H1@8 (query 12) | 0.00 ± 0.00 | +2.31 | +1.35 | -0.96 | +0.00 | -0.01 | +0.00 | -1.25 | -0.11 | -0.75 | -1.04 | +0.21 | -0.16 | +3.06 |
| K of L0H0@6 (query 12) | 0.00 ± 0.00 | -0.41 | +0.01 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 12) | 0.00 ± 0.00 | -0.10 | -0.11 | -0.01 | -0.01 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 12) | 0.00 ± 0.00 | -0.75 | -0.06 | +0.69 | +0.01 | -0.01 | -0.00 | +0.70 | – | – | – | – | – | – |
| K of L1H1@6 (query 12) | 0.00 ± 0.00 | -1.45 | -0.65 | +0.80 | +0.01 | -0.02 | -0.00 | +0.81 | – | – | – | – | – | – |
| K of L2H0@6 (query 12) | 0.00 ± 0.00 | +28.08 | +39.18 | +11.10 | -0.05 | -0.11 | +0.05 | +12.26 | -4.62 | +1.33 | +1.76 | – | – | – |
| K of L2H1@6 (query 12) | 0.00 ± 0.00 | +14.18 | +27.94 | +13.75 | +0.02 | +0.04 | +0.09 | +14.70 | -2.79 | +0.58 | +0.84 | – | – | – |
| K of L3H0@6 (query 12) | 0.00 ± 0.00 | +1.25 | -3.04 | -4.29 | -0.00 | -0.01 | -0.02 | -0.81 | -0.46 | -0.11 | +0.07 | -0.00 | -0.05 | -2.24 |
| K of L3H1@6 (query 12) | 0.00 ± 0.00 | +4.58 | +5.78 | +1.20 | -0.01 | -0.01 | +0.00 | -0.49 | -0.31 | +0.01 | +0.33 | -0.00 | -0.05 | +1.76 |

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
| L2H0 | 0.39 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.31 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.14 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 24 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@12: 0.98 ± 0.00
  - edge from L2H0: 0.39 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2
  - edge from L2H1: 0.31 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 3.7e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_bare_verb_into_adj_offset0_m2](paths_C3_bare_verb_into_adj_offset0_m2.png)

![paths_C3_bare_verb_into_adj_offset0_m2_edges](paths_C3_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.37 ± 0.05 in the original, -8.75 ± 0.16 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.78 ± 0.29 | carries | – |
| MLP2@8 | 0 | initial | 0.22 ± 0.08 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.79 ± 0.28 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.01 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.10 ± 0.21 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.03 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.02 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.05 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | -0.40 | +0.01 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | -0.14 | +0.43 | +0.56 | +0.56 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | -0.15 | +1.96 | +2.11 | +0.02 | +0.01 | -0.03 | +2.12 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | -4.04 | -0.37 | +3.67 | +0.03 | +0.03 | -0.02 | +3.62 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -3.02 | -14.92 | -11.90 | +0.01 | -0.25 | -0.02 | -6.03 | -4.61 | -0.82 | +0.38 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | +7.92 | +9.68 | +1.76 | -0.04 | -0.06 | +0.05 | +1.43 | +1.62 | +0.52 | -2.08 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | +5.09 | -0.89 | -5.99 | -0.01 | -0.04 | -0.04 | -0.94 | -0.10 | +0.05 | -1.16 | +0.00 | -0.07 | -2.64 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | +6.73 | +4.93 | -1.80 | +0.02 | -0.01 | +0.02 | +0.70 | -0.17 | +0.08 | -0.97 | +0.00 | -0.06 | -1.04 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@8**: node patch 0.78 ± 0.29.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.09 ± 0.20 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@8**: node patch 0.22 ± 0.08.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.05 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | -0.03 ± 0.01 | none | – |
| L2H0 | -0.04 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.08 ± 0.01 | none | – |
| L2H0 | -0.04 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.44 ± 0.06 | partial | – |
| L3H0 | 0.01 ± 0.00 | none | – |
| L3H1 | -0.05 ± 0.01 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@8: 0.78 ± 0.29
- MLP2@8: 0.22 ± 0.08
- MLP3@8: 0.99 ± 0.00
  - edge from MLP2: 0.44 ± 0.06; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.22 ± 0.08 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C3_bare_verb_into_adj_offset0_m1](paths_C3_bare_verb_into_adj_offset0_m1.png)

![paths_C3_bare_verb_into_adj_offset0_m1_edges](paths_C3_bare_verb_into_adj_offset0_m1_edges.png)

### C3, bare, adj_into_verb (adjective sentence copied into verb sentence)

- Kept: 42 of 64 pairs translated.
- Pair 0, original (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- Swapped word at position 6, shared verb at position 8, `<sep>` at position 10 of the original (10 of the counterfactual), M2 reading position 11 of the original (12 of the counterfactual).
- Aligned positions with another index in the counterfactual (original → counterfactual): 11 → 12.
- Positions of the original up to its M2 reading position without an aligned position (no receiver there): 9 (`jaguar`).

#### P-M2: normalized M2, `logit(swapped verb) - logit(shared verb)`, read at the M2 reading position, position 11 of the original (after the noun `tiger` in pair 0; the counterfactual's own is position 12)

Unpatched value of the measurement before it is normalized: +16.22 ± 3.15 in the original, -16.39 ± 3.24 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 10 (`<sep>`), 11 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@11 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H0@8 (query 11) | 0 | initial | 0.58 ± 0.07 | carries | 0.14 / 0.83 / 0.02 |
| K of L2H1@8 (query 11) | 0 | initial | 0.52 ± 0.07 | carries | 0.40 / 0.60 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.58 ± 0.07 | 0.52 ± 0.07 | 1.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.01 |
| 2 | the swapped word (position 6) | 0.07 ± 0.06 | 0.14 ± 0.11 | 0.36 ± 0.18 | 0.19 ± 0.14 | 0.17 ± 0.10 | 0.51 ± 0.19 | 0.64 ± 0.17 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 1.01 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.57 ± 0.16 | carries | 0.05 / 0.12 / 0.83 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.61 ± 0.06 | carries | 0.05 / 0.95 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.49 ± 0.05 | partial | 0.55 / 0.45 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | -0.03 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 11) | 0.00 ± 0.00 | -0.01 | -0.01 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 11) | 0.00 ± 0.00 | -0.12 | -0.12 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 11) | 0.00 ± 0.00 | -0.16 | -0.06 | +0.10 | -0.00 | +0.01 | +0.00 | +0.09 | – | – | – | – | – | – |
| K of L1H1@8 (query 11) | 0.00 ± 0.00 | +0.05 | -0.33 | -0.37 | -0.00 | +0.02 | -0.00 | -0.39 | – | – | – | – | – | – |
| K of L2H0@8 (query 11) | 0.58 ± 0.07 | +10.79 | +44.07 | +33.28 | +0.00 | +0.10 | +0.01 | +5.84 | +1.19 | +17.60 | +12.28 | – | – | – |
| K of L2H1@8 (query 11) | 0.52 ± 0.07 | +14.61 | +32.13 | +17.52 | +0.00 | -0.01 | -0.01 | +0.55 | +2.40 | +5.08 | +11.96 | – | – | – |
| K of L3H0@8 (query 11) | 0.00 ± 0.00 | -4.73 | -0.12 | +4.61 | -0.00 | +0.00 | -0.01 | +0.37 | +0.26 | +0.45 | +0.99 | -0.13 | -0.36 | +3.33 |
| K of L3H1@8 (query 11) | 0.00 ± 0.00 | +0.90 | +2.64 | +1.73 | -0.00 | +0.01 | -0.00 | +1.58 | +0.16 | +1.09 | +1.83 | +0.09 | +0.11 | -2.23 |
| K of L0H0@6 (query 11) | 0.00 ± 0.00 | +0.01 | -0.39 | -0.40 | -0.40 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 11) | 0.00 ± 0.00 | -0.15 | -0.08 | +0.08 | +0.08 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 11) | 0.00 ± 0.00 | -0.05 | -0.73 | -0.68 | -0.00 | +0.01 | +0.00 | -0.69 | – | – | – | – | – | – |
| K of L1H1@6 (query 11) | 0.00 ± 0.00 | -0.65 | -1.49 | -0.83 | -0.01 | +0.02 | +0.00 | -0.84 | – | – | – | – | – | – |
| K of L2H0@6 (query 11) | 0.07 ± 0.06 | +38.95 | +28.59 | -10.36 | +0.12 | +0.13 | -0.05 | -11.80 | +3.70 | -1.40 | -1.83 | – | – | – |
| K of L2H1@6 (query 11) | 0.14 ± 0.11 | +28.19 | +15.25 | -12.94 | +0.03 | -0.02 | -0.10 | -14.14 | +2.10 | -0.55 | -0.80 | – | – | – |
| K of L3H0@6 (query 11) | 0.00 ± 0.00 | -3.10 | +0.79 | +3.89 | +0.00 | +0.01 | +0.02 | +1.23 | +0.66 | +0.11 | -0.10 | +0.00 | +0.08 | +2.56 |
| K of L3H1@6 (query 11) | 0.00 ± 0.00 | +5.45 | +4.40 | -1.05 | +0.01 | +0.02 | -0.00 | +0.57 | +0.17 | +0.00 | -0.33 | -0.00 | -0.32 | -1.31 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@8 (query 11)**: node patch 0.58 ± 0.07; attention score +10.79 in the original, +44.07 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.10 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.84 ± 0.45 | +18% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.19 ± 0.23 | +4% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +17.60 ± 1.48 | +53% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +12.28 ± 1.07 | +37% |

**K of L2H1@8 (query 11)**: node patch 0.52 ± 0.07; attention score +14.61 in the original, +32.13 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.55 ± 0.28 | +3% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.40 ± 0.25 | +14% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.08 ± 0.57 | +29% |
| MLP1 | 0.06 ± 0.06 | none | 1.00 / 0.00 / 0.00 | +11.96 ± 0.87 | +68% |

**MLP3@11**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.44 ± 0.05 | partial | 0.86 / 0.14 / 0.00 |
| L2H1 | 0.35 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.15 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | -0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 24 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@8 (query 11): 0.58 ± 0.07
- K of L2H1@8 (query 11): 0.52 ± 0.07
- MLP3@11: 0.98 ± 0.00
  - edge from L2H0: 0.44 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 22 below 0.2
    - K of L2H0@8 (query 11): 0.58 ± 0.07 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.35 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 22 below 0.2
    - K of L2H1@8 (query 11): 0.52 ± 0.07 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): V of L2H0@6 (query 11) 0.193 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.6e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.7e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_bare_adj_into_verb_offset0_m2](paths_C3_bare_adj_into_verb_offset0_m2.png)

![paths_C3_bare_adj_into_verb_offset0_m2_edges](paths_C3_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.75 ± 0.16 in the original, +8.37 ± 0.05 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP3@8 | 0 | initial | 0.98 ± 0.00 | carries | – |
| V of L0H0@6 (query 8) | 0 | initial | 0.98 ± 0.01 | carries | – |
| MLP2@8 | 0 | initial | 0.86 ± 0.05 | carries | – |
| MLP1@8 | 0 | initial | 0.33 ± 0.18 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.05 | 0.00 ± 0.01 | 0.10 ± 0.14 | 0.98 ± 0.01 | -0.01 ± 0.04 | 0.99 ± 0.00 | 0.98 ± 0.00 |
| 1 | the swapped word (position 6) | -0.01 ± 0.03 | 0.00 ± 0.00 | -0.01 ± 0.03 | 0.00 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.09 | -0.01 ± 0.04 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.98 ± 0.01 | carries | – |
| L0H1: Q, and K and V at every source position | 7 | -0.01 ± 0.04 | none | – |
| L1H0: Q, and K and V at every source position | 7 | -0.02 ± 0.02 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.37 ± 0.18 | partial | – |
| L2H0: Q, and K and V at every source position | 7 | -0.02 ± 0.03 | none | – |
| L2H1: Q, and K and V at every source position | 7 | -0.02 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.13 ± 0.04 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.04 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.05 | +0.01 | -0.40 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.01 | +0.43 | -0.14 | -0.56 | -0.56 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | -0.01 ± 0.03 | +1.43 | -0.69 | -2.11 | -0.02 | -0.01 | +0.03 | -2.12 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | -2.25 | -5.35 | -3.09 | -0.03 | -0.02 | +0.01 | -3.07 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -19.65 | -21.00 | -1.35 | -0.01 | -0.22 | -0.03 | +0.52 | -1.54 | +0.53 | -0.22 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | -4.38 | -4.46 | -0.08 | +0.04 | -0.01 | +0.03 | +0.52 | -2.17 | +0.01 | +1.22 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | +8.54 | -2.35 | -10.90 | +0.01 | -0.06 | +0.04 | -1.07 | -1.46 | +0.07 | -0.43 | -0.00 | -0.22 | -9.39 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | +1.85 | -5.15 | -7.00 | -0.05 | -0.01 | -0.00 | -1.48 | +0.74 | +0.01 | -1.15 | -0.00 | -0.18 | -5.85 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@6 (query 8)**: node patch 0.98 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.98 ± 0.01 | carries | – |

**MLP0@8**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.98 ± 0.01 | carries | – |
| L0H1 | -0.01 ± 0.04 | none | – |

**MLP1@8**: node patch 0.33 ± 0.18.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.12 ± 0.10 | none | – |
| L1H0 | -0.01 ± 0.01 | none | – |
| L1H1 | 0.08 ± 0.06 | none | – |

**MLP2@8**: node patch 0.86 ± 0.05.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.00 ± 0.02 | none | – |
| L1H0 | -0.01 ± 0.01 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.05 ± 0.02 | none | – |
| L2H0 | -0.01 ± 0.03 | none | – |
| L2H1 | -0.01 ± 0.00 | none | – |

**MLP3@8**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.06 ± 0.02 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.17 ± 0.05 | none | – |
| L2H0 | 0.10 ± 0.02 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.94 ± 0.06 | carries | – |
| L3H0 | 0.12 ± 0.04 | none | – |
| L3H1 | -0.04 ± 0.01 | none | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@6 (query 8): 0.98 ± 0.01
  - edge from emb: 0.98 ± 0.01; a path ends here
- MLP0@8: 0.98 ± 0.00
  - edge from L0H0: 0.98 ± 0.01; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - V of L0H0@6 (query 8): 0.98 ± 0.01 (already in the exploration: an initial receiver)
- MLP1@8: 0.33 ± 0.18
- MLP2@8: 0.86 ± 0.05
- MLP3@8: 0.98 ± 0.00
  - edge from MLP2: 0.94 ± 0.06; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.86 ± 0.05 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.7e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.91 ± 2.73 in the original, +15.87 ± 2.73 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 12 (`<sep>`), 13 (head-final word), 14 (head-final word), 16 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.13 ± 0.08 | 0.00 ± 0.01 | 0.17 ± 0.12 | 0.01 ± 0.02 | 0.00 ± 0.01 | 0.01 ± 0.02 | 0.15 ± 0.12 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| 3 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.13 ± 0.11 | none | 0.97 / 0.02 / 0.02 |
| All layers: K and V of all heads at the swapped word | 16 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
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
| L2H0: Q, and K and V at every source position | 15 | 0.55 ± 0.04 | carries | 0.09 / 0.91 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.45 ± 0.04 | partial | 0.89 / 0.11 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 16) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 16) | 0.00 ± 0.00 | -0.11 | -0.11 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 16) | 0.00 ± 0.00 | -0.44 | -0.40 | +0.05 | -0.00 | -0.01 | -0.00 | +0.06 | – | – | – | – | – | – |
| K of L1H1@10 (query 16) | 0.00 ± 0.00 | -0.25 | +0.30 | +0.54 | -0.00 | -0.01 | +0.00 | +0.56 | – | – | – | – | – | – |
| K of L2H0@10 (query 16) | 0.13 ± 0.08 | +45.29 | +13.86 | -31.43 | -0.00 | -0.07 | -0.01 | -4.20 | -1.19 | -12.34 | -9.19 | – | – | – |
| K of L2H1@10 (query 16) | 0.00 ± 0.01 | +31.88 | +15.31 | -16.57 | -0.00 | +0.01 | +0.00 | +1.17 | -2.22 | -3.06 | -9.97 | – | – | – |
| K of L3H0@10 (query 16) | 0.00 ± 0.00 | -0.91 | -4.70 | -3.78 | -0.00 | +0.00 | +0.00 | -0.16 | -0.10 | -0.05 | -0.68 | +0.20 | -0.06 | -2.62 |
| K of L3H1@10 (query 16) | 0.00 ± 0.00 | +2.46 | +1.31 | -1.16 | +0.00 | -0.00 | +0.00 | -1.29 | -0.12 | -0.38 | -1.10 | +0.14 | -0.27 | +2.69 |
| K of L0H0@8 (query 16) | 0.00 ± 0.00 | -0.40 | -0.00 | +0.40 | +0.40 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 16) | 0.00 ± 0.00 | -0.07 | -0.11 | -0.05 | -0.05 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 16) | 0.00 ± 0.00 | -0.90 | -0.08 | +0.82 | +0.01 | -0.01 | -0.00 | +0.83 | – | – | – | – | – | – |
| K of L1H1@8 (query 16) | 0.00 ± 0.00 | -1.49 | -0.58 | +0.91 | +0.01 | -0.01 | -0.00 | +0.92 | – | – | – | – | – | – |
| K of L2H0@8 (query 16) | 0.00 ± 0.00 | +25.23 | +40.63 | +15.40 | -0.02 | -0.10 | +0.02 | +15.20 | -3.92 | +1.12 | +2.50 | – | – | – |
| K of L2H1@8 (query 16) | 0.00 ± 0.00 | +10.79 | +27.74 | +16.94 | +0.05 | +0.02 | +0.05 | +16.44 | -2.48 | +0.53 | +1.95 | – | – | – |
| K of L3H0@8 (query 16) | 0.00 ± 0.00 | +0.19 | -3.64 | -3.83 | -0.01 | -0.00 | -0.01 | -0.74 | -0.30 | -0.08 | +0.14 | -0.00 | +0.03 | -2.41 |
| K of L3H1@8 (query 16) | 0.00 ± 0.00 | +4.25 | +5.40 | +1.15 | -0.01 | -0.00 | +0.01 | -0.48 | -0.17 | -0.01 | +0.23 | -0.00 | +0.04 | +1.44 |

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
| L2H0 | 0.37 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.29 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.14 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 32 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@16: 0.98 ± 0.00
  - edge from L2H0: 0.37 ± 0.04; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2
  - edge from L2H1: 0.29 ± 0.04; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.7e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_det_verb_into_adj_offset0_m2](paths_C3_det_verb_into_adj_offset0_m2.png)

![paths_C3_det_verb_into_adj_offset0_m2_edges](paths_C3_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: +8.39 ± 0.05 in the original, -9.05 ± 0.09 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@10 | 0 | initial | 0.87 ± 0.24 | carries | – |
| MLP2@10 | 0 | initial | 0.21 ± 0.06 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.88 ± 0.23 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.04 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.09 ± 0.19 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.04 ± 0.00 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | -0.42 | +0.01 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | -0.19 | +0.45 | +0.64 | +0.64 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.00 ± 0.00 | -0.60 | +1.82 | +2.41 | +0.02 | +0.01 | -0.02 | +2.42 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | -4.45 | -0.45 | +4.00 | +0.02 | +0.03 | -0.01 | +3.94 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -5.65 | -16.65 | -11.00 | +0.01 | -0.18 | -0.04 | -5.30 | -4.52 | -0.85 | +0.52 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | +6.07 | +6.58 | +0.51 | -0.03 | -0.05 | +0.05 | +0.21 | +1.55 | +0.37 | -1.85 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | +2.69 | -0.70 | -3.38 | -0.01 | -0.02 | -0.04 | +0.24 | +0.17 | +0.04 | -0.99 | +0.00 | -0.10 | -2.24 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | +6.02 | +4.66 | -1.36 | +0.03 | -0.01 | +0.01 | +1.35 | -0.27 | +0.06 | -0.82 | +0.01 | -0.07 | -1.43 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@10**: node patch 0.87 ± 0.24.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.08 ± 0.18 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@10**: node patch 0.21 ± 0.06.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.05 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | -0.02 ± 0.01 | none | – |
| L2H0 | -0.04 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.03 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.07 ± 0.01 | none | – |
| L2H0 | -0.04 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.40 ± 0.05 | partial | – |
| L3H0 | 0.02 ± 0.00 | none | – |
| L3H1 | -0.04 ± 0.00 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@10: 0.87 ± 0.24
- MLP2@10: 0.21 ± 0.06
- MLP3@10: 0.99 ± 0.00
  - edge from MLP2: 0.40 ± 0.05; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@10: 0.21 ± 0.06 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.2e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.87 ± 2.73 in the original, -15.91 ± 2.73 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 13 (`<sep>`), 14 (head-final word), 15 (head-final word), 16 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@8 | 1 | MLP0 → K of L2H1@8 (query 16) | 0.84 ± 0.12 | carries | 0.00 / 0.95 / 0.05 |
| K of L2H0@10 (query 16) | 0 | initial | 0.56 ± 0.07 | carries | 0.14 / 0.84 / 0.02 |
| K of L2H1@10 (query 16) | 0 | initial | 0.50 ± 0.05 | carries | 0.53 / 0.47 / 0.00 |
| K of L2H1@8 (query 16) | 0 | initial | 0.38 ± 0.13 | partial | 0.80 / 0.20 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.56 ± 0.07 | 0.50 ± 0.05 | 1.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 |
| 2 | the swapped word (position 8) | 0.09 ± 0.06 | 0.38 ± 0.13 | 0.70 ± 0.16 | 0.17 ± 0.13 | 0.13 ± 0.10 | 0.50 ± 0.19 | 0.83 ± 0.15 |
| 3 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.78 ± 0.15 | carries | 0.02 / 0.66 / 0.33 |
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
| L2H0: Q, and K and V at every source position | 15 | 0.57 ± 0.04 | carries | 0.08 / 0.92 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.46 ± 0.04 | partial | 0.84 / 0.16 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 16) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 16) | 0.00 ± 0.00 | -0.11 | -0.11 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 16) | 0.00 ± 0.00 | -0.43 | -0.49 | -0.06 | -0.00 | +0.01 | +0.00 | -0.06 | – | – | – | – | – | – |
| K of L1H1@10 (query 16) | 0.00 ± 0.00 | +0.24 | -0.27 | -0.51 | +0.00 | +0.01 | -0.00 | -0.52 | – | – | – | – | – | – |
| K of L2H0@10 (query 16) | 0.56 ± 0.07 | +14.28 | +45.56 | +31.28 | +0.00 | +0.08 | +0.01 | +6.15 | +1.76 | +14.23 | +12.69 | – | – | – |
| K of L2H1@10 (query 16) | 0.50 ± 0.05 | +15.45 | +32.39 | +16.93 | -0.00 | -0.00 | -0.00 | +0.35 | +2.59 | +4.10 | +12.12 | – | – | – |
| K of L3H0@10 (query 16) | 0.00 ± 0.00 | -4.79 | -0.76 | +4.03 | -0.00 | -0.00 | -0.01 | +0.06 | +0.20 | +0.17 | +0.76 | +0.02 | +0.10 | +2.81 |
| K of L3H1@10 (query 16) | 0.00 ± 0.00 | +0.67 | +2.28 | +1.61 | -0.00 | +0.00 | -0.00 | +1.60 | +0.16 | +0.48 | +1.70 | +0.11 | +0.39 | -2.12 |
| K of L0H0@8 (query 16) | 0.00 ± 0.00 | -0.00 | -0.40 | -0.40 | -0.40 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 16) | 0.00 ± 0.00 | -0.11 | -0.07 | +0.05 | +0.05 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 16) | 0.00 ± 0.00 | -0.10 | -0.88 | -0.77 | -0.00 | +0.01 | +0.00 | -0.77 | – | – | – | – | – | – |
| K of L1H1@8 (query 16) | 0.00 ± 0.00 | -0.56 | -1.40 | -0.84 | -0.01 | +0.02 | +0.00 | -0.84 | – | – | – | – | – | – |
| K of L2H0@8 (query 16) | 0.09 ± 0.06 | +40.66 | +25.56 | -15.10 | +0.09 | +0.12 | -0.03 | -15.46 | +3.21 | -1.15 | -2.73 | – | – | – |
| K of L2H1@8 (query 16) | 0.38 ± 0.13 | +28.11 | +12.17 | -15.94 | +0.00 | -0.00 | -0.06 | -15.81 | +1.92 | -0.52 | -2.12 | – | – | – |
| K of L3H0@8 (query 16) | 0.00 ± 0.00 | -3.88 | -0.22 | +3.66 | +0.00 | +0.00 | +0.01 | +1.09 | +0.39 | +0.07 | -0.15 | +0.00 | -0.05 | +2.80 |
| K of L3H1@8 (query 16) | 0.00 ± 0.00 | +4.82 | +4.11 | -0.72 | +0.02 | +0.01 | -0.01 | +0.51 | -0.02 | +0.02 | -0.11 | -0.00 | -0.49 | -0.84 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@10 (query 16)**: node patch 0.56 ± 0.07; attention score +14.28 in the original, +45.56 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.08 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.15 ± 0.25 | +20% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.76 ± 0.26 | +6% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +14.23 ± 1.53 | +46% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +12.69 ± 1.33 | +41% |

**K of L2H1@8 (query 16)**: node patch 0.38 ± 0.13; attention score +28.11 in the original, +12.17 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.07 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.06 ± 0.01 | +0% |
| MLP0 | 0.38 ± 0.14 | partial | 0.81 / 0.19 / 0.00 | -15.81 ± 1.01 | +99% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.92 ± 0.35 | -12% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.52 ± 0.09 | +3% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.12 ± 0.40 | +13% |

**K of L2H1@10 (query 16)**: node patch 0.50 ± 0.05; attention score +15.45 in the original, +32.39 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.35 ± 0.21 | +2% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.59 ± 0.25 | +15% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.10 ± 0.65 | +24% |
| MLP1 | 0.13 ± 0.09 | none | 1.00 / 0.00 / 0.00 | +12.12 ± 1.13 | +72% |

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
| L2H0 | 0.38 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.31 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.15 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP0@8**: node patch 0.84 ± 0.12.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.63 ± 0.22 | carries | 0.03 / 0.33 / 0.64 |
| L0H0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 33 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@10 (query 16): 0.56 ± 0.07
- K of L2H1@8 (query 16): 0.38 ± 0.13
  - edge from MLP0: 0.38 ± 0.14; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@8: 0.84 ± 0.12
      - edge from emb: 0.63 ± 0.22; a path ends here
- K of L2H1@10 (query 16): 0.50 ± 0.05
- MLP3@16: 0.98 ± 0.00
  - edge from L2H0: 0.38 ± 0.03; it becomes 31 receivers (16 new, 15 already in the exploration), 30 below 0.2
    - K of L2H0@10 (query 16): 0.56 ± 0.07 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.31 ± 0.03; it becomes 31 receivers (16 new, 15 already in the exploration), 29 below 0.2
    - K of L2H1@8 (query 16): 0.38 ± 0.13 (already in the exploration: an initial receiver)
    - K of L2H1@10 (query 16): 0.50 ± 0.05 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3_det_adj_into_verb_offset0_m2](paths_C3_det_adj_into_verb_offset0_m2.png)

![paths_C3_det_adj_into_verb_offset0_m2_edges](paths_C3_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: -9.05 ± 0.09 in the original, +8.39 ± 0.05 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| V of L0H0@8 (query 10) | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP3@10 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP2@10 | 0 | initial | 0.86 ± 0.06 | carries | – |
| MLP1@10 | 0 | initial | 0.23 ± 0.18 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.04 | 0.00 ± 0.01 | 0.08 ± 0.15 | 0.99 ± 0.00 | 0.00 ± 0.02 | 0.99 ± 0.00 | 0.99 ± 0.00 |
| 1 | the swapped word (position 8) | -0.01 ± 0.02 | 0.00 ± 0.00 | -0.01 ± 0.02 | 0.00 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.07 | -0.01 ± 0.02 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.01 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.99 ± 0.00 | carries | – |
| L0H1: Q, and K and V at every source position | 7 | -0.01 ± 0.02 | none | – |
| L1H0: Q, and K and V at every source position | 7 | -0.01 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.03 ± 0.10 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.01 ± 0.02 | none | – |
| L2H1: Q, and K and V at every source position | 7 | -0.02 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.10 ± 0.02 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.02 ± 0.00 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.04 | +0.01 | -0.42 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.01 | +0.45 | -0.19 | -0.64 | -0.64 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | -0.01 ± 0.02 | +1.36 | -0.94 | -2.31 | -0.02 | -0.01 | +0.02 | -2.30 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | -2.25 | -5.50 | -3.25 | -0.03 | -0.02 | +0.01 | -3.22 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -20.04 | -17.87 | +2.17 | +0.00 | -0.15 | -0.04 | +2.61 | -0.93 | +0.40 | +0.74 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | -5.66 | -3.77 | +1.89 | +0.04 | +0.01 | +0.01 | +2.26 | -2.65 | +0.04 | +1.96 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | +9.69 | -2.29 | -11.98 | +0.01 | -0.05 | +0.02 | -1.45 | -1.24 | +0.06 | -0.46 | -0.00 | -0.30 | -10.31 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | +3.22 | -4.19 | -7.42 | -0.05 | -0.01 | -0.00 | -1.81 | +0.63 | +0.02 | -0.78 | -0.00 | -0.19 | -6.19 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@8 (query 10)**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.99 ± 0.00 | carries | – |

**MLP0@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.99 ± 0.01 | carries | – |
| L0H1 | -0.01 ± 0.02 | none | – |

**MLP1@10**: node patch 0.23 ± 0.18.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.28 ± 0.13 | partial | – |
| L1H0 | -0.01 ± 0.01 | none | – |
| L1H1 | 0.02 ± 0.03 | none | – |

**MLP2@10**: node patch 0.86 ± 0.06.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.01 | none | – |
| L1H0 | -0.01 ± 0.01 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.05 ± 0.01 | none | – |
| L2H0 | 0.01 ± 0.02 | none | – |
| L2H1 | -0.02 ± 0.00 | none | – |

**MLP3@10**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.06 ± 0.02 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.12 ± 0.03 | none | – |
| L2H0 | 0.09 ± 0.01 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.85 ± 0.04 | carries | – |
| L3H0 | 0.09 ± 0.02 | none | – |
| L3H1 | -0.02 ± 0.00 | none | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@8 (query 10): 0.99 ± 0.00
  - edge from emb: 0.99 ± 0.00; a path ends here
- MLP0@10: 0.99 ± 0.00
  - edge from L0H0: 0.99 ± 0.01; it becomes 23 receivers (16 new, 7 already in the exploration), 22 below 0.2
    - V of L0H0@8 (query 10): 0.99 ± 0.00 (already in the exploration: an initial receiver)
- MLP1@10: 0.23 ± 0.18
  - edge from MLP0: 0.28 ± 0.13; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP0@10: 0.99 ± 0.00 (already in the exploration: an initial receiver)
- MLP2@10: 0.86 ± 0.06
- MLP3@10: 0.98 ± 0.00
  - edge from MLP2: 0.85 ± 0.04; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@10: 0.86 ± 0.06 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.3e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.87 ± 2.72 in the original, +15.66 ± 2.78 in the counterfactual. Source positions: 5 (swapped word), 6, 7 (shared verb), 10 (`<sep>`), 12 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.15 ± 0.08 | 0.05 ± 0.06 | 0.34 ± 0.15 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.33 ± 0.15 |
| 2 | the swapped word (position 5) | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.05 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.23 ± 0.11 |
| 3 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.01 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.32 ± 0.15 | partial | 0.25 / 0.02 / 0.73 |
| All layers: K and V of all heads at the swapped word | 16 | 0.41 ± 0.15 | partial | 0.67 / 0.33 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.49 ± 0.05 | partial | 0.58 / 0.42 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.41 ± 0.05 | partial | 0.97 / 0.03 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 5), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 12) | 0.00 ± 0.00 | +0.01 | +0.01 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 12) | 0.00 ± 0.00 | -0.09 | -0.09 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 12) | 0.00 ± 0.00 | +0.42 | -0.18 | -0.59 | +0.00 | -0.01 | +0.00 | -0.58 | – | – | – | – | – | – |
| K of L1H1@7 (query 12) | 0.00 ± 0.00 | -0.43 | -0.37 | +0.06 | +0.00 | -0.01 | +0.00 | +0.08 | – | – | – | – | – | – |
| K of L2H0@7 (query 12) | 0.15 ± 0.08 | +42.47 | +23.80 | -18.66 | -0.00 | -0.10 | -0.01 | -5.91 | -1.66 | -5.51 | -5.24 | – | – | – |
| K of L2H1@7 (query 12) | 0.05 ± 0.06 | +32.94 | +21.46 | -11.48 | -0.00 | +0.03 | +0.01 | +0.31 | -1.50 | -1.20 | -8.18 | – | – | – |
| K of L3H0@7 (query 12) | 0.00 ± 0.00 | -1.72 | -0.56 | +1.16 | +0.00 | -0.00 | +0.00 | -0.60 | -0.25 | +0.05 | -0.77 | +0.54 | +0.25 | +1.94 |
| K of L3H1@7 (query 12) | 0.00 ± 0.00 | +5.34 | +1.73 | -3.61 | -0.00 | -0.01 | +0.00 | -1.38 | -0.10 | -0.20 | -0.09 | +0.17 | -0.25 | -1.60 |
| K of L0H0@5 (query 12) | 0.00 ± 0.00 | -0.41 | +0.01 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 12) | 0.00 ± 0.00 | -0.08 | -0.08 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 12) | 0.00 ± 0.00 | -0.29 | +0.36 | +0.66 | +0.01 | -0.01 | -0.00 | +0.66 | – | – | – | – | – | – |
| K of L1H1@5 (query 12) | 0.00 ± 0.00 | -1.13 | -0.84 | +0.29 | +0.01 | -0.02 | -0.00 | +0.30 | – | – | – | – | – | – |
| K of L2H0@5 (query 12) | 0.01 ± 0.02 | +29.30 | +41.29 | +11.99 | -0.02 | -0.13 | +0.06 | +12.06 | -7.15 | +2.28 | +3.63 | – | – | – |
| K of L2H1@5 (query 12) | 0.01 ± 0.02 | +17.54 | +32.50 | +14.96 | +0.04 | +0.04 | +0.11 | +12.23 | -2.46 | +1.38 | +2.59 | – | – | – |
| K of L3H0@5 (query 12) | 0.00 ± 0.00 | +1.20 | -2.57 | -3.77 | -0.01 | -0.00 | -0.03 | -0.72 | -0.47 | +0.04 | +0.26 | +0.00 | +0.03 | -2.63 |
| K of L3H1@5 (query 12) | 0.00 ± 0.01 | +5.60 | +7.63 | +2.03 | -0.01 | -0.01 | +0.01 | +0.42 | -0.40 | +0.07 | +0.40 | +0.00 | -0.03 | +1.24 |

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
| L2H0 | 0.33 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.27 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.13 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 20 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@12: 0.98 ± 0.00
  - edge from L2H0: 0.33 ± 0.05; it becomes 21 receivers (10 new, 11 already in the exploration), 21 below 0.2
  - edge from L2H1: 0.27 ± 0.04; it becomes 21 receivers (10 new, 11 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.6e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.66 ± 2.78 in the original, -15.87 ± 2.72 in the counterfactual. Source positions: 5 (swapped word), 6, 7 (shared verb), 9 (`<sep>`), 10 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@5 | 1 | MLP0 → K of L2H1@5 (query 10) | 0.92 ± 0.08 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H1@5 (query 10) | 0 | initial | 0.52 ± 0.07 | carries | 0.38 / 0.62 / 0.00 |
| K of L2H0@7 (query 10) | 0 | initial | 0.38 ± 0.10 | partial | 0.84 / 0.14 / 0.02 |
| K of L2H1@7 (query 10) | 0 | initial | 0.30 ± 0.09 | partial | 0.95 / 0.05 / 0.00 |
| V of L2H0@5 (query 10) | 0 | initial | 0.22 ± 0.15 | partial | 0.64 / 0.00 / 0.36 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.38 ± 0.10 | 0.30 ± 0.09 | 0.76 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.77 ± 0.13 |
| 2 | the swapped word (position 5) | 0.00 ± 0.01 | 0.52 ± 0.07 | 0.56 ± 0.08 | 0.22 ± 0.15 | 0.19 ± 0.12 | 0.52 ± 0.20 | 0.86 ± 0.13 |
| 3 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 5) | 0.00 ± 0.00 | -0.01 ± 0.01 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.02 | 0.00 ± 0.02 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.77 ± 0.13 | carries | 0.02 / 0.98 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.83 ± 0.13 | carries | 0.00 / 0.98 / 0.02 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.65 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.55 ± 0.05 | carries | 0.20 / 0.80 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | -0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 5), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 10) | 0.00 ± 0.00 | +0.01 | +0.01 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 10) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 10) | 0.00 ± 0.00 | -0.25 | +0.39 | +0.63 | -0.00 | +0.01 | +0.00 | +0.63 | – | – | – | – | – | – |
| K of L1H1@7 (query 10) | 0.00 ± 0.00 | -0.37 | -0.36 | +0.02 | +0.00 | +0.02 | -0.00 | +0.01 | – | – | – | – | – | – |
| K of L2H0@7 (query 10) | 0.38 ± 0.10 | +24.08 | +43.11 | +19.02 | -0.00 | +0.12 | +0.00 | +6.54 | +2.15 | +5.80 | +4.42 | – | – | – |
| K of L2H1@7 (query 10) | 0.30 ± 0.09 | +21.48 | +33.08 | +11.60 | -0.00 | -0.01 | -0.01 | +0.84 | +1.85 | +1.28 | +8.38 | – | – | – |
| K of L3H0@7 (query 10) | 0.00 ± 0.00 | -0.73 | -1.64 | -0.90 | -0.00 | +0.01 | -0.00 | +0.47 | +0.33 | -0.11 | +1.10 | -0.80 | -0.34 | -1.57 |
| K of L3H1@7 (query 10) | 0.00 ± 0.00 | +1.55 | +4.52 | +2.96 | +0.00 | +0.01 | -0.00 | +1.25 | +0.08 | +0.24 | +0.23 | -0.25 | +0.08 | +1.41 |
| K of L0H0@5 (query 10) | 0.00 ± 0.00 | +0.02 | -0.41 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 10) | 0.00 ± 0.00 | -0.04 | -0.09 | -0.05 | -0.05 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 10) | 0.00 ± 0.00 | +0.37 | -0.23 | -0.60 | -0.00 | +0.01 | +0.00 | -0.61 | – | – | – | – | – | – |
| K of L1H1@5 (query 10) | 0.00 ± 0.00 | -0.70 | -0.93 | -0.22 | -0.01 | +0.02 | +0.00 | -0.23 | – | – | – | – | – | – |
| K of L2H0@5 (query 10) | 0.00 ± 0.01 | +42.26 | +31.22 | -11.04 | +0.07 | +0.16 | -0.05 | -11.82 | +5.20 | -2.30 | -4.17 | – | – | – |
| K of L2H1@5 (query 10) | 0.52 ± 0.07 | +32.62 | +18.76 | -13.86 | +0.01 | -0.02 | -0.10 | -12.04 | +0.98 | -1.27 | -2.93 | – | – | – |
| K of L3H0@5 (query 10) | 0.00 ± 0.00 | -3.18 | +0.62 | +3.80 | +0.01 | +0.01 | +0.03 | +0.98 | +0.68 | -0.15 | -0.40 | -0.00 | -0.06 | +3.11 |
| K of L3H1@5 (query 10) | -0.01 ± 0.01 | +7.25 | +5.70 | -1.55 | +0.02 | +0.02 | +0.00 | -0.22 | -0.06 | -0.11 | -0.66 | -0.00 | -0.17 | -0.93 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@7 (query 10)**: node patch 0.38 ± 0.10; attention score +24.08 in the original, +43.11 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.12 ± 0.01 | +1% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.54 ± 0.34 | +34% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.15 ± 0.22 | +11% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.80 ± 0.88 | +31% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.42 ± 0.46 | +23% |

**V of L2H0@5 (query 10)**: node patch 0.22 ± 0.15.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP0 | 0.20 ± 0.13 | none | 0.73 / 0.00 / 0.27 |
| L1H0 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| MLP1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

**K of L2H1@5 (query 10)**: node patch 0.52 ± 0.07; attention score +32.62 in the original, +18.76 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.06 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.10 ± 0.01 | +1% |
| MLP0 | 0.36 ± 0.12 | partial | 0.86 / 0.14 / 0.00 | -12.04 ± 0.79 | +87% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.98 ± 0.28 | -7% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -1.27 ± 0.18 | +9% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.93 ± 0.32 | +21% |

**K of L2H1@7 (query 10)**: node patch 0.30 ± 0.09; attention score +21.48 in the original, +33.08 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.84 ± 0.18 | +7% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.85 ± 0.22 | +16% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.28 ± 0.31 | +11% |
| MLP1 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 | +8.38 ± 0.41 | +72% |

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
| L2H0 | 0.47 ± 0.05 | partial | 0.64 / 0.34 / 0.02 |
| L2H1 | 0.39 ± 0.05 | partial | 0.95 / 0.05 / 0.00 |
| MLP2 | 0.19 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | -0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

**MLP0@5**: node patch 0.92 ± 0.08.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.48 ± 0.20 | partial | 0.00 / 0.02 / 0.98 |
| L0H0 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 21 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@7 (query 10): 0.38 ± 0.10
- V of L2H0@5 (query 10): 0.22 ± 0.15
- K of L2H1@5 (query 10): 0.52 ± 0.07
  - edge from MLP0: 0.36 ± 0.12; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@5: 0.92 ± 0.08
      - edge from emb: 0.48 ± 0.20; a path ends here
- K of L2H1@7 (query 10): 0.30 ± 0.09
- MLP3@10: 0.99 ± 0.00
  - edge from L2H0: 0.47 ± 0.05; it becomes 21 receivers (10 new, 11 already in the exploration), 19 below 0.2
    - K of L2H0@7 (query 10): 0.38 ± 0.10 (already in the exploration: an initial receiver)
    - V of L2H0@5 (query 10): 0.22 ± 0.15 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.39 ± 0.05; it becomes 21 receivers (10 new, 11 already in the exploration), 19 below 0.2
    - K of L2H1@5 (query 10): 0.52 ± 0.07 (already in the exploration: an initial receiver)
    - K of L2H1@7 (query 10): 0.30 ± 0.09 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): MLP0 → V of L2H0@5 (query 10) 0.197 (below); MLP2@10 0.196 (below); MLP2 → MLP3@10 0.193 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.6e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.99 ± 2.73 in the original, +15.79 ± 2.78 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 12 (`<sep>`), 13 (head-final word), 14 (head-final word), 16 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.14 ± 0.08 | 0.02 ± 0.04 | 0.27 ± 0.14 | 0.01 ± 0.02 | 0.00 ± 0.02 | 0.01 ± 0.02 | 0.25 ± 0.14 |
| 2 | the swapped word (position 7) | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.09 ± 0.05 |
| 3 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.01 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.24 ± 0.14 | partial | 0.61 / 0.00 / 0.39 |
| All layers: K and V of all heads at the swapped word | 16 | 0.16 ± 0.07 | none | 1.00 / 0.00 / 0.00 |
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
| L2H0: Q, and K and V at every source position | 15 | 0.53 ± 0.04 | carries | 0.30 / 0.70 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.44 ± 0.04 | partial | 0.91 / 0.09 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 16) | 0.00 ± 0.00 | -0.01 | -0.01 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 16) | 0.00 ± 0.00 | -0.15 | -0.15 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 16) | 0.00 ± 0.00 | +0.40 | -0.30 | -0.70 | +0.00 | -0.01 | +0.00 | -0.69 | – | – | – | – | – | – |
| K of L1H1@9 (query 16) | 0.00 ± 0.00 | -0.20 | -0.17 | +0.03 | +0.00 | -0.01 | +0.00 | +0.04 | – | – | – | – | – | – |
| K of L2H0@9 (query 16) | 0.14 ± 0.08 | +43.95 | +26.60 | -17.35 | -0.00 | -0.09 | -0.00 | -5.97 | -1.53 | -4.33 | -5.07 | – | – | – |
| K of L2H1@9 (query 16) | 0.02 ± 0.04 | +32.54 | +21.91 | -10.63 | -0.00 | +0.02 | +0.00 | +0.15 | -1.33 | -0.91 | -7.63 | – | – | – |
| K of L3H0@9 (query 16) | 0.00 ± 0.00 | -2.63 | -0.55 | +2.08 | +0.00 | +0.00 | +0.00 | -0.49 | -0.15 | +0.21 | -0.67 | +0.68 | +0.17 | +2.25 |
| K of L3H1@9 (query 16) | 0.00 ± 0.00 | +4.89 | +1.16 | -3.72 | -0.00 | -0.00 | +0.00 | -1.15 | -0.13 | -0.04 | -0.04 | +0.49 | -0.50 | -2.26 |
| K of L0H0@7 (query 16) | 0.00 ± 0.00 | -0.41 | +0.01 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 16) | 0.00 ± 0.00 | -0.08 | -0.12 | -0.04 | -0.04 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 16) | 0.00 ± 0.00 | -0.50 | +0.34 | +0.85 | +0.01 | -0.01 | -0.00 | +0.85 | – | – | – | – | – | – |
| K of L1H1@7 (query 16) | 0.00 ± 0.00 | -1.15 | -0.83 | +0.32 | +0.01 | -0.01 | -0.00 | +0.33 | – | – | – | – | – | – |
| K of L2H0@7 (query 16) | 0.00 ± 0.01 | +27.27 | +41.69 | +14.42 | -0.01 | -0.13 | +0.02 | +14.39 | -5.19 | +0.65 | +3.50 | – | – | – |
| K of L2H1@7 (query 16) | 0.00 ± 0.01 | +13.84 | +31.18 | +17.34 | +0.04 | +0.01 | +0.06 | +14.01 | -1.51 | +0.74 | +3.01 | – | – | – |
| K of L3H0@7 (query 16) | 0.00 ± 0.00 | +0.00 | -3.30 | -3.30 | -0.01 | +0.00 | -0.02 | -0.63 | -0.24 | +0.11 | +0.42 | -0.00 | +0.05 | -2.74 |
| K of L3H1@7 (query 16) | 0.00 ± 0.00 | +5.21 | +6.91 | +1.70 | -0.02 | -0.00 | +0.01 | +0.39 | -0.15 | +0.03 | +0.27 | -0.00 | +0.05 | +0.75 |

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
| L2H0 | 0.34 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.28 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.15 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 28 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@16: 0.98 ± 0.00
  - edge from L2H0: 0.34 ± 0.04; it becomes 29 receivers (14 new, 15 already in the exploration), 29 below 0.2
  - edge from L2H1: 0.28 ± 0.04; it becomes 29 receivers (14 new, 15 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.79 ± 2.78 in the original, -15.99 ± 2.73 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 11 (`<sep>`), 12 (head-final word), 13 (head-final word), 14 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@7 | 1 | MLP0 → K of L2H1@7 (query 14) | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| MLP3@14 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H1@7 (query 14) | 0 | initial | 0.53 ± 0.05 | carries | 0.25 / 0.75 / 0.00 |
| K of L2H0@9 (query 14) | 0 | initial | 0.51 ± 0.06 | carries | 0.44 / 0.56 / 0.00 |
| K of L2H1@9 (query 14) | 0 | initial | 0.37 ± 0.07 | partial | 0.94 / 0.06 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.51 ± 0.06 | 0.37 ± 0.07 | 0.91 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.92 ± 0.05 |
| 2 | the swapped word (position 7) | 0.15 ± 0.12 | 0.53 ± 0.05 | 0.79 ± 0.10 | 0.17 ± 0.13 | 0.15 ± 0.10 | 0.51 ± 0.19 | 0.97 ± 0.07 |
| 3 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.92 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.93 ± 0.08 | carries | 0.00 / 1.00 / 0.00 |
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
| L2H0: Q, and K and V at every source position | 15 | 0.59 ± 0.05 | carries | 0.05 / 0.95 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.49 ± 0.04 | partial | 0.50 / 0.50 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 14) | 0.00 ± 0.00 | +0.00 | +0.00 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 14) | 0.00 ± 0.00 | -0.16 | -0.16 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 14) | 0.00 ± 0.00 | -0.30 | +0.40 | +0.70 | +0.00 | +0.01 | -0.00 | +0.69 | – | – | – | – | – | – |
| K of L1H1@9 (query 14) | 0.00 ± 0.00 | -0.18 | -0.20 | -0.02 | +0.00 | +0.01 | -0.00 | -0.03 | – | – | – | – | – | – |
| K of L2H0@9 (query 14) | 0.51 ± 0.06 | +27.09 | +44.37 | +17.27 | -0.00 | +0.11 | +0.01 | +6.51 | +2.16 | +4.38 | +4.26 | – | – | – |
| K of L2H1@9 (query 14) | 0.37 ± 0.07 | +22.23 | +32.85 | +10.62 | -0.00 | -0.00 | -0.00 | +0.76 | +1.76 | +0.86 | +8.04 | – | – | – |
| K of L3H0@9 (query 14) | 0.00 ± 0.00 | -0.33 | -2.53 | -2.20 | -0.00 | +0.00 | -0.00 | +0.35 | +0.16 | -0.20 | +0.83 | -1.09 | -0.24 | -2.09 |
| K of L3H1@9 (query 14) | 0.00 ± 0.00 | +1.69 | +4.40 | +2.70 | +0.00 | +0.00 | -0.00 | +1.08 | +0.14 | +0.04 | +0.03 | -0.90 | +0.29 | +2.04 |
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | +0.02 | -0.41 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | -0.13 | -0.06 | +0.07 | +0.07 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | +0.34 | -0.52 | -0.86 | -0.00 | +0.01 | +0.00 | -0.86 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | -0.83 | -1.14 | -0.31 | -0.01 | +0.02 | +0.00 | -0.32 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.15 ± 0.12 | +42.04 | +27.87 | -14.18 | +0.07 | +0.15 | -0.03 | -15.29 | +4.25 | -0.51 | -4.26 | – | – | – |
| K of L2H1@7 (query 14) | 0.53 ± 0.05 | +31.57 | +14.35 | -17.22 | -0.00 | -0.01 | -0.07 | -14.87 | +0.67 | -0.56 | -3.67 | – | – | – |
| K of L3H0@7 (query 14) | 0.00 ± 0.00 | -3.82 | -0.26 | +3.56 | +0.01 | +0.00 | +0.02 | +0.98 | +0.34 | -0.20 | -0.46 | +0.00 | -0.05 | +3.34 |
| K of L3H1@7 (query 14) | 0.00 ± 0.01 | +6.72 | +5.21 | -1.51 | +0.02 | +0.01 | -0.01 | -0.47 | -0.18 | -0.02 | -0.40 | +0.00 | -0.35 | -0.65 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@9 (query 14)**: node patch 0.51 ± 0.06; attention score +27.09 in the original, +44.37 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.11 ± 0.01 | +1% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.51 ± 0.37 | +38% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.16 ± 0.28 | +13% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.38 ± 0.60 | +25% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.26 ± 0.38 | +25% |

**K of L2H1@7 (query 14)**: node patch 0.53 ± 0.05; attention score +31.57 in the original, +14.35 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.06 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.07 ± 0.01 | +0% |
| MLP0 | 0.53 ± 0.05 | carries | 0.25 / 0.75 / 0.00 | -14.87 ± 0.97 | +86% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.67 ± 0.29 | -4% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.56 ± 0.22 | +3% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -3.67 ± 0.37 | +21% |

**K of L2H1@9 (query 14)**: node patch 0.37 ± 0.07; attention score +22.23 in the original, +32.85 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.76 ± 0.20 | +7% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.76 ± 0.22 | +17% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.86 ± 0.19 | +8% |
| MLP1 | 0.07 ± 0.04 | none | 1.00 / 0.00 / 0.00 | +8.04 ± 0.44 | +76% |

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
| L2H0 | 0.40 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.32 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.17 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

**MLP0@7**: node patch 1.00 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.83 ± 0.15 | carries | 0.00 / 0.91 / 0.09 |
| L0H0 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 29 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@9 (query 14): 0.51 ± 0.06
- K of L2H1@7 (query 14): 0.53 ± 0.05
  - edge from MLP0: 0.53 ± 0.05; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@7: 1.00 ± 0.01
      - edge from emb: 0.83 ± 0.15; a path ends here
- K of L2H1@9 (query 14): 0.37 ± 0.07
- MLP3@14: 0.98 ± 0.00
  - edge from L2H0: 0.40 ± 0.04; it becomes 29 receivers (14 new, 15 already in the exploration), 28 below 0.2
    - K of L2H0@9 (query 14): 0.51 ± 0.06 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.32 ± 0.04; it becomes 29 receivers (14 new, 15 already in the exploration), 27 below 0.2
    - K of L2H1@7 (query 14): 0.53 ± 0.05 (already in the exploration: an initial receiver)
    - K of L2H1@9 (query 14): 0.37 ± 0.07 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.9e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.83 ± 2.75 in the original, +15.66 ± 2.79 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 11 (`<sep>`), 12 (head-final word), 14 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@14 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.07 ± 0.05 | 0.03 ± 0.03 | 0.40 ± 0.14 | 0.00 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.01 | 0.40 ± 0.14 |
| 2 | the swapped word (position 7) | 0.10 ± 0.10 | 0.01 ± 0.02 | 0.21 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.58 ± 0.13 |
| 3 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 |
| 3 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.03 ± 0.02 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.40 ± 0.14 | partial | 0.17 / 0.06 / 0.77 |
| All layers: K and V of all heads at the swapped word | 16 | 0.53 ± 0.13 | carries | 0.39 / 0.61 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 0.99 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.01 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.54 ± 0.05 | carries | 0.19 / 0.81 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.43 ± 0.05 | partial | 0.89 / 0.11 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 14) | 0.00 ± 0.00 | +0.00 | +0.00 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 14) | 0.00 ± 0.00 | -0.16 | -0.16 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 14) | 0.00 ± 0.00 | -0.18 | -0.38 | -0.19 | +0.00 | -0.01 | -0.00 | -0.18 | – | – | – | – | – | – |
| K of L1H1@9 (query 14) | 0.00 ± 0.00 | +0.57 | +0.79 | +0.21 | -0.00 | -0.01 | +0.00 | +0.23 | – | – | – | – | – | – |
| K of L2H0@9 (query 14) | 0.07 ± 0.05 | +15.63 | +0.82 | -14.81 | +0.00 | -0.09 | -0.03 | -7.12 | +0.93 | -2.40 | -5.83 | – | – | – |
| K of L2H1@9 (query 14) | 0.03 ± 0.03 | +15.04 | +8.03 | -7.01 | +0.00 | -0.02 | -0.03 | -3.92 | +0.26 | -0.63 | -2.29 | – | – | – |
| K of L3H0@9 (query 14) | 0.00 ± 0.00 | -2.67 | -2.86 | -0.19 | -0.00 | +0.02 | +0.01 | +0.40 | -0.13 | +0.39 | -0.27 | +0.09 | +0.72 | -1.45 |
| K of L3H1@9 (query 14) | 0.00 ± 0.00 | +2.59 | +0.27 | -2.32 | -0.00 | +0.00 | -0.00 | -0.78 | +0.03 | +0.00 | -0.22 | +0.06 | -0.48 | -0.87 |
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | -0.41 | +0.02 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | -0.06 | -0.13 | -0.07 | -0.07 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | -1.22 | +0.01 | +1.23 | +0.01 | -0.01 | -0.01 | +1.25 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | -0.69 | -0.29 | +0.40 | +0.02 | -0.02 | -0.00 | +0.41 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.10 ± 0.10 | +4.84 | +16.73 | +11.89 | -0.08 | -0.10 | +0.08 | +8.76 | -1.13 | -0.53 | +4.44 | – | – | – |
| K of L2H1@7 (query 14) | 0.01 ± 0.02 | +8.62 | +14.51 | +5.88 | -0.02 | -0.01 | +0.09 | +5.54 | -0.92 | -0.14 | +0.87 | – | – | – |
| K of L3H0@7 (query 14) | 0.00 ± 0.00 | +0.30 | -2.94 | -3.23 | +0.01 | +0.01 | -0.03 | -0.58 | -0.53 | +0.07 | +0.16 | -0.47 | +0.00 | -1.36 |
| K of L3H1@7 (query 14) | 0.00 ± 0.01 | +3.37 | +4.57 | +1.19 | -0.01 | +0.01 | +0.01 | +0.04 | -0.11 | -0.02 | +0.65 | -0.22 | -0.00 | +0.47 |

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
| L2H0 | 0.44 ± 0.05 | partial | 0.89 / 0.11 / 0.00 |
| L2H1 | 0.34 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.09 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 28 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@14: 0.98 ± 0.00
  - edge from L2H0: 0.44 ± 0.05; it becomes 27 receivers (14 new, 13 already in the exploration), 27 below 0.2
  - edge from L2H1: 0.34 ± 0.04; it becomes 27 receivers (14 new, 13 already in the exploration), 27 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 8.3e-08 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.66 ± 2.79 in the original, -15.83 ± 2.75 in the counterfactual. Source positions: 7 (swapped word), 8, 9 (shared verb), 10 (`<sep>`), 11 (head-final word), 12 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@12 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H1@9 (query 12) | 0 | initial | 0.21 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 9) | 0.07 ± 0.05 | 0.21 ± 0.05 | 0.38 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.39 ± 0.13 |
| 2 | the swapped word (position 7) | 0.05 ± 0.03 | 0.05 ± 0.03 | 0.28 ± 0.14 | 0.16 ± 0.12 | 0.10 ± 0.08 | 0.45 ± 0.19 | 0.47 ± 0.15 |
| 3 | the shared verb (position 9) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 7) | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.02 | 0.00 ± 0.02 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.42 ± 0.14 | partial | 0.72 / 0.27 / 0.02 |
| All layers: K and V of all heads at the swapped word | 16 | 0.60 ± 0.16 | carries | 0.03 / 0.20 / 0.77 |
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
| L2H0: Q, and K and V at every source position | 13 | 0.50 ± 0.05 | partial | 0.48 / 0.48 / 0.03 |
| L2H1: Q, and K and V at every source position | 13 | 0.40 ± 0.05 | partial | 0.97 / 0.03 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | -0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 9) and to the swapped word (position 7), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@9 (query 12) | 0.00 ± 0.00 | -0.01 | -0.01 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@9 (query 12) | 0.00 ± 0.00 | -0.12 | -0.12 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@9 (query 12) | 0.00 ± 0.00 | -0.33 | -0.14 | +0.19 | +0.00 | +0.01 | +0.00 | +0.18 | – | – | – | – | – | – |
| K of L1H1@9 (query 12) | 0.00 ± 0.00 | +0.72 | +0.52 | -0.20 | -0.00 | +0.02 | +0.00 | -0.22 | – | – | – | – | – | – |
| K of L2H0@9 (query 12) | 0.07 ± 0.05 | +1.56 | +15.86 | +14.30 | -0.00 | +0.08 | +0.03 | +7.27 | -0.91 | +1.98 | +6.05 | – | – | – |
| K of L2H1@9 (query 12) | 0.21 ± 0.05 | +8.32 | +15.34 | +7.02 | -0.00 | +0.02 | +0.03 | +4.41 | -0.22 | +0.44 | +2.70 | – | – | – |
| K of L3H0@9 (query 12) | 0.00 ± 0.00 | -2.53 | -2.74 | -0.21 | -0.00 | -0.01 | -0.01 | -0.34 | +0.20 | -0.34 | +0.18 | -0.27 | -0.84 | +1.26 |
| K of L3H1@9 (query 12) | 0.00 ± 0.00 | +0.47 | +1.86 | +1.38 | -0.00 | -0.00 | +0.00 | +0.57 | -0.05 | -0.06 | +0.28 | -0.10 | +0.29 | +0.48 |
| K of L0H0@7 (query 12) | 0.00 ± 0.00 | +0.01 | -0.42 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 12) | 0.00 ± 0.00 | -0.09 | -0.09 | -0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 12) | 0.00 ± 0.00 | +0.03 | -1.20 | -1.23 | -0.01 | +0.01 | +0.01 | -1.24 | – | – | – | – | – | – |
| K of L1H1@7 (query 12) | 0.00 ± 0.00 | -0.33 | -0.64 | -0.31 | -0.02 | +0.02 | +0.00 | -0.31 | – | – | – | – | – | – |
| K of L2H0@7 (query 12) | 0.05 ± 0.03 | +16.99 | +5.45 | -11.54 | +0.12 | +0.11 | -0.09 | -8.85 | +0.38 | +0.63 | -4.56 | – | – | – |
| K of L2H1@7 (query 12) | 0.05 ± 0.03 | +14.61 | +9.12 | -5.49 | +0.06 | +0.02 | -0.09 | -5.59 | +0.24 | +0.18 | -0.96 | – | – | – |
| K of L3H0@7 (query 12) | 0.00 ± 0.00 | -3.91 | +0.18 | +4.09 | -0.01 | -0.01 | +0.04 | +1.20 | +0.87 | -0.11 | -0.37 | +0.71 | -0.00 | +2.57 |
| K of L3H1@7 (query 12) | 0.00 ± 0.01 | +4.03 | +3.07 | -0.97 | +0.02 | -0.00 | -0.01 | +0.11 | -0.12 | +0.03 | -1.05 | +0.16 | +0.00 | -0.54 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H1@9 (query 12)**: node patch 0.21 ± 0.05; attention score +8.32 in the original, +15.34 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.03 ± 0.00 | +0% |
| MLP0 | 0.03 ± 0.01 | none | 1.00 / 0.00 / 0.00 | +4.41 ± 0.28 | +63% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.22 ± 0.19 | -3% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.44 ± 0.14 | +6% |
| MLP1 | 0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.70 ± 0.17 | +38% |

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
| L2H0 | 0.41 ± 0.04 | partial | 0.97 / 0.03 / 0.00 |
| L2H1 | 0.32 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.10 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | -0.02 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 28 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H1@9 (query 12): 0.21 ± 0.05
- MLP3@12: 0.98 ± 0.00
  - edge from L2H0: 0.41 ± 0.04; it becomes 27 receivers (14 new, 13 already in the exploration), 27 below 0.2
  - edge from L2H1: 0.32 ± 0.04; it becomes 27 receivers (14 new, 13 already in the exploration), 26 below 0.2
    - K of L2H1@9 (query 12): 0.21 ± 0.05 (already in the exploration: an initial receiver)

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

Unpatched value of the measurement before it is normalized: -15.96 ± 2.72 in the original, +15.87 ± 2.77 in the counterfactual. Source positions: 10 (swapped word), 11, 12 (shared verb), 14 (`<sep>`), 15 (head-final word), 16 (head-final word), 17 (head-final word), 18 (head-final word), 20 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@20 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 12) | 0.06 ± 0.05 | 0.04 ± 0.04 | 0.41 ± 0.14 | 0.00 ± 0.02 | 0.01 ± 0.02 | 0.01 ± 0.01 | 0.40 ± 0.14 |
| 2 | the swapped word (position 10) | 0.08 ± 0.10 | 0.02 ± 0.03 | 0.22 ± 0.17 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.60 ± 0.15 |
| 3 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.03 ± 0.01 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.38 ± 0.14 | partial | 0.34 / 0.03 / 0.62 |
| All layers: K and V of all heads at the swapped word | 16 | 0.47 ± 0.15 | partial | 0.55 / 0.45 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 64 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.05 ± 0.07 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.57 ± 0.04 | carries | 0.06 / 0.94 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.46 ± 0.04 | partial | 0.80 / 0.20 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 12) and to the swapped word (position 10), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@12 (query 20) | 0.00 ± 0.00 | +0.01 | +0.01 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@12 (query 20) | 0.00 ± 0.00 | -0.08 | -0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@12 (query 20) | 0.00 ± 0.00 | -0.30 | -0.48 | -0.18 | -0.00 | -0.01 | -0.00 | -0.17 | – | – | – | – | – | – |
| K of L1H1@12 (query 20) | 0.00 ± 0.00 | +0.61 | +0.99 | +0.38 | +0.00 | -0.01 | +0.00 | +0.40 | – | – | – | – | – | – |
| K of L2H0@12 (query 20) | 0.06 ± 0.05 | +16.35 | +0.23 | -16.12 | -0.00 | -0.08 | -0.03 | -7.92 | +0.78 | -2.44 | -6.02 | – | – | – |
| K of L2H1@12 (query 20) | 0.04 ± 0.04 | +15.29 | +7.78 | -7.52 | +0.00 | -0.03 | -0.03 | -4.11 | +0.05 | -0.65 | -2.33 | – | – | – |
| K of L3H0@12 (query 20) | 0.00 ± 0.00 | -3.93 | -3.97 | -0.03 | -0.00 | +0.02 | +0.01 | +0.47 | +0.05 | +0.42 | -0.50 | +0.34 | +0.72 | -1.67 |
| K of L3H1@12 (query 20) | 0.00 ± 0.00 | +1.91 | -0.08 | -1.99 | -0.00 | +0.01 | -0.00 | -0.78 | +0.09 | +0.09 | -0.33 | +0.33 | -0.37 | -0.95 |
| K of L0H0@10 (query 20) | 0.00 ± 0.00 | -0.38 | +0.05 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 20) | 0.00 ± 0.00 | -0.07 | -0.12 | -0.04 | -0.04 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 20) | 0.00 ± 0.00 | -1.18 | -0.27 | +0.91 | +0.01 | -0.00 | -0.01 | +0.92 | – | – | – | – | – | – |
| K of L1H1@10 (query 20) | 0.00 ± 0.00 | -0.55 | -0.32 | +0.24 | +0.02 | -0.02 | -0.00 | +0.24 | – | – | – | – | – | – |
| K of L2H0@10 (query 20) | 0.08 ± 0.10 | +4.86 | +17.16 | +12.30 | -0.06 | -0.10 | +0.05 | +10.86 | -2.34 | -1.44 | +5.27 | – | – | – |
| K of L2H1@10 (query 20) | 0.02 ± 0.03 | +7.65 | +15.00 | +7.35 | -0.00 | -0.03 | +0.06 | +6.42 | -1.37 | -0.32 | +2.31 | – | – | – |
| K of L3H0@10 (query 20) | 0.00 ± 0.00 | -0.62 | -3.45 | -2.83 | +0.00 | +0.01 | -0.02 | -0.78 | -0.22 | +0.23 | +0.43 | -0.50 | -0.00 | -1.85 |
| K of L3H1@10 (query 20) | 0.00 ± 0.00 | +3.26 | +4.17 | +0.91 | -0.01 | +0.01 | +0.01 | +0.00 | +0.09 | +0.02 | +0.22 | -0.22 | -0.00 | +0.58 |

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
| L2H0 | 0.41 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.33 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.12 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 40 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@20: 0.98 ± 0.00
  - edge from L2H0: 0.41 ± 0.04; it becomes 39 receivers (20 new, 19 already in the exploration), 39 below 0.2
  - edge from L2H1: 0.33 ± 0.04; it becomes 39 receivers (20 new, 19 already in the exploration), 39 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.7e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.87 ± 2.77 in the original, -15.96 ± 2.72 in the counterfactual. Source positions: 10 (swapped word), 11, 12 (shared verb), 13 (`<sep>`), 14 (head-final word), 15 (head-final word), 16 (head-final word), 17 (head-final word), 18 (reading position). 156 initial receivers.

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
| 2 | the shared verb (position 12) | 0.08 ± 0.05 | 0.16 ± 0.04 | 0.33 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.33 ± 0.14 |
| 2 | the swapped word (position 10) | 0.06 ± 0.04 | 0.08 ± 0.06 | 0.34 ± 0.16 | 0.16 ± 0.12 | 0.11 ± 0.09 | 0.46 ± 0.19 | 0.55 ± 0.17 |
| 3 | the shared verb (position 12) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.34 ± 0.14 | partial | 0.88 / 0.12 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.71 ± 0.14 | carries | 0.00 / 0.62 / 0.38 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 64 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.50 ± 0.04 | partial | 0.53 / 0.47 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.40 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 12) and to the swapped word (position 10), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@12 (query 18) | 0.00 ± 0.00 | +0.00 | +0.00 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@12 (query 18) | 0.00 ± 0.00 | -0.05 | -0.05 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@12 (query 18) | 0.00 ± 0.00 | -0.56 | -0.41 | +0.15 | +0.00 | +0.01 | +0.00 | +0.15 | – | – | – | – | – | – |
| K of L1H1@12 (query 18) | 0.00 ± 0.00 | +0.88 | +0.59 | -0.29 | +0.00 | +0.01 | +0.00 | -0.30 | – | – | – | – | – | – |
| K of L2H0@12 (query 18) | 0.08 ± 0.05 | -0.43 | +15.42 | +15.85 | -0.00 | +0.07 | +0.03 | +8.05 | -0.86 | +2.17 | +6.68 | – | – | – |
| K of L2H1@12 (query 18) | 0.16 ± 0.04 | +7.35 | +14.93 | +7.58 | +0.00 | +0.03 | +0.03 | +4.63 | -0.15 | +0.50 | +2.89 | – | – | – |
| K of L3H0@12 (query 18) | 0.00 ± 0.00 | -3.85 | -4.32 | -0.47 | -0.00 | -0.02 | -0.01 | -0.45 | -0.01 | -0.35 | +0.35 | -0.60 | -0.85 | +1.45 |
| K of L3H1@12 (query 18) | 0.00 ± 0.00 | -0.12 | +0.98 | +1.09 | -0.00 | -0.01 | -0.00 | +0.60 | -0.10 | -0.14 | +0.35 | -0.39 | +0.27 | +0.54 |
| K of L0H0@10 (query 18) | 0.00 ± 0.00 | +0.04 | -0.38 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 18) | 0.00 ± 0.00 | -0.08 | -0.08 | -0.01 | -0.01 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 18) | 0.00 ± 0.00 | -0.35 | -1.19 | -0.84 | -0.00 | +0.01 | +0.00 | -0.84 | – | – | – | – | – | – |
| K of L1H1@10 (query 18) | 0.00 ± 0.00 | -0.29 | -0.43 | -0.14 | -0.01 | +0.02 | +0.00 | -0.14 | – | – | – | – | – | – |
| K of L2H0@10 (query 18) | 0.06 ± 0.04 | +16.51 | +4.53 | -11.98 | +0.09 | +0.10 | -0.06 | -10.33 | +1.48 | +1.78 | -5.29 | – | – | – |
| K of L2H1@10 (query 18) | 0.08 ± 0.06 | +14.68 | +7.92 | -6.76 | +0.04 | +0.04 | -0.06 | -5.86 | +0.53 | +0.50 | -2.38 | – | – | – |
| K of L3H0@10 (query 18) | 0.00 ± 0.00 | -4.40 | -0.76 | +3.65 | -0.00 | -0.02 | +0.02 | +1.26 | +0.25 | -0.29 | -0.51 | +0.60 | +0.00 | +2.64 |
| K of L3H1@10 (query 18) | 0.00 ± 0.00 | +3.46 | +3.23 | -0.23 | +0.02 | -0.01 | -0.01 | +0.24 | -0.44 | -0.02 | -0.26 | +0.25 | +0.00 | -0.18 |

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
| L2H0 | 0.36 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.29 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.11 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 40 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@18: 0.98 ± 0.00
  - edge from L2H0: 0.36 ± 0.03; it becomes 39 receivers (20 new, 19 already in the exploration), 39 below 0.2
  - edge from L2H1: 0.29 ± 0.04; it becomes 39 receivers (20 new, 19 already in the exploration), 39 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.5e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.4e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.95 ± 2.73 in the original, +15.79 ± 2.72 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 13 (`<sep>`), 15 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.16 ± 0.11 | 0.09 ± 0.07 | 0.50 ± 0.19 | 0.01 ± 0.02 | 0.00 ± 0.02 | 0.01 ± 0.02 | 0.50 ± 0.19 |
| 2 | the swapped word (position 3) | 0.01 ± 0.02 | 0.05 ± 0.06 | 0.10 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.37 ± 0.13 |
| 3 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.49 ± 0.19 | partial | 0.00 / 0.02 / 0.98 |
| All layers: K and V of all heads at the swapped word | 16 | 0.70 ± 0.13 | carries | 0.08 / 0.92 / 0.00 |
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
| L2H0: Q, and K and V at every source position | 11 | 0.50 ± 0.05 | carries | 0.47 / 0.52 / 0.02 |
| L2H1: Q, and K and V at every source position | 11 | 0.41 ± 0.04 | partial | 0.95 / 0.05 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 15) | 0.00 ± 0.00 | +0.00 | +0.00 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 15) | 0.00 ± 0.00 | -0.12 | -0.12 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 15) | 0.00 ± 0.00 | +0.25 | +0.47 | +0.22 | -0.00 | -0.01 | +0.00 | +0.24 | – | – | – | – | – | – |
| K of L1H1@5 (query 15) | 0.00 ± 0.00 | -0.50 | +0.29 | +0.79 | +0.00 | -0.02 | +0.00 | +0.80 | – | – | – | – | – | – |
| K of L2H0@5 (query 15) | 0.16 ± 0.11 | +25.58 | +4.74 | -20.84 | +0.00 | -0.03 | -0.01 | -3.44 | -0.02 | -10.76 | -3.87 | – | – | – |
| K of L2H1@5 (query 15) | 0.09 ± 0.07 | +14.73 | +6.72 | -8.01 | -0.00 | +0.04 | -0.00 | -0.04 | -0.03 | -4.25 | -1.85 | – | – | – |
| K of L3H0@5 (query 15) | 0.00 ± 0.00 | -2.68 | -3.16 | -0.49 | -0.00 | +0.02 | +0.01 | +0.03 | +0.08 | -0.81 | +0.20 | +0.16 | -0.20 | -0.34 |
| K of L3H1@5 (query 15) | 0.00 ± 0.00 | +2.87 | -0.01 | -2.88 | +0.00 | +0.01 | +0.00 | -1.73 | -0.10 | -0.94 | -0.12 | -0.13 | +0.03 | +1.13 |
| K of L0H0@3 (query 15) | 0.00 ± 0.00 | -0.41 | +0.01 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 15) | 0.00 ± 0.00 | -0.03 | -0.09 | -0.05 | -0.05 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 15) | 0.00 ± 0.00 | -1.12 | +0.14 | +1.26 | +0.01 | -0.01 | -0.01 | +1.28 | – | – | – | – | – | – |
| K of L1H1@3 (query 15) | 0.00 ± 0.00 | -1.99 | -0.93 | +1.06 | +0.01 | -0.02 | -0.01 | +1.08 | – | – | – | – | – | – |
| K of L2H0@3 (query 15) | 0.01 ± 0.02 | +14.62 | +23.78 | +9.16 | -0.10 | -0.02 | +0.02 | +5.45 | -0.01 | +2.30 | +0.01 | – | – | – |
| K of L2H1@3 (query 15) | 0.05 ± 0.06 | +9.59 | +15.80 | +6.21 | -0.06 | +0.08 | +0.04 | +2.30 | +1.51 | +0.84 | +0.06 | – | – | – |
| K of L3H0@3 (query 15) | 0.00 ± 0.00 | +0.06 | -2.89 | -2.95 | -0.00 | +0.02 | -0.02 | -0.56 | +0.22 | -0.26 | -0.20 | -0.00 | +0.18 | -1.87 |
| K of L3H1@3 (query 15) | 0.00 ± 0.00 | +4.09 | +4.55 | +0.46 | -0.02 | +0.01 | +0.01 | -0.91 | -0.39 | -0.06 | -0.25 | +0.00 | -0.11 | +2.57 |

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
| L2H0 | 0.31 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.24 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.16 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@15: 0.98 ± 0.00
  - edge from L2H0: 0.31 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2
  - edge from L2H1: 0.24 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.6e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_bare_verb_into_adj_offset0_m2](paths_C1-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C1-trained_bare_verb_into_adj_offset0_m2_edges](paths_C1-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: +9.67 ± 0.08 in the original, -8.98 ± 0.05 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@5 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP0@5 | 0 | initial | 0.98 ± 0.08 | carries | – |
| MLP2@5 | 0 | initial | 0.57 ± 0.04 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.04 ± 0.03 | 0.98 ± 0.06 |
| 1 | the swapped word (position 3) | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.02 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.35 ± 0.34 | partial | – |
| L0H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.05 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.05 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.03 ± 0.00 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.00 ± 0.00 | -0.40 | +0.02 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | -0.22 | +0.37 | +0.59 | +0.59 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | -0.01 ± 0.00 | -1.16 | +0.79 | +1.95 | +0.01 | +0.01 | -0.03 | +1.97 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | -5.18 | -1.15 | +4.02 | +0.02 | +0.05 | -0.02 | +3.95 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | +10.41 | +1.84 | -8.57 | +0.05 | -0.15 | +0.08 | -3.75 | -2.70 | -2.04 | -0.05 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | +2.27 | +4.34 | +2.07 | -0.03 | -0.02 | +0.06 | +0.83 | +2.85 | -0.41 | -1.62 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | +3.57 | +3.09 | -0.48 | +0.02 | +0.09 | -0.09 | -3.31 | +1.84 | -0.02 | -1.86 | +0.00 | +0.03 | +3.48 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | +3.22 | +4.07 | +0.84 | +0.03 | +0.01 | +0.02 | +0.15 | -0.34 | +0.11 | -1.28 | +0.00 | -0.09 | +2.67 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@5**: node patch 0.98 ± 0.08.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.32 ± 0.33 | partial | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@5**: node patch 0.57 ± 0.04.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.04 ± 0.01 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.01 | none | – |
| L2H0 | -0.01 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@5**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.06 ± 0.00 | none | – |
| L2H0 | -0.07 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.61 ± 0.02 | carries | – |
| L3H0 | 0.01 ± 0.00 | none | – |
| L3H1 | -0.03 ± 0.00 | none | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@5: 0.98 ± 0.08
  - edge from L0H0: 0.32 ± 0.33; it becomes 13 receivers (6 new, 7 already in the exploration), 13 below 0.2
- MLP2@5: 0.57 ± 0.04
- MLP3@5: 1.00 ± 0.00
  - edge from MLP2: 0.61 ± 0.02; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@5: 0.57 ± 0.04 (already in the exploration: an initial receiver)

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

Unpatched value of the measurement before it is normalized: +15.79 ± 2.72 in the original, -15.95 ± 2.73 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb), 12 (`<sep>`), 13 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@13 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H0@5 (query 13) | 0 | initial | 0.53 ± 0.07 | carries | 0.30 / 0.70 / 0.00 |
| K of L2H1@5 (query 13) | 0 | initial | 0.20 ± 0.07 | partial | 1.00 / 0.00 / 0.00 |
| MLP2@13 | 0 | initial | 0.20 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 5) | 0.53 ± 0.07 | 0.20 ± 0.07 | 0.84 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.84 ± 0.07 |
| 2 | the swapped word (position 3) | 0.14 ± 0.10 | 0.02 ± 0.02 | 0.27 ± 0.14 | 0.19 ± 0.14 | 0.13 ± 0.10 | 0.49 ± 0.20 | 0.50 ± 0.15 |
| 3 | the shared verb (position 5) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.91 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.50 ± 0.15 | partial | 0.02 / 0.02 / 0.97 |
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
| L2H0: Q, and K and V at every source position | 11 | 0.59 ± 0.05 | carries | 0.05 / 0.95 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.50 ± 0.04 | partial | 0.48 / 0.52 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 5) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@5 (query 13) | 0.00 ± 0.00 | +0.01 | +0.01 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@5 (query 13) | 0.00 ± 0.00 | -0.06 | -0.06 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@5 (query 13) | 0.00 ± 0.00 | +0.45 | +0.25 | -0.20 | -0.00 | +0.02 | +0.00 | -0.21 | – | – | – | – | – | – |
| K of L1H1@5 (query 13) | 0.00 ± 0.00 | +0.29 | -0.48 | -0.77 | -0.00 | +0.02 | -0.00 | -0.78 | – | – | – | – | – | – |
| K of L2H0@5 (query 13) | 0.53 ± 0.07 | +3.52 | +26.58 | +23.06 | -0.00 | +0.05 | +0.01 | +4.89 | +0.66 | +12.63 | +6.61 | – | – | – |
| K of L2H1@5 (query 13) | 0.20 ± 0.07 | +6.19 | +16.28 | +10.08 | -0.00 | -0.02 | +0.01 | +1.20 | +0.57 | +5.67 | +4.14 | – | – | – |
| K of L3H0@5 (query 13) | 0.00 ± 0.00 | -4.12 | -3.06 | +1.06 | -0.00 | -0.03 | -0.01 | -0.18 | -0.08 | +1.51 | -0.41 | -0.33 | +0.11 | -0.13 |
| K of L3H1@5 (query 13) | 0.00 ± 0.00 | +0.86 | +3.40 | +2.55 | -0.00 | -0.00 | -0.01 | +2.15 | +0.07 | +1.35 | +0.59 | +0.36 | +0.11 | -1.26 |
| K of L0H0@3 (query 13) | 0.00 ± 0.00 | +0.02 | -0.40 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 13) | 0.00 ± 0.00 | -0.04 | -0.07 | -0.03 | -0.03 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 13) | 0.00 ± 0.00 | +0.12 | -1.16 | -1.28 | -0.01 | +0.01 | +0.01 | -1.29 | – | – | – | – | – | – |
| K of L1H1@3 (query 13) | 0.00 ± 0.00 | -0.91 | -1.95 | -1.04 | -0.02 | +0.02 | +0.01 | -1.05 | – | – | – | – | – | – |
| K of L2H0@3 (query 13) | 0.14 ± 0.10 | +23.72 | +15.91 | -7.81 | +0.14 | +0.10 | -0.04 | -6.33 | -0.31 | -2.99 | -0.03 | – | – | – |
| K of L2H1@3 (query 13) | 0.02 ± 0.02 | +16.07 | +10.09 | -5.98 | +0.09 | -0.04 | -0.09 | -4.51 | -1.88 | -1.20 | +0.27 | – | – | – |
| K of L3H0@3 (query 13) | 0.00 ± 0.00 | -3.38 | -0.19 | +3.19 | -0.00 | -0.03 | +0.04 | +1.31 | -0.13 | +0.33 | +0.41 | +0.00 | -0.30 | +2.27 |
| K of L3H1@3 (query 13) | 0.00 ± 0.00 | +5.38 | +3.86 | -1.52 | +0.02 | +0.01 | -0.01 | +0.96 | +0.07 | -0.01 | +0.51 | -0.00 | -0.12 | -2.93 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@5 (query 13)**: node patch 0.53 ± 0.07; attention score +3.52 in the original, +26.58 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.89 ± 0.50 | +21% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.66 ± 0.17 | +3% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +12.63 ± 0.68 | +55% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.61 ± 0.39 | +29% |

**K of L2H1@5 (query 13)**: node patch 0.20 ± 0.07; attention score +6.19 in the original, +16.28 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.20 ± 0.31 | +12% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.57 ± 0.21 | +6% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.67 ± 0.30 | +56% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.14 ± 0.30 | +41% |

**MLP2@13**: node patch 0.20 ± 0.04.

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
| L2H0 | 0.09 ± 0.02 | none | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.08 ± 0.02 | none | 1.00 / 0.00 / 0.00 |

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
| L2H0 | 0.38 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.31 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.19 ± 0.04 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@5 (query 13): 0.53 ± 0.07
- K of L2H1@5 (query 13): 0.20 ± 0.07
- MLP2@13: 0.20 ± 0.04
- MLP3@13: 0.98 ± 0.00
  - edge from L2H0: 0.38 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 16 below 0.2
    - K of L2H0@5 (query 13): 0.53 ± 0.07 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.31 ± 0.04; it becomes 17 receivers (6 new, 11 already in the exploration), 16 below 0.2
    - K of L2H1@5 (query 13): 0.20 ± 0.07 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): K of L2H1@5 (query 13) 0.203 (reaches it); MLP2@13 0.200 (reaches it).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.9e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_bare_adj_into_verb_offset0_m2](paths_C1-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C1-trained_bare_adj_into_verb_offset0_m2_edges](paths_C1-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 5)

Unpatched value of the measurement before it is normalized: -8.98 ± 0.05 in the original, +9.67 ± 0.08 in the counterfactual. Source positions: 3 (swapped word), 4, 5 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@5 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@5 | 0 | initial | 0.97 ± 0.01 | carries | – |
| V of L0H0@3 (query 5) | 0 | initial | 0.96 ± 0.01 | carries | – |
| MLP2@5 | 0 | initial | 0.75 ± 0.03 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.02 ± 0.04 | 0.00 ± 0.00 | 0.18 ± 0.22 | 0.96 ± 0.01 | 0.00 ± 0.01 | 0.97 ± 0.01 | 0.97 ± 0.01 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.08 | 0.00 ± 0.00 | 0.04 ± 0.08 | 0.01 ± 0.01 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.08 ± 0.01 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.96 ± 0.01 | carries | – |
| L0H1: Q, and K and V at every source position | 7 | 0.00 ± 0.01 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.02 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.03 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.04 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 5) | 0.02 ± 0.04 | +0.02 | -0.40 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 5) | 0.00 ± 0.00 | +0.37 | -0.22 | -0.59 | -0.59 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 5) | 0.00 ± 0.00 | -0.10 | -1.55 | -1.44 | -0.02 | -0.02 | +0.04 | -1.45 | – | – | – | – | – | – |
| K of L1H1@3 (query 5) | 0.00 ± 0.00 | -2.21 | -5.35 | -3.14 | -0.03 | -0.02 | +0.01 | -3.12 | – | – | – | – | – | – |
| K of L2H0@3 (query 5) | 0.00 ± 0.00 | -2.47 | -10.87 | -8.40 | +0.02 | -0.33 | -0.08 | -3.44 | -4.05 | +0.00 | -1.10 | – | – | – |
| K of L2H1@3 (query 5) | 0.00 ± 0.00 | +1.56 | -3.51 | -5.07 | +0.05 | +0.00 | +0.06 | -0.65 | -2.74 | +0.11 | -3.11 | – | – | – |
| K of L3H0@3 (query 5) | 0.00 ± 0.00 | +8.48 | -3.70 | -12.18 | +0.01 | -0.10 | +0.06 | -3.28 | -1.86 | +0.22 | -1.39 | -0.00 | +0.05 | -8.73 |
| K of L3H1@3 (query 5) | 0.00 ± 0.00 | +1.14 | -3.83 | -4.98 | -0.03 | -0.05 | -0.01 | -1.13 | +1.08 | +0.17 | -0.49 | -0.00 | +0.13 | -5.20 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@3 (query 5)**: node patch 0.96 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.96 ± 0.01 | carries | – |

**MLP0@5**: node patch 0.97 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.95 ± 0.01 | carries | – |
| L0H1 | 0.00 ± 0.01 | none | – |

**MLP2@5**: node patch 0.75 ± 0.03.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.06 ± 0.03 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.02 ± 0.02 | none | – |
| L2H0 | 0.02 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@5**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.06 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.84 ± 0.03 | carries | – |
| L3H0 | 0.04 ± 0.01 | none | – |
| L3H1 | -0.01 ± 0.00 | none | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@3 (query 5): 0.96 ± 0.01
  - edge from emb: 0.96 ± 0.01; a path ends here
- MLP0@5: 0.97 ± 0.01
  - edge from L0H0: 0.95 ± 0.01; it becomes 13 receivers (6 new, 7 already in the exploration), 12 below 0.2
    - V of L0H0@3 (query 5): 0.96 ± 0.01 (already in the exploration: an initial receiver)
- MLP2@5: 0.75 ± 0.03
- MLP3@5: 0.98 ± 0.00
  - edge from MLP2: 0.84 ± 0.03; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@5: 0.75 ± 0.03 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.2e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.92 ± 2.70 in the original, +15.84 ± 2.76 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 16 (`<sep>`), 17 (head-final word), 19 (reading position). 108 initial receivers.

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
| 2 | the shared verb (position 6) | 0.12 ± 0.08 | 0.06 ± 0.06 | 0.47 ± 0.16 | 0.01 ± 0.02 | 0.00 ± 0.02 | 0.02 ± 0.02 | 0.48 ± 0.16 |
| 2 | the swapped word (position 4) | 0.00 ± 0.01 | 0.01 ± 0.03 | 0.02 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.08 |
| 3 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.45 ± 0.17 | partial | 0.05 / 0.05 / 0.91 |
| All layers: K and V of all heads at the swapped word | 16 | 0.44 ± 0.14 | partial | 0.70 / 0.30 / 0.00 |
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
| L2H0: Q, and K and V at every source position | 13 | 0.53 ± 0.04 | carries | 0.20 / 0.80 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.43 ± 0.05 | partial | 0.91 / 0.09 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 19) | 0.00 ± 0.00 | +0.01 | +0.01 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 19) | 0.00 ± 0.00 | -0.12 | -0.12 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 19) | 0.00 ± 0.00 | +0.19 | +0.40 | +0.21 | +0.00 | -0.01 | +0.00 | +0.22 | – | – | – | – | – | – |
| K of L1H1@6 (query 19) | 0.00 ± 0.00 | -0.28 | +0.54 | +0.82 | -0.00 | -0.02 | +0.00 | +0.84 | – | – | – | – | – | – |
| K of L2H0@6 (query 19) | 0.12 ± 0.08 | +26.10 | +4.36 | -21.74 | +0.00 | -0.02 | -0.01 | -3.69 | -0.28 | -11.36 | -4.15 | – | – | – |
| K of L2H1@6 (query 19) | 0.06 ± 0.06 | +15.00 | +6.16 | -8.84 | -0.00 | +0.03 | -0.00 | +0.01 | -0.44 | -4.48 | -2.32 | – | – | – |
| K of L3H0@6 (query 19) | 0.00 ± 0.00 | -2.61 | -2.92 | -0.32 | -0.00 | +0.02 | +0.01 | +0.07 | +0.02 | -0.56 | +0.23 | +0.37 | -0.32 | -0.65 |
| K of L3H1@6 (query 19) | 0.00 ± 0.00 | +2.27 | -0.20 | -2.46 | +0.00 | +0.01 | +0.01 | -1.36 | -0.17 | -0.74 | -0.37 | +0.20 | -0.00 | +0.61 |
| K of L0H0@4 (query 19) | 0.00 ± 0.00 | -0.40 | +0.02 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 19) | 0.00 ± 0.00 | -0.07 | -0.11 | -0.03 | -0.03 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 19) | 0.00 ± 0.00 | -1.26 | +0.21 | +1.47 | +0.01 | -0.01 | -0.00 | +1.48 | – | – | – | – | – | – |
| K of L1H1@4 (query 19) | 0.00 ± 0.00 | -2.04 | -0.83 | +1.21 | +0.01 | -0.02 | -0.01 | +1.23 | – | – | – | – | – | – |
| K of L2H0@4 (query 19) | 0.00 ± 0.01 | +13.58 | +22.97 | +9.40 | -0.09 | -0.01 | +0.01 | +8.09 | -0.44 | +1.49 | -0.48 | – | – | – |
| K of L2H1@4 (query 19) | 0.01 ± 0.03 | +8.23 | +14.62 | +6.39 | -0.05 | +0.07 | +0.04 | +3.87 | +0.84 | +0.64 | +0.16 | – | – | – |
| K of L3H0@4 (query 19) | 0.00 ± 0.00 | -0.45 | -2.60 | -2.15 | -0.00 | +0.02 | -0.02 | -0.15 | +0.20 | -0.15 | -0.10 | -0.00 | +0.11 | -1.84 |
| K of L3H1@4 (query 19) | 0.00 ± 0.00 | +3.30 | +3.51 | +0.21 | -0.02 | +0.02 | +0.02 | -1.18 | -0.27 | -0.03 | -0.37 | +0.00 | -0.04 | +2.43 |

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
| L2H0 | 0.32 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.26 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.16 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@19: 0.98 ± 0.00
  - edge from L2H0: 0.32 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2
  - edge from L2H1: 0.26 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 21 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_det_verb_into_adj_offset0_m2](paths_C1-trained_det_verb_into_adj_offset0_m2.png)

![paths_C1-trained_det_verb_into_adj_offset0_m2_edges](paths_C1-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: +9.69 ± 0.08 in the original, -9.01 ± 0.05 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP3@6 | 0 | initial | 1.00 ± 0.00 | carries | – |
| MLP2@6 | 0 | initial | 0.61 ± 0.03 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.31 ± 0.35 | 1.00 ± 0.00 |
| 1 | the swapped word (position 4) | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.03 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.85 ± 0.28 | carries | – |
| L0H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.05 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.04 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.02 ± 0.00 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | -0.39 | +0.03 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | -0.13 | +0.40 | +0.53 | +0.53 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | -0.01 ± 0.00 | -1.54 | +0.45 | +2.00 | +0.01 | +0.01 | -0.03 | +2.01 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | -5.25 | -1.08 | +4.17 | +0.02 | +0.04 | -0.01 | +4.10 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | +8.76 | +3.60 | -5.15 | +0.04 | -0.11 | +0.07 | -2.34 | -2.20 | -1.20 | +0.57 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | +2.89 | +4.56 | +1.67 | -0.04 | -0.04 | +0.07 | +0.11 | +2.37 | -0.34 | -0.82 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | +4.76 | +4.87 | +0.11 | +0.02 | +0.09 | -0.09 | -2.90 | +1.51 | -0.07 | -1.80 | +0.00 | +0.01 | +3.79 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | +3.42 | +4.51 | +1.09 | +0.03 | +0.01 | +0.02 | +0.61 | -0.37 | +0.02 | -1.39 | +0.00 | -0.03 | +2.49 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.84 ± 0.29 | carries | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@6**: node patch 0.61 ± 0.03.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.03 ± 0.01 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.00 | none | – |
| L2H0 | 0.00 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@6**: node patch 1.00 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.06 ± 0.00 | none | – |
| L2H0 | -0.06 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.61 ± 0.02 | carries | – |
| L3H0 | 0.01 ± 0.00 | none | – |
| L3H1 | -0.02 ± 0.00 | none | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@6: 1.00 ± 0.00
  - edge from L0H0: 0.84 ± 0.29; it becomes 15 receivers (8 new, 7 already in the exploration), 15 below 0.2
- MLP2@6: 0.61 ± 0.03
- MLP3@6: 1.00 ± 0.00
  - edge from MLP2: 0.61 ± 0.02; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@6: 0.61 ± 0.03 (already in the exploration: an initial receiver)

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

Unpatched value of the measurement before it is normalized: +15.84 ± 2.76 in the original, -15.92 ± 2.70 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb), 15 (`<sep>`), 16 (head-final word), 17 (reading position). 108 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@17 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H0@6 (query 17) | 0 | initial | 0.53 ± 0.06 | carries | 0.30 / 0.70 / 0.00 |
| K of L2H1@6 (query 17) | 0 | initial | 0.30 ± 0.06 | partial | 1.00 / 0.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 6) | 0.53 ± 0.06 | 0.30 ± 0.06 | 0.91 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.94 ± 0.04 |
| 2 | the swapped word (position 4) | 0.10 ± 0.08 | 0.02 ± 0.02 | 0.23 ± 0.14 | 0.16 ± 0.13 | 0.12 ± 0.09 | 0.49 ± 0.20 | 0.50 ± 0.15 |
| 3 | the shared verb (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.96 ± 0.02 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.50 ± 0.15 | partial | 0.02 / 0.02 / 0.97 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 13 | 0.57 ± 0.04 | carries | 0.11 / 0.89 / 0.00 |
| L2H1: Q, and K and V at every source position | 13 | 0.47 ± 0.04 | partial | 0.75 / 0.25 / 0.00 |
| L3H0: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 13 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 108 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 6) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 17) | 0.00 ± 0.00 | +0.01 | +0.01 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 17) | 0.00 ± 0.00 | -0.19 | -0.19 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 17) | 0.00 ± 0.00 | +0.35 | +0.17 | -0.17 | -0.00 | +0.01 | +0.00 | -0.18 | – | – | – | – | – | – |
| K of L1H1@6 (query 17) | 0.00 ± 0.00 | +0.61 | -0.24 | -0.85 | -0.00 | +0.02 | -0.00 | -0.87 | – | – | – | – | – | – |
| K of L2H0@6 (query 17) | 0.53 ± 0.06 | +3.50 | +27.42 | +23.92 | -0.00 | +0.05 | +0.02 | +5.10 | +0.70 | +12.66 | +6.69 | – | – | – |
| K of L2H1@6 (query 17) | 0.30 ± 0.06 | +5.53 | +16.16 | +10.63 | -0.00 | -0.02 | +0.01 | +0.92 | +0.76 | +5.80 | +4.29 | – | – | – |
| K of L3H0@6 (query 17) | 0.00 ± 0.00 | -3.61 | -2.74 | +0.87 | +0.00 | -0.03 | -0.01 | -0.30 | -0.01 | +0.97 | -0.47 | -0.54 | +0.24 | +0.37 |
| K of L3H1@6 (query 17) | 0.00 ± 0.00 | +0.03 | +2.93 | +2.90 | -0.00 | -0.02 | -0.01 | +1.67 | +0.20 | +1.01 | +0.75 | +0.05 | +0.24 | -0.54 |
| K of L0H0@4 (query 17) | 0.00 ± 0.00 | +0.03 | -0.38 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 17) | 0.00 ± 0.00 | -0.17 | -0.05 | +0.12 | +0.12 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 17) | 0.00 ± 0.00 | +0.19 | -1.32 | -1.51 | -0.01 | +0.01 | +0.01 | -1.51 | – | – | – | – | – | – |
| K of L1H1@4 (query 17) | 0.00 ± 0.00 | -0.82 | -2.16 | -1.35 | -0.02 | +0.02 | +0.01 | -1.36 | – | – | – | – | – | – |
| K of L2H0@4 (query 17) | 0.10 ± 0.08 | +23.30 | +15.44 | -7.87 | +0.14 | +0.09 | -0.01 | -8.01 | +0.15 | -1.64 | +0.54 | – | – | – |
| K of L2H1@4 (query 17) | 0.02 ± 0.02 | +14.86 | +9.18 | -5.68 | +0.09 | -0.03 | -0.06 | -4.92 | -1.09 | -0.75 | +0.32 | – | – | – |
| K of L3H0@4 (query 17) | 0.00 ± 0.00 | -3.05 | -0.54 | +2.51 | -0.00 | -0.04 | +0.03 | +0.64 | -0.20 | +0.17 | +0.32 | +0.00 | -0.15 | +2.12 |
| K of L3H1@4 (query 17) | 0.00 ± 0.00 | +4.12 | +3.42 | -0.69 | +0.02 | -0.01 | -0.02 | +1.30 | +0.06 | +0.05 | +0.61 | -0.00 | -0.19 | -2.35 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@6 (query 17)**: node patch 0.53 ± 0.06; attention score +3.50 in the original, +27.42 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.10 ± 0.51 | +21% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.70 ± 0.14 | +3% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +12.66 ± 0.67 | +53% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.69 ± 0.39 | +28% |

**K of L2H1@6 (query 17)**: node patch 0.30 ± 0.06; attention score +5.53 in the original, +16.16 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.02 ± 0.00 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.01 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.92 ± 0.32 | +9% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.76 ± 0.20 | +7% |
| L1H1 | 0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.80 ± 0.31 | +55% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.29 ± 0.30 | +40% |

**MLP3@17**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.36 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.29 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.17 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@6 (query 17): 0.53 ± 0.06
- K of L2H1@6 (query 17): 0.30 ± 0.06
- MLP3@17: 0.98 ± 0.00
  - edge from L2H0: 0.36 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 20 below 0.2
    - K of L2H0@6 (query 17): 0.53 ± 0.06 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.29 ± 0.04; it becomes 21 receivers (8 new, 13 already in the exploration), 20 below 0.2
    - K of L2H1@6 (query 17): 0.30 ± 0.06 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C1-trained_det_adj_into_verb_offset0_m2](paths_C1-trained_det_adj_into_verb_offset0_m2.png)

![paths_C1-trained_det_adj_into_verb_offset0_m2_edges](paths_C1-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 6)

Unpatched value of the measurement before it is normalized: -9.01 ± 0.05 in the original, +9.69 ± 0.08 in the counterfactual. Source positions: 4 (swapped word), 5, 6 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@6 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@6 | 0 | initial | 0.98 ± 0.01 | carries | – |
| V of L0H0@4 (query 6) | 0 | initial | 0.96 ± 0.02 | carries | – |
| MLP2@6 | 0 | initial | 0.70 ± 0.03 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.03 | 0.96 ± 0.02 | 0.00 ± 0.00 | 0.98 ± 0.01 | 0.98 ± 0.01 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.07 ± 0.01 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.97 ± 0.02 | carries | – |
| L0H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | -0.03 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.04 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.01 ± 0.00 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 6) | 0.00 ± 0.00 | +0.03 | -0.39 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 6) | 0.00 ± 0.00 | +0.40 | -0.13 | -0.53 | -0.53 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 6) | 0.00 ± 0.00 | -0.27 | -1.66 | -1.39 | -0.02 | -0.02 | +0.04 | -1.40 | – | – | – | – | – | – |
| K of L1H1@4 (query 6) | 0.00 ± 0.00 | -1.90 | -5.11 | -3.21 | -0.03 | -0.01 | +0.01 | -3.19 | – | – | – | – | – | – |
| K of L2H0@4 (query 6) | 0.00 ± 0.00 | -1.88 | -11.39 | -9.51 | +0.03 | -0.32 | -0.10 | -4.85 | -3.17 | -0.36 | -1.27 | – | – | – |
| K of L2H1@4 (query 6) | 0.00 ± 0.00 | +1.57 | -4.02 | -5.59 | +0.05 | +0.00 | +0.04 | -0.65 | -2.24 | -0.04 | -3.71 | – | – | – |
| K of L3H0@4 (query 6) | 0.00 ± 0.00 | +8.15 | -4.21 | -12.36 | +0.01 | -0.09 | +0.03 | -3.24 | -1.48 | +0.19 | -1.54 | +0.00 | +0.10 | -8.66 |
| K of L3H1@4 (query 6) | 0.00 ± 0.00 | +2.01 | -4.29 | -6.30 | -0.03 | -0.05 | +0.00 | -1.26 | +0.86 | +0.08 | -0.64 | -0.00 | +0.22 | -6.24 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@4 (query 6)**: node patch 0.96 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.96 ± 0.02 | carries | – |

**MLP0@6**: node patch 0.98 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.96 ± 0.02 | carries | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@6**: node patch 0.70 ± 0.03.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.05 ± 0.02 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.00 ± 0.01 | none | – |
| L2H0 | 0.02 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@6**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.03 ± 0.00 | none | – |
| L2H0 | 0.04 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.77 ± 0.03 | carries | – |
| L3H0 | 0.03 ± 0.01 | none | – |
| L3H1 | 0.00 ± 0.00 | none | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@4 (query 6): 0.96 ± 0.02
  - edge from emb: 0.96 ± 0.02; a path ends here
- MLP0@6: 0.98 ± 0.01
  - edge from L0H0: 0.96 ± 0.02; it becomes 15 receivers (8 new, 7 already in the exploration), 14 below 0.2
    - V of L0H0@4 (query 6): 0.96 ± 0.02 (already in the exploration: an initial receiver)
- MLP2@6: 0.70 ± 0.03
- MLP3@6: 0.98 ± 0.00
  - edge from MLP2: 0.77 ± 0.03; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@6: 0.70 ± 0.03 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.99 ± 2.72 in the original, +15.85 ± 2.73 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 12 (`<sep>`), 13 (head-final word), 14 (head-final word), 16 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@16 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.08 ± 0.06 | 0.08 ± 0.07 | 0.47 ± 0.19 | 0.01 ± 0.02 | 0.00 ± 0.02 | 0.02 ± 0.03 | 0.47 ± 0.19 |
| 2 | the swapped word (position 3) | 0.00 ± 0.02 | 0.09 ± 0.08 | 0.18 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.50 ± 0.13 |
| 3 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.44 ± 0.18 | partial | 0.12 / 0.03 / 0.84 |
| All layers: K and V of all heads at the swapped word | 16 | 0.71 ± 0.14 | carries | 0.08 / 0.92 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.48 ± 0.05 | partial | 0.59 / 0.41 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.39 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 16) | 0.00 ± 0.00 | +0.00 | +0.00 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 16) | 0.00 ± 0.00 | -0.12 | -0.12 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 16) | 0.00 ± 0.00 | +0.03 | -0.05 | -0.08 | +0.00 | -0.01 | +0.00 | -0.07 | – | – | – | – | – | – |
| K of L1H1@7 (query 16) | 0.00 ± 0.00 | -0.22 | +0.47 | +0.70 | +0.00 | -0.01 | +0.00 | +0.71 | – | – | – | – | – | – |
| K of L2H0@7 (query 16) | 0.08 ± 0.06 | +30.48 | +10.67 | -19.81 | +0.00 | -0.04 | -0.02 | -4.11 | +0.87 | -8.43 | -5.55 | – | – | – |
| K of L2H1@7 (query 16) | 0.08 ± 0.07 | +18.69 | +10.90 | -7.79 | -0.00 | +0.03 | -0.01 | +0.86 | -0.41 | -3.78 | -2.94 | – | – | – |
| K of L3H0@7 (query 16) | 0.00 ± 0.00 | -1.53 | -4.49 | -2.95 | -0.00 | +0.00 | +0.00 | +0.23 | -0.12 | -0.34 | -0.23 | +0.10 | -0.64 | -1.91 |
| K of L3H1@7 (query 16) | 0.00 ± 0.00 | +1.48 | +2.27 | +0.79 | -0.00 | -0.01 | +0.00 | -0.74 | -0.22 | -0.40 | +0.12 | +0.14 | +0.15 | +1.97 |
| K of L0H0@3 (query 16) | 0.00 ± 0.00 | -0.40 | +0.01 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 16) | 0.00 ± 0.00 | -0.05 | -0.08 | -0.03 | -0.03 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 16) | 0.00 ± 0.00 | -1.37 | +0.06 | +1.43 | +0.01 | -0.01 | -0.01 | +1.45 | – | – | – | – | – | – |
| K of L1H1@3 (query 16) | 0.00 ± 0.00 | -2.36 | -1.00 | +1.36 | +0.01 | -0.02 | -0.01 | +1.37 | – | – | – | – | – | – |
| K of L2H0@3 (query 16) | 0.00 ± 0.02 | +20.82 | +28.96 | +8.14 | -0.10 | -0.02 | -0.02 | +5.02 | -0.18 | +1.45 | +0.07 | – | – | – |
| K of L2H1@3 (query 16) | 0.09 ± 0.08 | +13.46 | +21.10 | +7.64 | -0.04 | +0.11 | +0.01 | +3.61 | +1.95 | +0.29 | -0.07 | – | – | – |
| K of L3H0@3 (query 16) | 0.00 ± 0.00 | -1.08 | -2.91 | -1.83 | +0.00 | +0.00 | -0.03 | +0.38 | -0.15 | -0.17 | +0.02 | -0.00 | +0.18 | -1.89 |
| K of L3H1@3 (query 16) | 0.00 ± 0.00 | +2.41 | +4.33 | +1.92 | -0.00 | -0.01 | +0.00 | -0.89 | -0.36 | +0.13 | -0.24 | +0.00 | -0.08 | +3.54 |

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
| L2H0 | 0.33 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.26 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.13 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@16: 0.98 ± 0.00
  - edge from L2H0: 0.33 ± 0.04; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2
  - edge from L2H1: 0.26 ± 0.04; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_bare_verb_into_adj_offset0_m2](paths_C2-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C2-trained_bare_verb_into_adj_offset0_m2_edges](paths_C2-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: +8.27 ± 0.06 in the original, -8.84 ± 0.07 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@7 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@7 | 0 | initial | 0.99 ± 0.02 | carries | – |
| MLP2@7 | 0 | initial | 0.41 ± 0.09 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.08 | 0.00 ± 0.00 | 0.16 ± 0.24 | 0.99 ± 0.02 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.01 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.02 ± 0.13 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.63 ± 0.40 | carries | – |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.03 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 11 | -0.04 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.01 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 11 | -0.03 ± 0.01 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.00 ± 0.00 | -0.41 | +0.02 | +0.43 | +0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.00 | -0.20 | +0.34 | +0.54 | +0.54 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | -1.65 | +0.71 | +2.37 | +0.01 | +0.02 | -0.04 | +2.38 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | -5.25 | -1.07 | +4.18 | +0.02 | +0.05 | -0.03 | +4.10 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | -5.92 | -14.97 | -9.05 | +0.01 | -0.12 | +0.07 | -6.94 | -1.40 | -2.57 | +2.50 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -8.31 | -1.36 | +6.95 | -0.06 | -0.01 | +0.08 | +0.93 | +3.83 | +0.01 | +1.53 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.00 | +5.01 | +9.97 | +4.96 | -0.01 | +0.01 | -0.06 | -0.09 | +0.74 | +0.22 | +0.30 | +0.00 | +0.01 | +2.77 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | +4.76 | +5.28 | +0.51 | +0.03 | -0.00 | +0.04 | +1.64 | -0.37 | +0.02 | -1.59 | +0.00 | +0.16 | +0.76 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@7**: node patch 0.99 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.62 ± 0.40 | carries | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@7**: node patch 0.41 ± 0.09.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.06 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | -0.03 ± 0.01 | none | – |
| L2H0 | -0.04 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@7**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.05 ± 0.01 | none | – |
| L2H0 | -0.05 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.55 ± 0.03 | carries | – |
| L3H0 | 0.01 ± 0.01 | none | – |
| L3H1 | -0.03 ± 0.01 | none | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@7: 0.99 ± 0.02
  - edge from L0H0: 0.62 ± 0.40; it becomes 17 receivers (6 new, 11 already in the exploration), 17 below 0.2
- MLP2@7: 0.41 ± 0.09
- MLP3@7: 0.99 ± 0.00
  - edge from MLP2: 0.55 ± 0.03; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@7: 0.41 ± 0.09 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.2e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.85 ± 2.73 in the original, -15.99 ± 2.72 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb), 11 (`<sep>`), 12 (head-final word), 13 (head-final word), 14 (reading position). 156 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@14 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H0@7 (query 14) | 0 | initial | 0.46 ± 0.11 | partial | 0.64 / 0.36 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| 1 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 7) | 0.46 ± 0.11 | 0.02 ± 0.01 | 0.52 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.53 ± 0.12 |
| 2 | the swapped word (position 3) | 0.08 ± 0.06 | 0.06 ± 0.04 | 0.29 ± 0.13 | 0.20 ± 0.14 | 0.14 ± 0.10 | 0.49 ± 0.19 | 0.53 ± 0.15 |
| 3 | the shared verb (position 7) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.53 ± 0.11 | carries | 0.31 / 0.69 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.52 ± 0.14 | carries | 0.03 / 0.06 / 0.91 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 32 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 19 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 19 | 0.61 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 19 | 0.52 ± 0.05 | carries | 0.39 / 0.61 / 0.00 |
| L3H0: Q, and K and V at every source position | 19 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 19 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 156 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 7) and to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@7 (query 14) | 0.00 ± 0.00 | +0.02 | +0.02 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@7 (query 14) | 0.00 ± 0.00 | -0.13 | -0.13 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@7 (query 14) | 0.00 ± 0.00 | -0.05 | +0.03 | +0.08 | -0.00 | +0.01 | +0.00 | +0.07 | – | – | – | – | – | – |
| K of L1H1@7 (query 14) | 0.00 ± 0.00 | +0.48 | -0.19 | -0.67 | -0.00 | +0.01 | -0.00 | -0.68 | – | – | – | – | – | – |
| K of L2H0@7 (query 14) | 0.46 ± 0.11 | +10.42 | +29.80 | +19.38 | -0.00 | +0.05 | +0.02 | +5.15 | -0.82 | +9.42 | +7.77 | – | – | – |
| K of L2H1@7 (query 14) | 0.02 ± 0.01 | +10.34 | +17.74 | +7.40 | +0.00 | -0.03 | +0.01 | -0.24 | +0.22 | +4.39 | +4.42 | – | – | – |
| K of L3H0@7 (query 14) | 0.00 ± 0.00 | -3.87 | -1.61 | +2.26 | -0.00 | -0.01 | -0.01 | -0.58 | +0.10 | +0.49 | +0.05 | +0.05 | +0.70 | +1.27 |
| K of L3H1@7 (query 14) | 0.00 ± 0.00 | +2.70 | +2.87 | +0.17 | -0.00 | +0.00 | -0.01 | +1.04 | +0.32 | +0.60 | +0.43 | +0.27 | -0.03 | -2.15 |
| K of L0H0@3 (query 14) | 0.00 ± 0.00 | +0.02 | -0.40 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 14) | 0.00 ± 0.00 | -0.09 | -0.03 | +0.06 | +0.06 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 14) | 0.00 ± 0.00 | +0.07 | -1.36 | -1.44 | -0.01 | +0.01 | +0.02 | -1.45 | – | – | – | – | – | – |
| K of L1H1@3 (query 14) | 0.00 ± 0.00 | -0.96 | -2.31 | -1.35 | -0.02 | +0.02 | +0.01 | -1.36 | – | – | – | – | – | – |
| K of L2H0@3 (query 14) | 0.08 ± 0.06 | +27.96 | +20.31 | -7.65 | +0.18 | +0.11 | +0.00 | -5.46 | -2.00 | -1.78 | -0.96 | – | – | – |
| K of L2H1@3 (query 14) | 0.06 ± 0.04 | +20.26 | +12.44 | -7.82 | +0.09 | -0.07 | -0.03 | -4.75 | -3.94 | -0.26 | -0.84 | – | – | – |
| K of L3H0@3 (query 14) | 0.00 ± 0.00 | -1.93 | -0.85 | +1.08 | -0.01 | -0.02 | +0.03 | -0.32 | -0.06 | +0.25 | -0.17 | +0.00 | -0.24 | +1.64 |
| K of L3H1@3 (query 14) | 0.00 ± 0.00 | +5.52 | +3.01 | -2.51 | +0.01 | +0.02 | -0.01 | +0.50 | -0.05 | -0.11 | +0.38 | -0.00 | -0.13 | -3.40 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@7 (query 14)**: node patch 0.46 ± 0.11; attention score +10.42 in the original, +29.80 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.05 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.15 ± 0.58 | +27% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.82 ± 0.37 | -4% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +9.42 ± 0.86 | +49% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +7.77 ± 0.68 | +40% |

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
| L2H0 | 0.41 ± 0.04 | partial | 0.98 / 0.02 / 0.00 |
| L2H1 | 0.33 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.14 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@7 (query 14): 0.46 ± 0.11
- MLP3@14: 0.98 ± 0.00
  - edge from L2H0: 0.41 ± 0.04; it becomes 25 receivers (6 new, 19 already in the exploration), 24 below 0.2
    - K of L2H0@7 (query 14): 0.46 ± 0.11 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.33 ± 0.05; it becomes 25 receivers (6 new, 19 already in the exploration), 25 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): V of L2H0@3 (query 14) 0.199 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.6e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_bare_adj_into_verb_offset0_m2](paths_C2-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C2-trained_bare_adj_into_verb_offset0_m2_edges](paths_C2-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 7)

Unpatched value of the measurement before it is normalized: -8.84 ± 0.07 in the original, +8.27 ± 0.06 in the counterfactual. Source positions: 3 (swapped word), 4, 5, 6, 7 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@7 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP0@7 | 0 | initial | 0.98 ± 0.01 | carries | – |
| V of L0H0@3 (query 7) | 0 | initial | 0.94 ± 0.02 | carries | – |
| MLP2@7 | 0 | initial | 0.42 ± 0.19 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 3) | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.09 ± 0.15 | 0.94 ± 0.02 | 0.00 ± 0.01 | 0.98 ± 0.01 | 0.98 ± 0.01 |
| 1 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 |
| 2 | the swapped word (position 3) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 3) | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.05 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.94 ± 0.02 | carries | – |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.01 | none | – |
| L1H0: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 11 | -0.01 ± 0.02 | none | – |
| L2H1: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.07 ± 0.02 | none | – |
| L3H1: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 3), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@3 (query 7) | 0.01 ± 0.02 | +0.02 | -0.41 | -0.43 | -0.43 | – | – | – | – | – | – | – | – | – |
| K of L0H1@3 (query 7) | 0.00 ± 0.00 | +0.34 | -0.20 | -0.54 | -0.54 | – | – | – | – | – | – | – | – | – |
| K of L1H0@3 (query 7) | 0.00 ± 0.00 | -0.10 | -1.98 | -1.88 | -0.02 | -0.03 | +0.06 | -1.89 | – | – | – | – | – | – |
| K of L1H1@3 (query 7) | 0.00 ± 0.00 | -2.14 | -5.73 | -3.58 | -0.04 | -0.04 | +0.02 | -3.55 | – | – | – | – | – | – |
| K of L2H0@3 (query 7) | 0.00 ± 0.00 | -11.67 | -19.74 | -8.07 | +0.03 | -0.41 | -0.07 | -3.96 | -2.71 | +1.35 | -2.11 | – | – | – |
| K of L2H1@3 (query 7) | 0.00 ± 0.00 | -1.18 | -10.86 | -9.68 | +0.02 | -0.05 | +0.03 | -4.22 | -2.10 | +0.27 | -4.78 | – | – | – |
| K of L3H0@3 (query 7) | 0.00 ± 0.01 | +11.78 | -2.62 | -14.39 | +0.01 | -0.12 | +0.05 | -3.51 | -2.40 | +0.25 | -1.78 | -0.00 | +0.10 | -10.42 |
| K of L3H1@3 (query 7) | 0.00 ± 0.00 | +2.53 | -4.14 | -6.67 | -0.04 | -0.04 | -0.00 | -1.27 | +1.05 | -0.07 | -0.36 | -0.00 | -0.03 | -6.78 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@3 (query 7)**: node patch 0.94 ± 0.02.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.94 ± 0.02 | carries | – |

**MLP0@7**: node patch 0.98 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.94 ± 0.02 | carries | – |
| L0H1 | 0.00 ± 0.01 | none | – |

**MLP2@7**: node patch 0.42 ± 0.19.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.02 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.05 ± 0.02 | none | – |
| L2H0 | 0.01 ± 0.02 | none | – |
| L2H1 | -0.02 ± 0.01 | none | – |

**MLP3@7**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.01 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.02 ± 0.01 | none | – |
| L2H0 | 0.08 ± 0.02 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.80 ± 0.10 | carries | – |
| L3H0 | 0.07 ± 0.02 | none | – |
| L3H1 | -0.01 ± 0.01 | none | – |

The recursion (depth at most 4) reached 6 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@3 (query 7): 0.94 ± 0.02
  - edge from emb: 0.94 ± 0.02; a path ends here
- MLP0@7: 0.98 ± 0.01
  - edge from L0H0: 0.94 ± 0.02; it becomes 17 receivers (6 new, 11 already in the exploration), 16 below 0.2
    - V of L0H0@3 (query 7): 0.94 ± 0.02 (already in the exploration: an initial receiver)
- MLP2@7: 0.42 ± 0.19
- MLP3@7: 0.98 ± 0.00
  - edge from MLP2: 0.80 ± 0.10; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@7: 0.42 ± 0.19 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.4e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.98 ± 2.73 in the original, +15.90 ± 2.82 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 14 (`<sep>`), 15 (head-final word), 16 (head-final word), 17 (head-final word), 19 (reading position). 172 initial receivers.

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
| 2 | the shared verb (position 8) | 0.08 ± 0.06 | 0.03 ± 0.04 | 0.34 ± 0.16 | 0.01 ± 0.02 | 0.00 ± 0.01 | 0.02 ± 0.02 | 0.33 ± 0.16 |
| 2 | the swapped word (position 4) | 0.00 ± 0.02 | 0.09 ± 0.08 | 0.14 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.46 ± 0.13 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.28 ± 0.16 | partial | 0.55 / 0.00 / 0.45 |
| All layers: K and V of all heads at the swapped word | 16 | 0.73 ± 0.14 | carries | 0.08 / 0.92 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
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
| L2H0: Q, and K and V at every source position | 21 | 0.52 ± 0.05 | carries | 0.39 / 0.61 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.42 ± 0.05 | partial | 0.95 / 0.05 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 19) | 0.00 ± 0.00 | -0.00 | -0.00 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 19) | 0.00 ± 0.00 | -0.09 | -0.09 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 19) | 0.00 ± 0.00 | +0.07 | -0.05 | -0.12 | -0.00 | -0.01 | -0.00 | -0.11 | – | – | – | – | – | – |
| K of L1H1@8 (query 19) | 0.00 ± 0.00 | -0.20 | +0.63 | +0.83 | -0.00 | -0.01 | +0.00 | +0.84 | – | – | – | – | – | – |
| K of L2H0@8 (query 19) | 0.08 ± 0.06 | +30.47 | +12.99 | -17.48 | +0.00 | -0.03 | -0.02 | -3.62 | +0.62 | -7.29 | -4.93 | – | – | – |
| K of L2H1@8 (query 19) | 0.03 ± 0.04 | +17.69 | +11.68 | -6.00 | +0.00 | +0.03 | -0.01 | +1.55 | -0.81 | -3.03 | -2.56 | – | – | – |
| K of L3H0@8 (query 19) | 0.00 ± 0.00 | -1.33 | -4.31 | -2.97 | -0.00 | +0.01 | +0.01 | +0.33 | -0.14 | -0.07 | -0.18 | +0.04 | -0.89 | -1.94 |
| K of L3H1@8 (query 19) | 0.00 ± 0.00 | +0.66 | +1.44 | +0.77 | -0.00 | +0.00 | +0.01 | -0.69 | -0.40 | -0.15 | -0.02 | +0.17 | -0.01 | +1.97 |
| K of L0H0@4 (query 19) | 0.00 ± 0.00 | -0.40 | +0.02 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 19) | 0.00 ± 0.00 | -0.07 | -0.11 | -0.03 | -0.03 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 19) | 0.00 ± 0.00 | -1.50 | +0.13 | +1.64 | +0.01 | -0.01 | -0.01 | +1.65 | – | – | – | – | – | – |
| K of L1H1@4 (query 19) | 0.00 ± 0.00 | -2.40 | -0.87 | +1.53 | +0.02 | -0.02 | -0.01 | +1.54 | – | – | – | – | – | – |
| K of L2H0@4 (query 19) | 0.00 ± 0.02 | +19.64 | +28.43 | +8.79 | -0.08 | -0.00 | -0.02 | +8.29 | -0.96 | +1.03 | -0.48 | – | – | – |
| K of L2H1@4 (query 19) | 0.09 ± 0.08 | +12.08 | +19.80 | +7.72 | -0.02 | +0.10 | +0.01 | +5.38 | +0.78 | +0.44 | +0.01 | – | – | – |
| K of L3H0@4 (query 19) | 0.00 ± 0.00 | -1.72 | -2.87 | -1.15 | +0.00 | +0.00 | -0.02 | +0.75 | -0.08 | -0.09 | +0.10 | -0.00 | +0.10 | -1.91 |
| K of L3H1@4 (query 19) | 0.00 ± 0.00 | +1.89 | +3.12 | +1.23 | -0.01 | -0.00 | +0.01 | -1.16 | -0.31 | +0.09 | -0.26 | +0.00 | -0.01 | +3.06 |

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
| L2H0 | 0.36 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.28 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.14 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@19: 0.98 ± 0.00
  - edge from L2H0: 0.36 ± 0.04; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2
  - edge from L2H1: 0.28 ± 0.04; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_det_verb_into_adj_offset0_m2](paths_C2-trained_det_verb_into_adj_offset0_m2.png)

![paths_C2-trained_det_verb_into_adj_offset0_m2_edges](paths_C2-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.25 ± 0.07 in the original, -8.99 ± 0.09 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.90 ± 0.20 | carries | – |
| MLP2@8 | 0 | initial | 0.36 ± 0.10 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.09 ± 0.22 | 0.91 ± 0.19 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.01 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | -0.02 ± 0.09 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.35 ± 0.38 | partial | – |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | 0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 11 | -0.03 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 11 | 0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.02 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 11 | -0.03 ± 0.01 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.00 ± 0.00 | -0.38 | +0.02 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | -0.15 | +0.39 | +0.55 | +0.55 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -1.96 | +0.51 | +2.47 | +0.01 | +0.01 | -0.04 | +2.49 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | -5.20 | -0.83 | +4.37 | +0.02 | +0.05 | -0.02 | +4.29 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | -3.30 | -10.81 | -7.52 | +0.01 | -0.12 | +0.05 | -6.57 | -1.38 | -1.73 | +2.52 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -6.68 | -1.06 | +5.62 | -0.07 | -0.03 | +0.07 | -0.14 | +3.52 | -0.17 | +1.85 | – | – | – |
| K of L3H0@4 (query 8) | 0.00 ± 0.00 | +4.64 | +7.34 | +2.70 | -0.01 | -0.01 | -0.06 | +0.00 | +0.51 | +0.13 | +0.25 | -0.00 | -0.02 | +1.44 |
| K of L3H1@4 (query 8) | 0.00 ± 0.00 | +5.20 | +4.76 | -0.43 | +0.03 | -0.01 | +0.04 | +1.62 | -0.38 | -0.03 | -1.71 | +0.00 | +0.24 | +0.11 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@8**: node patch 0.90 ± 0.20.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.34 ± 0.37 | partial | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@8**: node patch 0.36 ± 0.10.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.06 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | -0.03 ± 0.01 | none | – |
| L2H0 | -0.04 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.04 ± 0.01 | none | – |
| L2H0 | -0.05 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.54 ± 0.04 | carries | – |
| L3H0 | 0.02 ± 0.00 | none | – |
| L3H1 | -0.03 ± 0.01 | none | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@8: 0.90 ± 0.20
  - edge from L0H0: 0.34 ± 0.37; it becomes 19 receivers (8 new, 11 already in the exploration), 19 below 0.2
- MLP2@8: 0.36 ± 0.10
- MLP3@8: 0.99 ± 0.00
  - edge from MLP2: 0.54 ± 0.04; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.36 ± 0.10 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.90 ± 2.82 in the original, -15.98 ± 2.73 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb), 13 (`<sep>`), 14 (head-final word), 15 (head-final word), 16 (head-final word), 17 (reading position). 172 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@17 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H0@8 (query 17) | 0 | initial | 0.53 ± 0.08 | carries | 0.30 / 0.70 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.53 ± 0.08 | 0.03 ± 0.02 | 0.61 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.62 ± 0.09 |
| 2 | the swapped word (position 4) | 0.09 ± 0.06 | 0.08 ± 0.05 | 0.37 ± 0.15 | 0.16 ± 0.13 | 0.11 ± 0.09 | 0.49 ± 0.19 | 0.58 ± 0.15 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.62 ± 0.09 | carries | 0.06 / 0.94 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.56 ± 0.14 | carries | 0.00 / 0.09 / 0.91 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the head-final words before the noun | 48 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 21 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 21 | 0.58 ± 0.05 | carries | 0.00 / 1.00 / 0.00 |
| L2H1: Q, and K and V at every source position | 21 | 0.48 ± 0.06 | partial | 0.61 / 0.39 / 0.00 |
| L3H0: Q, and K and V at every source position | 21 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 21 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 172 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 17) | 0.00 ± 0.00 | +0.00 | +0.00 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 17) | 0.00 ± 0.00 | -0.15 | -0.15 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 17) | 0.00 ± 0.00 | -0.11 | -0.01 | +0.10 | -0.00 | +0.01 | +0.00 | +0.09 | – | – | – | – | – | – |
| K of L1H1@8 (query 17) | 0.00 ± 0.00 | +0.54 | -0.17 | -0.71 | +0.00 | +0.02 | -0.00 | -0.72 | – | – | – | – | – | – |
| K of L2H0@8 (query 17) | 0.53 ± 0.08 | +13.71 | +31.62 | +17.90 | +0.00 | +0.04 | +0.02 | +4.51 | -0.49 | +8.66 | +7.32 | – | – | – |
| K of L2H1@8 (query 17) | 0.03 ± 0.02 | +11.63 | +17.71 | +6.09 | +0.00 | -0.04 | +0.01 | -1.38 | +0.65 | +3.79 | +4.17 | – | – | – |
| K of L3H0@8 (query 17) | 0.00 ± 0.00 | -3.91 | -1.29 | +2.63 | -0.00 | -0.01 | -0.01 | -0.58 | +0.17 | +0.28 | +0.08 | +0.11 | +0.93 | +1.57 |
| K of L3H1@8 (query 17) | 0.00 ± 0.00 | +1.82 | +2.06 | +0.24 | -0.00 | -0.01 | -0.01 | +1.01 | +0.59 | +0.38 | +0.65 | +0.11 | +0.12 | -2.43 |
| K of L0H0@4 (query 17) | 0.00 ± 0.00 | +0.03 | -0.38 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 17) | 0.00 ± 0.00 | -0.17 | -0.05 | +0.12 | +0.12 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 17) | 0.00 ± 0.00 | +0.15 | -1.41 | -1.56 | -0.01 | +0.01 | +0.01 | -1.57 | – | – | – | – | – | – |
| K of L1H1@4 (query 17) | 0.00 ± 0.00 | -0.81 | -2.18 | -1.37 | -0.02 | +0.02 | +0.01 | -1.38 | – | – | – | – | – | – |
| K of L2H0@4 (query 17) | 0.09 ± 0.06 | +28.59 | +21.09 | -7.50 | +0.18 | +0.07 | +0.03 | -6.75 | -1.31 | -1.13 | +0.13 | – | – | – |
| K of L2H1@4 (query 17) | 0.08 ± 0.05 | +19.72 | +12.62 | -7.10 | +0.09 | -0.08 | -0.02 | -4.83 | -2.73 | -0.40 | -0.33 | – | – | – |
| K of L3H0@4 (query 17) | 0.00 ± 0.00 | -2.11 | -1.16 | +0.95 | -0.00 | -0.02 | +0.02 | -0.64 | -0.06 | +0.10 | -0.24 | +0.00 | -0.10 | +1.87 |
| K of L3H1@4 (query 17) | 0.00 ± 0.00 | +4.32 | +3.00 | -1.32 | +0.02 | -0.00 | -0.02 | +1.00 | -0.01 | -0.04 | +0.51 | -0.00 | -0.15 | -2.61 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@8 (query 17)**: node patch 0.53 ± 0.08; attention score +13.71 in the original, +31.62 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.04 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.02 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.51 ± 0.55 | +25% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.49 ± 0.40 | -3% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +8.66 ± 1.17 | +48% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +7.32 ± 0.82 | +41% |

**MLP3@17**: node patch 0.98 ± 0.00.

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
| L2H0 | 0.38 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.31 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.13 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@8 (query 17): 0.53 ± 0.08
- MLP3@17: 0.98 ± 0.00
  - edge from L2H0: 0.38 ± 0.04; it becomes 29 receivers (8 new, 21 already in the exploration), 28 below 0.2
    - K of L2H0@8 (query 17): 0.53 ± 0.08 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.31 ± 0.05; it becomes 29 receivers (8 new, 21 already in the exploration), 29 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.2e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.1e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C2-trained_det_adj_into_verb_offset0_m2](paths_C2-trained_det_adj_into_verb_offset0_m2.png)

![paths_C2-trained_det_adj_into_verb_offset0_m2_edges](paths_C2-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.99 ± 0.09 in the original, +8.25 ± 0.07 in the counterfactual. Source positions: 4 (swapped word), 5, 6, 7, 8 (shared verb). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 0.99 ± 0.01 | carries | – |
| MLP3@8 | 0 | initial | 0.98 ± 0.00 | carries | – |
| V of L0H0@4 (query 8) | 0 | initial | 0.97 ± 0.01 | carries | – |
| MLP2@8 | 0 | initial | 0.59 ± 0.21 | carries | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 4) | 0.04 ± 0.12 | 0.00 ± 0.00 | 0.21 ± 0.29 | 0.97 ± 0.01 | 0.01 ± 0.05 | 0.99 ± 0.01 | 0.99 ± 0.01 |
| 1 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 |
| 2 | the swapped word (position 4) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 4) | -0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.01 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 0.99 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 48 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 80 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.09 ± 0.03 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 11 | 0.96 ± 0.01 | carries | – |
| L0H1: Q, and K and V at every source position | 11 | 0.01 ± 0.04 | none | – |
| L1H0: Q, and K and V at every source position | 11 | -0.01 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 11 | -0.02 ± 0.01 | none | – |
| L2H0: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 11 | -0.02 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 11 | 0.08 ± 0.01 | none | – |
| L3H1: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | – |
| Everything together | 92 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 4), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@4 (query 8) | 0.04 ± 0.12 | +0.02 | -0.38 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@4 (query 8) | 0.00 ± 0.00 | +0.39 | -0.15 | -0.55 | -0.55 | – | – | – | – | – | – | – | – | – |
| K of L1H0@4 (query 8) | 0.00 ± 0.00 | -0.18 | -2.17 | -1.99 | -0.02 | -0.02 | +0.05 | -2.00 | – | – | – | – | – | – |
| K of L1H1@4 (query 8) | 0.00 ± 0.00 | -1.76 | -5.59 | -3.83 | -0.04 | -0.03 | +0.01 | -3.80 | – | – | – | – | – | – |
| K of L2H0@4 (query 8) | 0.00 ± 0.00 | -9.95 | -16.91 | -6.96 | +0.03 | -0.29 | -0.09 | -2.81 | -2.01 | +0.56 | -2.50 | – | – | – |
| K of L2H1@4 (query 8) | 0.00 ± 0.00 | -0.81 | -10.45 | -9.64 | +0.04 | -0.01 | +0.01 | -3.11 | -2.51 | +0.13 | -5.20 | – | – | – |
| K of L3H0@4 (query 8) | -0.01 ± 0.01 | +13.18 | -1.74 | -14.91 | +0.02 | -0.10 | +0.04 | -3.24 | -2.19 | +0.24 | -2.10 | +0.00 | +0.13 | -10.57 |
| K of L3H1@4 (query 8) | 0.01 ± 0.01 | +4.23 | -3.10 | -7.33 | -0.04 | -0.03 | -0.01 | -1.57 | +0.75 | -0.09 | -0.22 | -0.00 | +0.06 | -7.10 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@4 (query 8)**: node patch 0.97 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.97 ± 0.01 | carries | – |

**MLP0@8**: node patch 0.99 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.96 ± 0.02 | carries | – |
| L0H1 | 0.01 ± 0.04 | none | – |

**MLP2@8**: node patch 0.59 ± 0.21.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.01 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.06 ± 0.01 | none | – |
| L2H0 | 0.00 ± 0.02 | none | – |
| L2H1 | -0.03 ± 0.01 | none | – |

**MLP3@8**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.02 ± 0.00 | none | – |
| L2H0 | 0.08 ± 0.01 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.79 ± 0.07 | carries | – |
| L3H0 | 0.07 ± 0.01 | none | – |
| L3H1 | -0.01 ± 0.01 | none | – |

The recursion (depth at most 4) reached 8 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@4 (query 8): 0.97 ± 0.01
  - edge from emb: 0.97 ± 0.01; a path ends here
- MLP0@8: 0.99 ± 0.01
  - edge from L0H0: 0.96 ± 0.02; it becomes 19 receivers (8 new, 11 already in the exploration), 18 below 0.2
    - V of L0H0@4 (query 8): 0.97 ± 0.01 (already in the exploration: an initial receiver)
- MLP2@8: 0.59 ± 0.21
- MLP3@8: 0.98 ± 0.00
  - edge from MLP2: 0.79 ± 0.07; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.59 ± 0.21 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.6e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.6e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.97 ± 2.77 in the original, +15.87 ± 2.67 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 13 (`<sep>`), 15 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@15 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.13 ± 0.08 | 0.06 ± 0.05 | 0.41 ± 0.15 | 0.01 ± 0.02 | 0.00 ± 0.02 | 0.02 ± 0.02 | 0.41 ± 0.16 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.39 ± 0.16 | partial | 0.14 / 0.03 / 0.83 |
| All layers: K and V of all heads at the swapped word | 16 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at `<sep>` | 16 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads at the reading position | 16 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: Q of all heads at the reading position | 8 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 0.99 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| L0H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L0H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L1H1: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L2H0: Q, and K and V at every source position | 11 | 0.53 ± 0.05 | carries | 0.20 / 0.80 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.43 ± 0.04 | partial | 0.91 / 0.09 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 15) | 0.00 ± 0.00 | -0.01 | -0.01 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 15) | 0.00 ± 0.00 | -0.12 | -0.12 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 15) | 0.00 ± 0.00 | -0.03 | -0.15 | -0.11 | -0.00 | -0.01 | -0.00 | -0.10 | – | – | – | – | – | – |
| K of L1H1@8 (query 15) | 0.00 ± 0.00 | -0.30 | +0.16 | +0.46 | -0.00 | -0.01 | +0.00 | +0.48 | – | – | – | – | – | – |
| K of L2H0@8 (query 15) | 0.13 ± 0.08 | +45.32 | +11.99 | -33.33 | -0.00 | -0.07 | -0.00 | -3.47 | -0.88 | -15.10 | -9.04 | – | – | – |
| K of L2H1@8 (query 15) | 0.06 ± 0.05 | +33.49 | +15.42 | -18.07 | -0.00 | +0.03 | +0.01 | +1.35 | -2.20 | -4.32 | -9.95 | – | – | – |
| K of L3H0@8 (query 15) | 0.00 ± 0.00 | -0.30 | -5.12 | -4.82 | +0.00 | -0.00 | +0.00 | -0.43 | -0.09 | -0.17 | -0.91 | +0.37 | +0.19 | -3.31 |
| K of L3H1@8 (query 15) | 0.00 ± 0.00 | +2.25 | +1.22 | -1.03 | +0.00 | -0.01 | +0.00 | -1.22 | -0.13 | -0.74 | -1.17 | +0.11 | -0.07 | +3.05 |
| K of L0H0@6 (query 15) | 0.00 ± 0.00 | -0.41 | +0.01 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 15) | 0.00 ± 0.00 | -0.08 | -0.16 | -0.08 | -0.08 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 15) | 0.00 ± 0.00 | -0.74 | -0.01 | +0.73 | +0.01 | -0.01 | -0.01 | +0.74 | – | – | – | – | – | – |
| K of L1H1@6 (query 15) | 0.00 ± 0.00 | -1.69 | -0.67 | +1.02 | +0.01 | -0.01 | -0.00 | +1.03 | – | – | – | – | – | – |
| K of L2H0@6 (query 15) | 0.00 ± 0.00 | +27.54 | +40.33 | +12.79 | -0.02 | -0.09 | +0.04 | +13.76 | -4.42 | +1.30 | +1.73 | – | – | – |
| K of L2H1@6 (query 15) | 0.00 ± 0.00 | +15.06 | +29.04 | +13.98 | +0.03 | +0.04 | +0.09 | +14.81 | -2.84 | +0.65 | +0.88 | – | – | – |
| K of L3H0@6 (query 15) | 0.00 ± 0.00 | +1.37 | -3.18 | -4.55 | -0.00 | -0.00 | -0.02 | -0.89 | -0.43 | -0.12 | +0.05 | -0.00 | -0.05 | -2.41 |
| K of L3H1@6 (query 15) | 0.00 ± 0.00 | +4.27 | +5.71 | +1.44 | -0.01 | -0.01 | +0.00 | -0.32 | -0.30 | -0.02 | +0.35 | -0.00 | -0.04 | +1.77 |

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
| L2H0 | 0.37 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.29 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.15 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | -0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 24 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@15: 0.98 ± 0.00
  - edge from L2H0: 0.37 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2
  - edge from L2H1: 0.29 ± 0.04; it becomes 23 receivers (12 new, 11 already in the exploration), 23 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.8e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.4e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_bare_verb_into_adj_offset0_m2](paths_C3-trained_bare_verb_into_adj_offset0_m2.png)

![paths_C3-trained_bare_verb_into_adj_offset0_m2_edges](paths_C3-trained_bare_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: +8.37 ± 0.05 in the original, -8.74 ± 0.13 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@8 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@8 | 0 | initial | 0.83 ± 0.25 | carries | – |
| MLP2@8 | 0 | initial | 0.23 ± 0.07 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.85 ± 0.24 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.01 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.01 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.09 ± 0.18 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.03 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.02 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.05 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | 0.00 ± 0.00 | -0.40 | +0.01 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.00 | -0.13 | +0.44 | +0.57 | +0.57 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.00 | -0.15 | +1.95 | +2.10 | +0.02 | +0.01 | -0.03 | +2.11 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | -4.04 | -0.38 | +3.66 | +0.02 | +0.03 | -0.02 | +3.61 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -3.23 | -15.24 | -12.01 | +0.01 | -0.25 | -0.02 | -6.23 | -4.54 | -0.80 | +0.39 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | +7.79 | +9.58 | +1.79 | -0.03 | -0.06 | +0.05 | +1.42 | +1.63 | +0.52 | -2.05 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | +5.09 | -0.83 | -5.93 | -0.01 | -0.03 | -0.04 | -0.98 | -0.09 | +0.05 | -1.15 | +0.00 | -0.08 | -2.54 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | +6.70 | +4.86 | -1.84 | +0.02 | -0.01 | +0.02 | +0.71 | -0.17 | +0.07 | -0.97 | +0.00 | -0.10 | -1.05 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@8**: node patch 0.83 ± 0.25.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.09 ± 0.17 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@8**: node patch 0.23 ± 0.07.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.05 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | -0.03 ± 0.01 | none | – |
| L2H0 | -0.04 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@8**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.04 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.08 ± 0.01 | none | – |
| L2H0 | -0.05 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.45 ± 0.05 | partial | – |
| L3H0 | 0.01 ± 0.00 | none | – |
| L3H1 | -0.05 ± 0.01 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@8: 0.83 ± 0.25
- MLP2@8: 0.23 ± 0.07
- MLP3@8: 0.99 ± 0.00
  - edge from MLP2: 0.45 ± 0.05; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.23 ± 0.07 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.1e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.87 ± 2.67 in the original, -15.97 ± 2.77 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb), 12 (`<sep>`), 13 (reading position). 92 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@13 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H0@8 (query 13) | 0 | initial | 0.58 ± 0.07 | carries | 0.14 / 0.84 / 0.02 |
| K of L2H1@8 (query 13) | 0 | initial | 0.52 ± 0.07 | carries | 0.39 / 0.61 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 8) | 0.58 ± 0.07 | 0.52 ± 0.07 | 0.99 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.01 |
| 2 | the swapped word (position 6) | 0.09 ± 0.06 | 0.12 ± 0.09 | 0.36 ± 0.18 | 0.19 ± 0.14 | 0.16 ± 0.11 | 0.51 ± 0.19 | 0.61 ± 0.17 |
| 3 | the shared verb (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.01 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 1.01 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.55 ± 0.16 | carries | 0.05 / 0.03 / 0.92 |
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
| L2H0: Q, and K and V at every source position | 11 | 0.59 ± 0.05 | carries | 0.06 / 0.94 / 0.00 |
| L2H1: Q, and K and V at every source position | 11 | 0.48 ± 0.05 | partial | 0.55 / 0.45 / 0.00 |
| L3H0: Q, and K and V at every source position | 11 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 11 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 92 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 8) and to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 13) | 0.00 ± 0.00 | +0.00 | +0.00 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 13) | 0.00 ± 0.00 | -0.06 | -0.06 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 13) | 0.00 ± 0.00 | -0.13 | -0.01 | +0.12 | -0.00 | +0.01 | +0.00 | +0.11 | – | – | – | – | – | – |
| K of L1H1@8 (query 13) | 0.00 ± 0.00 | +0.16 | -0.29 | -0.46 | -0.00 | +0.02 | -0.00 | -0.47 | – | – | – | – | – | – |
| K of L2H0@8 (query 13) | 0.58 ± 0.07 | +11.73 | +46.01 | +34.29 | +0.00 | +0.09 | +0.00 | +5.62 | +1.39 | +17.96 | +13.01 | – | – | – |
| K of L2H1@8 (query 13) | 0.52 ± 0.07 | +15.24 | +34.55 | +19.32 | +0.00 | -0.01 | -0.01 | +0.32 | +2.61 | +6.03 | +12.96 | – | – | – |
| K of L3H0@8 (query 13) | 0.00 ± 0.00 | -5.40 | -0.09 | +5.31 | -0.00 | -0.00 | -0.00 | +0.48 | +0.23 | +0.45 | +1.09 | -0.14 | -0.37 | +3.78 |
| K of L3H1@8 (query 13) | 0.00 ± 0.00 | +0.83 | +2.62 | +1.79 | -0.00 | +0.01 | -0.00 | +1.58 | +0.15 | +1.07 | +2.06 | +0.16 | +0.01 | -2.44 |
| K of L0H0@6 (query 13) | 0.00 ± 0.00 | +0.02 | -0.40 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 13) | 0.00 ± 0.00 | -0.09 | -0.10 | -0.01 | -0.01 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 13) | 0.00 ± 0.00 | -0.01 | -0.76 | -0.75 | -0.00 | +0.01 | +0.01 | -0.76 | – | – | – | – | – | – |
| K of L1H1@6 (query 13) | 0.00 ± 0.00 | -0.66 | -1.66 | -1.00 | -0.01 | +0.02 | +0.00 | -1.01 | – | – | – | – | – | – |
| K of L2H0@6 (query 13) | 0.09 ± 0.06 | +40.76 | +28.99 | -11.77 | +0.10 | +0.13 | -0.05 | -13.12 | +3.72 | -1.43 | -1.90 | – | – | – |
| K of L2H1@6 (query 13) | 0.12 ± 0.09 | +29.84 | +16.26 | -13.58 | +0.02 | -0.02 | -0.10 | -14.68 | +2.26 | -0.69 | -0.94 | – | – | – |
| K of L3H0@6 (query 13) | 0.00 ± 0.00 | -3.45 | +1.18 | +4.63 | +0.00 | +0.00 | +0.02 | +1.52 | +0.62 | +0.13 | -0.06 | +0.00 | +0.07 | +3.12 |
| K of L3H1@6 (query 13) | 0.00 ± 0.00 | +5.60 | +4.49 | -1.11 | +0.02 | +0.02 | -0.00 | +0.44 | +0.11 | +0.03 | -0.33 | -0.00 | -0.30 | -1.24 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@8 (query 13)**: node patch 0.58 ± 0.07; attention score +11.73 in the original, +46.01 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.09 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.62 ± 0.57 | +16% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.39 ± 0.23 | +4% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +17.96 ± 1.33 | +52% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +13.01 ± 0.98 | +38% |

**K of L2H1@8 (query 13)**: node patch 0.52 ± 0.07; attention score +15.24 in the original, +34.55 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.00 | -0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.32 ± 0.37 | +2% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.61 ± 0.24 | +14% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +6.03 ± 0.59 | +31% |
| MLP1 | 0.06 ± 0.05 | none | 1.00 / 0.00 / 0.00 | +12.96 ± 0.83 | +67% |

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
| L2H0 | 0.41 ± 0.04 | partial | 0.95 / 0.03 / 0.02 |
| L2H1 | 0.33 ± 0.05 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.15 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | -0.02 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 24 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@8 (query 13): 0.58 ± 0.07
- K of L2H1@8 (query 13): 0.52 ± 0.07
- MLP3@13: 0.98 ± 0.00
  - edge from L2H0: 0.41 ± 0.04; it becomes 23 receivers (12 new, 11 already in the exploration), 22 below 0.2
    - K of L2H0@8 (query 13): 0.58 ± 0.07 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.33 ± 0.05; it becomes 23 receivers (12 new, 11 already in the exploration), 22 below 0.2
    - K of L2H1@8 (query 13): 0.52 ± 0.07 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): V of L2H0@6 (query 13) 0.193 (below).

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.6e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 2.3e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_bare_adj_into_verb_offset0_m2](paths_C3-trained_bare_adj_into_verb_offset0_m2.png)

![paths_C3-trained_bare_adj_into_verb_offset0_m2_edges](paths_C3-trained_bare_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 8)

Unpatched value of the measurement before it is normalized: -8.74 ± 0.13 in the original, +8.37 ± 0.05 in the counterfactual. Source positions: 6 (swapped word), 7, 8 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP0@8 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP3@8 | 0 | initial | 0.98 ± 0.00 | carries | – |
| V of L0H0@6 (query 8) | 0 | initial | 0.97 ± 0.01 | carries | – |
| MLP2@8 | 0 | initial | 0.85 ± 0.05 | carries | – |
| MLP1@8 | 0 | initial | 0.27 ± 0.18 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 6) | -0.01 ± 0.05 | 0.00 ± 0.01 | 0.07 ± 0.13 | 0.97 ± 0.01 | -0.01 ± 0.03 | 0.98 ± 0.00 | 0.98 ± 0.00 |
| 1 | the swapped word (position 6) | 0.00 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.02 | -0.02 ± 0.07 | 0.00 ± 0.00 | -0.02 ± 0.07 | -0.01 ± 0.04 |
| 2 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.01 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | -0.01 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.98 ± 0.01 | carries | – |
| L0H1: Q, and K and V at every source position | 7 | -0.01 ± 0.03 | none | – |
| L1H0: Q, and K and V at every source position | 7 | -0.01 ± 0.02 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.32 ± 0.19 | partial | – |
| L2H0: Q, and K and V at every source position | 7 | -0.01 ± 0.03 | none | – |
| L2H1: Q, and K and V at every source position | 7 | -0.02 ± 0.01 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.12 ± 0.03 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.04 ± 0.01 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 6), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@6 (query 8) | -0.01 ± 0.05 | +0.01 | -0.40 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@6 (query 8) | 0.00 ± 0.01 | +0.44 | -0.13 | -0.57 | -0.57 | – | – | – | – | – | – | – | – | – |
| K of L1H0@6 (query 8) | 0.00 ± 0.03 | +1.41 | -0.69 | -2.09 | -0.02 | -0.01 | +0.03 | -2.10 | – | – | – | – | – | – |
| K of L1H1@6 (query 8) | 0.00 ± 0.00 | -2.27 | -5.34 | -3.07 | -0.03 | -0.02 | +0.01 | -3.05 | – | – | – | – | – | – |
| K of L2H0@6 (query 8) | 0.00 ± 0.00 | -19.52 | -21.10 | -1.58 | +0.01 | -0.23 | -0.03 | +0.39 | -1.63 | +0.52 | -0.23 | – | – | – |
| K of L2H1@6 (query 8) | 0.00 ± 0.00 | -4.64 | -4.76 | -0.12 | +0.04 | -0.01 | +0.03 | +0.55 | -2.12 | +0.01 | +1.11 | – | – | – |
| K of L3H0@6 (query 8) | 0.00 ± 0.00 | +8.49 | -2.45 | -10.94 | +0.01 | -0.06 | +0.04 | -1.08 | -1.45 | +0.07 | -0.48 | -0.00 | -0.21 | -9.40 |
| K of L3H1@6 (query 8) | 0.00 ± 0.00 | +1.78 | -5.29 | -7.07 | -0.05 | -0.01 | -0.00 | -1.46 | +0.74 | +0.01 | -1.19 | -0.00 | -0.21 | -5.90 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@6 (query 8)**: node patch 0.97 ± 0.01.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.97 ± 0.01 | carries | – |

**MLP0@8**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.97 ± 0.02 | carries | – |
| L0H1 | -0.01 ± 0.03 | none | – |

**MLP1@8**: node patch 0.27 ± 0.18.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.13 ± 0.10 | none | – |
| L1H0 | -0.01 ± 0.01 | none | – |
| L1H1 | 0.07 ± 0.05 | none | – |

**MLP2@8**: node patch 0.85 ± 0.05.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.02 | none | – |
| L1H0 | -0.01 ± 0.01 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.05 ± 0.02 | none | – |
| L2H0 | 0.00 ± 0.03 | none | – |
| L2H1 | -0.01 ± 0.00 | none | – |

**MLP3@8**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.05 ± 0.02 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.02 ± 0.00 | none | – |
| MLP1 | 0.17 ± 0.05 | none | – |
| L2H0 | 0.10 ± 0.02 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.94 ± 0.05 | carries | – |
| L3H0 | 0.12 ± 0.03 | none | – |
| L3H1 | -0.04 ± 0.01 | none | – |

The recursion (depth at most 4) reached 12 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@6 (query 8): 0.97 ± 0.01
  - edge from emb: 0.97 ± 0.01; a path ends here
- MLP0@8: 0.98 ± 0.00
  - edge from L0H0: 0.97 ± 0.02; it becomes 19 receivers (12 new, 7 already in the exploration), 18 below 0.2
    - V of L0H0@6 (query 8): 0.97 ± 0.01 (already in the exploration: an initial receiver)
- MLP1@8: 0.27 ± 0.18
- MLP2@8: 0.85 ± 0.05
- MLP3@8: 0.98 ± 0.00
  - edge from MLP2: 0.94 ± 0.05; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@8: 0.85 ± 0.05 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.7e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: -15.92 ± 2.72 in the original, +15.87 ± 2.72 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 16 (`<sep>`), 17 (head-final word), 18 (head-final word), 20 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@20 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.13 ± 0.09 | 0.01 ± 0.01 | 0.18 ± 0.12 | 0.01 ± 0.02 | 0.00 ± 0.01 | 0.01 ± 0.02 | 0.17 ± 0.12 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| 3 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 0.17 ± 0.12 | none | 0.88 / 0.02 / 0.11 |
| All layers: K and V of all heads at the swapped word | 16 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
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
| L2H0: Q, and K and V at every source position | 15 | 0.55 ± 0.04 | carries | 0.09 / 0.89 / 0.02 |
| L2H1: Q, and K and V at every source position | 15 | 0.45 ± 0.04 | partial | 0.91 / 0.09 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 20) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 20) | 0.00 ± 0.00 | -0.11 | -0.11 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 20) | 0.00 ± 0.00 | -0.37 | -0.35 | +0.02 | -0.00 | -0.01 | +0.00 | +0.03 | – | – | – | – | – | – |
| K of L1H1@10 (query 20) | 0.00 ± 0.00 | -0.28 | +0.43 | +0.71 | -0.00 | -0.01 | +0.00 | +0.72 | – | – | – | – | – | – |
| K of L2H0@10 (query 20) | 0.13 ± 0.09 | +45.00 | +15.10 | -29.90 | -0.00 | -0.06 | -0.00 | -3.52 | -1.25 | -11.85 | -8.89 | – | – | – |
| K of L2H1@10 (query 20) | 0.01 ± 0.01 | +32.13 | +16.00 | -16.13 | -0.00 | +0.01 | +0.00 | +1.54 | -2.24 | -3.12 | -9.79 | – | – | – |
| K of L3H0@10 (query 20) | 0.00 ± 0.00 | -0.99 | -4.90 | -3.91 | -0.00 | +0.00 | +0.00 | -0.21 | -0.09 | +0.08 | -0.72 | +0.24 | -0.11 | -2.83 |
| K of L3H1@10 (query 20) | 0.00 ± 0.00 | +2.28 | +1.20 | -1.08 | +0.00 | -0.00 | +0.00 | -1.19 | -0.14 | -0.26 | -1.17 | +0.08 | -0.23 | +2.57 |
| K of L0H0@8 (query 20) | 0.00 ± 0.00 | -0.40 | +0.00 | +0.41 | +0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 20) | 0.00 ± 0.00 | -0.06 | -0.11 | -0.05 | -0.05 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 20) | 0.00 ± 0.00 | -0.94 | -0.01 | +0.93 | +0.01 | -0.01 | -0.00 | +0.94 | – | – | – | – | – | – |
| K of L1H1@8 (query 20) | 0.00 ± 0.00 | -1.78 | -0.64 | +1.14 | +0.01 | -0.01 | -0.00 | +1.15 | – | – | – | – | – | – |
| K of L2H0@8 (query 20) | 0.00 ± 0.00 | +23.51 | +40.63 | +17.12 | -0.02 | -0.08 | +0.02 | +16.78 | -3.71 | +1.10 | +2.46 | – | – | – |
| K of L2H1@8 (query 20) | 0.00 ± 0.00 | +10.78 | +27.91 | +17.13 | +0.04 | +0.02 | +0.05 | +16.45 | -2.44 | +0.56 | +2.03 | – | – | – |
| K of L3H0@8 (query 20) | 0.00 ± 0.00 | +0.22 | -3.77 | -3.98 | -0.01 | +0.00 | -0.01 | -0.76 | -0.29 | -0.09 | +0.10 | -0.00 | +0.05 | -2.51 |
| K of L3H1@8 (query 20) | 0.00 ± 0.00 | +3.68 | +5.11 | +1.43 | -0.01 | -0.00 | +0.01 | -0.35 | -0.17 | -0.02 | +0.26 | -0.00 | +0.03 | +1.54 |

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
| L2H0 | 0.36 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.28 ± 0.04 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.15 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 32 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP3@20: 0.98 ± 0.00
  - edge from L2H0: 0.36 ± 0.04; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2
  - edge from L2H1: 0.28 ± 0.04; it becomes 31 receivers (16 new, 15 already in the exploration), 31 below 0.2

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 2.7e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_det_verb_into_adj_offset0_m2](paths_C3-trained_det_verb_into_adj_offset0_m2.png)

![paths_C3-trained_det_verb_into_adj_offset0_m2_edges](paths_C3-trained_det_verb_into_adj_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: +8.39 ± 0.05 in the original, -9.05 ± 0.09 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@10 | 0 | initial | 0.87 ± 0.24 | carries | – |
| MLP2@10 | 0 | initial | 0.21 ± 0.06 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.88 ± 0.23 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.04 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.09 ± 0.19 | none | – |
| L0H1: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H0: Q, and K and V at every source position | 7 | 0.00 ± 0.00 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L2H0: Q, and K and V at every source position | 7 | 0.00 ± 0.01 | none | – |
| L2H1: Q, and K and V at every source position | 7 | 0.01 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.02 ± 0.00 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.04 ± 0.00 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.00 | -0.42 | +0.01 | +0.42 | +0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.00 | -0.19 | +0.45 | +0.64 | +0.64 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | 0.00 ± 0.00 | -0.60 | +1.82 | +2.41 | +0.02 | +0.01 | -0.02 | +2.42 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | -4.45 | -0.45 | +4.00 | +0.02 | +0.03 | -0.01 | +3.94 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -5.65 | -16.65 | -11.00 | +0.01 | -0.18 | -0.04 | -5.30 | -4.52 | -0.85 | +0.52 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | +6.07 | +6.58 | +0.51 | -0.03 | -0.05 | +0.05 | +0.21 | +1.55 | +0.37 | -1.85 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | +2.69 | -0.70 | -3.38 | -0.01 | -0.02 | -0.04 | +0.24 | +0.17 | +0.04 | -0.99 | +0.00 | -0.10 | -2.24 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | +6.02 | +4.66 | -1.36 | +0.03 | -0.01 | +0.01 | +1.35 | -0.27 | +0.06 | -0.82 | +0.01 | -0.07 | -1.43 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**MLP0@10**: node patch 0.87 ± 0.24.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.08 ± 0.18 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |

**MLP2@10**: node patch 0.21 ± 0.06.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | -0.05 ± 0.00 | none | – |
| L1H0 | -0.01 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | -0.02 ± 0.01 | none | – |
| L2H0 | -0.04 ± 0.01 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |

**MLP3@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.03 ± 0.00 | none | – |
| L1H0 | 0.00 ± 0.00 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | 0.07 ± 0.01 | none | – |
| L2H0 | -0.04 ± 0.00 | none | – |
| L2H1 | 0.00 ± 0.00 | none | – |
| MLP2 | 0.40 ± 0.05 | partial | – |
| L3H0 | 0.02 ± 0.00 | none | – |
| L3H1 | -0.04 ± 0.00 | none | – |

The recursion (depth at most 4) reached 0 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- MLP0@10: 0.87 ± 0.24
- MLP2@10: 0.21 ± 0.06
- MLP3@10: 0.99 ± 0.00
  - edge from MLP2: 0.40 ± 0.05; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@10: 0.21 ± 0.06 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.2e-07 (0 by construction).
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

Unpatched value of the measurement before it is normalized: +15.87 ± 2.72 in the original, -15.92 ± 2.72 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb), 15 (`<sep>`), 16 (head-final word), 17 (head-final word), 18 (reading position). 124 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| MLP3@18 | 0 | initial | 0.98 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |
| MLP0@8 | 1 | MLP0 → K of L2H1@8 (query 18) | 0.87 ± 0.11 | carries | 0.00 / 1.00 / 0.00 |
| K of L2H0@10 (query 18) | 0 | initial | 0.56 ± 0.07 | carries | 0.19 / 0.80 / 0.02 |
| K of L2H1@10 (query 18) | 0 | initial | 0.49 ± 0.05 | partial | 0.56 / 0.44 / 0.00 |
| K of L2H1@8 (query 18) | 0 | initial | 0.45 ± 0.09 | partial | 0.73 / 0.27 / 0.00 |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | the shared verb (position 10) | 0.56 ± 0.07 | 0.49 ± 0.05 | 0.99 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 |
| 2 | the swapped word (position 8) | 0.08 ± 0.06 | 0.45 ± 0.09 | 0.76 ± 0.12 | 0.17 ± 0.13 | 0.13 ± 0.10 | 0.50 ± 0.19 | 0.89 ± 0.11 |
| 3 | the shared verb (position 10) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the shared verb | 16 | 1.00 ± 0.01 | carries | 0.00 / 1.00 / 0.00 |
| All layers: K and V of all heads at the swapped word | 16 | 0.80 ± 0.15 | carries | 0.02 / 0.73 / 0.25 |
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
| L2H0: Q, and K and V at every source position | 15 | 0.56 ± 0.04 | carries | 0.11 / 0.89 / 0.00 |
| L2H1: Q, and K and V at every source position | 15 | 0.46 ± 0.04 | partial | 0.88 / 0.12 / 0.00 |
| L3H0: Q, and K and V at every source position | 15 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1: Q, and K and V at every source position | 15 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| Everything together | 124 | 1.00 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |

Attention score from the query to the shared verb (position 10) and to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@10 (query 18) | 0.00 ± 0.00 | +0.04 | +0.04 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L0H1@10 (query 18) | 0.00 ± 0.00 | -0.08 | -0.08 | +0.00 | -0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@10 (query 18) | 0.00 ± 0.00 | -0.33 | -0.34 | -0.01 | -0.00 | +0.01 | +0.00 | -0.02 | – | – | – | – | – | – |
| K of L1H1@10 (query 18) | 0.00 ± 0.00 | +0.50 | -0.25 | -0.75 | -0.00 | +0.01 | -0.00 | -0.76 | – | – | – | – | – | – |
| K of L2H0@10 (query 18) | 0.56 ± 0.07 | +15.07 | +45.65 | +30.59 | +0.00 | +0.07 | +0.00 | +5.87 | +1.94 | +13.86 | +12.45 | – | – | – |
| K of L2H1@10 (query 18) | 0.49 ± 0.05 | +16.08 | +33.09 | +17.01 | -0.00 | -0.01 | +0.00 | -0.05 | +2.86 | +4.10 | +12.36 | – | – | – |
| K of L3H0@10 (query 18) | 0.00 ± 0.00 | -5.10 | -0.90 | +4.20 | -0.00 | -0.01 | -0.01 | +0.09 | +0.17 | +0.06 | +0.77 | -0.03 | +0.12 | +3.05 |
| K of L3H1@10 (query 18) | 0.00 ± 0.00 | +0.65 | +2.29 | +1.63 | -0.00 | -0.00 | -0.00 | +1.60 | +0.15 | +0.37 | +1.78 | +0.23 | +0.35 | -2.19 |
| K of L0H0@8 (query 18) | 0.00 ± 0.00 | +0.00 | -0.40 | -0.41 | -0.41 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 18) | 0.00 ± 0.00 | -0.07 | -0.07 | +0.00 | +0.00 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 18) | 0.00 ± 0.00 | +0.02 | -0.95 | -0.96 | -0.00 | +0.01 | +0.00 | -0.97 | – | – | – | – | – | – |
| K of L1H1@8 (query 18) | 0.00 ± 0.00 | -0.62 | -1.87 | -1.25 | -0.02 | +0.02 | +0.01 | -1.25 | – | – | – | – | – | – |
| K of L2H0@8 (query 18) | 0.08 ± 0.06 | +41.08 | +23.83 | -17.24 | +0.08 | +0.11 | -0.03 | -17.53 | +3.49 | -1.16 | -3.04 | – | – | – |
| K of L2H1@8 (query 18) | 0.45 ± 0.09 | +28.71 | +11.04 | -17.68 | -0.00 | -0.01 | -0.07 | -17.47 | +2.29 | -0.54 | -2.50 | – | – | – |
| K of L3H0@8 (query 18) | 0.00 ± 0.00 | -4.10 | +0.00 | +4.10 | +0.00 | -0.00 | +0.01 | +1.34 | +0.37 | +0.09 | -0.13 | +0.00 | -0.06 | +3.06 |
| K of L3H1@8 (query 18) | 0.00 ± 0.00 | +4.81 | +3.88 | -0.93 | +0.02 | +0.00 | -0.01 | +0.34 | -0.04 | +0.04 | -0.11 | -0.00 | -0.48 | -0.91 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**K of L2H0@10 (query 18)**: node patch 0.56 ± 0.07; attention score +15.07 in the original, +45.65 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.07 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +5.87 ± 0.38 | +19% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +1.94 ± 0.26 | +6% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +13.86 ± 1.38 | +45% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +12.45 ± 1.27 | +41% |

**K of L2H1@8 (query 18)**: node patch 0.45 ± 0.09; attention score +28.71 in the original, +11.04 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.07 | +0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.01 | +0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.07 ± 0.01 | +0% |
| MLP0 | 0.45 ± 0.09 | partial | 0.73 / 0.27 / 0.00 | -17.47 ± 0.95 | +99% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.29 ± 0.34 | -13% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.54 ± 0.09 | +3% |
| MLP1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -2.50 ± 0.40 | +14% |

**K of L2H1@10 (query 18)**: node patch 0.49 ± 0.05; attention score +16.08 in the original, +33.09 with the counterfactual's key.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
|---|---|---|---|---|---|
| emb | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.00 ± 0.00 | -0% |
| L0H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.01 ± 0.01 | -0% |
| L0H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +0.00 ± 0.00 | +0% |
| MLP0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | -0.05 ± 0.29 | -0% |
| L1H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +2.86 ± 0.22 | +17% |
| L1H1 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 | +4.10 ± 0.56 | +24% |
| MLP1 | 0.15 ± 0.09 | none | 1.00 / 0.00 / 0.00 | +12.36 ± 1.10 | +73% |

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
| L2H0 | 0.36 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| L2H1 | 0.29 ± 0.03 | partial | 1.00 / 0.00 / 0.00 |
| MLP2 | 0.15 ± 0.03 | none | 1.00 / 0.00 / 0.00 |
| L3H0 | 0.00 ± 0.00 | none | 1.00 / 0.00 / 0.00 |
| L3H1 | -0.01 ± 0.00 | none | 1.00 / 0.00 / 0.00 |

**MLP0@8**: node patch 0.87 ± 0.11.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.71 ± 0.19 | carries | 0.00 / 0.48 / 0.52 |
| L0H0 | 0.01 ± 0.01 | none | 1.00 / 0.00 / 0.00 |
| L0H1 | 0.00 ± 0.01 | none | 1.00 / 0.00 / 0.00 |

The recursion (depth at most 4) reached 33 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- K of L2H0@10 (query 18): 0.56 ± 0.07
- K of L2H1@8 (query 18): 0.45 ± 0.09
  - edge from MLP0: 0.45 ± 0.09; it becomes 1 receiver (1 new, 0 already in the exploration), 0 below 0.2
    - MLP0@8: 0.87 ± 0.11
      - edge from emb: 0.71 ± 0.19; a path ends here
- K of L2H1@10 (query 18): 0.49 ± 0.05
- MLP3@18: 0.98 ± 0.00
  - edge from L2H0: 0.36 ± 0.03; it becomes 31 receivers (16 new, 15 already in the exploration), 30 below 0.2
    - K of L2H0@10 (query 18): 0.56 ± 0.07 (already in the exploration: an initial receiver)
  - edge from L2H1: 0.29 ± 0.03; it becomes 31 receivers (16 new, 15 already in the exploration), 29 below 0.2
    - K of L2H1@8 (query 18): 0.45 ± 0.09 (already in the exploration: an initial receiver)
    - K of L2H1@10 (query 18): 0.49 ± 0.05 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 8e-08 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.9e-07 (0 by construction).
- Everything together: 1.00 ± 0.00. The residual grid's value with the whole head-initial side swapped (`prefix_check.json`, source swapped): 1.00 ± 0.00. The two need not be equal: the patch leaves the positions without an aligned position as the original has them.

![paths_C3-trained_det_adj_into_verb_offset0_m2](paths_C3-trained_det_adj_into_verb_offset0_m2.png)

![paths_C3-trained_det_adj_into_verb_offset0_m2_edges](paths_C3-trained_det_adj_into_verb_offset0_m2_edges.png)

#### P-M1: normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`, read at the shared verb (position 10)

Unpatched value of the measurement before it is normalized: -9.05 ± 0.09 in the original, +8.39 ± 0.05 in the counterfactual. Source positions: 8 (swapped word), 9, 10 (shared verb). 60 initial receivers.

Node patches that reach partial (0.2), largest first:

| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|---|
| V of L0H0@8 (query 10) | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP0@10 | 0 | initial | 0.99 ± 0.00 | carries | – |
| MLP3@10 | 0 | initial | 0.98 ± 0.00 | carries | – |
| MLP2@10 | 0 | initial | 0.86 ± 0.06 | carries | – |
| MLP1@10 | 0 | initial | 0.23 ± 0.18 | partial | – |

Key against value, per layer (one head alone is a node patch; both heads are one joint patch):

| Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
|---|---|---|---|---|---|---|---|---|
| 0 | the swapped word (position 8) | 0.00 ± 0.04 | 0.00 ± 0.01 | 0.08 ± 0.15 | 0.99 ± 0.00 | 0.00 ± 0.02 | 0.99 ± 0.00 | 0.99 ± 0.00 |
| 1 | the swapped word (position 8) | -0.01 ± 0.02 | 0.00 ± 0.00 | -0.01 ± 0.02 | 0.00 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.07 | -0.01 ± 0.02 |
| 2 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | the swapped word (position 8) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

The other joint node patches:

| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|---|
| All layers: K and V of all heads at the swapped word | 16 | 1.00 ± 0.00 | carries | – |
| All layers: K and V of all heads at the positions between the swapped word and the shared verb | 16 | 0.00 ± 0.00 | none | – |
| All layers: K and V of all heads from the swapped word to the shared verb | 48 | 1.00 ± 0.00 | carries | – |
| All layers: Q of all heads at the reading position | 8 | 0.01 ± 0.02 | none | – |
| All layers: Q of all heads and every MLP input at the reading position | 12 | 1.00 ± 0.00 | carries | – |
| L0H0: Q, and K and V at every source position | 7 | 0.99 ± 0.00 | carries | – |
| L0H1: Q, and K and V at every source position | 7 | -0.01 ± 0.02 | none | – |
| L1H0: Q, and K and V at every source position | 7 | -0.01 ± 0.01 | none | – |
| L1H1: Q, and K and V at every source position | 7 | 0.03 ± 0.10 | none | – |
| L2H0: Q, and K and V at every source position | 7 | -0.01 ± 0.02 | none | – |
| L2H1: Q, and K and V at every source position | 7 | -0.02 ± 0.00 | none | – |
| L3H0: Q, and K and V at every source position | 7 | 0.10 ± 0.02 | none | – |
| L3H1: Q, and K and V at every source position | 7 | -0.02 ± 0.00 | none | – |
| Everything together | 60 | 1.00 ± 0.00 | carries | – |

Attention score from the query to the swapped word (position 8), per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each sender's edge accounts for (score units, before the softmax; no run of the model):

| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K of L0H0@8 (query 10) | 0.00 ± 0.04 | +0.01 | -0.42 | -0.42 | -0.42 | – | – | – | – | – | – | – | – | – |
| K of L0H1@8 (query 10) | 0.00 ± 0.01 | +0.45 | -0.19 | -0.64 | -0.64 | – | – | – | – | – | – | – | – | – |
| K of L1H0@8 (query 10) | -0.01 ± 0.02 | +1.36 | -0.94 | -2.31 | -0.02 | -0.01 | +0.02 | -2.30 | – | – | – | – | – | – |
| K of L1H1@8 (query 10) | 0.00 ± 0.00 | -2.25 | -5.50 | -3.25 | -0.03 | -0.02 | +0.01 | -3.22 | – | – | – | – | – | – |
| K of L2H0@8 (query 10) | 0.00 ± 0.00 | -20.04 | -17.87 | +2.17 | +0.00 | -0.15 | -0.04 | +2.61 | -0.93 | +0.40 | +0.74 | – | – | – |
| K of L2H1@8 (query 10) | 0.00 ± 0.00 | -5.66 | -3.77 | +1.89 | +0.04 | +0.01 | +0.01 | +2.26 | -2.65 | +0.04 | +1.96 | – | – | – |
| K of L3H0@8 (query 10) | 0.00 ± 0.00 | +9.69 | -2.29 | -11.98 | +0.01 | -0.05 | +0.02 | -1.45 | -1.24 | +0.06 | -0.46 | -0.00 | -0.30 | -10.31 |
| K of L3H1@8 (query 10) | 0.00 ± 0.00 | +3.22 | -4.19 | -7.42 | -0.05 | -0.01 | -0.00 | -1.81 | +0.63 | +0.02 | -0.78 | -0.00 | -0.19 | -6.19 |

Edge patches of the receivers whose node patch reaches 0.2 (one sender's output at the receiver's position swapped for the counterfactual's):

**V of L0H0@8 (query 10)**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.99 ± 0.00 | carries | – |

**MLP0@10**: node patch 0.99 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.99 ± 0.01 | carries | – |
| L0H1 | -0.01 ± 0.02 | none | – |

**MLP1@10**: node patch 0.23 ± 0.18.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.28 ± 0.13 | partial | – |
| L1H0 | -0.01 ± 0.01 | none | – |
| L1H1 | 0.02 ± 0.03 | none | – |

**MLP2@10**: node patch 0.86 ± 0.06.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.01 ± 0.01 | none | – |
| L1H0 | -0.01 ± 0.01 | none | – |
| L1H1 | 0.00 ± 0.00 | none | – |
| MLP1 | -0.05 ± 0.01 | none | – |
| L2H0 | 0.01 ± 0.02 | none | – |
| L2H1 | -0.02 ± 0.00 | none | – |

**MLP3@10**: node patch 0.98 ± 0.00.

| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
|---|---|---|---|
| emb | 0.00 ± 0.00 | none | – |
| L0H0 | 0.00 ± 0.00 | none | – |
| L0H1 | 0.00 ± 0.00 | none | – |
| MLP0 | 0.06 ± 0.02 | none | – |
| L1H0 | 0.01 ± 0.00 | none | – |
| L1H1 | 0.01 ± 0.00 | none | – |
| MLP1 | 0.12 ± 0.03 | none | – |
| L2H0 | 0.09 ± 0.01 | none | – |
| L2H1 | 0.01 ± 0.00 | none | – |
| MLP2 | 0.85 ± 0.04 | carries | – |
| L3H0 | 0.09 ± 0.02 | none | – |
| L3H1 | -0.02 ± 0.00 | none | – |

The recursion (depth at most 4) reached 16 more receivers; those that reach 0.2 are in the first table. The tree, with the edges and receivers that reach 0.2 (under an edge stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):

- V of L0H0@8 (query 10): 0.99 ± 0.00
  - edge from emb: 0.99 ± 0.00; a path ends here
- MLP0@10: 0.99 ± 0.00
  - edge from L0H0: 0.99 ± 0.01; it becomes 23 receivers (16 new, 7 already in the exploration), 22 below 0.2
    - V of L0H0@8 (query 10): 0.99 ± 0.00 (already in the exploration: an initial receiver)
- MLP1@10: 0.23 ± 0.18
  - edge from MLP0: 0.28 ± 0.13; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP0@10: 0.99 ± 0.00 (already in the exploration: an initial receiver)
- MLP2@10: 0.86 ± 0.06
- MLP3@10: 0.98 ± 0.00
  - edge from MLP2: 0.85 ± 0.04; it becomes 1 receiver (0 new, 1 already in the exploration), 0 below 0.2
    - MLP2@10: 0.86 ± 0.06 (already in the exploration: an initial receiver)

Node and edge patches whose mean is within 0.01 of the cut-off 0.2 (which receivers are edge-patched and which senders are followed turns on these): none.

Checks:

- The original's own input put back (5 patches): largest absolute value of a kept pair 1.3e-07 (0 by construction).
- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair 1.3e-07 (0 by construction).
- Everything together, kept pair by kept pair: 1.0000 to 1.0000 (1 by construction: with every input at the shared verb replaced, the run there is the counterfactual's).

![paths_C3-trained_det_adj_into_verb_offset0_m1](paths_C3-trained_det_adj_into_verb_offset0_m1.png)

![paths_C3-trained_det_adj_into_verb_offset0_m1_edges](paths_C3-trained_det_adj_into_verb_offset0_m1_edges.png)

## Other offsets against offset 0

Node and joint patches only. One row per patch of an initial receiver or joint set whose mean reaches 0.2 at some offset of the grid; a dash where the grid is not reported or was not run at that offset.

| Grid | Exploration | Patch | Offset 0 | Offset 50 | Offset 99 |
|---|---|---|---|---|---|
| C1 bare verb_into_adj | P-M2 | K of L2H0@3 (query 9) | 0.34 | 0.24 | 0.27 |
| C1 bare verb_into_adj | P-M2 | K of L2H0@5 (query 9) | 0.45 | 0.42 | 0.45 |
| C1 bare verb_into_adj | P-M2 | V of L2H1@3 (query 9) | 0.24 | 0.22 | 0.30 |
| C1 bare verb_into_adj | P-M2 | MLP2@9 | 0.21 | 0.19 | 0.23 |
| C1 bare verb_into_adj | P-M2 | MLP3@9 | 0.99 | 0.99 | 0.99 |
| C1 bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.48 | 0.48 | 0.46 |
| C1 bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.48 | 0.48 | 0.46 |
| C1 bare verb_into_adj | P-M2 | L2: K of both heads at the swapped word | 0.39 | 0.31 | 0.30 |
| C1 bare verb_into_adj | P-M2 | L2: V of both heads at the swapped word | 0.25 | 0.24 | 0.32 |
| C1 bare verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.88 | 0.79 | 0.81 |
| C1 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.42 | 0.45 | 0.45 |
| C1 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.92 | 0.88 | 0.90 |
| C1 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1 bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.82 | 0.80 | 0.85 |
| C1 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.30 | 0.31 | 0.33 |
| C1 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | MLP0@5 | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | MLP2@5 | 0.57 | 0.58 | 0.55 |
| C1 bare verb_into_adj | P-M1 | MLP3@5 | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1 bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.43 | 0.83 | 0.58 |
| C1 bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M2 | K of L2H0@5 (query 8) | 0.21 | 0.29 | 0.27 |
| C1 bare adj_into_verb | P-M2 | V of L2H0@3 (query 8) | 0.21 | 0.22 | 0.21 |
| C1 bare adj_into_verb | P-M2 | MLP3@8 | 0.98 | 0.98 | 0.98 |
| C1 bare adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.22 | 0.32 | 0.29 |
| C1 bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.23 | 0.34 | 0.30 |
| C1 bare adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.39 | 0.22 | 0.20 |
| C1 bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.51 | 0.52 | 0.54 |
| C1 bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.58 | 0.54 | 0.55 |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.36 | 0.48 | 0.46 |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.57 | 0.53 | 0.54 |
| C1 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.06 | 1.04 | 1.06 |
| C1 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1 bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.70 | 0.69 | 0.68 |
| C1 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.18 | 0.21 | 0.16 |
| C1 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M1 | V of L0H0@3 (query 5) | 0.96 | 0.96 | 0.97 |
| C1 bare adj_into_verb | P-M1 | MLP0@5 | 0.97 | 0.97 | 0.98 |
| C1 bare adj_into_verb | P-M1 | MLP2@5 | 0.75 | 0.71 | 0.74 |
| C1 bare adj_into_verb | P-M1 | MLP3@5 | 0.98 | 0.98 | 0.98 |
| C1 bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.97 | 0.97 | 0.98 |
| C1 bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.97 | 0.97 | 0.98 |
| C1 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1 bare adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.96 | 0.97 | 0.98 |
| C1 bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M2 | K of L2H0@6 (query 11) | 0.28 | 0.40 | 0.42 |
| C1 det verb_into_adj | P-M2 | V of L2H1@4 (query 11) | 0.09 | 0.19 | 0.25 |
| C1 det verb_into_adj | P-M2 | MLP2@11 | 0.17 | 0.19 | 0.20 |
| C1 det verb_into_adj | P-M2 | MLP3@11 | 0.98 | 0.99 | 0.99 |
| C1 det verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.51 | 0.48 | 0.48 |
| C1 det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.51 | 0.48 | 0.48 |
| C1 det verb_into_adj | P-M2 | L2: K of both heads at the swapped word | 0.16 | 0.24 | 0.24 |
| C1 det verb_into_adj | P-M2 | L2: V of both heads at the swapped word | 0.09 | 0.20 | 0.25 |
| C1 det verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.52 | 0.68 | 0.70 |
| C1 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.49 | 0.43 | 0.46 |
| C1 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.66 | 0.80 | 0.81 |
| C1 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1 det verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.66 | 0.79 | 0.83 |
| C1 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.37 | 0.35 | 0.33 |
| C1 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | MLP0@6 | 1.00 | 1.00 | 0.99 |
| C1 det verb_into_adj | P-M1 | MLP2@6 | 0.61 | 0.61 | 0.57 |
| C1 det verb_into_adj | P-M1 | MLP3@6 | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.31 | 0.06 | 0.03 |
| C1 det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 0.99 |
| C1 det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1 det verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.85 | 0.59 | 0.48 |
| C1 det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M2 | K of L2H0@6 (query 11) | 0.46 | 0.41 | 0.36 |
| C1 det adj_into_verb | P-M2 | V of L2H0@4 (query 11) | 0.19 | 0.21 | 0.21 |
| C1 det adj_into_verb | P-M2 | MLP3@11 | 0.98 | 0.98 | 0.98 |
| C1 det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.59 | 0.48 | 0.39 |
| C1 det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.61 | 0.50 | 0.40 |
| C1 det adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.30 | 0.25 | 0.29 |
| C1 det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.49 | 0.51 | 0.52 |
| C1 det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.51 | 0.52 | 0.55 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.67 | 0.60 | 0.52 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.51 | 0.53 | 0.54 |
| C1 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.01 | 1.05 | 1.06 |
| C1 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1 det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.63 | 0.66 | 0.68 |
| C1 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.34 | 0.21 | 0.17 |
| C1 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | V of L0H0@4 (query 6) | 0.96 | 0.97 | 0.97 |
| C1 det adj_into_verb | P-M1 | MLP0@6 | 0.98 | 0.97 | 0.98 |
| C1 det adj_into_verb | P-M1 | MLP2@6 | 0.70 | 0.70 | 0.73 |
| C1 det adj_into_verb | P-M1 | MLP3@6 | 0.98 | 0.98 | 0.98 |
| C1 det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.98 | 0.97 | 0.98 |
| C1 det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.98 | 0.97 | 0.98 |
| C1 det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1 det adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.97 | 0.97 | 0.97 |
| C1 det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M2 | MLP3@13 | – | 0.98 | 0.98 |
| C2 bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | – | 0.54 | 0.50 |
| C2 bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | – | 0.53 | 0.50 |
| C2 bare verb_into_adj | P-M2 | L2: K of both heads at the swapped word | – | 0.25 | 0.30 |
| C2 bare verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | – | 0.52 | 0.63 |
| C2 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | – | 0.43 | 0.41 |
| C2 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | – | 0.65 | 0.82 |
| C2 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | – | 0.99 | 1.00 |
| C2 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | – | 0.98 | 0.99 |
| C2 bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | – | 0.47 | 0.49 |
| C2 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | – | 0.36 | 0.39 |
| C2 bare verb_into_adj | P-M2 | Everything together | – | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | MLP0@7 | – | 0.98 | 0.98 |
| C2 bare verb_into_adj | P-M1 | MLP2@7 | – | 0.40 | 0.38 |
| C2 bare verb_into_adj | P-M1 | MLP3@7 | – | 0.99 | 0.99 |
| C2 bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | – | 0.98 | 0.98 |
| C2 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | – | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | – | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | – | 1.00 | 1.00 |
| C2 bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | – | 0.48 | 0.28 |
| C2 bare verb_into_adj | P-M1 | Everything together | – | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M2 | K of L2H0@7 (query 12) | – | 0.42 | 0.34 |
| C2 bare adj_into_verb | P-M2 | MLP3@12 | – | 0.98 | 0.98 |
| C2 bare adj_into_verb | P-M2 | L2: K of both heads at the shared verb | – | 0.45 | 0.35 |
| C2 bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | – | 0.46 | 0.37 |
| C2 bare adj_into_verb | P-M2 | L2: K of both heads at the swapped word | – | 0.22 | 0.19 |
| C2 bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | – | 0.40 | 0.43 |
| C2 bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | – | 0.55 | 0.57 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | – | 0.47 | 0.40 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | – | 0.68 | 0.66 |
| C2 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | – | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | – | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | – | 0.63 | 0.59 |
| C2 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | – | 0.53 | 0.50 |
| C2 bare adj_into_verb | P-M2 | Everything together | – | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | V of L0H0@3 (query 7) | – | 0.97 | 0.97 |
| C2 bare adj_into_verb | P-M1 | MLP0@7 | – | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M1 | MLP2@7 | – | 0.56 | 0.63 |
| C2 bare adj_into_verb | P-M1 | MLP3@7 | – | 0.98 | 0.98 |
| C2 bare adj_into_verb | P-M1 | L0: K of both heads at the swapped word | – | 0.30 | 0.40 |
| C2 bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | – | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | – | 0.99 | 0.99 |
| C2 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | – | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | – | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | – | 1.00 | 1.00 |
| C2 bare adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | – | 0.97 | 0.97 |
| C2 bare adj_into_verb | P-M1 | Everything together | – | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M2 | MLP3@15 | 0.98 | 0.98 | 0.98 |
| C2 det verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.37 | 0.45 | 0.43 |
| C2 det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.36 | 0.45 | 0.43 |
| C2 det verb_into_adj | P-M2 | L2: K of both heads at the swapped word | 0.23 | 0.14 | 0.24 |
| C2 det verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.63 | 0.42 | 0.64 |
| C2 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.27 | 0.35 | 0.35 |
| C2 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.78 | 0.62 | 0.78 |
| C2 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 det verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.53 | 0.50 | 0.53 |
| C2 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.42 | 0.40 | 0.42 |
| C2 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | MLP0@8 | 0.90 | 0.99 | 0.91 |
| C2 det verb_into_adj | P-M1 | MLP2@8 | 0.36 | 0.47 | 0.38 |
| C2 det verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C2 det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.91 | 0.99 | 0.92 |
| C2 det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2 det verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.35 | 0.52 | 0.26 |
| C2 det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M2 | K of L2H0@8 (query 15) | 0.38 | 0.44 | 0.27 |
| C2 det adj_into_verb | P-M2 | MLP3@15 | 0.98 | 0.98 | 0.98 |
| C2 det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.42 | 0.52 | 0.31 |
| C2 det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.42 | 0.54 | 0.31 |
| C2 det adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.30 | 0.27 | 0.33 |
| C2 det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.49 | 0.48 | 0.49 |
| C2 det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.59 | 0.64 | 0.66 |
| C2 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.42 | 0.53 | 0.31 |
| C2 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.63 | 0.72 | 0.71 |
| C2 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2 det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.58 | 0.60 | 0.57 |
| C2 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.47 | 0.50 | 0.47 |
| C2 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M1 | V of L0H0@4 (query 8) | 0.97 | 0.96 | 0.95 |
| C2 det adj_into_verb | P-M1 | MLP0@8 | 0.99 | 0.99 | 0.98 |
| C2 det adj_into_verb | P-M1 | MLP2@8 | 0.59 | 0.50 | 0.52 |
| C2 det adj_into_verb | P-M1 | MLP3@8 | 0.98 | 0.98 | 0.98 |
| C2 det adj_into_verb | P-M1 | L0: K of both heads at the swapped word | 0.21 | 0.19 | 0.23 |
| C2 det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.99 | 0.99 | 0.98 |
| C2 det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.99 | 0.99 | 0.98 |
| C2 det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 1.00 | 0.99 |
| C2 det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2 det adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.96 | 0.96 | 0.95 |
| C2 det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3 bare verb_into_adj | P-M2 | MLP3@12 | 0.98 | – | – |
| C3 bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.35 | – | – |
| C3 bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.34 | – | – |
| C3 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.29 | – | – |
| C3 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | – | – |
| C3 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | – | – |
| C3 bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.53 | – | – |
| C3 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.43 | – | – |
| C3 bare verb_into_adj | P-M2 | Everything together | 1.00 | – | – |
| C3 bare verb_into_adj | P-M1 | MLP0@8 | 0.78 | – | – |
| C3 bare verb_into_adj | P-M1 | MLP2@8 | 0.22 | – | – |
| C3 bare verb_into_adj | P-M1 | MLP3@8 | 0.99 | – | – |
| C3 bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.79 | – | – |
| C3 bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | – | – |
| C3 bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | – | – |
| C3 bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | – | – |
| C3 bare verb_into_adj | P-M1 | Everything together | 1.00 | – | – |
| C3 bare adj_into_verb | P-M2 | K of L2H0@8 (query 11) | 0.58 | – | – |
| C3 bare adj_into_verb | P-M2 | K of L2H1@8 (query 11) | 0.52 | – | – |
| C3 bare adj_into_verb | P-M2 | MLP3@11 | 0.98 | – | – |
| C3 bare adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 1.00 | – | – |
| C3 bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 1.01 | – | – |
| C3 bare adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.36 | – | – |
| C3 bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.51 | – | – |
| C3 bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.64 | – | – |
| C3 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 1.01 | – | – |
| C3 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.57 | – | – |
| C3 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | – | – |
| C3 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | – | – |
| C3 bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.61 | – | – |
| C3 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.49 | – | – |
| C3 bare adj_into_verb | P-M2 | Everything together | 1.00 | – | – |
| C3 bare adj_into_verb | P-M1 | V of L0H0@6 (query 8) | 0.98 | – | – |
| C3 bare adj_into_verb | P-M1 | MLP0@8 | 0.98 | – | – |
| C3 bare adj_into_verb | P-M1 | MLP1@8 | 0.33 | – | – |
| C3 bare adj_into_verb | P-M1 | MLP2@8 | 0.86 | – | – |
| C3 bare adj_into_verb | P-M1 | MLP3@8 | 0.98 | – | – |
| C3 bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.99 | – | – |
| C3 bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.98 | – | – |
| C3 bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | – | – |
| C3 bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | – | – |
| C3 bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | – | – |
| C3 bare adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.98 | – | – |
| C3 bare adj_into_verb | P-M1 | L1H1: Q, and K and V at every source position | 0.37 | – | – |
| C3 bare adj_into_verb | P-M1 | Everything together | 1.00 | – | – |
| C3 det verb_into_adj | P-M2 | MLP3@16 | 0.98 | – | 0.98 |
| C3 det verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.17 | – | 0.45 |
| C3 det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.15 | – | 0.45 |
| C3 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.13 | – | 0.44 |
| C3 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | – | 1.00 |
| C3 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | – | 0.99 |
| C3 det verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.55 | – | 0.55 |
| C3 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.45 | – | 0.44 |
| C3 det verb_into_adj | P-M2 | Everything together | 1.00 | – | 1.00 |
| C3 det verb_into_adj | P-M1 | MLP0@10 | 0.87 | – | 1.01 |
| C3 det verb_into_adj | P-M1 | MLP2@10 | 0.21 | – | 0.32 |
| C3 det verb_into_adj | P-M1 | MLP3@10 | 0.99 | – | 0.99 |
| C3 det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.88 | – | 1.01 |
| C3 det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | – | 1.00 |
| C3 det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | – | 1.00 |
| C3 det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | – | 1.00 |
| C3 det verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.09 | – | 0.71 |
| C3 det verb_into_adj | P-M1 | Everything together | 1.00 | – | 1.00 |
| C3 det adj_into_verb | P-M2 | K of L2H0@10 (query 16) | 0.56 | – | 0.54 |
| C3 det adj_into_verb | P-M2 | K of L2H1@8 (query 16) | 0.38 | – | 0.13 |
| C3 det adj_into_verb | P-M2 | K of L2H1@10 (query 16) | 0.50 | – | 0.49 |
| C3 det adj_into_verb | P-M2 | MLP3@16 | 0.98 | – | 0.98 |
| C3 det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 1.00 | – | 0.99 |
| C3 det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 1.00 | – | 1.00 |
| C3 det adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.70 | – | 0.46 |
| C3 det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.50 | – | 0.48 |
| C3 det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.83 | – | 0.55 |
| C3 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 1.00 | – | 1.00 |
| C3 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.78 | – | 0.54 |
| C3 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | – | 1.00 |
| C3 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | – | 0.99 |
| C3 det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.57 | – | 0.57 |
| C3 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.46 | – | 0.46 |
| C3 det adj_into_verb | P-M2 | Everything together | 1.00 | – | 1.00 |
| C3 det adj_into_verb | P-M1 | V of L0H0@8 (query 10) | 0.99 | – | 0.96 |
| C3 det adj_into_verb | P-M1 | MLP0@10 | 0.99 | – | 0.99 |
| C3 det adj_into_verb | P-M1 | MLP1@10 | 0.23 | – | 0.07 |
| C3 det adj_into_verb | P-M1 | MLP2@10 | 0.86 | – | 0.73 |
| C3 det adj_into_verb | P-M1 | MLP3@10 | 0.98 | – | 0.98 |
| C3 det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.99 | – | 0.99 |
| C3 det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.99 | – | 0.99 |
| C3 det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | – | 1.00 |
| C3 det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | – | 1.00 |
| C3 det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | – | 1.00 |
| C3 det adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.99 | – | 0.97 |
| C3 det adj_into_verb | P-M1 | Everything together | 1.00 | – | 1.00 |
| C4 bare verb_into_adj | P-M2 | MLP3@12 | 0.98 | 0.98 | 0.98 |
| C4 bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.34 | 0.28 | 0.27 |
| C4 bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.33 | 0.26 | 0.25 |
| C4 bare verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.23 | 0.13 | 0.17 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.32 | 0.25 | 0.24 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.41 | 0.24 | 0.33 |
| C4 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.49 | 0.51 | 0.53 |
| C4 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.41 | 0.42 | 0.44 |
| C4 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 bare adj_into_verb | P-M2 | K of L2H0@7 (query 10) | 0.38 | 0.49 | 0.46 |
| C4 bare adj_into_verb | P-M2 | V of L2H0@5 (query 10) | 0.22 | 0.22 | 0.21 |
| C4 bare adj_into_verb | P-M2 | K of L2H1@5 (query 10) | 0.52 | 0.55 | 0.55 |
| C4 bare adj_into_verb | P-M2 | K of L2H1@7 (query 10) | 0.30 | 0.32 | 0.32 |
| C4 bare adj_into_verb | P-M2 | MLP3@10 | 0.99 | 0.99 | 0.98 |
| C4 bare adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.76 | 0.85 | 0.84 |
| C4 bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.77 | 0.86 | 0.85 |
| C4 bare adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.56 | 0.60 | 0.63 |
| C4 bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.52 | 0.53 | 0.53 |
| C4 bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.86 | 0.88 | 0.90 |
| C4 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.77 | 0.86 | 0.84 |
| C4 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.83 | 0.85 | 0.86 |
| C4 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.65 | 0.64 | 0.62 |
| C4 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.55 | 0.54 | 0.52 |
| C4 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 det verb_into_adj | P-M2 | MLP3@16 | 0.98 | 0.98 | 0.98 |
| C4 det verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.27 | 0.26 | 0.25 |
| C4 det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.25 | 0.24 | 0.23 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.24 | 0.23 | 0.22 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.16 | 0.16 | 0.20 |
| C4 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 det verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.53 | 0.51 | 0.51 |
| C4 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.44 | 0.42 | 0.42 |
| C4 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C4 det adj_into_verb | P-M2 | K of L2H0@9 (query 14) | 0.51 | 0.46 | 0.46 |
| C4 det adj_into_verb | P-M2 | V of L2H0@7 (query 14) | 0.17 | 0.20 | 0.20 |
| C4 det adj_into_verb | P-M2 | K of L2H1@7 (query 14) | 0.53 | 0.55 | 0.56 |
| C4 det adj_into_verb | P-M2 | K of L2H1@9 (query 14) | 0.37 | 0.41 | 0.37 |
| C4 det adj_into_verb | P-M2 | MLP3@14 | 0.98 | 0.98 | 0.98 |
| C4 det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.91 | 0.89 | 0.88 |
| C4 det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.92 | 0.89 | 0.88 |
| C4 det adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.79 | 0.70 | 0.69 |
| C4 det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.51 | 0.52 | 0.52 |
| C4 det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.97 | 0.94 | 0.93 |
| C4 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.92 | 0.89 | 0.88 |
| C4 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.93 | 0.92 | 0.90 |
| C4 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C4 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C4 det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.59 | 0.61 | 0.62 |
| C4 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.49 | 0.51 | 0.52 |
| C4 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 bare verb_into_adj | P-M2 | MLP3@14 | 0.98 | 0.98 | 0.98 |
| C5 bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.40 | 0.43 | 0.45 |
| C5 bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.40 | 0.43 | 0.45 |
| C5 bare verb_into_adj | P-M2 | L2: K of both heads at the swapped word | 0.21 | 0.23 | 0.24 |
| C5 bare verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.58 | 0.64 | 0.65 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.40 | 0.43 | 0.46 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.53 | 0.60 | 0.57 |
| C5 bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 0.99 | 0.99 | 0.97 |
| C5 bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.54 | 0.57 | 0.56 |
| C5 bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.43 | 0.45 | 0.44 |
| C5 bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 bare adj_into_verb | P-M2 | K of L2H1@9 (query 12) | 0.21 | 0.18 | 0.19 |
| C5 bare adj_into_verb | P-M2 | MLP3@12 | 0.98 | 0.98 | 0.98 |
| C5 bare adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.38 | 0.32 | 0.32 |
| C5 bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.39 | 0.32 | 0.32 |
| C5 bare adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.28 | 0.17 | 0.15 |
| C5 bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.45 | 0.46 | 0.46 |
| C5 bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.47 | 0.47 | 0.44 |
| C5 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.42 | 0.35 | 0.34 |
| C5 bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.60 | 0.57 | 0.56 |
| C5 bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C5 bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.98 | 0.99 |
| C5 bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.50 | 0.48 | 0.49 |
| C5 bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.40 | 0.38 | 0.39 |
| C5 bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 det verb_into_adj | P-M2 | MLP3@20 | 0.98 | 0.98 | 0.98 |
| C5 det verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.41 | 0.50 | 0.47 |
| C5 det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.40 | 0.49 | 0.47 |
| C5 det verb_into_adj | P-M2 | L2: K of both heads at the swapped word | 0.22 | 0.31 | 0.27 |
| C5 det verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.60 | 0.77 | 0.69 |
| C5 det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.38 | 0.49 | 0.46 |
| C5 det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.47 | 0.68 | 0.61 |
| C5 det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 0.99 | 0.99 |
| C5 det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C5 det verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.57 | 0.60 | 0.56 |
| C5 det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.46 | 0.49 | 0.46 |
| C5 det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C5 det adj_into_verb | P-M2 | MLP3@18 | 0.98 | 0.98 | 0.98 |
| C5 det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.33 | 0.20 | 0.27 |
| C5 det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.33 | 0.21 | 0.28 |
| C5 det adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.34 | 0.30 | 0.33 |
| C5 det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.46 | 0.46 | 0.46 |
| C5 det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.55 | 0.51 | 0.54 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.34 | 0.21 | 0.29 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.71 | 0.62 | 0.68 |
| C5 det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C5 det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.98 | 0.98 | 0.99 |
| C5 det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.50 | 0.48 | 0.51 |
| C5 det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.40 | 0.38 | 0.41 |
| C5 det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M2 | MLP3@15 | 0.98 | 0.98 | 0.98 |
| C1-trained bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.50 | 0.51 | 0.50 |
| C1-trained bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.50 | 0.51 | 0.50 |
| C1-trained bare verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.37 | 0.18 | 0.24 |
| C1-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.49 | 0.51 | 0.50 |
| C1-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.70 | 0.50 | 0.61 |
| C1-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.50 | 0.46 | 0.49 |
| C1-trained bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.41 | 0.37 | 0.39 |
| C1-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | MLP0@5 | 0.98 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | MLP2@5 | 0.57 | 0.58 | 0.55 |
| C1-trained bare verb_into_adj | P-M1 | MLP3@5 | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.98 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.35 | 0.79 | 0.58 |
| C1-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M2 | K of L2H0@5 (query 13) | 0.53 | 0.55 | 0.54 |
| C1-trained bare adj_into_verb | P-M2 | K of L2H1@5 (query 13) | 0.20 | 0.12 | 0.12 |
| C1-trained bare adj_into_verb | P-M2 | MLP2@13 | 0.20 | 0.23 | 0.21 |
| C1-trained bare adj_into_verb | P-M2 | MLP3@13 | 0.98 | 0.98 | 0.98 |
| C1-trained bare adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.84 | 0.75 | 0.76 |
| C1-trained bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.84 | 0.77 | 0.77 |
| C1-trained bare adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.27 | 0.17 | 0.13 |
| C1-trained bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.49 | 0.49 | 0.49 |
| C1-trained bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.50 | 0.50 | 0.49 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.91 | 0.84 | 0.86 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.50 | 0.49 | 0.49 |
| C1-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.59 | 0.63 | 0.61 |
| C1-trained bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.50 | 0.54 | 0.51 |
| C1-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | V of L0H0@3 (query 5) | 0.96 | 0.96 | 0.97 |
| C1-trained bare adj_into_verb | P-M1 | MLP0@5 | 0.97 | 0.97 | 0.98 |
| C1-trained bare adj_into_verb | P-M1 | MLP2@5 | 0.75 | 0.71 | 0.74 |
| C1-trained bare adj_into_verb | P-M1 | MLP3@5 | 0.98 | 0.98 | 0.98 |
| C1-trained bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.97 | 0.97 | 0.98 |
| C1-trained bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.97 | 0.97 | 0.98 |
| C1-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained bare adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.96 | 0.96 | 0.98 |
| C1-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M2 | MLP3@19 | 0.98 | 0.98 | 0.98 |
| C1-trained det verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.47 | 0.50 | 0.45 |
| C1-trained det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.48 | 0.50 | 0.45 |
| C1-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.45 | 0.49 | 0.43 |
| C1-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.44 | 0.44 | 0.45 |
| C1-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained det verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.53 | 0.51 | 0.52 |
| C1-trained det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.43 | 0.41 | 0.43 |
| C1-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | MLP0@6 | 1.00 | 1.00 | 0.99 |
| C1-trained det verb_into_adj | P-M1 | MLP2@6 | 0.61 | 0.61 | 0.57 |
| C1-trained det verb_into_adj | P-M1 | MLP3@6 | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | L0: V of both heads at the swapped word | 0.31 | 0.06 | 0.03 |
| C1-trained det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 1.00 | 1.00 | 0.99 |
| C1-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained det verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.85 | 0.59 | 0.48 |
| C1-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M2 | K of L2H0@6 (query 17) | 0.53 | 0.54 | 0.54 |
| C1-trained det adj_into_verb | P-M2 | K of L2H1@6 (query 17) | 0.30 | 0.23 | 0.23 |
| C1-trained det adj_into_verb | P-M2 | MLP3@17 | 0.98 | 0.98 | 0.98 |
| C1-trained det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.91 | 0.86 | 0.88 |
| C1-trained det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.94 | 0.89 | 0.89 |
| C1-trained det adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.23 | 0.16 | 0.19 |
| C1-trained det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.49 | 0.49 | 0.49 |
| C1-trained det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.50 | 0.51 | 0.51 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.96 | 0.93 | 0.94 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.50 | 0.50 | 0.50 |
| C1-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C1-trained det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.57 | 0.59 | 0.57 |
| C1-trained det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.47 | 0.49 | 0.48 |
| C1-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | V of L0H0@4 (query 6) | 0.96 | 0.97 | 0.97 |
| C1-trained det adj_into_verb | P-M1 | MLP0@6 | 0.98 | 0.97 | 0.98 |
| C1-trained det adj_into_verb | P-M1 | MLP2@6 | 0.70 | 0.70 | 0.73 |
| C1-trained det adj_into_verb | P-M1 | MLP3@6 | 0.98 | 0.98 | 0.98 |
| C1-trained det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.98 | 0.97 | 0.98 |
| C1-trained det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.98 | 0.97 | 0.98 |
| C1-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C1-trained det adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.97 | 0.97 | 0.97 |
| C1-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M2 | MLP3@16 | 0.98 | 0.98 | 0.98 |
| C2-trained bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.47 | 0.48 | 0.44 |
| C2-trained bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.47 | 0.48 | 0.43 |
| C2-trained bare verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.50 | 0.41 | 0.52 |
| C2-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.44 | 0.46 | 0.40 |
| C2-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.71 | 0.64 | 0.81 |
| C2-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.98 | 0.99 |
| C2-trained bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.48 | 0.46 | 0.49 |
| C2-trained bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.39 | 0.36 | 0.39 |
| C2-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | MLP0@7 | 0.99 | 0.96 | 0.94 |
| C2-trained bare verb_into_adj | P-M1 | MLP2@7 | 0.41 | 0.38 | 0.38 |
| C2-trained bare verb_into_adj | P-M1 | MLP3@7 | 0.99 | 0.99 | 0.99 |
| C2-trained bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.99 | 0.96 | 0.94 |
| C2-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.63 | 0.41 | 0.30 |
| C2-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M2 | K of L2H0@7 (query 14) | 0.46 | 0.55 | 0.47 |
| C2-trained bare adj_into_verb | P-M2 | MLP3@14 | 0.98 | 0.99 | 0.98 |
| C2-trained bare adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.52 | 0.61 | 0.50 |
| C2-trained bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.53 | 0.63 | 0.52 |
| C2-trained bare adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.29 | 0.25 | 0.24 |
| C2-trained bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.49 | 0.49 | 0.50 |
| C2-trained bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.53 | 0.60 | 0.58 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.53 | 0.63 | 0.53 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.52 | 0.58 | 0.55 |
| C2-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.61 | 0.64 | 0.61 |
| C2-trained bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.52 | 0.54 | 0.51 |
| C2-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | V of L0H0@3 (query 7) | 0.94 | 0.96 | 0.97 |
| C2-trained bare adj_into_verb | P-M1 | MLP0@7 | 0.98 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M1 | MLP2@7 | 0.42 | 0.55 | 0.58 |
| C2-trained bare adj_into_verb | P-M1 | MLP3@7 | 0.98 | 0.98 | 0.98 |
| C2-trained bare adj_into_verb | P-M1 | L0: K of both heads at the swapped word | 0.09 | 0.33 | 0.37 |
| C2-trained bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.98 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.98 | 0.99 | 0.99 |
| C2-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained bare adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.94 | 0.96 | 0.96 |
| C2-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M2 | MLP3@19 | 0.98 | 0.98 | 0.98 |
| C2-trained det verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.34 | 0.45 | 0.35 |
| C2-trained det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.33 | 0.44 | 0.34 |
| C2-trained det verb_into_adj | P-M2 | L2: K and V of both heads at the swapped word | 0.46 | 0.36 | 0.49 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.28 | 0.41 | 0.30 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the swapped word | 0.73 | 0.52 | 0.69 |
| C2-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained det verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.52 | 0.50 | 0.52 |
| C2-trained det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.42 | 0.40 | 0.42 |
| C2-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | MLP0@8 | 0.90 | 0.98 | 0.88 |
| C2-trained det verb_into_adj | P-M1 | MLP2@8 | 0.36 | 0.44 | 0.37 |
| C2-trained det verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C2-trained det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.91 | 0.98 | 0.88 |
| C2-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained det verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.35 | 0.40 | 0.23 |
| C2-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M2 | K of L2H0@8 (query 17) | 0.53 | 0.53 | 0.42 |
| C2-trained det adj_into_verb | P-M2 | MLP3@17 | 0.98 | 0.98 | 0.98 |
| C2-trained det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.61 | 0.62 | 0.49 |
| C2-trained det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 0.62 | 0.63 | 0.50 |
| C2-trained det adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.37 | 0.29 | 0.47 |
| C2-trained det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.49 | 0.49 | 0.49 |
| C2-trained det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.58 | 0.59 | 0.70 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 0.62 | 0.62 | 0.49 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.56 | 0.57 | 0.62 |
| C2-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C2-trained det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.58 | 0.60 | 0.58 |
| C2-trained det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.48 | 0.50 | 0.48 |
| C2-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M1 | V of L0H0@4 (query 8) | 0.97 | 0.96 | 0.95 |
| C2-trained det adj_into_verb | P-M1 | MLP0@8 | 0.99 | 0.99 | 0.98 |
| C2-trained det adj_into_verb | P-M1 | MLP2@8 | 0.59 | 0.54 | 0.54 |
| C2-trained det adj_into_verb | P-M1 | MLP3@8 | 0.98 | 0.98 | 0.98 |
| C2-trained det adj_into_verb | P-M1 | L0: K of both heads at the swapped word | 0.21 | 0.28 | 0.26 |
| C2-trained det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.99 | 0.99 | 0.98 |
| C2-trained det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.99 | 0.99 | 0.98 |
| C2-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 0.99 | 1.00 | 0.99 |
| C2-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C2-trained det adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.96 | 0.96 | 0.95 |
| C2-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M2 | MLP3@15 | 0.98 | 0.98 | 0.98 |
| C3-trained bare verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.41 | 0.38 | 0.35 |
| C3-trained bare verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.41 | 0.38 | 0.35 |
| C3-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.39 | 0.34 | 0.32 |
| C3-trained bare verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained bare verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.53 | 0.52 | 0.55 |
| C3-trained bare verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.43 | 0.43 | 0.45 |
| C3-trained bare verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | MLP0@8 | 0.83 | 0.96 | 0.93 |
| C3-trained bare verb_into_adj | P-M1 | MLP2@8 | 0.23 | 0.30 | 0.25 |
| C3-trained bare verb_into_adj | P-M1 | MLP3@8 | 0.99 | 0.99 | 0.99 |
| C3-trained bare verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.85 | 0.97 | 0.93 |
| C3-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained bare verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.09 | 0.58 | 0.32 |
| C3-trained bare verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M2 | K of L2H0@8 (query 13) | 0.58 | 0.57 | 0.54 |
| C3-trained bare adj_into_verb | P-M2 | K of L2H1@8 (query 13) | 0.52 | 0.51 | 0.49 |
| C3-trained bare adj_into_verb | P-M2 | MLP3@13 | 0.98 | 0.98 | 0.98 |
| C3-trained bare adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 1.01 | 1.01 | 1.00 |
| C3-trained bare adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.36 | 0.40 | 0.36 |
| C3-trained bare adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.51 | 0.51 | 0.51 |
| C3-trained bare adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.61 | 0.56 | 0.59 |
| C3-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 1.01 | 1.01 | 1.01 |
| C3-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.55 | 0.53 | 0.54 |
| C3-trained bare adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained bare adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.59 | 0.59 | 0.58 |
| C3-trained bare adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.48 | 0.49 | 0.47 |
| C3-trained bare adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | V of L0H0@6 (query 8) | 0.97 | 0.94 | 0.94 |
| C3-trained bare adj_into_verb | P-M1 | MLP0@8 | 0.98 | 0.98 | 0.99 |
| C3-trained bare adj_into_verb | P-M1 | MLP1@8 | 0.27 | 0.13 | 0.19 |
| C3-trained bare adj_into_verb | P-M1 | MLP2@8 | 0.85 | 0.74 | 0.75 |
| C3-trained bare adj_into_verb | P-M1 | MLP3@8 | 0.98 | 0.98 | 0.98 |
| C3-trained bare adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.98 | 0.98 | 0.99 |
| C3-trained bare adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.98 | 0.98 | 0.99 |
| C3-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained bare adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.98 | 0.94 | 0.95 |
| C3-trained bare adj_into_verb | P-M1 | L1H1: Q, and K and V at every source position | 0.32 | 0.10 | 0.13 |
| C3-trained bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M2 | MLP3@20 | 0.98 | 0.98 | 0.98 |
| C3-trained det verb_into_adj | P-M2 | L2: K of both heads at the shared verb | 0.18 | 0.45 | 0.41 |
| C3-trained det verb_into_adj | P-M2 | L2: K and V of both heads at the shared verb | 0.17 | 0.45 | 0.42 |
| C3-trained det verb_into_adj | P-M2 | All layers: K and V of all heads at the shared verb | 0.17 | 0.43 | 0.40 |
| C3-trained det verb_into_adj | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained det verb_into_adj | P-M2 | L2H0: Q, and K and V at every source position | 0.55 | 0.53 | 0.55 |
| C3-trained det verb_into_adj | P-M2 | L2H1: Q, and K and V at every source position | 0.45 | 0.43 | 0.45 |
| C3-trained det verb_into_adj | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | MLP0@10 | 0.87 | 1.00 | 1.01 |
| C3-trained det verb_into_adj | P-M1 | MLP2@10 | 0.21 | 0.36 | 0.29 |
| C3-trained det verb_into_adj | P-M1 | MLP3@10 | 0.99 | 0.99 | 0.99 |
| C3-trained det verb_into_adj | P-M1 | L0: K and V of both heads at the swapped word | 0.88 | 1.00 | 1.01 |
| C3-trained det verb_into_adj | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained det verb_into_adj | P-M1 | L0H0: Q, and K and V at every source position | 0.09 | 0.66 | 0.59 |
| C3-trained det verb_into_adj | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M2 | K of L2H0@10 (query 18) | 0.56 | 0.55 | 0.54 |
| C3-trained det adj_into_verb | P-M2 | K of L2H1@8 (query 18) | 0.45 | 0.13 | 0.13 |
| C3-trained det adj_into_verb | P-M2 | K of L2H1@10 (query 18) | 0.49 | 0.47 | 0.48 |
| C3-trained det adj_into_verb | P-M2 | MLP3@18 | 0.98 | 0.98 | 0.98 |
| C3-trained det adj_into_verb | P-M2 | L2: K of both heads at the shared verb | 0.99 | 0.98 | 0.98 |
| C3-trained det adj_into_verb | P-M2 | L2: K and V of both heads at the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M2 | L2: K of both heads at the swapped word | 0.76 | 0.46 | 0.44 |
| C3-trained det adj_into_verb | P-M2 | L2: V of both heads at the swapped word | 0.50 | 0.49 | 0.50 |
| C3-trained det adj_into_verb | P-M2 | L2: K and V of both heads at the swapped word | 0.89 | 0.55 | 0.56 |
| C3-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M2 | All layers: K and V of all heads at the swapped word | 0.80 | 0.53 | 0.54 |
| C3-trained det adj_into_verb | P-M2 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M2 | All layers: Q of all heads and every MLP input at the reading position | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M2 | L2H0: Q, and K and V at every source position | 0.56 | 0.57 | 0.56 |
| C3-trained det adj_into_verb | P-M2 | L2H1: Q, and K and V at every source position | 0.46 | 0.47 | 0.46 |
| C3-trained det adj_into_verb | P-M2 | Everything together | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | V of L0H0@8 (query 10) | 0.99 | 0.93 | 0.96 |
| C3-trained det adj_into_verb | P-M1 | MLP0@10 | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M1 | MLP1@10 | 0.23 | 0.05 | 0.09 |
| C3-trained det adj_into_verb | P-M1 | MLP2@10 | 0.86 | 0.72 | 0.73 |
| C3-trained det adj_into_verb | P-M1 | MLP3@10 | 0.98 | 0.98 | 0.98 |
| C3-trained det adj_into_verb | P-M1 | L0: V of both heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M1 | L0: K and V of both heads at the swapped word | 0.99 | 0.99 | 0.99 |
| C3-trained det adj_into_verb | P-M1 | All layers: K and V of all heads at the swapped word | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | All layers: K and V of all heads from the swapped word to the shared verb | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | All layers: Q of all heads and every MLP input at the reading position | 1.00 | 1.00 | 1.00 |
| C3-trained det adj_into_verb | P-M1 | L0H0: Q, and K and V at every source position | 0.99 | 0.95 | 0.97 |
| C3-trained det adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 | 1.00 |

## Construction checks

All reported grids pass within 0.001.

| Grid | P-M2: own input (0) | P-M2: layer 0 K, V at the shared verb (0) | P-M1: own input (0) | P-M1: layer 0 K, V at the shared verb (0) | P-M1: everything together (1) |
|---|---|---|---|---|---|
| C1_bare_verb_into_adj_offset0 | 1.1e-06 | 1.3e-06 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C1_bare_verb_into_adj_offset50 | 7.1e-07 | 7e-07 | 1.2e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1_bare_verb_into_adj_offset99 | 1e-06 | 1e-06 | 1.4e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1_bare_adj_into_verb_offset0 | 3.5e-07 | 3.5e-07 | 1.1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C1_bare_adj_into_verb_offset50 | 3e-07 | 3e-07 | 1.2e-07 | 1.6e-07 | 1.0000 to 1.0000 |
| C1_bare_adj_into_verb_offset99 | 3e-07 | 3e-07 | 9.8e-08 | 1e-07 | 1.0000 to 1.0000 |
| C1_det_verb_into_adj_offset0 | 6.1e-07 | 6.1e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C1_det_verb_into_adj_offset50 | 3.2e-07 | 3.2e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C1_det_verb_into_adj_offset99 | 7.8e-07 | 7.8e-07 | 9.6e-08 | 1.6e-07 | 1.0000 to 1.0000 |
| C1_det_adj_into_verb_offset0 | 6.9e-07 | 6.9e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C1_det_adj_into_verb_offset50 | 3.9e-07 | 3.9e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1_det_adj_into_verb_offset99 | 4e-07 | 3.6e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C2_bare_verb_into_adj_offset50 | 3.5e-07 | 3.5e-07 | 9.9e-08 | 9.9e-08 | 1.0000 to 1.0000 |
| C2_bare_verb_into_adj_offset99 | 2e-07 | 1.9e-07 | 8.2e-08 | 8e-08 | 1.0000 to 1.0000 |
| C2_bare_adj_into_verb_offset50 | 2.5e-07 | 2.4e-07 | 9.5e-08 | 9.5e-08 | 1.0000 to 1.0000 |
| C2_bare_adj_into_verb_offset99 | 2.4e-07 | 1.9e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2_det_verb_into_adj_offset0 | 1.3e-07 | 1.6e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2_det_verb_into_adj_offset50 | 1.6e-07 | 1.5e-07 | 1.6e-07 | 1.6e-07 | 1.0000 to 1.0000 |
| C2_det_verb_into_adj_offset99 | 2.4e-07 | 7.8e-08 | 1.1e-07 | 9.6e-08 | 1.0000 to 1.0000 |
| C2_det_adj_into_verb_offset0 | 1.2e-07 | 1.5e-07 | 1.6e-07 | 1.6e-07 | 1.0000 to 1.0000 |
| C2_det_adj_into_verb_offset50 | 1.2e-07 | 1e-07 | 1.3e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2_det_adj_into_verb_offset99 | 2.1e-07 | 1.8e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C3_bare_verb_into_adj_offset0 | 3.7e-07 | 3.7e-07 | 1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3_bare_adj_into_verb_offset0 | 1.6e-07 | 1.7e-07 | 1.7e-07 | 1.7e-07 | 1.0000 to 1.0000 |
| C3_det_verb_into_adj_offset0 | 1.7e-07 | 1.7e-07 | 1.2e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3_det_verb_into_adj_offset99 | 1.1e-07 | 5.1e-08 | 1.7e-07 | 1.7e-07 | 1.0000 to 1.0000 |
| C3_det_adj_into_verb_offset0 | 2e-07 | 1.1e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C3_det_adj_into_verb_offset99 | 1.4e-07 | 1e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C4_bare_verb_into_adj_offset0 | 3.5e-07 | 2.6e-07 | – | – | – |
| C4_bare_verb_into_adj_offset50 | 3.1e-07 | 4.2e-07 | – | – | – |
| C4_bare_verb_into_adj_offset99 | 2.8e-07 | 3.8e-07 | – | – | – |
| C4_bare_adj_into_verb_offset0 | 2.7e-07 | 2.6e-07 | – | – | – |
| C4_bare_adj_into_verb_offset50 | 3e-07 | 3e-07 | – | – | – |
| C4_bare_adj_into_verb_offset99 | 3e-07 | 3e-07 | – | – | – |
| C4_det_verb_into_adj_offset0 | 1.5e-07 | 1.4e-07 | – | – | – |
| C4_det_verb_into_adj_offset50 | 2.3e-07 | 2.1e-07 | – | – | – |
| C4_det_verb_into_adj_offset99 | 2.6e-07 | 2.7e-07 | – | – | – |
| C4_det_adj_into_verb_offset0 | 1.3e-07 | 1.9e-07 | – | – | – |
| C4_det_adj_into_verb_offset50 | 3.1e-07 | 1.4e-07 | – | – | – |
| C4_det_adj_into_verb_offset99 | 1.5e-07 | 1.7e-07 | – | – | – |
| C5_bare_verb_into_adj_offset0 | 1.8e-07 | 8.3e-08 | – | – | – |
| C5_bare_verb_into_adj_offset50 | 1.7e-07 | 2.4e-07 | – | – | – |
| C5_bare_verb_into_adj_offset99 | 2.3e-07 | 3e-07 | – | – | – |
| C5_bare_adj_into_verb_offset0 | 3e-07 | 3e-07 | – | – | – |
| C5_bare_adj_into_verb_offset50 | 2.6e-07 | 2.7e-07 | – | – | – |
| C5_bare_adj_into_verb_offset99 | 2.4e-07 | 2.3e-07 | – | – | – |
| C5_det_verb_into_adj_offset0 | 1.7e-07 | 1.8e-07 | – | – | – |
| C5_det_verb_into_adj_offset50 | 2.3e-07 | 2.1e-07 | – | – | – |
| C5_det_verb_into_adj_offset99 | 1.9e-07 | 1.5e-07 | – | – | – |
| C5_det_adj_into_verb_offset0 | 1.5e-07 | 2.4e-07 | – | – | – |
| C5_det_adj_into_verb_offset50 | 8.2e-08 | 1.7e-07 | – | – | – |
| C5_det_adj_into_verb_offset99 | 1.6e-07 | 9.1e-08 | – | – | – |
| C1-trained_bare_verb_into_adj_offset0 | 1.6e-07 | 1.4e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_verb_into_adj_offset50 | 2.1e-07 | 1e-07 | 1.5e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_verb_into_adj_offset99 | 1.5e-07 | 6.3e-08 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset0 | 2.9e-07 | 2.9e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset50 | 2.4e-07 | 2.4e-07 | 1e-07 | 1e-07 | 1.0000 to 1.0000 |
| C1-trained_bare_adj_into_verb_offset99 | 3.1e-07 | 3.1e-07 | 1.3e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset0 | 3e-07 | 1.4e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset50 | 1.9e-07 | 1.6e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C1-trained_det_verb_into_adj_offset99 | 1.7e-07 | 1.7e-07 | 9.6e-08 | 1.6e-07 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset0 | 1.7e-07 | 1.4e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset50 | 1.5e-07 | 1.6e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C1-trained_det_adj_into_verb_offset99 | 1.5e-07 | 1e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset0 | 1.1e-07 | 1.1e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset50 | 1.9e-07 | 1.7e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_verb_into_adj_offset99 | 2.4e-07 | 3.2e-07 | 1.2e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset0 | 1.6e-07 | 1.4e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset50 | 1.8e-07 | 1.4e-07 | 1.1e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C2-trained_bare_adj_into_verb_offset99 | 1.6e-07 | 1.7e-07 | 1.6e-07 | 1.6e-07 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset0 | 1.8e-07 | 1.9e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset50 | 1.4e-07 | 2e-07 | 1.6e-07 | 1.6e-07 | 1.0000 to 1.0000 |
| C2-trained_det_verb_into_adj_offset99 | 1.5e-07 | 1.4e-07 | 1.1e-07 | 9.8e-08 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset0 | 1.2e-07 | 1.1e-07 | 1.6e-07 | 1.6e-07 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset50 | 1.4e-07 | 1.3e-07 | 1.3e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C2-trained_det_adj_into_verb_offset99 | 1.6e-07 | 2e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset0 | 1.8e-07 | 1.4e-07 | 1.1e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset50 | 1.6e-07 | 1.3e-07 | 1.4e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_verb_into_adj_offset99 | 1.6e-07 | 1e-07 | 9.9e-08 | 9.9e-08 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset0 | 2.6e-07 | 2.3e-07 | 1.7e-07 | 1.7e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset50 | 3.1e-07 | 3.1e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C3-trained_bare_adj_into_verb_offset99 | 3e-07 | 2.8e-07 | 1.5e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset0 | 2.7e-07 | 1.9e-07 | 1.2e-07 | 1.1e-07 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset50 | 1.5e-07 | 1.4e-07 | 1.4e-07 | 1.4e-07 | 1.0000 to 1.0000 |
| C3-trained_det_verb_into_adj_offset99 | 1.6e-07 | 1.6e-07 | 1.7e-07 | 1.7e-07 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset0 | 8e-08 | 1.9e-07 | 1.3e-07 | 1.3e-07 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset50 | 1e-07 | 2e-07 | 1.2e-07 | 1.2e-07 | 1.0000 to 1.0000 |
| C3-trained_det_adj_into_verb_offset99 | 1.4e-07 | 1.6e-07 | 1.7e-07 | 1.7e-07 | 1.0000 to 1.0000 |
