# Experiment 5, seed 43: residual-stream grids

Written by `run_closure_grids.py` from `grids.json` (96 grids, step 75,000). The residual stream of the counterfactual run is written into the original run at one head-initial position (1 to the shared verb) and one of five sites. A cell is the mean ± population standard deviation, over the kept pairs, of the normalized measurement: 0 = the original's value, 1 = the counterfactual's. A pair is kept when the model translates both of its sentences at the offset of the run; a grid with fewer than 16 kept pairs is not reported.

- **M2**, the primary measurement: the normalized `LD = logit(swapped verb) - logit(shared verb)`, read where the relative clause's noun has just been written and its verb comes next. That is the position that predicts the shared verb in the adjective sentence and the one that predicts the swapped verb in the verb sentence, so the two sentences are aligned by the noun. The patched run and the original are read at the original's position, the counterfactual at its own. A cell carries at a mean of at least 0.5 and is partial from 0.2. In `verb_into_adj` the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused; `adj_into_verb`, where both verbs are in the original, is the cleaner direction for the shared verb's column. The swapped word's own column mixes the clause decision with the identity of the swapped word.
- **The raw difference** is `logit(the original's gold word) - logit(the counterfactual's gold word)` at the M2 position, positive when unpatched. The gold word is the shared verb in the adjective sentence and the swapped verb in the verb sentence.
- **The top prediction** at the M2 position is given as the fractions of the kept pairs for which it is the original's gold word, the counterfactual's gold word (the flip rate) and another word. Where another word is the top prediction of at least 5% of the kept pairs, the page says what those words are in their pairs (a relativizer of the original's sentence, the noun, the adjective, another verb of the original's sentence, a word absent from the original, another word of the original) and names the 3 most frequent. The shares per kind of word count each pair with what the word is in that pair; a named word has the kind it is in most of the pairs that predict it.
- **M1**: the normalized `log P(verb) - log P(Det, Adj, N)` of the next word at the shared verb, with the same cut-offs.
- **M0**, a control that the patch works: the normalized `LD = logit(noun) - logit(adjective)` where the first head-final word on which the two translations differ is predicted. It is expected near 1 at the swapped word at the Embedding and after Layer 0, and near 0 at the shared verb at every site; at the swapped word it falls in the upper layers and is 0 after Layer 3 by construction. It has no part in the reading of the shared verb.
- **The relativizer measurement**, the first design's M2, for the record only and without verdicts: the normalized `LD = logit(relativizer) - logit(shared verb)` where head-final word `j` is predicted in both sentences. At that position the two sentences have already been given different head-final words, so no head-initial patch can bring it near 1.

## Grids at offset 0

30 of 32 grids are reported. Not reported: C2 bare verb_into_adj (8 of 64 pairs translated); C2 bare adj_into_verb (8 of 64 pairs translated).

### C1: the shared verb closes relative clause 1 / matrix clause

Adjective sentence F005 `N [N V _] V` with an adjective, verb sentence F007 `N [_ V N] V N`.

#### C1, bare, verb_into_adj

- Kept: 32 of 64 pairs translated (original 64, counterfactual 32).
- Pair 0, original (adjective sentence): `iguana who zany dog touches waits` -> `zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog touches tiger` -> `dog kicks who iguana tiger touches`.
- M2 is read at position 9 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 8). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -13.20 ± 3.88 in the original, +15.99 ± 2.97 in the counterfactual. Unpatched raw difference in the original's favour: +13.20 ± 3.88. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.98 ± 0.02, Layer 1 0.88 ± 0.08.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 0 0.36 ± 0.13; position 5 (shared verb): Layer 0 0.46 ± 0.17, Layer 1 0.48 ± 0.18.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +9.67 ± 0.09 in the original, -8.97 ± 0.04 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 7 of the original (the counterfactual's own value at its position 7). Unpatched `LD = logit(noun) - logit(adjective)`: -23.86 ± 4.29 in the original, +25.66 ± 4.56 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.88 ± 0.08 | -0.02 ± 0.08 | 0.48 ± 0.18 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.98 ± 0.03 | 0.64 ± 0.16 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.36 ± 0.13 | 0.01 ± 0.02 | 0.46 ± 0.17 | 0.03 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 0.98 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 9 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +13.20 ± 3.88 | +13.20 ± 3.88 | +13.20 ± 3.88 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +13.24 ± 3.88 | +13.22 ± 3.85 | +13.19 ± 3.88 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -12.44 ± 3.84 | +13.57 ± 3.32 | -0.49 ± 6.84 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 0 | +2.71 ± 4.11 | +12.81 ± 3.95 | -0.04 ± 6.84 | 0.72 / 0.28 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Embedding | -15.46 ± 3.10 | +13.20 ± 3.88 | +13.20 ± 3.88 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 5 (shared verb), 1.00: the adjective 1.00. Most frequent: `gentle` 0.09, `jolly` 0.09, `lazy` 0.09.
- Layer 0 at 5 (shared verb), 1.00: the adjective 1.00. Most frequent: `gentle` 0.09, `jolly` 0.09, `lazy` 0.09.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 9 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -16.77 ± 1.66 in the original, +20.99 ± 1.84 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.27 ± 0.09 | -0.01 ± 0.03 | 0.36 ± 0.11 |
| Layer 0 | 0.02 ± 0.05 | 0.01 ± 0.01 | 0.34 ± 0.11 |
| Embedding | 0.34 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_bare_verb_into_adj_offset0](C1_bare_verb_into_adj_offset0.png)

#### C1, bare, adj_into_verb

- Kept: 32 of 64 pairs translated (original 32, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog touches tiger` -> `dog kicks who iguana tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog touches waits` -> `zany dog touches who iguana waits`.
- M2 is read at position 8 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 9). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.99 ± 2.97 in the original, -13.20 ± 3.88 in the counterfactual. Unpatched raw difference in the original's favour: +15.99 ± 2.97. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.98 ± 0.03, Layer 0 0.51 ± 0.18, Layer 1 0.58 ± 0.19; position 5 (shared verb): Layer 0 0.76 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): position 5 (shared verb): Layer 1 0.23 ± 0.13.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.97 ± 0.04 in the original, +9.67 ± 0.09 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 0 0.97 ± 0.01, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 7 of the original (the counterfactual's own value at its position 7). Unpatched `LD = logit(noun) - logit(adjective)`: +25.66 ± 4.56 in the original, -23.86 ± 4.29 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.58 ± 0.19 | -0.01 ± 0.01 | 0.23 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.33 ± 0.16 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.03 |
| Layer 0 | 0.51 ± 0.18 | -0.01 ± 0.01 | 0.76 ± 0.13 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.97 ± 0.01 | 1.00 ± 0.00 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.94 |
| Embedding | 0.98 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 8 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.99 ± 2.97 | +15.99 ± 2.97 | +15.99 ± 2.97 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +16.00 ± 2.96 | +16.00 ± 2.98 | +15.98 ± 2.97 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.64 ± 4.69 | +16.18 ± 3.01 | +9.19 ± 4.54 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.97 / 0.03 / 0.00 |
| Layer 0 | +0.97 ± 6.82 | +16.15 ± 3.00 | -6.02 ± 3.93 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.06 / 0.94 / 0.00 |
| Embedding | -12.70 ± 4.06 | +15.99 ± 2.97 | +15.99 ± 2.97 | 0.00 / 0.94 / 0.06 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 3 (swapped word), 1.00: the noun 1.00. Most frequent: `cat` 0.12, `bird` 0.09, `mole` 0.09.
- Layer 0 at 3 (swapped word), 1.00: the adjective 1.00. Most frequent: `gentle` 0.09, `jolly` 0.09, `lazy` 0.09.
- Embedding at 3 (swapped word), 0.06: the adjective 0.06. Most frequent: `dark` 0.03, `kind` 0.03.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 9 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +20.99 ± 1.84 in the original, -16.77 ± 1.66 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_bare_adj_into_verb_offset0](C1_bare_adj_into_verb_offset0.png)

#### C1, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog touches waits` -> `this zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog touches this tiger` -> `this dog kicks who iguana this tiger touches`.
- M2 is read at position 11 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 11). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.60 ± 2.82 in the original, +15.72 ± 2.80 in the counterfactual. Unpatched raw difference in the original's favour: +15.60 ± 2.82. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 1 0.52 ± 0.15; position 6 (shared verb): Layer 1 0.51 ± 0.18.
- M2 partial (mean at least 0.2, below 0.5): position 6 (shared verb): Layer 0 0.49 ± 0.18.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +9.69 ± 0.08 in the original, -9.01 ± 0.05 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 9 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: -24.59 ± 4.39 in the original, +24.84 ± 4.46 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.52 ± 0.15 | 0.01 ± 0.02 | 0.51 ± 0.18 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.01 | 0.14 ± 0.09 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.19 ± 0.09 | 0.01 ± 0.01 | 0.49 ± 0.18 | 0.02 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 11 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.60 ± 2.82 | +15.60 ± 2.82 | +15.60 ± 2.82 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.60 ± 2.82 | +15.60 ± 2.82 | +15.60 ± 2.82 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.44 ± 5.03 | +15.31 ± 2.82 | -0.17 ± 6.12 | 0.45 / 0.55 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 0 | +9.85 ± 4.10 | +15.32 ± 2.88 | +0.36 ± 6.13 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Embedding | -15.71 ± 2.83 | +15.60 ± 2.82 | +15.60 ± 2.82 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 6 (shared verb), 1.00: the adjective 0.98, a word absent from the original 0.02. Most frequent: `calm` 0.06 (the adjective), `fancy` 0.06 (the adjective), `icy` 0.06 (the adjective).
- Layer 0 at 6 (shared verb), 1.00: the adjective 0.98, a word absent from the original 0.02. Most frequent: `calm` 0.06 (the adjective), `fancy` 0.06 (the adjective), `icy` 0.06 (the adjective).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.38 ± 1.36 in the original, +21.21 ± 2.09 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.11 ± 0.07 | 0.00 ± 0.01 | 0.40 ± 0.10 |
| Layer 0 | 0.01 ± 0.03 | 0.00 ± 0.01 | 0.38 ± 0.10 |
| Embedding | 0.39 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_det_verb_into_adj_offset0](C1_det_verb_into_adj_offset0.png)

#### C1, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog touches this tiger` -> `this dog kicks who iguana this tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog touches waits` -> `this zany dog touches who iguana waits`.
- M2 is read at position 11 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 11). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.72 ± 2.80 in the original, -15.60 ± 2.82 in the counterfactual. Unpatched raw difference in the original's favour: +15.72 ± 2.80. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 0.98 ± 0.03, Layer 1 0.51 ± 0.15; position 6 (shared verb): Layer 0 0.84 ± 0.09, Layer 1 0.61 ± 0.15.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 0 0.49 ± 0.18.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -9.01 ± 0.05 in the original, +9.69 ± 0.08 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 0 0.98 ± 0.01, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(noun) - logit(adjective)`: +24.84 ± 4.46 in the original, -24.59 ± 4.39 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.51 ± 0.15 | -0.01 ± 0.01 | 0.61 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.86 ± 0.08 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.77 |
| Layer 0 | 0.49 ± 0.18 | 0.00 ± 0.01 | 0.84 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 0.99 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.98 |
| Embedding | 0.98 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 11 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.72 ± 2.80 | +15.72 ± 2.80 | +15.72 ± 2.80 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.72 ± 2.81 | +15.73 ± 2.81 | +15.71 ± 2.81 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.27 ± 4.73 | +15.94 ± 2.83 | -3.49 ± 5.36 | 0.00 / 0.02 / 0.98 | 1.00 / 0.00 / 0.00 | 0.23 / 0.77 / 0.00 |
| Layer 0 | +0.37 ± 5.88 | +15.82 ± 2.81 | -10.76 ± 4.01 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.02 / 0.98 / 0.00 |
| Embedding | -15.03 ± 3.03 | +15.72 ± 2.80 | +15.72 ± 2.80 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 4 (swapped word), 0.98: the noun 0.92, a word absent from the original 0.06. Most frequent: `iguana` 0.08 (the noun), `mole` 0.08 (the noun), `cat` 0.06 (the noun).
- Layer 0 at 4 (swapped word), 1.00: the adjective 0.98, a word absent from the original 0.02. Most frequent: `calm` 0.06 (the adjective), `fancy` 0.06 (the adjective), `icy` 0.06 (the adjective).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.21 ± 2.09 in the original, -19.38 ± 1.36 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | -0.01 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 |
| Layer 0 | -0.01 ± 0.03 | 0.00 ± 0.01 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_det_adj_into_verb_offset0](C1_det_adj_into_verb_offset0.png)

### C2: the shared verb closes relative clause 1 / matrix clause; after an inner clause

Adjective sentence F030 `N [N [_ V] V _] V` with an adjective, verb sentence F037 `N [_ V N [_ V]] V N`.

#### C2, bare, verb_into_adj

Not reported: 8 of 64 pairs translated (original 64, counterfactual 8), fewer than 16.

![C2_bare_verb_into_adj_offset0](C2_bare_verb_into_adj_offset0.png)

#### C2, bare, adj_into_verb

Not reported: 8 of 64 pairs translated (original 8, counterfactual 64), fewer than 16.

![C2_bare_adj_into_verb_offset0](C2_bare_adj_into_verb_offset0.png)

#### C2, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog which pauses touches waits` -> `this pauses which zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog which pauses touches this tiger` -> `this pauses which dog kicks who iguana this tiger touches`.
- M2 is read at position 15 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.01 ± 2.74 in the original, +15.89 ± 2.82 in the counterfactual. Unpatched raw difference in the original's favour: +16.01 ± 2.74. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 0.97 ± 0.03, Layer 0 0.60 ± 0.14, Layer 1 0.63 ± 0.15.
- M2 partial (mean at least 0.2, below 0.5): position 8 (shared verb): Layer 0 0.25 ± 0.17, Layer 1 0.37 ± 0.19.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.25 ± 0.07 in the original, -8.99 ± 0.09 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.91 ± 0.19, Layer 1 0.99 ± 0.01, Layer 2 0.99 ± 0.01, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: -24.47 ± 4.43 in the original, +24.85 ± 4.38 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.63 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.37 ± 0.19 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.99 ± 0.01 | 0.99 ± 0.01 | 0.12 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.60 ± 0.14 | 0.00 ± 0.00 | 0.19 ± 0.14 | 0.01 ± 0.01 | 0.25 ± 0.17 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.91 ± 0.19 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Embedding | 0.97 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +16.01 ± 2.74 | +16.01 ± 2.74 | +16.01 ± 2.74 | +16.01 ± 2.74 | +16.01 ± 2.74 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +16.02 ± 2.74 | +16.01 ± 2.74 | +16.01 ± 2.74 | +16.01 ± 2.74 | +16.01 ± 2.74 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -3.89 ± 4.97 | +15.99 ± 2.73 | +16.01 ± 2.74 | +16.00 ± 2.74 | +4.51 ± 6.45 | 0.23 / 0.77 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.22 / 0.00 / 0.78 |
| Layer 0 | -2.93 ± 4.74 | +16.01 ± 2.74 | +9.94 ± 5.04 | +15.78 ± 2.77 | +8.14 ± 6.07 | 0.30 / 0.70 / 0.00 | 1.00 / 0.00 / 0.00 | 0.80 / 0.02 / 0.19 | 1.00 / 0.00 / 0.00 | 0.62 / 0.02 / 0.36 |
| Embedding | -14.89 ± 2.95 | +16.01 ± 2.74 | +16.01 ± 2.74 | +16.01 ± 2.74 | +16.01 ± 2.74 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 0 at 6, 0.19: a word absent from the original 0.16, the adjective 0.03. Most frequent: `observes` 0.03 (a word absent from the original), `touches` 0.03 (a word absent from the original), `vain` 0.03 (the adjective).
- Layer 1 at 8 (shared verb), 0.78: the adjective 0.47, a word absent from the original 0.31. Most frequent: `fancy` 0.06 (the adjective), `grabs` 0.05 (a word absent from the original), `icy` 0.05 (the adjective).
- Layer 0 at 8 (shared verb), 0.36: the adjective 0.20, a word absent from the original 0.16. Most frequent: `quiet` 0.05 (the adjective), `fancy` 0.03 (the adjective), `observes` 0.03 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.93 ± 1.34 in the original, +20.91 ± 1.95 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.15 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.27 ± 0.11 |
| Layer 0 | 0.13 ± 0.08 | 0.00 ± 0.00 | 0.07 ± 0.09 | -0.02 ± 0.01 | 0.19 ± 0.10 |
| Embedding | 0.38 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_det_verb_into_adj_offset0](C2_det_verb_into_adj_offset0.png)

#### C2, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog which pauses touches this tiger` -> `this pauses which dog kicks who iguana this tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog which pauses touches waits` -> `this pauses which zany dog touches who iguana waits`.
- M2 is read at position 15 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.89 ± 2.82 in the original, -16.01 ± 2.74 in the counterfactual. Unpatched raw difference in the original's favour: +15.89 ± 2.82. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.64 ± 0.18, Layer 1 0.59 ± 0.16.
- M2 partial (mean at least 0.2, below 0.5): position 8 (shared verb): Layer 1 0.42 ± 0.14.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.99 ± 0.09 in the original, +8.25 ± 0.07 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.99 ± 0.01, Layer 1 0.97 ± 0.01, Layer 2 0.98 ± 0.01, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: +24.85 ± 4.38 in the original, -24.47 ± 4.43 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.59 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.42 ± 0.14 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.97 ± 0.01 | 0.87 ± 0.08 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.30 |
| Layer 0 | 0.64 ± 0.18 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.89 ± 2.82 | +15.89 ± 2.82 | +15.89 ± 2.82 | +15.89 ± 2.82 | +15.89 ± 2.82 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.89 ± 2.82 | +15.89 ± 2.82 | +15.89 ± 2.82 | +15.89 ± 2.82 | +15.89 ± 2.82 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -3.17 ± 5.34 | +15.90 ± 2.83 | +15.89 ± 2.82 | +15.89 ± 2.82 | +2.23 ± 4.62 | 0.02 / 0.19 / 0.80 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.70 / 0.30 / 0.00 |
| Layer 0 | -4.84 ± 6.14 | +15.90 ± 2.83 | +15.89 ± 2.82 | +15.90 ± 2.82 | +15.82 ± 2.84 | 0.02 / 0.31 / 0.67 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.92 ± 2.77 | +15.89 ± 2.82 | +15.89 ± 2.82 | +15.89 ± 2.82 | +15.89 ± 2.82 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 4 (swapped word), 0.80: a word absent from the original 0.64, the noun 0.16. Most frequent: `touches` 0.08 (a word absent from the original), `grabs` 0.06 (a word absent from the original), `zaps` 0.06 (a word absent from the original).
- Layer 0 at 4 (swapped word), 0.67: a word absent from the original 0.50, the adjective 0.17. Most frequent: `touches` 0.06 (a word absent from the original), `drags` 0.05 (a word absent from the original), `joins` 0.05 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +20.91 ± 1.95 in the original, -19.93 ± 1.34 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_det_adj_into_verb_offset0](C2_det_adj_into_verb_offset0.png)

### C3: the shared verb closes relative clause 2 / matrix clause

Adjective sentence F032 `N [_ V N [N V _]] V` with an adjective, verb sentence F039 `N [_ V N [_ V N]] V N`.

#### C3, bare, verb_into_adj

- Kept: 42 of 64 pairs translated (original 64, counterfactual 42).
- Pair 0, original (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- M2 is read at position 12 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 11). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.39 ± 3.24 in the original, +16.22 ± 3.15 in the counterfactual. Unpatched raw difference in the original's favour: +16.39 ± 3.24. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): position 8 (shared verb): Layer 1 0.34 ± 0.18.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.37 ± 0.05 in the original, -8.75 ± 0.16 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.79 ± 0.28, Layer 1 1.00 ± 0.01, Layer 2 1.00 ± 0.01, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: -24.07 ± 2.99 in the original, +24.88 ± 3.42 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.03 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.34 ± 0.18 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 1.01 ± 0.02 | 0.10 ± 0.05 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.11 ± 0.10 | 0.00 ± 0.01 | 0.13 ± 0.10 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.79 ± 0.28 | 1.01 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.39 ± 3.24 | +16.39 ± 3.24 | +16.39 ± 3.24 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +16.71 ± 3.18 | +16.35 ± 3.25 | +16.39 ± 3.24 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +16.55 ± 3.22 | +16.35 ± 3.26 | +5.25 ± 6.01 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.33 / 0.02 / 0.64 |
| Layer 0 | +12.83 ± 4.85 | +16.37 ± 3.26 | +12.20 ± 3.78 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.28 ± 3.21 | +16.39 ± 3.24 | +16.39 ± 3.24 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 8 (shared verb), 0.64: a word absent from the original 0.33, another verb of the original's sentence 0.26, the noun 0.02, the adjective 0.02. Most frequent: `hugs` 0.07 (another verb of the original's sentence), `nudges` 0.05 (another verb of the original's sentence), `observes` 0.05 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.44 ± 1.38 in the original, +22.63 ± 2.19 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.24 ± 0.11 |
| Layer 0 | -0.01 ± 0.01 | -0.01 ± 0.00 | 0.09 ± 0.03 |
| Embedding | 0.38 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_bare_verb_into_adj_offset0](C3_bare_verb_into_adj_offset0.png)

#### C3, bare, adj_into_verb

- Kept: 42 of 64 pairs translated (original 42, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- M2 is read at position 11 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.22 ± 3.15 in the original, -16.39 ± 3.24 in the counterfactual. Unpatched raw difference in the original's favour: +16.22 ± 3.15. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.80 ± 0.14, Layer 1 0.60 ± 0.17; position 8 (shared verb): Layer 0 0.93 ± 0.07, Layer 1 1.01 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.75 ± 0.16 in the original, +8.37 ± 0.05 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.98 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: +24.88 ± 3.42 in the original, -24.07 ± 2.99 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 1.00 ± 0.00 | 0.03 ± 0.01 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.60 ± 0.17 | 0.00 ± 0.00 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 1.00 ± 0.00 | 0.88 ± 0.06 | -0.01 ± 0.02 | 0.00 ± 0.00 | 1.00 |
| Layer 0 | 0.80 ± 0.14 | 0.00 ± 0.00 | 0.93 ± 0.07 | -0.03 ± 0.04 | 0.00 ± 0.01 | 0.98 ± 0.00 | 1.00 ± 0.00 | -0.02 ± 0.02 | 0.01 ± 0.00 | 1.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 11 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.22 ± 3.15 | +16.22 ± 3.15 | +16.22 ± 3.15 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +16.37 ± 3.18 | +16.27 ± 3.18 | +16.24 ± 3.14 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -3.37 ± 5.77 | +16.27 ± 3.18 | -16.61 ± 3.22 | 0.07 / 0.19 / 0.74 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 0 | -9.76 ± 4.51 | +16.26 ± 3.18 | -14.10 ± 4.13 | 0.00 / 0.79 / 0.21 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Embedding | -16.33 ± 3.23 | +16.22 ± 3.15 | +16.22 ± 3.15 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 6 (swapped word), 0.74: a word absent from the original 0.38, another verb of the original's sentence 0.19, the noun 0.12, the adjective 0.05. Most frequent: `hugs` 0.07 (a word absent from the original), `lifts` 0.05 (a word absent from the original), `nudges` 0.05 (another verb of the original's sentence).
- Layer 0 at 6 (swapped word), 0.21: the noun 0.17, a word absent from the original 0.05. Most frequent: `fox` 0.02 (the noun), `goat` 0.02 (the noun), `hugs` 0.02 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +22.63 ± 2.19 in the original, -20.44 ± 1.38 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.02 ± 0.01 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.02 ± 0.01 |
| Embedding | 0.04 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_bare_adj_into_verb_offset0](C3_bare_adj_into_verb_offset0.png)

#### C3, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who lifts the dog which zany tiger touches waits` -> `this the zany tiger touches which dog lifts who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar` -> `this the tiger kicks which dog lifts who iguana the jaguar touches`.
- M2 is read at position 16 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.91 ± 2.73 in the original, +15.87 ± 2.73 in the counterfactual. Unpatched raw difference in the original's favour: +15.91 ± 2.73. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.00.
- M2 partial (mean at least 0.2, below 0.5): position 8 (swapped word): Layer 0 0.20 ± 0.15.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.39 ± 0.05 in the original, -9.05 ± 0.09 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 0 0.88 ± 0.23, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(noun) - logit(adjective)`: -25.23 ± 3.45 in the original, +25.10 ± 3.63 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.15 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.20 ± 0.15 | 0.00 ± 0.01 | 0.10 ± 0.08 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.88 ± 0.23 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.91 ± 2.73 | +15.91 ± 2.73 | +15.91 ± 2.73 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +16.08 ± 2.70 | +15.88 ± 2.73 | +15.91 ± 2.73 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +15.87 ± 2.74 | +15.88 ± 2.73 | +11.23 ± 4.03 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.94 / 0.02 / 0.05 |
| Layer 0 | +9.75 ± 5.55 | +15.89 ± 2.73 | +12.63 ± 3.29 | 0.95 / 0.05 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.87 ± 2.74 | +15.91 ± 2.73 | +15.91 ± 2.73 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones: none.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.83 ± 1.38 in the original, +22.11 ± 1.92 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.11 ± 0.05 |
| Layer 0 | 0.00 ± 0.03 | -0.01 ± 0.00 | 0.08 ± 0.03 |
| Embedding | 0.38 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_det_verb_into_adj_offset0](C3_det_verb_into_adj_offset0.png)

#### C3, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar` -> `this the tiger kicks which dog lifts who iguana the jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who lifts the dog which zany tiger touches waits` -> `this the zany tiger touches which dog lifts who iguana waits`.
- M2 is read at position 16 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.87 ± 2.73 in the original, -15.91 ± 2.73 in the counterfactual. Unpatched raw difference in the original's favour: +15.87 ± 2.73. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.84 ± 0.12, Layer 1 0.79 ± 0.15; position 10 (shared verb): Layer 0 0.91 ± 0.08, Layer 1 1.00 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -9.05 ± 0.09 in the original, +8.39 ± 0.05 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 0 0.99 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 15 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: +25.10 ± 3.63 in the original, -25.23 ± 3.45 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.05 ± 0.02 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.79 ± 0.15 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.96 ± 0.02 | 0.00 ± 0.01 | 0.00 ± 0.00 | 1.00 |
| Layer 0 | 0.84 ± 0.12 | 0.00 ± 0.00 | 0.91 ± 0.08 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.99 ± 0.00 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.11 ± 0.09 | 1.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.87 ± 2.73 | +15.87 ± 2.73 | +15.87 ± 2.73 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.90 ± 2.74 | +15.92 ± 2.74 | +15.88 ± 2.73 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -9.21 ± 5.03 | +15.91 ± 2.74 | -15.91 ± 2.73 | 0.02 / 0.75 / 0.23 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 0 | -10.91 ± 4.01 | +15.92 ± 2.74 | -13.21 ± 3.81 | 0.00 / 0.97 / 0.03 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Embedding | -15.93 ± 2.74 | +15.87 ± 2.73 | +15.87 ± 2.73 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 8 (swapped word), 0.23: a word absent from the original 0.16, the noun 0.06, another verb of the original's sentence 0.02. Most frequent: `hugs` 0.03 (another verb of the original's sentence), `tiger` 0.03 (the noun), `zaps` 0.03 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 17 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +22.11 ± 1.92 in the original, -20.83 ± 1.38 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.02 ± 0.01 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 |
| Embedding | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_det_adj_into_verb_offset0](C3_det_adj_into_verb_offset0.png)

### C4: the shared verb closes relative clause 2 / relative clause 1; on the subject

Adjective sentence F034 `N [N [N V _] V _] V` with an adjective, verb sentence F033 `N [N [_ V N] V _] V`.

#### C4, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who dog which zany tiger touches admires waits` -> `zany tiger touches which dog admires who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who dog which kicks tiger touches waits` -> `tiger kicks which dog touches who iguana waits`.
- M2 is read at position 12 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 10). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.87 ± 2.72 in the original, +15.66 ± 2.78 in the counterfactual. Unpatched raw difference in the original's favour: +15.87 ± 2.72. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 5 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.96 ± 0.03.
- M2 partial (mean at least 0.2, below 0.5): position 5 (swapped word): Layer 1 0.20 ± 0.11; position 7 (shared verb): Layer 1 0.32 ± 0.15.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(noun) - logit(adjective)`: -24.26 ± 3.30 in the original, +24.75 ± 3.74 in the counterfactual.

| Site | M2 at 5 (swapped word) | M2 at 6 | M2 at 7 (shared verb) | M0 at 5 (swapped word) | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.01 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.20 ± 0.11 | 0.00 ± 0.00 | 0.32 ± 0.15 | 1.03 ± 0.03 | 0.08 ± 0.04 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.96 ± 0.03 | 0.00 ± 0.01 | 0.16 ± 0.10 | 1.03 ± 0.02 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 5 (swapped word) | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 5 (swapped word) | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.87 ± 2.72 | +15.87 ± 2.72 | +15.87 ± 2.72 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +16.31 ± 2.67 | +15.88 ± 2.71 | +15.87 ± 2.72 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +9.52 ± 4.01 | +15.85 ± 2.71 | +5.62 ± 4.64 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.23 / 0.02 / 0.75 |
| Layer 0 | -14.45 ± 2.95 | +15.86 ± 2.72 | +10.75 ± 3.62 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.94 / 0.00 / 0.06 |
| Embedding | -15.70 ± 2.85 | +15.87 ± 2.72 | +15.87 ± 2.72 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 7 (shared verb), 0.75: another verb of the original's sentence 0.62, a word absent from the original 0.12. Most frequent: `ignores` 0.08 (another verb of the original's sentence), `rescues` 0.08 (another verb of the original's sentence), `grabs` 0.06 (another verb of the original's sentence).
- Layer 0 at 7 (shared verb), 0.06: another verb of the original's sentence 0.05, a word absent from the original 0.02. Most frequent: `grabs` 0.02 (another verb of the original's sentence), `mocks` 0.02 (another verb of the original's sentence), `rescues` 0.02 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.21 ± 1.42 in the original, +22.34 ± 1.92 in the counterfactual.

| Site | Relativizer measurement at 5 (swapped word) | at 6 | at 7 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.24 ± 0.08 |
| Layer 0 | 0.33 ± 0.07 | 0.00 ± 0.00 | 0.12 ± 0.05 |
| Embedding | 0.37 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_bare_verb_into_adj_offset0](C4_bare_verb_into_adj_offset0.png)

#### C4, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who dog which kicks tiger touches waits` -> `tiger kicks which dog touches who iguana waits`.
- Pair 0, counterfactual (adjective sentence): `iguana who dog which zany tiger touches admires waits` -> `zany tiger touches which dog admires who iguana waits`.
- M2 is read at position 10 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.66 ± 2.78 in the original, -15.87 ± 2.72 in the counterfactual. Unpatched raw difference in the original's favour: +15.66 ± 2.78. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 5 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.92 ± 0.09, Layer 1 0.84 ± 0.13; position 7 (shared verb): Layer 1 0.77 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 9 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: +24.75 ± 3.74 in the original, -24.26 ± 3.30 in the counterfactual.

| Site | M2 at 5 (swapped word) | M2 at 6 | M2 at 7 (shared verb) | M0 at 5 (swapped word) | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.84 ± 0.13 | 0.00 ± 0.00 | 0.77 ± 0.13 | 0.91 ± 0.04 | -0.03 ± 0.02 | 0.00 ± 0.00 | 0.98 |
| Layer 0 | 0.92 ± 0.09 | 0.00 ± 0.00 | 0.15 ± 0.12 | 1.00 ± 0.01 | -0.04 ± 0.02 | 0.00 ± 0.00 | 0.02 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 10 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 5 (swapped word) | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 5 (swapped word) | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.66 ± 2.78 | +15.66 ± 2.78 | +15.66 ± 2.78 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.82 ± 2.89 | +15.67 ± 2.77 | +15.71 ± 2.78 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -10.68 ± 4.49 | +15.67 ± 2.77 | -8.53 ± 4.51 | 0.00 / 0.98 / 0.02 | 1.00 / 0.00 / 0.00 | 0.02 / 0.98 / 0.00 |
| Layer 0 | -13.40 ± 3.77 | +15.67 ± 2.78 | +10.99 ± 4.60 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| Embedding | -15.83 ± 2.71 | +15.66 ± 2.78 | +15.66 ± 2.78 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones: none.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +22.34 ± 1.92 in the original, -20.21 ± 1.42 in the counterfactual.

| Site | Relativizer measurement at 5 (swapped word) | at 6 | at 7 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.00 |
| Embedding | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_bare_adj_into_verb_offset0](C4_bare_adj_into_verb_offset0.png)

#### C4, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who the dog which zany tiger touches admires waits` -> `this the zany tiger touches which dog admires who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who the dog which kicks tiger touches waits` -> `this the tiger kicks which dog touches who iguana waits`.
- M2 is read at position 16 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.99 ± 2.73 in the original, +15.79 ± 2.78 in the counterfactual. Unpatched raw difference in the original's favour: +15.99 ± 2.73. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.77 ± 0.17.
- M2 partial (mean at least 0.2, below 0.5): position 9 (shared verb): Layer 1 0.24 ± 0.14.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: -25.26 ± 3.37 in the original, +25.05 ± 3.69 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.08 ± 0.05 | 0.00 ± 0.00 | 0.24 ± 0.14 | 1.02 ± 0.01 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.77 ± 0.17 | 0.00 ± 0.00 | 0.09 ± 0.09 | 1.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.99 ± 2.73 | +15.99 ± 2.73 | +15.99 ± 2.73 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +16.25 ± 2.70 | +15.99 ± 2.72 | +15.99 ± 2.73 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +13.51 ± 3.15 | +15.98 ± 2.72 | +8.21 ± 4.46 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.61 / 0.00 / 0.39 |
| Layer 0 | -8.47 ± 5.81 | +16.00 ± 2.72 | +12.98 ± 3.53 | 0.12 / 0.88 / 0.00 | 1.00 / 0.00 / 0.00 | 0.98 / 0.00 / 0.02 |
| Embedding | -15.79 ± 2.79 | +15.99 ± 2.73 | +15.99 ± 2.73 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 9 (shared verb), 0.39: another verb of the original's sentence 0.31, a word absent from the original 0.08. Most frequent: `rescues` 0.06 (another verb of the original's sentence), `lifts` 0.05 (another verb of the original's sentence), `grabs` 0.03 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.57 ± 1.45 in the original, +21.97 ± 1.87 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.18 ± 0.08 |
| Layer 0 | 0.21 ± 0.10 | 0.00 ± 0.00 | 0.06 ± 0.05 |
| Embedding | 0.38 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_det_verb_into_adj_offset0](C4_det_verb_into_adj_offset0.png)

#### C4, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who the dog which kicks tiger touches waits` -> `this the tiger kicks which dog touches who iguana waits`.
- Pair 0, counterfactual (adjective sentence): `this iguana who the dog which zany tiger touches admires waits` -> `this the zany tiger touches which dog admires who iguana waits`.
- M2 is read at position 14 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.79 ± 2.78 in the original, -15.99 ± 2.73 in the counterfactual. Unpatched raw difference in the original's favour: +15.79 ± 2.78. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.00, Layer 0 1.00 ± 0.01, Layer 1 0.95 ± 0.06; position 9 (shared verb): Layer 0 0.51 ± 0.22, Layer 1 0.92 ± 0.05.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: +25.05 ± 3.69 in the original, -25.26 ± 3.37 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.06 ± 0.02 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.95 ± 0.06 | 0.00 ± 0.00 | 0.92 ± 0.05 | 0.99 ± 0.00 | -0.02 ± 0.01 | 0.00 ± 0.00 | 1.00 |
| Layer 0 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.51 ± 0.22 | 1.00 ± 0.00 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.45 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.79 ± 2.78 | +15.79 ± 2.78 | +15.79 ± 2.78 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.85 ± 2.82 | +15.82 ± 2.78 | +15.82 ± 2.78 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -14.45 ± 3.34 | +15.82 ± 2.78 | -13.48 ± 3.11 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 0 | -15.85 ± 2.77 | +15.83 ± 2.79 | -0.50 ± 7.21 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.55 / 0.45 / 0.00 |
| Embedding | -16.00 ± 2.72 | +15.79 ± 2.78 | +15.79 ± 2.78 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones: none.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.97 ± 1.87 in the original, -20.57 ± 1.45 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_det_adj_into_verb_offset0](C4_det_adj_into_verb_offset0.png)

### C5: the shared verb closes relative clause 2 / relative clause 1; on the object

Adjective sentence F050 `N V N [N [N V _] V _]` with an adjective, verb sentence F049 `N V N [N [_ V N] V _]`.

#### C5, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana lifts dog who tiger which zany jaguar touches admires` -> `iguana zany jaguar touches which tiger admires who dog lifts`.
- Pair 0, counterfactual (verb sentence): `iguana lifts dog who tiger which kicks jaguar touches` -> `iguana jaguar kicks which tiger touches who dog lifts`.
- M2 is read at position 14 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.83 ± 2.75 in the original, +15.66 ± 2.79 in the counterfactual. Unpatched raw difference in the original's favour: +15.83 ± 2.75. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.90 ± 0.04, Layer 1 0.63 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): position 9 (shared verb): Layer 0 0.25 ± 0.13, Layer 1 0.42 ± 0.14.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(noun) - logit(adjective)`: -23.04 ± 3.42 in the original, +25.37 ± 3.43 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.63 ± 0.13 | 0.00 ± 0.00 | 0.42 ± 0.14 | 1.01 ± 0.01 | 0.09 ± 0.05 | 0.00 ± 0.00 | 0.06 |
| Layer 0 | 0.90 ± 0.04 | 0.00 ± 0.00 | 0.25 ± 0.13 | 1.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.83 ± 2.75 | +15.83 ± 2.75 | +15.83 ± 2.75 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +14.82 ± 2.87 | +15.83 ± 2.76 | +15.79 ± 2.73 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -3.84 ± 4.28 | +15.83 ± 2.76 | +2.80 ± 4.47 | 0.12 / 0.88 / 0.00 | 1.00 / 0.00 / 0.00 | 0.17 / 0.06 / 0.77 |
| Layer 0 | -12.65 ± 3.02 | +15.84 ± 2.75 | +8.03 ± 4.47 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.77 / 0.02 / 0.22 |
| Embedding | -15.55 ± 2.80 | +15.83 ± 2.75 | +15.83 ± 2.75 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 9 (shared verb), 0.77: a word absent from the original 0.64, another verb of the original's sentence 0.12. Most frequent: `grabs` 0.20 (a word absent from the original), `chases` 0.06 (another verb of the original's sentence), `follows` 0.06 (a word absent from the original).
- Layer 0 at 9 (shared verb), 0.22: another verb of the original's sentence 0.14, a word absent from the original 0.08. Most frequent: `grabs` 0.06 (another verb of the original's sentence), `chases` 0.03 (another verb of the original's sentence), `sees` 0.03 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.26 ± 1.41 in the original, +23.10 ± 1.93 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.13 ± 0.07 | 0.00 ± 0.00 | 0.20 ± 0.08 |
| Layer 0 | 0.29 ± 0.07 | 0.00 ± 0.00 | 0.06 ± 0.07 |
| Embedding | 0.36 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_bare_verb_into_adj_offset0](C5_bare_verb_into_adj_offset0.png)

#### C5, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana lifts dog who tiger which kicks jaguar touches` -> `iguana jaguar kicks which tiger touches who dog lifts`.
- Pair 0, counterfactual (adjective sentence): `iguana lifts dog who tiger which zany jaguar touches admires` -> `iguana zany jaguar touches which tiger admires who dog lifts`.
- M2 is read at position 12 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.66 ± 2.79 in the original, -15.83 ± 2.75 in the counterfactual. Unpatched raw difference in the original's favour: +15.66 ± 2.79. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.91 ± 0.09, Layer 1 0.58 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): position 9 (shared verb): Layer 1 0.39 ± 0.13.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: +25.37 ± 3.43 in the original, -23.04 ± 3.42 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.11 ± 0.02 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.58 ± 0.14 | 0.00 ± 0.00 | 0.39 ± 0.13 | 0.91 ± 0.04 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.17 |
| Layer 0 | 0.91 ± 0.09 | 0.00 ± 0.00 | 0.19 ± 0.09 | 1.00 ± 0.00 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.02 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.66 ± 2.79 | +15.66 ± 2.79 | +15.66 ± 2.79 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.70 ± 2.92 | +15.65 ± 2.80 | +15.64 ± 2.80 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -2.78 ± 4.43 | +15.64 ± 2.79 | +3.20 ± 4.06 | 0.02 / 0.19 / 0.80 | 1.00 / 0.00 / 0.00 | 0.83 / 0.17 / 0.00 |
| Layer 0 | -12.98 ± 3.76 | +15.68 ± 2.80 | +9.80 ± 3.75 | 0.00 / 0.98 / 0.02 | 1.00 / 0.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| Embedding | -15.86 ± 2.77 | +15.66 ± 2.79 | +15.66 ± 2.79 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 7 (swapped word), 0.80: a word absent from the original 0.77, another verb of the original's sentence 0.03. Most frequent: `yanks` 0.25 (a word absent from the original), `grabs` 0.17 (a word absent from the original), `chases` 0.12 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +23.10 ± 1.93 in the original, -20.26 ± 1.41 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_bare_adj_into_verb_offset0](C5_bare_adj_into_verb_offset0.png)

#### C5, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana lifts the dog who this tiger which zany jaguar touches admires` -> `this iguana the this zany jaguar touches which tiger admires who dog lifts`.
- Pair 0, counterfactual (verb sentence): `this iguana lifts the dog who this tiger which kicks jaguar touches` -> `this iguana the this jaguar kicks which tiger touches who dog lifts`.
- M2 is read at position 20 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 18). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.96 ± 2.72 in the original, +15.87 ± 2.77 in the counterfactual. Unpatched raw difference in the original's favour: +15.96 ± 2.72. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 10 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.91 ± 0.05, Layer 1 0.62 ± 0.15.
- M2 partial (mean at least 0.2, below 0.5): position 12 (shared verb): Layer 0 0.27 ± 0.13, Layer 1 0.41 ± 0.14.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 18 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: -23.04 ± 3.60 in the original, +24.98 ± 3.45 in the counterfactual.

| Site | M2 at 10 (swapped word) | M2 at 11 | M2 at 12 (shared verb) | M0 at 10 (swapped word) | M0 at 11 | M0 at 12 (shared verb) | Flip rate at 12 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.62 ± 0.15 | 0.00 ± 0.00 | 0.41 ± 0.14 | 0.98 ± 0.01 | 0.05 ± 0.03 | 0.00 ± 0.00 | 0.03 |
| Layer 0 | 0.91 ± 0.05 | 0.00 ± 0.00 | 0.27 ± 0.13 | 0.98 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 20 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 10 (swapped word) | Raw difference at 11 | Raw difference at 12 (shared verb) | Top prediction at 10 (swapped word) | Top prediction at 11 | Top prediction at 12 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.96 ± 2.72 | +15.96 ± 2.72 | +15.96 ± 2.72 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.20 ± 2.85 | +15.94 ± 2.72 | +15.95 ± 2.70 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -3.84 ± 4.76 | +15.93 ± 2.72 | +3.10 ± 4.66 | 0.17 / 0.83 / 0.00 | 1.00 / 0.00 / 0.00 | 0.25 / 0.03 / 0.72 |
| Layer 0 | -12.98 ± 3.15 | +15.93 ± 2.71 | +7.45 ± 4.56 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.72 / 0.02 / 0.27 |
| Embedding | -15.76 ± 2.77 | +15.96 ± 2.72 | +15.96 ± 2.72 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 12 (shared verb), 0.72: a word absent from the original 0.61, another verb of the original's sentence 0.11. Most frequent: `chases` 0.11 (a word absent from the original), `escorts` 0.11 (a word absent from the original), `hugs` 0.08 (a word absent from the original).
- Layer 0 at 12 (shared verb), 0.27: a word absent from the original 0.19, another verb of the original's sentence 0.08. Most frequent: `chases` 0.06 (another verb of the original's sentence), `escorts` 0.06 (a word absent from the original), `ignores` 0.03 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 20 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.49 ± 1.43 in the original, +22.44 ± 1.87 in the counterfactual.

| Site | Relativizer measurement at 10 (swapped word) | at 11 | at 12 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.13 ± 0.07 | -0.01 ± 0.00 | 0.20 ± 0.10 |
| Layer 0 | 0.29 ± 0.07 | -0.01 ± 0.00 | 0.09 ± 0.08 |
| Embedding | 0.36 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_det_verb_into_adj_offset0](C5_det_verb_into_adj_offset0.png)

#### C5, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana lifts the dog who this tiger which kicks jaguar touches` -> `this iguana the this jaguar kicks which tiger touches who dog lifts`.
- Pair 0, counterfactual (adjective sentence): `this iguana lifts the dog who this tiger which zany jaguar touches admires` -> `this iguana the this zany jaguar touches which tiger admires who dog lifts`.
- M2 is read at position 18 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 20). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.87 ± 2.77 in the original, -15.96 ± 2.72 in the counterfactual. Unpatched raw difference in the original's favour: +15.87 ± 2.77. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 10 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.85 ± 0.11, Layer 1 0.63 ± 0.16.
- M2 partial (mean at least 0.2, below 0.5): position 12 (shared verb): Layer 1 0.33 ± 0.14.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(noun) - logit(adjective)`: +24.98 ± 3.45 in the original, -23.04 ± 3.60 in the counterfactual.

| Site | M2 at 10 (swapped word) | M2 at 11 | M2 at 12 (shared verb) | M0 at 10 (swapped word) | M0 at 11 | M0 at 12 (shared verb) | Flip rate at 12 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.09 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.63 ± 0.16 | 0.00 ± 0.00 | 0.33 ± 0.14 | 0.95 ± 0.03 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.11 |
| Layer 0 | 0.85 ± 0.11 | 0.00 ± 0.00 | 0.20 ± 0.11 | 1.00 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.03 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 18 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 10 (swapped word) | Raw difference at 11 | Raw difference at 12 (shared verb) | Top prediction at 10 (swapped word) | Top prediction at 11 | Top prediction at 12 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.87 ± 2.77 | +15.87 ± 2.77 | +15.87 ± 2.77 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.88 ± 2.83 | +15.88 ± 2.78 | +15.86 ± 2.77 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -4.11 ± 5.22 | +15.88 ± 2.78 | +5.32 ± 4.43 | 0.02 / 0.39 / 0.59 | 1.00 / 0.00 / 0.00 | 0.89 / 0.11 / 0.00 |
| Layer 0 | -11.33 ± 4.17 | +15.91 ± 2.79 | +9.66 ± 4.25 | 0.00 / 0.92 / 0.08 | 1.00 / 0.00 / 0.00 | 0.97 / 0.03 / 0.00 |
| Embedding | -16.02 ± 2.74 | +15.87 ± 2.77 | +15.87 ± 2.77 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 10 (swapped word), 0.59: a word absent from the original 0.56, another verb of the original's sentence 0.03. Most frequent: `grabs` 0.11 (a word absent from the original), `escorts` 0.09 (a word absent from the original), `chases` 0.06 (a word absent from the original).
- Layer 0 at 10 (swapped word), 0.08: a word absent from the original 0.06, another verb of the original's sentence 0.02. Most frequent: `grabs` 0.03 (a word absent from the original), `sees` 0.03 (a word absent from the original), `chases` 0.02 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 20). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +22.44 ± 1.87 in the original, -20.49 ± 1.43 in the counterfactual.

| Site | Relativizer measurement at 10 (swapped word) | at 11 | at 12 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_det_adj_into_verb_offset0](C5_det_adj_into_verb_offset0.png)

### C1-trained: the shared verb closes relative clause 1 / matrix clause; as C1, inside (1,2)

Adjective sentence F081 `N [N V _] V N [_ V N [_ V]]` with an adjective, verb sentence F079 `N [_ V N] V N [_ V N [_ V]]`.

#### C1-trained, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog touches watches tiger which pushes jaguar who waits` -> `zany dog touches who iguana waits who jaguar pushes which tiger watches`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog touches tiger which pushes jaguar who waits` -> `dog kicks who iguana waits who jaguar pushes which tiger touches`.
- M2 is read at position 15 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 13). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.95 ± 2.73 in the original, +15.79 ± 2.72 in the counterfactual. Unpatched raw difference in the original's favour: +15.95 ± 2.73. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.99 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 1 0.36 ± 0.13; position 5 (shared verb): Layer 0 0.49 ± 0.19, Layer 1 0.50 ± 0.19.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +9.67 ± 0.08 in the original, -8.98 ± 0.05 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 0 0.98 ± 0.06, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: -23.21 ± 4.37 in the original, +25.83 ± 4.44 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.36 ± 0.13 | 0.00 ± 0.00 | 0.50 ± 0.19 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.98 ± 0.04 | 0.61 ± 0.19 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.11 ± 0.04 | 0.00 ± 0.00 | 0.49 ± 0.19 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.98 ± 0.06 | 1.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.95 ± 2.73 | +15.95 ± 2.73 | +15.95 ± 2.73 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.96 ± 2.73 | +15.95 ± 2.73 | +15.95 ± 2.73 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +4.46 ± 4.50 | +15.94 ± 2.73 | +0.20 ± 6.28 | 0.88 / 0.12 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.02 / 0.98 |
| Layer 0 | +12.68 ± 3.04 | +15.97 ± 2.72 | +0.57 ± 6.36 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.02 / 0.98 |
| Embedding | -15.59 ± 2.76 | +15.95 ± 2.73 | +15.95 ± 2.73 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 5 (shared verb), 0.98: the adjective 0.92, a word absent from the original 0.05, another verb of the original's sentence 0.02. Most frequent: `fancy` 0.06 (the adjective), `icy` 0.06 (the adjective), `jolly` 0.06 (the adjective).
- Layer 0 at 5 (shared verb), 0.98: the adjective 0.92, a word absent from the original 0.05, another verb of the original's sentence 0.02. Most frequent: `fancy` 0.06 (the adjective), `icy` 0.06 (the adjective), `jolly` 0.06 (the adjective).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.00 ± 1.33 in the original, +21.05 ± 1.94 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.06 ± 0.04 | 0.00 ± 0.00 | 0.40 ± 0.10 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.39 ± 0.10 |
| Embedding | 0.38 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_bare_verb_into_adj_offset0](C1-trained_bare_verb_into_adj_offset0.png)

#### C1-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog touches tiger which pushes jaguar who waits` -> `dog kicks who iguana waits who jaguar pushes which tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog touches watches tiger which pushes jaguar who waits` -> `zany dog touches who iguana waits who jaguar pushes which tiger watches`.
- M2 is read at position 13 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.79 ± 2.72 in the original, -15.95 ± 2.73 in the counterfactual. Unpatched raw difference in the original's favour: +15.79 ± 2.72. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.01; position 5 (shared verb): Layer 0 0.93 ± 0.04, Layer 1 0.84 ± 0.07.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 0 0.49 ± 0.17, Layer 1 0.50 ± 0.15.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.98 ± 0.05 in the original, +9.67 ± 0.08 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 0 0.97 ± 0.01, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: +25.83 ± 4.44 in the original, -23.21 ± 4.37 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.50 ± 0.15 | 0.00 ± 0.00 | 0.84 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.29 ± 0.16 | 0.01 ± 0.02 | 0.00 ± 0.00 | 1.00 |
| Layer 0 | 0.49 ± 0.17 | 0.00 ± 0.00 | 0.93 ± 0.04 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.97 ± 0.01 | 1.00 ± 0.00 | -0.02 ± 0.02 | 0.00 ± 0.00 | 1.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 13 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.79 ± 2.72 | +15.79 ± 2.72 | +15.79 ± 2.72 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.80 ± 2.72 | +15.79 ± 2.72 | +15.79 ± 2.72 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.13 ± 4.67 | +15.82 ± 2.73 | -11.08 ± 3.52 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 0 | +0.14 ± 5.75 | +15.79 ± 2.72 | -13.68 ± 3.08 | 0.02 / 0.00 / 0.98 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Embedding | -15.86 ± 2.77 | +15.79 ± 2.72 | +15.79 ± 2.72 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 3 (swapped word), 1.00: the noun 0.59, a word absent from the original 0.39, another verb of the original's sentence 0.02. Most frequent: `zaps` 0.09 (a word absent from the original), `cat` 0.06 (the noun), `vulture` 0.06 (the noun).
- Layer 0 at 3 (swapped word), 0.98: the adjective 0.75, a word absent from the original 0.20, another verb of the original's sentence 0.03. Most frequent: `fancy` 0.06 (the adjective), `jolly` 0.06 (the adjective), `mean` 0.06 (the adjective).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.05 ± 1.94 in the original, -20.00 ± 1.33 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_bare_adj_into_verb_offset0](C1-trained_bare_adj_into_verb_offset0.png)

#### C1-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog touches watches this tiger which pushes the jaguar who waits` -> `this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog touches this tiger which pushes the jaguar who waits` -> `this dog kicks who iguana this the waits who jaguar pushes which tiger touches`.
- M2 is read at position 19 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 17). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.92 ± 2.70 in the original, +15.84 ± 2.76 in the counterfactual. Unpatched raw difference in the original's favour: +15.92 ± 2.70. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 0.99 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): position 6 (shared verb): Layer 0 0.43 ± 0.17, Layer 1 0.48 ± 0.16.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +9.69 ± 0.08 in the original, -9.01 ± 0.05 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(noun) - logit(adjective)`: -24.46 ± 4.44 in the original, +24.83 ± 4.50 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.14 ± 0.08 | 0.00 ± 0.00 | 0.48 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | 0.09 ± 0.06 | 0.00 ± 0.00 | 0.05 |
| Layer 0 | 0.06 ± 0.03 | 0.00 ± 0.00 | 0.43 ± 0.17 | 0.02 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 19 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.92 ± 2.70 | +15.92 ± 2.70 | +15.92 ± 2.70 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.92 ± 2.70 | +15.92 ± 2.70 | +15.92 ± 2.70 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +11.46 ± 3.75 | +15.91 ± 2.69 | +0.93 ± 5.33 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.03 / 0.05 / 0.92 |
| Layer 0 | +14.11 ± 2.94 | +15.93 ± 2.68 | +2.26 ± 5.47 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.08 / 0.05 / 0.88 |
| Embedding | -15.39 ± 2.80 | +15.92 ± 2.70 | +15.92 ± 2.70 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 6 (shared verb), 0.92: a word absent from the original 0.41, the adjective 0.39, another verb of the original's sentence 0.11, the noun 0.02. Most frequent: `ignores` 0.09 (a word absent from the original), `watches` 0.08 (another verb of the original's sentence), `vain` 0.06 (the adjective).
- Layer 0 at 6 (shared verb), 0.88: the adjective 0.39, a word absent from the original 0.39, another verb of the original's sentence 0.09. Most frequent: `ignores` 0.08 (a word absent from the original), `watches` 0.08 (a word absent from the original), `vain` 0.06 (the adjective).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.02 ± 1.38 in the original, +21.25 ± 1.97 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.37 ± 0.09 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.34 ± 0.09 |
| Embedding | 0.38 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_det_verb_into_adj_offset0](C1-trained_det_verb_into_adj_offset0.png)

#### C1-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog touches this tiger which pushes the jaguar who waits` -> `this dog kicks who iguana this the waits who jaguar pushes which tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog touches watches this tiger which pushes the jaguar who waits` -> `this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`.
- M2 is read at position 17 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 19). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.84 ± 2.76 in the original, -15.92 ± 2.70 in the counterfactual. Unpatched raw difference in the original's favour: +15.84 ± 2.76. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.50 ± 0.15, Layer 1 0.50 ± 0.15; position 6 (shared verb): Layer 0 0.95 ± 0.03, Layer 1 0.94 ± 0.04.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -9.01 ± 0.05 in the original, +9.69 ± 0.08 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 0 0.98 ± 0.01, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 16 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: +24.83 ± 4.50 in the original, -24.46 ± 4.44 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.50 ± 0.15 | 0.00 ± 0.00 | 0.94 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.91 ± 0.06 | 0.00 ± 0.01 | 0.00 ± 0.00 | 1.00 |
| Layer 0 | 0.50 ± 0.15 | 0.00 ± 0.00 | 0.95 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 1.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 17 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.84 ± 2.76 | +15.84 ± 2.76 | +15.84 ± 2.76 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.84 ± 2.76 | +15.84 ± 2.76 | +15.84 ± 2.76 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.27 ± 4.68 | +15.86 ± 2.76 | -13.97 ± 2.98 | 0.02 / 0.02 / 0.97 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 0 | -0.19 ± 4.70 | +15.84 ± 2.76 | -14.44 ± 2.90 | 0.02 / 0.02 / 0.97 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Embedding | -15.91 ± 2.72 | +15.84 ± 2.76 | +15.84 ± 2.76 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 4 (swapped word), 0.97: a word absent from the original 0.66, the noun 0.27, another verb of the original's sentence 0.05. Most frequent: `zaps` 0.11 (a word absent from the original), `drags` 0.08 (a word absent from the original), `grabs` 0.06 (another verb of the original's sentence).
- Layer 0 at 4 (swapped word), 0.97: a word absent from the original 0.70, the adjective 0.19, the noun 0.05, another verb of the original's sentence 0.03. Most frequent: `zaps` 0.11 (a word absent from the original), `watches` 0.08 (a word absent from the original), `ignores` 0.06 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 18 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.25 ± 1.97 in the original, -20.02 ± 1.38 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_det_adj_into_verb_offset0](C1-trained_det_adj_into_verb_offset0.png)

### C2-trained: the shared verb closes relative clause 1 / matrix clause; as C2, inside (2,1)

Adjective sentence F062 `N [N [_ V] V _] V N [_ V]` with an adjective, verb sentence F061 `N [_ V N [_ V]] V N [_ V]`.

#### C2-trained, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog which pauses touches watches tiger who waits` -> `pauses which zany dog touches who iguana waits who tiger watches`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog which pauses touches tiger who waits` -> `pauses which dog kicks who iguana waits who tiger touches`.
- M2 is read at position 16 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.99 ± 2.72 in the original, +15.85 ± 2.73 in the counterfactual. Unpatched raw difference in the original's favour: +15.99 ± 2.72. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.99 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 0 0.48 ± 0.12, Layer 1 0.49 ± 0.13; position 7 (shared verb): Layer 0 0.46 ± 0.18, Layer 1 0.47 ± 0.19.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.27 ± 0.06 in the original, -8.84 ± 0.07 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 0.99 ± 0.02, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: -24.58 ± 4.48 in the original, +25.18 ± 4.40 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.01 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.49 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.47 ± 0.19 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.02 | 1.00 ± 0.00 | 0.99 ± 0.01 | 0.44 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 |
| Layer 0 | 0.48 ± 0.12 | 0.00 ± 0.00 | 0.08 ± 0.06 | 0.00 ± 0.01 | 0.46 ± 0.18 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.99 ± 0.02 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.99 ± 2.72 | +15.99 ± 2.72 | +15.99 ± 2.72 | +15.99 ± 2.72 | +15.99 ± 2.72 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +16.05 ± 2.71 | +16.00 ± 2.72 | +15.99 ± 2.72 | +15.99 ± 2.72 | +15.99 ± 2.72 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +0.37 ± 4.35 | +15.98 ± 2.71 | +15.99 ± 2.72 | +15.99 ± 2.72 | +0.99 ± 6.25 | 0.53 / 0.47 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.08 / 0.03 / 0.89 |
| Layer 0 | +0.77 ± 4.11 | +16.00 ± 2.72 | +13.58 ± 3.18 | +15.88 ± 2.71 | +1.44 ± 6.13 | 0.59 / 0.41 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.12 / 0.03 / 0.84 |
| Embedding | -15.61 ± 2.76 | +15.99 ± 2.72 | +15.99 ± 2.72 | +15.99 ± 2.72 | +15.99 ± 2.72 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 7 (shared verb), 0.89: a word absent from the original 0.64, the adjective 0.19, another verb of the original's sentence 0.06. Most frequent: `touches` 0.20 (a word absent from the original), `zaps` 0.08 (a word absent from the original), `icy` 0.06 (the adjective).
- Layer 0 at 7 (shared verb), 0.84: a word absent from the original 0.66, the adjective 0.12, another verb of the original's sentence 0.06. Most frequent: `touches` 0.19 (a word absent from the original), `ignores` 0.09 (a word absent from the original), `zaps` 0.08 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.73 ± 1.39 in the original, +21.01 ± 1.95 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.08 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.29 ± 0.11 |
| Layer 0 | 0.07 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.03 | -0.01 ± 0.01 | 0.27 ± 0.11 |
| Embedding | 0.37 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_bare_verb_into_adj_offset0](C2-trained_bare_verb_into_adj_offset0.png)

#### C2-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog which pauses touches tiger who waits` -> `pauses which dog kicks who iguana waits who tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog which pauses touches watches tiger who waits` -> `pauses which zany dog touches who iguana waits who tiger watches`.
- M2 is read at position 14 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.85 ± 2.73 in the original, -15.99 ± 2.72 in the counterfactual. Unpatched raw difference in the original's favour: +15.85 ± 2.73. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.55 ± 0.16, Layer 1 0.53 ± 0.15; position 7 (shared verb): Layer 1 0.54 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.84 ± 0.07 in the original, +8.27 ± 0.06 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 0.98 ± 0.01, Layer 1 0.95 ± 0.01, Layer 2 0.96 ± 0.01, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: +25.18 ± 4.40 in the original, -24.58 ± 4.48 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.96 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.53 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.54 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.95 ± 0.01 | 0.56 ± 0.13 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.66 |
| Layer 0 | 0.55 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.06 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 0.99 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.85 ± 2.73 | +15.85 ± 2.73 | +15.85 ± 2.73 | +15.85 ± 2.73 | +15.85 ± 2.73 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.85 ± 2.73 | +15.85 ± 2.74 | +15.85 ± 2.73 | +15.85 ± 2.73 | +15.84 ± 2.73 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.98 ± 4.64 | +15.86 ± 2.74 | +15.85 ± 2.73 | +15.85 ± 2.73 | -1.34 ± 3.89 | 0.00 / 0.05 / 0.95 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.34 / 0.66 / 0.00 |
| Layer 0 | -1.72 ± 5.36 | +15.84 ± 2.74 | +15.84 ± 2.73 | +15.85 ± 2.73 | +14.62 ± 3.49 | 0.03 / 0.09 / 0.88 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.01 ± 2.71 | +15.85 ± 2.73 | +15.85 ± 2.73 | +15.85 ± 2.73 | +15.85 ± 2.73 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 3 (swapped word), 0.95: a word absent from the original 0.86, the noun 0.09. Most frequent: `touches` 0.20 (a word absent from the original), `lifts` 0.08 (a word absent from the original), `zaps` 0.08 (a word absent from the original).
- Layer 0 at 3 (swapped word), 0.88: a word absent from the original 0.86, the adjective 0.02. Most frequent: `touches` 0.20 (a word absent from the original), `ignores` 0.17 (a word absent from the original), `zaps` 0.11 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.01 ± 1.95 in the original, -19.73 ± 1.39 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_bare_adj_into_verb_offset0](C2-trained_bare_adj_into_verb_offset0.png)

#### C2-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog which pauses touches watches this tiger who waits` -> `this pauses which zany dog touches who iguana this waits who tiger watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog which pauses touches this tiger who waits` -> `this pauses which dog kicks who iguana this waits who tiger touches`.
- M2 is read at position 19 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 17). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.98 ± 2.73 in the original, +15.90 ± 2.82 in the counterfactual. Unpatched raw difference in the original's favour: +15.98 ± 2.73. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 0.98 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 0 0.44 ± 0.12, Layer 1 0.46 ± 0.13; position 8 (shared verb): Layer 0 0.27 ± 0.16, Layer 1 0.33 ± 0.16.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.25 ± 0.07 in the original, -8.99 ± 0.09 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.91 ± 0.19, Layer 1 0.99 ± 0.01, Layer 2 0.99 ± 0.01, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(noun) - logit(adjective)`: -24.96 ± 4.41 in the original, +24.48 ± 4.39 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.46 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.33 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.99 ± 0.01 | 0.99 ± 0.01 | 0.19 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.44 ± 0.12 | 0.00 ± 0.00 | 0.06 ± 0.05 | 0.00 ± 0.01 | 0.27 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.91 ± 0.19 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 0.98 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 19 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.98 ± 2.73 | +15.98 ± 2.73 | +15.98 ± 2.73 | +15.98 ± 2.73 | +15.98 ± 2.73 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.99 ± 2.73 | +15.98 ± 2.73 | +15.98 ± 2.73 | +15.98 ± 2.73 | +15.98 ± 2.73 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +1.55 ± 4.37 | +15.96 ± 2.73 | +15.98 ± 2.73 | +15.97 ± 2.73 | +5.60 ± 5.50 | 0.72 / 0.28 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.36 / 0.00 / 0.64 |
| Layer 0 | +2.10 ± 4.12 | +15.98 ± 2.73 | +14.06 ± 3.00 | +15.86 ± 2.71 | +7.39 ± 5.38 | 0.78 / 0.22 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.55 / 0.00 / 0.45 |
| Embedding | -15.34 ± 2.85 | +15.98 ± 2.73 | +15.98 ± 2.73 | +15.98 ± 2.73 | +15.98 ± 2.73 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 8 (shared verb), 0.64: a word absent from the original 0.50, another verb of the original's sentence 0.12, the adjective 0.02. Most frequent: `touches` 0.12 (a word absent from the original), `zaps` 0.08 (a word absent from the original), `joins` 0.06 (another verb of the original's sentence).
- Layer 0 at 8 (shared verb), 0.45: a word absent from the original 0.41, another verb of the original's sentence 0.05. Most frequent: `touches` 0.08 (a word absent from the original), `zaps` 0.06 (another verb of the original's sentence), `mocks` 0.05 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.91 ± 1.38 in the original, +21.09 ± 1.94 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.07 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.11 |
| Layer 0 | 0.06 ± 0.05 | 0.00 ± 0.00 | -0.03 ± 0.02 | -0.01 ± 0.01 | 0.12 ± 0.10 |
| Embedding | 0.37 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_det_verb_into_adj_offset0](C2-trained_det_verb_into_adj_offset0.png)

#### C2-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog which pauses touches this tiger who waits` -> `this pauses which dog kicks who iguana this waits who tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog which pauses touches watches this tiger who waits` -> `this pauses which zany dog touches who iguana this waits who tiger watches`.
- M2 is read at position 17 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 19). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.90 ± 2.82 in the original, -15.98 ± 2.73 in the counterfactual. Unpatched raw difference in the original's favour: +15.90 ± 2.82. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.62 ± 0.15, Layer 1 0.57 ± 0.15; position 8 (shared verb): Layer 1 0.62 ± 0.09.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.99 ± 0.09 in the original, +8.25 ± 0.07 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.99 ± 0.01, Layer 1 0.97 ± 0.01, Layer 2 0.98 ± 0.01, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 16 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: +24.48 ± 4.39 in the original, -24.96 ± 4.41 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.57 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.62 ± 0.09 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.97 ± 0.01 | 0.86 ± 0.08 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.92 |
| Layer 0 | 0.62 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.07 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 17 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.90 ± 2.82 | +15.90 ± 2.82 | +15.90 ± 2.82 | +15.90 ± 2.82 | +15.90 ± 2.82 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.90 ± 2.82 | +15.90 ± 2.82 | +15.90 ± 2.82 | +15.90 ± 2.82 | +15.90 ± 2.82 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -2.52 ± 4.75 | +15.91 ± 2.82 | +15.90 ± 2.82 | +15.90 ± 2.82 | -4.01 ± 3.44 | 0.02 / 0.16 / 0.83 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.08 / 0.92 / 0.00 |
| Layer 0 | -3.96 ± 4.84 | +15.90 ± 2.82 | +15.89 ± 2.82 | +15.90 ± 2.82 | +14.27 ± 3.60 | 0.02 / 0.30 / 0.69 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.04 ± 2.74 | +15.90 ± 2.82 | +15.90 ± 2.82 | +15.90 ± 2.82 | +15.90 ± 2.82 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 4 (swapped word), 0.83: a word absent from the original 0.80, the noun 0.03. Most frequent: `touches` 0.14 (a word absent from the original), `zaps` 0.09 (a word absent from the original), `lifts` 0.06 (a word absent from the original).
- Layer 0 at 4 (swapped word), 0.69: a word absent from the original 0.69. Most frequent: `drags` 0.12, `zaps` 0.12, `touches` 0.08.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 18 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.09 ± 1.94 in the original, -19.91 ± 1.38 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_det_adj_into_verb_offset0](C2-trained_det_adj_into_verb_offset0.png)

### C3-trained: the shared verb closes relative clause 2 / matrix clause; as C3, inside (2,1)

Adjective sentence F068 `N [_ V N [N V _]] V N [_ V]` with an adjective, verb sentence F067 `N [_ V N [_ V N]] V N [_ V]`.

#### C3-trained, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who lifts dog which zany tiger touches watches jaguar who waits` -> `zany tiger touches which dog lifts who iguana waits who jaguar watches`.
- Pair 0, counterfactual (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar who waits` -> `tiger kicks which dog lifts who iguana waits who jaguar touches`.
- M2 is read at position 15 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 13). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.97 ± 2.77 in the original, +15.87 ± 2.67 in the counterfactual. Unpatched raw difference in the original's favour: +15.97 ± 2.77. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): position 8 (shared verb): Layer 1 0.41 ± 0.16.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.37 ± 0.05 in the original, -8.74 ± 0.13 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.85 ± 0.24, Layer 1 1.00 ± 0.01, Layer 2 1.00 ± 0.01, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: -24.18 ± 3.40 in the original, +25.52 ± 3.60 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.41 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 1.01 ± 0.02 | 0.10 ± 0.05 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.11 ± 0.09 | 0.00 ± 0.01 | 0.14 ± 0.10 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.85 ± 0.24 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.97 ± 2.77 | +15.97 ± 2.77 | +15.97 ± 2.77 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +16.20 ± 2.73 | +15.94 ± 2.77 | +15.97 ± 2.77 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +16.09 ± 2.76 | +15.95 ± 2.78 | +2.97 ± 4.98 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.12 / 0.02 / 0.86 |
| Layer 0 | +12.59 ± 4.20 | +15.96 ± 2.77 | +11.60 ± 3.43 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.88 ± 2.72 | +15.97 ± 2.77 | +15.97 ± 2.77 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 8 (shared verb), 0.86: another verb of the original's sentence 0.59, a word absent from the original 0.22, the noun 0.05. Most frequent: `watches` 0.11 (a word absent from the original), `zaps` 0.09 (another verb of the original's sentence), `upsets` 0.08 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.38 ± 1.40 in the original, +22.27 ± 2.03 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.30 ± 0.09 |
| Layer 0 | -0.01 ± 0.01 | -0.01 ± 0.00 | 0.10 ± 0.04 |
| Embedding | 0.38 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_bare_verb_into_adj_offset0](C3-trained_bare_verb_into_adj_offset0.png)

#### C3-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar who waits` -> `tiger kicks which dog lifts who iguana waits who jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who lifts dog which zany tiger touches watches jaguar who waits` -> `zany tiger touches which dog lifts who iguana waits who jaguar watches`.
- M2 is read at position 13 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.87 ± 2.67 in the original, -15.97 ± 2.77 in the counterfactual. Unpatched raw difference in the original's favour: +15.87 ± 2.67. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.77 ± 0.14, Layer 1 0.58 ± 0.17; position 8 (shared verb): Layer 0 0.93 ± 0.06, Layer 1 1.01 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.74 ± 0.13 in the original, +8.37 ± 0.05 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.98 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: +25.52 ± 3.60 in the original, -24.18 ± 3.40 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 1.00 ± 0.00 | 0.03 ± 0.01 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.58 ± 0.17 | 0.00 ± 0.00 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 1.00 ± 0.00 | 0.89 ± 0.06 | -0.01 ± 0.02 | 0.00 ± 0.00 | 1.00 |
| Layer 0 | 0.77 ± 0.14 | 0.00 ± 0.00 | 0.93 ± 0.06 | -0.02 ± 0.04 | 0.00 ± 0.01 | 0.98 ± 0.00 | 1.00 ± 0.00 | -0.02 ± 0.02 | 0.01 ± 0.01 | 1.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 13 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.87 ± 2.67 | +15.87 ± 2.67 | +15.87 ± 2.67 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.96 ± 2.68 | +15.92 ± 2.68 | +15.89 ± 2.67 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -2.63 ± 5.45 | +15.92 ± 2.68 | -16.15 ± 2.75 | 0.03 / 0.09 / 0.88 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 0 | -8.72 ± 4.58 | +15.92 ± 2.68 | -13.78 ± 3.57 | 0.00 / 0.66 / 0.34 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Embedding | -15.96 ± 2.76 | +15.87 ± 2.67 | +15.87 ± 2.67 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 6 (swapped word), 0.88: a word absent from the original 0.48, the noun 0.31, the adjective 0.05, another verb of the original's sentence 0.03. Most frequent: `watches` 0.08 (a word absent from the original), `elephant` 0.05 (the noun), `snake` 0.05 (the noun).
- Layer 0 at 6 (swapped word), 0.34: the noun 0.27, a word absent from the original 0.08. Most frequent: `newt` 0.03 (the noun), `tiger` 0.03 (the noun), `bird` 0.02 (the noun).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +22.27 ± 2.03 in the original, -20.38 ± 1.40 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.01 ± 0.01 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.01 |
| Embedding | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_bare_adj_into_verb_offset0](C3-trained_bare_adj_into_verb_offset0.png)

#### C3-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who lifts the dog which zany tiger touches watches the jaguar who waits` -> `this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar who waits` -> `this the tiger kicks which dog lifts who iguana the waits who jaguar touches`.
- M2 is read at position 20 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 18). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.92 ± 2.72 in the original, +15.87 ± 2.72 in the counterfactual. Unpatched raw difference in the original's favour: +15.92 ± 2.72. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.00.
- M2 partial (mean at least 0.2, below 0.5): position 8 (swapped word): Layer 0 0.22 ± 0.15.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.39 ± 0.05 in the original, -9.05 ± 0.09 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 0 0.88 ± 0.23, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 18 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: -25.07 ± 3.46 in the original, +25.08 ± 3.67 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.17 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.22 ± 0.15 | 0.00 ± 0.00 | 0.10 ± 0.09 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.88 ± 0.23 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 20 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.92 ± 2.72 | +15.92 ± 2.72 | +15.92 ± 2.72 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +16.02 ± 2.70 | +15.90 ± 2.72 | +15.92 ± 2.72 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +15.78 ± 2.74 | +15.90 ± 2.72 | +10.57 ± 4.19 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.88 / 0.02 / 0.11 |
| Layer 0 | +9.14 ± 5.69 | +15.91 ± 2.72 | +12.67 ± 3.40 | 0.95 / 0.05 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.85 ± 2.72 | +15.92 ± 2.72 | +15.92 ± 2.72 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 10 (shared verb), 0.11: another verb of the original's sentence 0.06, a word absent from the original 0.05. Most frequent: `watches` 0.03 (another verb of the original's sentence), `escorts` 0.02 (a word absent from the original), `grabs` 0.02 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 20 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.81 ± 1.39 in the original, +21.95 ± 1.92 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.13 ± 0.06 |
| Layer 0 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.08 ± 0.04 |
| Embedding | 0.38 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_det_verb_into_adj_offset0](C3-trained_det_verb_into_adj_offset0.png)

#### C3-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar who waits` -> `this the tiger kicks which dog lifts who iguana the waits who jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who lifts the dog which zany tiger touches watches the jaguar who waits` -> `this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`.
- M2 is read at position 18 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 20). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.87 ± 2.72 in the original, -15.92 ± 2.72 in the counterfactual. Unpatched raw difference in the original's favour: +15.87 ± 2.72. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.87 ± 0.11, Layer 1 0.85 ± 0.12; position 10 (shared verb): Layer 0 0.84 ± 0.13, Layer 1 1.00 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -9.05 ± 0.09 in the original, +8.39 ± 0.05 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 0 0.99 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(noun) - logit(adjective)`: +25.08 ± 3.67 in the original, -25.07 ± 3.46 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.05 ± 0.02 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.85 ± 0.12 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.97 ± 0.02 | 0.00 ± 0.01 | 0.00 ± 0.00 | 1.00 |
| Layer 0 | 0.87 ± 0.11 | 0.00 ± 0.00 | 0.84 ± 0.13 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.99 ± 0.00 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.08 ± 0.08 | 0.98 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 18 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.87 ± 2.72 | +15.87 ± 2.72 | +15.87 ± 2.72 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.89 ± 2.72 | +15.89 ± 2.73 | +15.87 ± 2.72 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -11.16 ± 4.19 | +15.89 ± 2.73 | -15.80 ± 2.74 | 0.02 / 0.98 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 0 | -11.78 ± 3.88 | +15.90 ± 2.73 | -11.00 ± 5.04 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.02 / 0.98 / 0.00 |
| Embedding | -15.92 ± 2.74 | +15.87 ± 2.72 | +15.87 ± 2.72 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones: none.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 20). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.95 ± 1.92 in the original, -20.81 ± 1.39 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 |
| Embedding | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_det_adj_into_verb_offset0](C3-trained_det_adj_into_verb_offset0.png)

## Other offsets against offset 0

Largest absolute difference, over all cells, between the mean at the offset and the mean at offset 0, with the cell where it is.

| Grid | Kept at offset 0 | Kept at offset 50 | Kept at offset 99 | M2, offset 50 | M2, offset 99 | M1, offset 50 | M1, offset 99 |
|---|---|---|---|---|---|---|---|
| C1, bare, verb_into_adj | 32/64 | 59/64 | 64/64 | 0.089 (Layer 1, position 3) | 0.066 (Layer 1, position 3) | 0.004 (Layer 0, position 5) | 0.008 (Layer 0, position 3) |
| C1, bare, adj_into_verb | 32/64 | 59/64 | 64/64 | 0.112 (Layer 1, position 5) | 0.070 (Layer 1, position 5) | 0.004 (Layer 0, position 5) | 0.010 (Layer 0, position 5) |
| C1, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.163 (Layer 1, position 4) | 0.190 (Layer 1, position 4) | 0.008 (Layer 0, position 4) | 0.005 (Layer 0, position 6) |
| C1, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.108 (Layer 1, position 6) | 0.204 (Layer 1, position 6) | 0.007 (Layer 0, position 6) | 0.004 (Layer 0, position 6) |
| C2, bare, verb_into_adj | 8/64 | 20/64 | 18/64 | – | – | – | – |
| C2, bare, adj_into_verb | 8/64 | 20/64 | 18/64 | – | – | – | – |
| C2, det, verb_into_adj | 64/64 | 41/64 | 55/64 | 0.204 (Layer 1, position 4) | 0.066 (Layer 1, position 8) | 0.084 (Layer 0, position 8) | 0.012 (Layer 1, position 7) |
| C2, det, adj_into_verb | 64/64 | 41/64 | 55/64 | 0.120 (Layer 1, position 8) | 0.109 (Layer 1, position 8) | 0.004 (Layer 0, position 7) | 0.005 (Layer 0, position 8) |
| C3, bare, verb_into_adj | 42/64 | 0/64 | 15/64 | – | – | – | – |
| C3, bare, adj_into_verb | 42/64 | 0/64 | 15/64 | – | – | – | – |
| C3, det, verb_into_adj | 64/64 | 15/64 | 19/64 | – | 0.301 (Layer 1, position 10) | – | 0.124 (Layer 0, position 10) |
| C3, det, adj_into_verb | 64/64 | 15/64 | 19/64 | – | 0.278 (Layer 0, position 8) | – | 0.008 (Layer 0, position 8) |
| C4, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.100 (Layer 1, position 5) | 0.080 (Layer 1, position 7) | – | – |
| C4, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.102 (Layer 0, position 7) | 0.152 (Layer 0, position 7) | – | – |
| C4, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.100 (Layer 0, position 7) | 0.117 (Layer 0, position 7) | – | – |
| C4, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.126 (Layer 0, position 9) | 0.171 (Layer 0, position 9) | – | – |
| C5, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.080 (Layer 0, position 9) | 0.113 (Layer 0, position 9) | – | – |
| C5, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.095 (Layer 0, position 7) | 0.150 (Layer 0, position 7) | – | – |
| C5, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.171 (Layer 0, position 12) | 0.132 (Layer 0, position 12) | – | – |
| C5, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.133 (Layer 0, position 12) | 0.057 (Layer 0, position 12) | – | – |
| C1-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.183 (Layer 1, position 3) | 0.124 (Layer 1, position 3) | 0.017 (Layer 0, position 5) | 0.015 (Layer 0, position 5) |
| C1-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.072 (Layer 1, position 5) | 0.069 (Layer 1, position 5) | 0.005 (Layer 0, position 5) | 0.011 (Layer 0, position 5) |
| C1-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.047 (Layer 0, position 6) | 0.050 (Layer 0, position 6) | 0.008 (Layer 0, position 4) | 0.005 (Layer 0, position 6) |
| C1-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.051 (Layer 1, position 6) | 0.044 (Layer 1, position 6) | 0.007 (Layer 0, position 6) | 0.004 (Layer 0, position 6) |
| C2-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.084 (Layer 1, position 3) | 0.053 (Layer 0, position 7) | 0.030 (Layer 0, position 7) | 0.051 (Layer 0, position 7) |
| C2-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.101 (Layer 1, position 7) | 0.053 (Layer 0, position 3) | 0.015 (Layer 1, position 7) | 0.016 (Layer 1, position 7) |
| C2-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.133 (Layer 0, position 8) | 0.034 (Layer 1, position 4) | 0.070 (Layer 0, position 8) | 0.029 (Layer 0, position 8) |
| C2-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.044 (Layer 0, position 8) | 0.123 (Layer 0, position 4) | 0.003 (Layer 0, position 7) | 0.005 (Layer 0, position 8) |
| C3-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.037 (Layer 1, position 8) | 0.084 (Layer 0, position 6) | 0.121 (Layer 0, position 8) | 0.087 (Layer 0, position 8) |
| C3-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.113 (Layer 0, position 6) | 0.037 (Layer 0, position 8) | 0.029 (Layer 0, position 6) | 0.013 (Layer 0, position 6) |
| C3-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.277 (Layer 1, position 10) | 0.241 (Layer 1, position 10) | 0.117 (Layer 0, position 10) | 0.124 (Layer 0, position 10) |
| C3-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.304 (Layer 1, position 8) | 0.297 (Layer 1, position 8) | 0.011 (Layer 0, position 8) | 0.005 (Layer 0, position 10) |

## Construction checks

Before the swapped word the two runs are identical, so every cell there must be 0, for M2, M0, M1 and the relativizer measurement. After the last layer the logits at the shared verb are the counterfactual's, so M1 there must be 1. Both are taken over the kept pairs one by one, not over their mean.

88 of 96 grids are reported; all of them pass both checks (tolerance 0.001).

| Grid | Largest absolute M2 before the swapped word | Largest absolute M0 before the swapped word | Largest absolute M1 before the swapped word | Largest absolute relativizer measurement before the swapped word | M1 at the shared verb after Layer 3, smallest to largest | Passes |
|---|---|---|---|---|---|---|
| C1, bare, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, bare, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, bare, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, bare, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, bare, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, bare, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, det, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, det, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, det, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, det, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, det, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, det, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, bare, verb_into_adj, offset 0 | – | – | – | – | – | not reported |
| C2, bare, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, bare, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, bare, adj_into_verb, offset 0 | – | – | – | – | – | not reported |
| C2, bare, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, bare, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, det, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, det, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, det, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, det, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, det, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, det, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, bare, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, bare, verb_into_adj, offset 50 | – | – | – | – | – | not reported |
| C3, bare, verb_into_adj, offset 99 | – | – | – | – | – | not reported |
| C3, bare, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, bare, adj_into_verb, offset 50 | – | – | – | – | – | not reported |
| C3, bare, adj_into_verb, offset 99 | – | – | – | – | – | not reported |
| C3, det, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, det, verb_into_adj, offset 50 | – | – | – | – | – | not reported |
| C3, det, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, det, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, det, adj_into_verb, offset 50 | – | – | – | – | – | not reported |
| C3, det, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C4, bare, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C4, bare, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C4, bare, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C4, bare, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C4, bare, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C4, bare, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C4, det, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C4, det, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C4, det, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C4, det, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C4, det, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C4, det, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C5, bare, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C5, bare, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C5, bare, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C5, bare, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C5, bare, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C5, bare, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C5, det, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C5, det, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C5, det, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C5, det, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C5, det, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C5, det, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | – | 0.00e+00 | – | yes |
| C1-trained, bare, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1-trained, bare, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1-trained, bare, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1-trained, bare, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1-trained, bare, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1-trained, bare, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1-trained, det, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1-trained, det, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1-trained, det, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1-trained, det, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1-trained, det, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1-trained, det, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2-trained, bare, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2-trained, bare, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2-trained, bare, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2-trained, bare, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2-trained, bare, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2-trained, bare, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2-trained, det, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2-trained, det, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2-trained, det, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2-trained, det, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2-trained, det, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2-trained, det, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3-trained, bare, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3-trained, bare, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3-trained, bare, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3-trained, bare, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3-trained, bare, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3-trained, bare, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3-trained, det, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3-trained, det, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3-trained, det, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3-trained, det, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3-trained, det, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3-trained, det, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
