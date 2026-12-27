# Experiment 5, seed 45: residual-stream grids

Written by `run_closure_grids.py` from `grids.json` (96 grids, step 75,000). The residual stream of the counterfactual run is written into the original run at one head-initial position (1 to the shared verb) and one of five sites. A cell is the mean ± population standard deviation, over the kept pairs, of the normalized measurement: 0 = the original's value, 1 = the counterfactual's. A pair is kept when the model translates both of its sentences at the offset of the run; a grid with fewer than 16 kept pairs is not reported.

- **M2**, the primary measurement: the normalized `LD = logit(swapped verb) - logit(shared verb)`, read where the relative clause's noun has just been written and its verb comes next. That is the position that predicts the shared verb in the adjective sentence and the one that predicts the swapped verb in the verb sentence, so the two sentences are aligned by the noun. The patched run and the original are read at the original's position, the counterfactual at its own. A cell carries at a mean of at least 0.5 and is partial from 0.2. In `verb_into_adj` the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused; `adj_into_verb`, where both verbs are in the original, is the cleaner direction for the shared verb's column. The swapped word's own column mixes the clause decision with the identity of the swapped word.
- **The raw difference** is `logit(the original's gold word) - logit(the counterfactual's gold word)` at the M2 position, positive when unpatched. The gold word is the shared verb in the adjective sentence and the swapped verb in the verb sentence.
- **The top prediction** at the M2 position is given as the fractions of the kept pairs for which it is the original's gold word, the counterfactual's gold word (the flip rate) and another word. Where another word is the top prediction of at least 5% of the kept pairs, the page says what those words are in their pairs (a relativizer of the original's sentence, the noun, the adjective, another verb of the original's sentence, a word absent from the original, another word of the original) and names the 3 most frequent. The shares per kind of word count each pair with what the word is in that pair; a named word has the kind it is in most of the pairs that predict it.
- **M1**: the normalized `log P(verb) - log P(Det, Adj, N)` of the next word at the shared verb, with the same cut-offs.
- **M0**, a control that the patch works: the normalized `LD = logit(noun) - logit(adjective)` where the first head-final word on which the two translations differ is predicted. It is expected near 1 at the swapped word at the Embedding and after Layer 0, and near 0 at the shared verb at every site; at the swapped word it falls in the upper layers and is 0 after Layer 3 by construction. It has no part in the reading of the shared verb.
- **The relativizer measurement**, the first design's M2, for the record only and without verdicts: the normalized `LD = logit(relativizer) - logit(shared verb)` where head-final word `j` is predicted in both sentences. At that position the two sentences have already been given different head-final words, so no head-initial patch can bring it near 1.

## Grids at offset 0

28 of 32 grids are reported. Not reported: C1 bare verb_into_adj (5 of 64 pairs translated); C1 bare adj_into_verb (5 of 64 pairs translated); C1 det verb_into_adj (9 of 64 pairs translated); C1 det adj_into_verb (9 of 64 pairs translated).

### C1: the shared verb closes relative clause 1 / matrix clause

Adjective sentence F005 `N [N V _] V` with an adjective, verb sentence F007 `N [_ V N] V N`.

#### C1, bare, verb_into_adj

Not reported: 5 of 64 pairs translated (original 6, counterfactual 35), fewer than 16.

![C1_bare_verb_into_adj_offset0](C1_bare_verb_into_adj_offset0.png)

#### C1, bare, adj_into_verb

Not reported: 5 of 64 pairs translated (original 35, counterfactual 6), fewer than 16.

![C1_bare_adj_into_verb_offset0](C1_bare_adj_into_verb_offset0.png)

#### C1, det, verb_into_adj

Not reported: 9 of 64 pairs translated (original 63, counterfactual 9), fewer than 16.

![C1_det_verb_into_adj_offset0](C1_det_verb_into_adj_offset0.png)

#### C1, det, adj_into_verb

Not reported: 9 of 64 pairs translated (original 9, counterfactual 63), fewer than 16.

![C1_det_adj_into_verb_offset0](C1_det_adj_into_verb_offset0.png)

### C2: the shared verb closes relative clause 1 / matrix clause; after an inner clause

Adjective sentence F030 `N [N [_ V] V _] V` with an adjective, verb sentence F037 `N [_ V N [_ V]] V N`.

#### C2, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog which pauses touches waits` -> `pauses which zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog which pauses touches tiger` -> `pauses which dog kicks who iguana tiger touches`.
- M2 is read at position 13 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.56 ± 2.01 in the original, +15.30 ± 2.03 in the counterfactual. Unpatched raw difference in the original's favour: +15.56 ± 2.01. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.99 ± 0.00, Layer 0 0.79 ± 0.10, Layer 1 0.79 ± 0.10, Layer 2 0.57 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.52 ± 0.11 in the original, -8.86 ± 0.05 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 0.98 ± 0.09, Layer 1 0.99 ± 0.10, Layer 2 1.00 ± 0.01, Layer 3 1.00 ± 0.00.
- M1 partial: position 4: Layer 0 0.20 ± 0.14, Layer 1 0.31 ± 0.15, Layer 2 0.47 ± 0.14.
- M0, the control, is read at position 11 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(noun) - logit(adjective)`: -23.26 ± 4.29 in the original, +23.36 ± 4.29 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.57 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.04 | 0.00 ± 0.00 | 0.47 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.68 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.79 ± 0.10 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.09 ± 0.05 | 0.00 ± 0.00 | 0.31 ± 0.15 | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.10 | 1.01 ± 0.02 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.79 ± 0.10 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.02 ± 0.02 | 0.10 ± 0.05 | 0.01 ± 0.00 | 0.20 ± 0.14 | 0.01 ± 0.00 | -0.01 ± 0.01 | 0.98 ± 0.09 | 1.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 0.99 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 13 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.56 ± 2.01 | +15.56 ± 2.01 | +15.56 ± 2.01 | +15.56 ± 2.01 | +15.56 ± 2.01 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -2.11 ± 4.76 | +15.55 ± 2.02 | +15.56 ± 2.01 | +15.56 ± 2.01 | +13.57 ± 2.45 | 0.38 / 0.62 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -8.88 ± 3.89 | +15.52 ± 2.03 | +15.41 ± 2.05 | +15.54 ± 2.01 | +12.85 ± 2.49 | 0.02 / 0.98 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -8.82 ± 3.89 | +15.53 ± 2.03 | +15.23 ± 2.06 | +14.82 ± 2.01 | +12.45 ± 2.46 | 0.02 / 0.98 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.11 ± 2.04 | +15.56 ± 2.01 | +15.56 ± 2.01 | +15.56 ± 2.01 | +15.56 ± 2.01 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones: none.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 13 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -18.71 ± 2.12 in the original, +24.87 ± 4.86 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.10 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.03 |
| Layer 1 | 0.22 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.03 |
| Layer 0 | 0.22 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.04 ± 0.03 |
| Embedding | 0.34 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_bare_verb_into_adj_offset0](C2_bare_verb_into_adj_offset0.png)

#### C2, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog which pauses touches tiger` -> `pauses which dog kicks who iguana tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog which pauses touches waits` -> `pauses which zany dog touches who iguana waits`.
- M2 is read at position 12 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 13). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.30 ± 2.03 in the original, -15.56 ± 2.01 in the counterfactual. Unpatched raw difference in the original's favour: +15.30 ± 2.03. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.51 ± 0.14, Layer 1 0.51 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 2 0.39 ± 0.13.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.86 ± 0.05 in the original, +8.52 ± 0.11 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 0.99 ± 0.01, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 11 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(noun) - logit(adjective)`: +23.36 ± 4.29 in the original, -23.26 ± 4.29 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.39 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.18 ± 0.04 | 0.56 ± 0.05 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.51 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.02 | 0.97 ± 0.02 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.51 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 1.01 ± 0.00 | -0.03 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.30 ± 2.03 | +15.30 ± 2.03 | +15.30 ± 2.03 | +15.30 ± 2.03 | +15.30 ± 2.03 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +3.17 ± 4.09 | +15.31 ± 2.03 | +15.30 ± 2.03 | +15.30 ± 2.03 | +11.06 ± 3.59 | 0.42 / 0.09 / 0.48 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.41 ± 4.25 | +15.31 ± 2.04 | +15.27 ± 2.02 | +15.30 ± 2.03 | +13.10 ± 2.37 | 0.02 / 0.05 / 0.94 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -0.28 ± 4.34 | +15.31 ± 2.04 | +15.23 ± 2.01 | +15.30 ± 2.04 | +15.15 ± 2.06 | 0.02 / 0.05 / 0.94 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.51 ± 2.00 | +15.30 ± 2.03 | +15.30 ± 2.03 | +15.30 ± 2.03 | +15.30 ± 2.03 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 3 (swapped word), 0.48: a word absent from the original 0.48. Most frequent: `sees` 0.12, `hugs` 0.09, `nudges` 0.06.
- Layer 1 at 3 (swapped word), 0.94: a word absent from the original 0.50, the noun 0.44. Most frequent: `touches` 0.08 (a word absent from the original), `upsets` 0.08 (a word absent from the original), `cat` 0.06 (the noun).
- Layer 0 at 3 (swapped word), 0.94: the noun 0.61, a word absent from the original 0.33. Most frequent: `aardvark` 0.08 (the noun), `upsets` 0.08 (a word absent from the original), `cat` 0.06 (the noun).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 13 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +24.87 ± 4.86 in the original, -18.71 ± 2.12 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_bare_adj_into_verb_offset0](C2_bare_adj_into_verb_offset0.png)

#### C2, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog which pauses touches waits` -> `this pauses which zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog which pauses touches this tiger` -> `this pauses which dog kicks who iguana this tiger touches`.
- M2 is read at position 15 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.64 ± 1.96 in the original, +15.65 ± 2.08 in the counterfactual. Unpatched raw difference in the original's favour: +15.64 ± 1.96. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.74 ± 0.12, Layer 1 0.74 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 2 0.47 ± 0.15.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.61 ± 0.07 in the original, -8.85 ± 0.05 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.89 ± 0.24, Layer 1 0.91 ± 0.24, Layer 2 0.97 ± 0.14, Layer 3 1.00 ± 0.00.
- M1 partial: position 5: Layer 2 0.24 ± 0.16.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: -24.38 ± 4.27 in the original, +22.79 ± 4.30 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.47 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.24 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.97 ± 0.14 | 0.71 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.74 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.05 ± 0.04 | 0.00 ± 0.00 | 0.12 ± 0.10 | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.91 ± 0.24 | 1.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.74 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.02 ± 0.02 | 0.06 ± 0.04 | 0.01 ± 0.00 | 0.06 ± 0.04 | 0.01 ± 0.00 | -0.01 ± 0.01 | 0.89 ± 0.24 | 1.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.64 ± 1.96 | +15.64 ± 1.96 | +15.64 ± 1.96 | +15.64 ± 1.96 | +15.64 ± 1.96 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +0.88 ± 4.91 | +15.64 ± 1.96 | +15.64 ± 1.96 | +15.64 ± 1.96 | +14.82 ± 2.11 | 0.59 / 0.41 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -7.58 ± 4.30 | +15.62 ± 1.97 | +15.58 ± 2.00 | +15.63 ± 1.96 | +14.20 ± 2.21 | 0.03 / 0.97 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -7.62 ± 4.23 | +15.62 ± 1.98 | +15.54 ± 1.98 | +15.09 ± 1.96 | +13.87 ± 2.19 | 0.03 / 0.97 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.55 ± 2.07 | +15.64 ± 1.96 | +15.64 ± 1.96 | +15.64 ± 1.96 | +15.64 ± 1.96 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones: none.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.34 ± 2.12 in the original, +24.85 ± 4.74 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.07 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.02 ± 0.01 |
| Layer 1 | 0.19 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -0.01 ± 0.02 |
| Layer 0 | 0.20 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.00 ± 0.02 |
| Embedding | 0.35 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_det_verb_into_adj_offset0](C2_det_verb_into_adj_offset0.png)

#### C2, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog which pauses touches this tiger` -> `this pauses which dog kicks who iguana this tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog which pauses touches waits` -> `this pauses which zany dog touches who iguana waits`.
- M2 is read at position 15 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.65 ± 2.08 in the original, -15.64 ± 1.96 in the counterfactual. Unpatched raw difference in the original's favour: +15.65 ± 2.08. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.61 ± 0.16, Layer 1 0.62 ± 0.16.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 2 0.44 ± 0.14; position 8 (shared verb): Layer 2 0.22 ± 0.11.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.85 ± 0.05 in the original, +8.61 ± 0.07 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 1.00 ± 0.01, Layer 3 1.00 ± 0.00.
- M1 partial: position 8 (shared verb): Layer 2 0.21 ± 0.03.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: +22.79 ± 4.30 in the original, -24.38 ± 4.27 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.44 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.22 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.21 ± 0.03 | 0.64 ± 0.03 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 1 | 0.62 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.02 | 1.00 ± 0.01 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.61 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 1.01 ± 0.00 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.65 ± 2.08 | +15.65 ± 2.08 | +15.65 ± 2.08 | +15.65 ± 2.08 | +15.65 ± 2.08 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +2.01 ± 4.35 | +15.65 ± 2.08 | +15.65 ± 2.08 | +15.65 ± 2.08 | +8.98 ± 4.12 | 0.50 / 0.23 / 0.27 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| Layer 1 | -3.84 ± 4.95 | +15.65 ± 2.08 | +15.63 ± 2.07 | +15.64 ± 2.08 | +12.43 ± 2.71 | 0.03 / 0.42 / 0.55 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -3.40 ± 4.94 | +15.65 ± 2.09 | +15.63 ± 2.06 | +15.64 ± 2.08 | +15.56 ± 2.10 | 0.02 / 0.27 / 0.72 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.58 ± 1.97 | +15.65 ± 2.08 | +15.65 ± 2.08 | +15.65 ± 2.08 | +15.65 ± 2.08 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 4 (swapped word), 0.27: a word absent from the original 0.27. Most frequent: `sees` 0.08, `chases` 0.05, `kicks` 0.05.
- Layer 1 at 4 (swapped word), 0.55: a word absent from the original 0.42, the noun 0.12. Most frequent: `nudges` 0.08 (a word absent from the original), `sees` 0.06 (a word absent from the original), `touches` 0.06 (a word absent from the original).
- Layer 0 at 4 (swapped word), 0.72: a word absent from the original 0.45, the noun 0.27. Most frequent: `hugs` 0.06 (a word absent from the original), `nudges` 0.06 (a word absent from the original), `chases` 0.05 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +24.85 ± 4.74 in the original, -19.34 ± 2.12 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_det_adj_into_verb_offset0](C2_det_adj_into_verb_offset0.png)

### C3: the shared verb closes relative clause 2 / matrix clause

Adjective sentence F032 `N [_ V N [N V _]] V` with an adjective, verb sentence F039 `N [_ V N [_ V N]] V N`.

#### C3, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- M2 is read at position 12 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 11). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.56 ± 2.03 in the original, +15.68 ± 1.96 in the counterfactual. Unpatched raw difference in the original's favour: +15.56 ± 2.03. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 0.99 ± 0.01, Layer 0 0.74 ± 0.11, Layer 1 0.64 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 6 (swapped word): Layer 2 0.33 ± 0.09; position 8 (shared verb): Layer 0 0.22 ± 0.11, Layer 1 0.26 ± 0.12.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.54 ± 0.10 in the original, -8.87 ± 0.04 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: -21.73 ± 4.09 in the original, +22.22 ± 3.89 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.33 ± 0.09 | 0.00 ± 0.00 | 0.13 ± 0.08 | 0.00 ± 0.00 | 0.06 ± 0.04 | 1.00 ± 0.00 | 0.54 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.64 ± 0.12 | 0.00 ± 0.00 | 0.26 ± 0.12 | 0.00 ± 0.00 | 0.07 ± 0.05 | 1.00 ± 0.00 | 1.02 ± 0.01 | 0.05 ± 0.03 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.74 ± 0.11 | 0.00 ± 0.00 | 0.22 ± 0.11 | 0.00 ± 0.00 | 0.05 ± 0.03 | 1.00 ± 0.00 | 1.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.56 ± 2.03 | +15.56 ± 2.03 | +15.56 ± 2.03 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +5.34 ± 3.12 | +15.56 ± 2.03 | +11.39 ± 2.81 | 0.94 / 0.06 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -4.58 ± 4.15 | +15.57 ± 2.03 | +7.36 ± 3.95 | 0.11 / 0.89 / 0.00 | 1.00 / 0.00 / 0.00 | 0.52 / 0.00 / 0.48 |
| Layer 0 | -7.61 ± 3.91 | +15.57 ± 2.02 | +8.77 ± 3.80 | 0.03 / 0.97 / 0.00 | 1.00 / 0.00 / 0.00 | 0.64 / 0.00 / 0.36 |
| Embedding | -15.50 ± 1.96 | +15.56 ± 2.03 | +15.56 ± 2.03 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 8 (shared verb), 0.48: another verb of the original's sentence 0.42, a word absent from the original 0.06. Most frequent: `drags` 0.06 (another verb of the original's sentence), `pushes` 0.06 (another verb of the original's sentence), `lifts` 0.05 (another verb of the original's sentence).
- Layer 0 at 8 (shared verb), 0.36: another verb of the original's sentence 0.36. Most frequent: `drags` 0.05, `pushes` 0.05, `bites` 0.03.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.82 ± 2.39 in the original, +25.56 ± 4.83 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.07 ± 0.05 |
| Layer 1 | 0.15 ± 0.07 | 0.00 ± 0.00 | 0.15 ± 0.09 |
| Layer 0 | 0.20 ± 0.08 | 0.00 ± 0.00 | 0.11 ± 0.08 |
| Embedding | 0.37 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_bare_verb_into_adj_offset0](C3_bare_verb_into_adj_offset0.png)

#### C3, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- M2 is read at position 11 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.68 ± 1.96 in the original, -15.56 ± 2.03 in the counterfactual. Unpatched raw difference in the original's favour: +15.68 ± 1.96. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.83 ± 0.10, Layer 1 0.74 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 6 (swapped word): Layer 2 0.36 ± 0.11; position 8 (shared verb): Layer 0 0.23 ± 0.10, Layer 1 0.31 ± 0.11.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.87 ± 0.04 in the original, +8.54 ± 0.10 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 3 1.00 ± 0.00.
- M1 partial: position 8 (shared verb): Layer 0 0.46 ± 0.12, Layer 1 0.42 ± 0.11, Layer 2 0.43 ± 0.11.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: +22.22 ± 3.89 in the original, -21.73 ± 4.09 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.36 ± 0.11 | 0.00 ± 0.00 | 0.16 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.43 ± 0.11 | 0.49 ± 0.03 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.74 ± 0.12 | 0.00 ± 0.00 | 0.31 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.42 ± 0.11 | 0.95 ± 0.03 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.06 |
| Layer 0 | 0.83 ± 0.10 | 0.00 ± 0.00 | 0.23 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.46 ± 0.12 | 1.00 ± 0.00 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.02 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 11 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.68 ± 1.96 | +15.68 ± 1.96 | +15.68 ± 1.96 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +4.42 ± 3.97 | +15.68 ± 1.96 | +10.88 ± 2.86 | 0.81 / 0.16 / 0.03 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -7.43 ± 3.76 | +15.68 ± 1.96 | +6.04 ± 3.99 | 0.00 / 0.77 / 0.23 | 1.00 / 0.00 / 0.00 | 0.94 / 0.06 / 0.00 |
| Layer 0 | -10.09 ± 3.35 | +15.69 ± 1.96 | +8.63 ± 3.69 | 0.00 / 0.91 / 0.09 | 1.00 / 0.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| Embedding | -15.66 ± 2.02 | +15.68 ± 1.96 | +15.68 ± 1.96 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 6 (swapped word), 0.23: a word absent from the original 0.11, another verb of the original's sentence 0.09, the noun 0.03. Most frequent: `pushes` 0.06 (another verb of the original's sentence), `drags` 0.03 (another verb of the original's sentence), `joins` 0.03 (another verb of the original's sentence).
- Layer 0 at 6 (swapped word), 0.09: a word absent from the original 0.05, another verb of the original's sentence 0.03, the noun 0.02. Most frequent: `drags` 0.02 (a word absent from the original), `escorts` 0.02 (a word absent from the original), `joins` 0.02 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.56 ± 4.83 in the original, -19.82 ± 2.39 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_bare_adj_into_verb_offset0](C3_bare_adj_into_verb_offset0.png)

#### C3, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who lifts the dog which zany tiger touches waits` -> `this the zany tiger touches which dog lifts who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar` -> `this the tiger kicks which dog lifts who iguana the jaguar touches`.
- M2 is read at position 16 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.72 ± 1.96 in the original, +15.49 ± 1.99 in the counterfactual. Unpatched raw difference in the original's favour: +15.72 ± 1.96. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.85 ± 0.07, Layer 1 0.69 ± 0.11.
- M2 partial (mean at least 0.2, below 0.5): position 8 (swapped word): Layer 2 0.32 ± 0.08.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.58 ± 0.06 in the original, -8.88 ± 0.06 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(noun) - logit(adjective)`: -22.73 ± 4.05 in the original, +21.90 ± 3.97 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.32 ± 0.08 | 0.00 ± 0.00 | 0.05 ± 0.04 | 0.00 ± 0.00 | 0.05 ± 0.03 | 1.00 ± 0.00 | 0.35 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.69 ± 0.11 | 0.00 ± 0.00 | 0.09 ± 0.05 | 0.00 ± 0.00 | 0.05 ± 0.03 | 1.00 ± 0.00 | 1.03 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.85 ± 0.07 | 0.00 ± 0.00 | 0.07 ± 0.04 | 0.00 ± 0.00 | 0.04 ± 0.02 | 1.00 ± 0.00 | 1.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.72 ± 1.96 | +15.72 ± 1.96 | +15.72 ± 1.96 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +5.66 ± 2.80 | +15.72 ± 1.96 | +14.12 ± 2.21 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -6.02 ± 3.87 | +15.72 ± 1.96 | +12.75 ± 2.09 | 0.05 / 0.95 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -10.82 ± 3.01 | +15.70 ± 1.96 | +13.63 ± 2.12 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.39 ± 1.97 | +15.72 ± 1.96 | +15.72 ± 1.96 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones: none.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -21.03 ± 2.35 in the original, +25.75 ± 4.84 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.01 ± 0.02 |
| Layer 1 | 0.17 ± 0.06 | 0.00 ± 0.00 | 0.02 ± 0.03 |
| Layer 0 | 0.25 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.02 |
| Embedding | 0.35 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_det_verb_into_adj_offset0](C3_det_verb_into_adj_offset0.png)

#### C3, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar` -> `this the tiger kicks which dog lifts who iguana the jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who lifts the dog which zany tiger touches waits` -> `this the zany tiger touches which dog lifts who iguana waits`.
- M2 is read at position 16 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.49 ± 1.99 in the original, -15.72 ± 1.96 in the counterfactual. Unpatched raw difference in the original's favour: +15.49 ± 1.99. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.93 ± 0.04, Layer 1 0.87 ± 0.07.
- M2 partial (mean at least 0.2, below 0.5): position 8 (swapped word): Layer 2 0.48 ± 0.11; position 10 (shared verb): Layer 1 0.30 ± 0.11.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.88 ± 0.06 in the original, +8.58 ± 0.06 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 3 1.00 ± 0.00.
- M1 partial: position 10 (shared verb): Layer 0 0.41 ± 0.12, Layer 1 0.39 ± 0.11, Layer 2 0.39 ± 0.11.
- M0, the control, is read at position 15 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: +21.90 ± 3.97 in the original, -22.73 ± 4.05 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.48 ± 0.11 | 0.00 ± 0.00 | 0.16 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.39 ± 0.11 | 0.40 ± 0.03 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.87 ± 0.07 | 0.00 ± 0.00 | 0.30 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.39 ± 0.11 | 0.99 ± 0.01 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.06 |
| Layer 0 | 0.93 ± 0.04 | 0.00 ± 0.00 | 0.18 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.41 ± 0.12 | 1.00 ± 0.00 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.49 ± 1.99 | +15.49 ± 1.99 | +15.49 ± 1.99 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +0.57 ± 3.59 | +15.49 ± 1.99 | +10.61 ± 2.83 | 0.53 / 0.47 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -11.51 ± 2.34 | +15.49 ± 1.99 | +6.17 ± 3.84 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.94 / 0.06 / 0.00 |
| Layer 0 | -13.48 ± 2.01 | +15.50 ± 1.99 | +9.86 ± 3.33 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.77 ± 1.98 | +15.49 ± 1.99 | +15.49 ± 1.99 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones: none.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 17 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.75 ± 4.84 in the original, -21.03 ± 2.35 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_det_adj_into_verb_offset0](C3_det_adj_into_verb_offset0.png)

### C4: the shared verb closes relative clause 2 / relative clause 1; on the subject

Adjective sentence F034 `N [N [N V _] V _] V` with an adjective, verb sentence F033 `N [N [_ V N] V _] V`.

#### C4, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who dog which zany tiger touches admires waits` -> `zany tiger touches which dog admires who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who dog which kicks tiger touches waits` -> `tiger kicks which dog touches who iguana waits`.
- M2 is read at position 12 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 10). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.88 ± 2.03 in the original, +15.60 ± 2.01 in the counterfactual. Unpatched raw difference in the original's favour: +15.88 ± 2.03. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 5 (swapped word): Embedding 0.99 ± 0.01, Layer 0 0.88 ± 0.07, Layer 1 0.70 ± 0.10.
- M2 partial (mean at least 0.2, below 0.5): position 5 (swapped word): Layer 2 0.28 ± 0.08; position 7 (shared verb): Layer 1 0.22 ± 0.10.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(noun) - logit(adjective)`: -21.97 ± 4.20 in the original, +22.82 ± 3.87 in the counterfactual.

| Site | M2 at 5 (swapped word) | M2 at 6 | M2 at 7 (shared verb) | M0 at 5 (swapped word) | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.28 ± 0.08 | 0.00 ± 0.00 | 0.17 ± 0.09 | 0.49 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.70 ± 0.10 | 0.00 ± 0.00 | 0.22 ± 0.10 | 1.00 ± 0.02 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.88 ± 0.07 | 0.00 ± 0.00 | 0.11 ± 0.08 | 1.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 5 (swapped word) | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 5 (swapped word) | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.88 ± 2.03 | +15.88 ± 2.03 | +15.88 ± 2.03 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +7.13 ± 2.98 | +15.88 ± 2.03 | +10.37 ± 3.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.98 / 0.00 / 0.02 |
| Layer 1 | -6.20 ± 3.61 | +15.88 ± 2.03 | +8.84 ± 3.36 | 0.03 / 0.97 / 0.00 | 1.00 / 0.00 / 0.00 | 0.73 / 0.00 / 0.27 |
| Layer 0 | -11.85 ± 3.08 | +15.87 ± 2.03 | +12.53 ± 3.08 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.83 / 0.00 / 0.17 |
| Embedding | -15.27 ± 2.02 | +15.88 ± 2.03 | +15.88 ± 2.03 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 7 (shared verb), 0.27: another verb of the original's sentence 0.25, a word absent from the original 0.02. Most frequent: `grabs` 0.05 (another verb of the original's sentence), `drags` 0.03 (another verb of the original's sentence), `follows` 0.03 (another verb of the original's sentence).
- Layer 0 at 7 (shared verb), 0.17: another verb of the original's sentence 0.17. Most frequent: `drags` 0.05, `joins` 0.03, `chases` 0.02.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.65 ± 2.44 in the original, +25.51 ± 4.84 in the counterfactual.

| Site | Relativizer measurement at 5 (swapped word) | at 6 | at 7 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.11 ± 0.04 |
| Layer 1 | 0.17 ± 0.06 | 0.00 ± 0.00 | 0.12 ± 0.07 |
| Layer 0 | 0.27 ± 0.07 | 0.00 ± 0.00 | 0.04 ± 0.06 |
| Embedding | 0.35 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_bare_verb_into_adj_offset0](C4_bare_verb_into_adj_offset0.png)

#### C4, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who dog which kicks tiger touches waits` -> `tiger kicks which dog touches who iguana waits`.
- Pair 0, counterfactual (adjective sentence): `iguana who dog which zany tiger touches admires waits` -> `zany tiger touches which dog admires who iguana waits`.
- M2 is read at position 10 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.60 ± 2.01 in the original, -15.88 ± 2.03 in the counterfactual. Unpatched raw difference in the original's favour: +15.60 ± 2.01. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 5 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.91 ± 0.09, Layer 1 0.69 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): position 5 (swapped word): Layer 2 0.26 ± 0.12; position 7 (shared verb): Layer 1 0.31 ± 0.10, Layer 2 0.27 ± 0.10.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 9 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: +22.82 ± 3.87 in the original, -21.97 ± 4.20 in the counterfactual.

| Site | M2 at 5 (swapped word) | M2 at 6 | M2 at 7 (shared verb) | M0 at 5 (swapped word) | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.26 ± 0.12 | 0.00 ± 0.00 | 0.27 ± 0.10 | 0.51 ± 0.03 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.02 |
| Layer 1 | 0.69 ± 0.13 | 0.00 ± 0.00 | 0.31 ± 0.10 | 0.98 ± 0.01 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.03 |
| Layer 0 | 0.91 ± 0.09 | 0.00 ± 0.00 | 0.17 ± 0.09 | 1.00 ± 0.00 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 10 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 5 (swapped word) | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 5 (swapped word) | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.60 ± 2.01 | +15.60 ± 2.01 | +15.60 ± 2.01 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +7.57 ± 3.98 | +15.60 ± 2.01 | +7.18 ± 3.68 | 0.80 / 0.02 / 0.19 | 1.00 / 0.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| Layer 1 | -6.12 ± 3.91 | +15.60 ± 2.01 | +6.00 ± 3.68 | 0.02 / 0.55 / 0.44 | 1.00 / 0.00 / 0.00 | 0.97 / 0.03 / 0.00 |
| Layer 0 | -12.94 ± 2.90 | +15.61 ± 2.01 | +10.28 ± 3.76 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.91 ± 2.02 | +15.60 ± 2.01 | +15.60 ± 2.01 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 5 (swapped word), 0.19: a word absent from the original 0.19. Most frequent: `sees` 0.05, `drags` 0.03, `visits` 0.03.
- Layer 1 at 5 (swapped word), 0.44: a word absent from the original 0.23, the noun 0.20. Most frequent: `pushes` 0.06 (a word absent from the original), `drags` 0.05 (a word absent from the original), `tiger` 0.05 (the noun).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.51 ± 4.84 in the original, -19.65 ± 2.44 in the counterfactual.

| Site | Relativizer measurement at 5 (swapped word) | at 6 | at 7 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_bare_adj_into_verb_offset0](C4_bare_adj_into_verb_offset0.png)

#### C4, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who the dog which zany tiger touches admires waits` -> `this the zany tiger touches which dog admires who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who the dog which kicks tiger touches waits` -> `this the tiger kicks which dog touches who iguana waits`.
- M2 is read at position 16 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.88 ± 2.02 in the original, +15.78 ± 2.00 in the counterfactual. Unpatched raw difference in the original's favour: +15.88 ± 2.02. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.82 ± 0.10, Layer 1 0.55 ± 0.11.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: -23.31 ± 4.07 in the original, +22.79 ± 3.90 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.16 ± 0.06 | 0.00 ± 0.00 | 0.09 ± 0.06 | 0.36 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.55 ± 0.11 | 0.00 ± 0.00 | 0.19 ± 0.09 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.82 ± 0.10 | 0.00 ± 0.00 | 0.11 ± 0.09 | 1.01 ± 0.01 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.88 ± 2.02 | +15.88 ± 2.02 | +15.88 ± 2.02 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +10.95 ± 2.41 | +15.88 ± 2.02 | +12.91 ± 2.57 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -1.63 ± 3.74 | +15.88 ± 2.03 | +9.98 ± 2.88 | 0.36 / 0.64 / 0.00 | 1.00 / 0.00 / 0.00 | 0.80 / 0.00 / 0.20 |
| Layer 0 | -10.30 ± 3.71 | +15.87 ± 2.03 | +12.53 ± 3.62 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.77 / 0.00 / 0.23 |
| Embedding | -15.70 ± 1.98 | +15.88 ± 2.02 | +15.88 ± 2.02 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 9 (shared verb), 0.20: another verb of the original's sentence 0.20. Most frequent: `grabs` 0.05, `drags` 0.03, `joins` 0.03.
- Layer 0 at 9 (shared verb), 0.23: another verb of the original's sentence 0.23. Most frequent: `chases` 0.03, `drags` 0.03, `joins` 0.03.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.63 ± 2.46 in the original, +26.28 ± 4.73 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.06 ± 0.02 |
| Layer 1 | 0.10 ± 0.05 | 0.00 ± 0.00 | 0.10 ± 0.06 |
| Layer 0 | 0.24 ± 0.07 | 0.00 ± 0.00 | 0.05 ± 0.06 |
| Embedding | 0.35 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_det_verb_into_adj_offset0](C4_det_verb_into_adj_offset0.png)

#### C4, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who the dog which kicks tiger touches waits` -> `this the tiger kicks which dog touches who iguana waits`.
- Pair 0, counterfactual (adjective sentence): `this iguana who the dog which zany tiger touches admires waits` -> `this the zany tiger touches which dog admires who iguana waits`.
- M2 is read at position 14 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.78 ± 2.00 in the original, -15.88 ± 2.02 in the counterfactual. Unpatched raw difference in the original's favour: +15.78 ± 2.00. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.99 ± 0.02, Layer 1 0.73 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 7 (swapped word): Layer 2 0.23 ± 0.10; position 9 (shared verb): Layer 1 0.42 ± 0.11, Layer 2 0.36 ± 0.10.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: +22.79 ± 3.90 in the original, -23.31 ± 4.07 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.23 ± 0.10 | 0.00 ± 0.00 | 0.36 ± 0.10 | 0.36 ± 0.03 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.06 |
| Layer 1 | 0.73 ± 0.12 | 0.00 ± 0.00 | 0.42 ± 0.11 | 1.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.30 |
| Layer 0 | 0.99 ± 0.02 | 0.00 ± 0.00 | 0.18 ± 0.10 | 1.01 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.02 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.78 ± 2.00 | +15.78 ± 2.00 | +15.78 ± 2.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +8.69 ± 3.63 | +15.78 ± 2.00 | +4.52 ± 3.42 | 0.98 / 0.00 / 0.02 | 1.00 / 0.00 / 0.00 | 0.94 / 0.06 / 0.00 |
| Layer 1 | -7.28 ± 3.72 | +15.78 ± 2.00 | +2.68 ± 3.85 | 0.02 / 0.72 / 0.27 | 1.00 / 0.00 / 0.00 | 0.70 / 0.30 / 0.00 |
| Layer 0 | -15.47 ± 2.04 | +15.78 ± 2.00 | +10.08 ± 3.75 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| Embedding | -15.90 ± 2.05 | +15.78 ± 2.00 | +15.78 ± 2.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 7 (swapped word), 0.27: a word absent from the original 0.27. Most frequent: `yanks` 0.06, `drags` 0.03, `grabs` 0.03.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +26.28 ± 4.73 in the original, -20.63 ± 2.46 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | -0.01 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 |
| Layer 0 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_det_adj_into_verb_offset0](C4_det_adj_into_verb_offset0.png)

### C5: the shared verb closes relative clause 2 / relative clause 1; on the object

Adjective sentence F050 `N V N [N [N V _] V _]` with an adjective, verb sentence F049 `N V N [N [_ V N] V _]`.

#### C5, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana lifts dog who tiger which zany jaguar touches admires` -> `iguana zany jaguar touches which tiger admires who dog lifts`.
- Pair 0, counterfactual (verb sentence): `iguana lifts dog who tiger which kicks jaguar touches` -> `iguana jaguar kicks which tiger touches who dog lifts`.
- M2 is read at position 14 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.80 ± 2.17 in the original, +15.72 ± 1.98 in the counterfactual. Unpatched raw difference in the original's favour: +15.80 ± 2.17. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.81 ± 0.13, Layer 1 0.62 ± 0.17.
- M2 partial (mean at least 0.2, below 0.5): position 7 (swapped word): Layer 2 0.39 ± 0.16; position 9 (shared verb): Layer 0 0.23 ± 0.13, Layer 1 0.24 ± 0.12.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(noun) - logit(adjective)`: -22.85 ± 4.23 in the original, +23.85 ± 3.99 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.39 ± 0.16 | 0.00 ± 0.00 | 0.06 ± 0.05 | 0.68 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.62 ± 0.17 | 0.00 ± 0.00 | 0.24 ± 0.12 | 0.98 ± 0.02 | 0.05 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.81 ± 0.13 | 0.00 ± 0.00 | 0.23 ± 0.13 | 1.00 ± 0.01 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.80 ± 2.17 | +15.80 ± 2.17 | +15.80 ± 2.17 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +3.61 ± 5.27 | +15.80 ± 2.17 | +13.86 ± 2.69 | 0.70 / 0.30 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -3.80 ± 5.68 | +15.81 ± 2.15 | +8.43 ± 4.34 | 0.27 / 0.73 / 0.00 | 1.00 / 0.00 / 0.00 | 0.61 / 0.00 / 0.39 |
| Layer 0 | -9.69 ± 4.57 | +15.81 ± 2.16 | +8.63 ± 4.79 | 0.05 / 0.95 / 0.00 | 1.00 / 0.00 / 0.00 | 0.34 / 0.00 / 0.66 |
| Embedding | -15.67 ± 1.98 | +15.80 ± 2.17 | +15.80 ± 2.17 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 9 (shared verb), 0.39: another verb of the original's sentence 0.23, a word absent from the original 0.16. Most frequent: `joins` 0.06 (a word absent from the original), `lifts` 0.05 (another verb of the original's sentence), `chases` 0.03 (another verb of the original's sentence).
- Layer 0 at 9 (shared verb), 0.66: another verb of the original's sentence 0.66. Most frequent: `drags` 0.06, `grabs` 0.06, `chases` 0.05.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.84 ± 2.47 in the original, +26.14 ± 4.88 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.03 ± 0.05 | 0.00 ± 0.00 | 0.04 ± 0.03 |
| Layer 1 | 0.13 ± 0.08 | 0.00 ± 0.00 | 0.16 ± 0.08 |
| Layer 0 | 0.21 ± 0.08 | 0.00 ± 0.00 | 0.15 ± 0.09 |
| Embedding | 0.35 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_bare_verb_into_adj_offset0](C5_bare_verb_into_adj_offset0.png)

#### C5, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana lifts dog who tiger which kicks jaguar touches` -> `iguana jaguar kicks which tiger touches who dog lifts`.
- Pair 0, counterfactual (adjective sentence): `iguana lifts dog who tiger which zany jaguar touches admires` -> `iguana zany jaguar touches which tiger admires who dog lifts`.
- M2 is read at position 12 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.72 ± 1.98 in the original, -15.80 ± 2.17 in the counterfactual. Unpatched raw difference in the original's favour: +15.72 ± 1.98. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.96 ± 0.04, Layer 1 0.81 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 7 (swapped word): Layer 2 0.36 ± 0.11; position 9 (shared verb): Layer 0 0.21 ± 0.12, Layer 1 0.31 ± 0.15.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: +23.85 ± 3.99 in the original, -22.85 ± 4.23 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.36 ± 0.11 | 0.00 ± 0.00 | 0.19 ± 0.12 | 0.63 ± 0.04 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.03 |
| Layer 1 | 0.81 ± 0.12 | 0.00 ± 0.00 | 0.31 ± 0.15 | 0.94 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.12 |
| Layer 0 | 0.96 ± 0.04 | 0.00 ± 0.00 | 0.21 ± 0.12 | 0.99 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.05 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.72 ± 1.98 | +15.72 ± 1.98 | +15.72 ± 1.98 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +4.36 ± 3.86 | +15.72 ± 1.98 | +9.73 ± 4.33 | 0.89 / 0.11 / 0.00 | 1.00 / 0.00 / 0.00 | 0.97 / 0.03 / 0.00 |
| Layer 1 | -9.70 ± 4.14 | +15.73 ± 1.98 | +5.94 ± 4.90 | 0.00 / 0.81 / 0.19 | 1.00 / 0.00 / 0.00 | 0.88 / 0.12 / 0.00 |
| Layer 0 | -14.47 ± 2.49 | +15.74 ± 1.98 | +9.06 ± 4.22 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.95 / 0.05 / 0.00 |
| Embedding | -15.83 ± 2.13 | +15.72 ± 1.98 | +15.72 ± 1.98 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 7 (swapped word), 0.19: a word absent from the original 0.17, another verb of the original's sentence 0.02. Most frequent: `pushes` 0.05 (a word absent from the original), `firmly` 0.03 (a word absent from the original), `joins` 0.03 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +26.14 ± 4.88 in the original, -19.84 ± 2.47 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | -0.02 ± 0.01 | -0.01 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | -0.01 ± 0.01 | -0.01 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_bare_adj_into_verb_offset0](C5_bare_adj_into_verb_offset0.png)

#### C5, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana lifts the dog who this tiger which zany jaguar touches admires` -> `this iguana the this zany jaguar touches which tiger admires who dog lifts`.
- Pair 0, counterfactual (verb sentence): `this iguana lifts the dog who this tiger which kicks jaguar touches` -> `this iguana the this jaguar kicks which tiger touches who dog lifts`.
- M2 is read at position 20 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 18). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.78 ± 1.99 in the original, +15.70 ± 2.00 in the counterfactual. Unpatched raw difference in the original's favour: +15.78 ± 1.99. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 10 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.80 ± 0.11, Layer 1 0.65 ± 0.15.
- M2 partial (mean at least 0.2, below 0.5): position 10 (swapped word): Layer 2 0.37 ± 0.12.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 18 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: -24.90 ± 4.05 in the original, +23.47 ± 4.22 in the counterfactual.

| Site | M2 at 10 (swapped word) | M2 at 11 | M2 at 12 (shared verb) | M0 at 10 (swapped word) | M0 at 11 | M0 at 12 (shared verb) | Flip rate at 12 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.37 ± 0.12 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.27 ± 0.05 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.65 ± 0.15 | 0.00 ± 0.00 | 0.09 ± 0.07 | 1.02 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.80 ± 0.11 | 0.00 ± 0.00 | 0.16 ± 0.11 | 1.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 20 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 10 (swapped word) | Raw difference at 11 | Raw difference at 12 (shared verb) | Top prediction at 10 (swapped word) | Top prediction at 11 | Top prediction at 12 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.78 ± 1.99 | +15.78 ± 1.99 | +15.78 ± 1.99 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +4.06 ± 4.05 | +15.78 ± 1.99 | +15.28 ± 2.13 | 0.81 / 0.19 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -4.64 ± 4.89 | +15.79 ± 1.98 | +13.03 ± 3.10 | 0.19 / 0.81 / 0.00 | 1.00 / 0.00 / 0.00 | 0.98 / 0.00 / 0.02 |
| Layer 0 | -9.54 ± 3.95 | +15.78 ± 1.99 | +10.92 ± 4.32 | 0.02 / 0.98 / 0.00 | 1.00 / 0.00 / 0.00 | 0.58 / 0.00 / 0.42 |
| Embedding | -15.61 ± 2.00 | +15.78 ± 1.99 | +15.78 ± 1.99 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 0 at 12 (shared verb), 0.42: another verb of the original's sentence 0.42. Most frequent: `grabs` 0.05, `joins` 0.05, `chases` 0.03.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 20 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.34 ± 2.34 in the original, +25.67 ± 4.78 in the counterfactual.

| Site | Relativizer measurement at 10 (swapped word) | at 11 | at 12 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| Layer 1 | 0.13 ± 0.07 | 0.00 ± 0.00 | 0.05 ± 0.04 |
| Layer 0 | 0.21 ± 0.08 | 0.00 ± 0.00 | 0.10 ± 0.07 |
| Embedding | 0.36 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_det_verb_into_adj_offset0](C5_det_verb_into_adj_offset0.png)

#### C5, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana lifts the dog who this tiger which kicks jaguar touches` -> `this iguana the this jaguar kicks which tiger touches who dog lifts`.
- Pair 0, counterfactual (adjective sentence): `this iguana lifts the dog who this tiger which zany jaguar touches admires` -> `this iguana the this zany jaguar touches which tiger admires who dog lifts`.
- M2 is read at position 18 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 20). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.70 ± 2.00 in the original, -15.78 ± 1.99 in the counterfactual. Unpatched raw difference in the original's favour: +15.70 ± 2.00. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 10 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.98 ± 0.03, Layer 1 0.95 ± 0.05, Layer 2 0.58 ± 0.10.
- M2 partial (mean at least 0.2, below 0.5): position 12 (shared verb): Layer 0 0.22 ± 0.11, Layer 1 0.32 ± 0.14.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(noun) - logit(adjective)`: +23.47 ± 4.22 in the original, -24.90 ± 4.05 in the counterfactual.

| Site | M2 at 10 (swapped word) | M2 at 11 | M2 at 12 (shared verb) | M0 at 10 (swapped word) | M0 at 11 | M0 at 12 (shared verb) | Flip rate at 12 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.58 ± 0.10 | 0.00 ± 0.00 | 0.18 ± 0.10 | 0.33 ± 0.04 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.95 ± 0.05 | 0.00 ± 0.00 | 0.32 ± 0.14 | 0.99 ± 0.01 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.17 |
| Layer 0 | 0.98 ± 0.03 | 0.00 ± 0.00 | 0.22 ± 0.11 | 1.00 ± 0.00 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.03 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 18 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 10 (swapped word) | Raw difference at 11 | Raw difference at 12 (shared verb) | Top prediction at 10 (swapped word) | Top prediction at 11 | Top prediction at 12 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.70 ± 2.00 | +15.70 ± 2.00 | +15.70 ± 2.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -2.40 ± 3.23 | +15.70 ± 2.00 | +9.96 ± 3.63 | 0.28 / 0.72 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -14.16 ± 2.47 | +15.70 ± 2.00 | +5.68 ± 4.63 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.83 / 0.17 / 0.00 |
| Layer 0 | -15.17 ± 2.19 | +15.71 ± 2.00 | +8.71 ± 4.01 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.97 / 0.03 / 0.00 |
| Embedding | -15.77 ± 1.99 | +15.70 ± 2.00 | +15.70 ± 2.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones: none.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 20). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.67 ± 4.78 in the original, -20.34 ± 2.34 in the counterfactual.

| Site | Relativizer measurement at 10 (swapped word) | at 11 | at 12 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_det_adj_into_verb_offset0](C5_det_adj_into_verb_offset0.png)

### C1-trained: the shared verb closes relative clause 1 / matrix clause; as C1, inside (1,2)

Adjective sentence F081 `N [N V _] V N [_ V N [_ V]]` with an adjective, verb sentence F079 `N [_ V N] V N [_ V N [_ V]]`.

#### C1-trained, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog touches watches tiger which pushes jaguar who waits` -> `zany dog touches who iguana waits who jaguar pushes which tiger watches`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog touches tiger which pushes jaguar who waits` -> `dog kicks who iguana waits who jaguar pushes which tiger touches`.
- M2 is read at position 15 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 13). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.67 ± 2.09 in the original, +15.48 ± 2.04 in the counterfactual. Unpatched raw difference in the original's favour: +15.67 ± 2.09. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.61 ± 0.10, Layer 1 0.65 ± 0.10; position 5 (shared verb): Layer 0 0.51 ± 0.15, Layer 1 0.51 ± 0.15.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 2 0.29 ± 0.09.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +9.85 ± 0.06 in the original, -8.91 ± 0.03 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: -23.80 ± 4.36 in the original, +23.35 ± 4.25 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.29 ± 0.09 | 0.00 ± 0.00 | 0.18 ± 0.11 | 0.00 ± 0.00 | 0.05 ± 0.01 | 1.00 ± 0.00 | 0.56 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 1 | 0.65 ± 0.10 | 0.00 ± 0.01 | 0.51 ± 0.15 | 0.00 ± 0.00 | 0.05 ± 0.01 | 1.00 ± 0.00 | 1.01 ± 0.02 | 0.24 ± 0.09 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.61 ± 0.10 | 0.00 ± 0.01 | 0.51 ± 0.15 | 0.00 ± 0.00 | 0.05 ± 0.01 | 1.00 ± 0.00 | 1.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.67 ± 2.09 | +15.67 ± 2.09 | +15.67 ± 2.09 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +6.70 ± 3.19 | +15.65 ± 2.09 | +10.24 ± 3.80 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 0.95 / 0.02 / 0.03 |
| Layer 1 | -4.52 ± 3.66 | +15.63 ± 2.10 | -0.19 ± 4.87 | 0.09 / 0.91 / 0.00 | 1.00 / 0.00 / 0.00 | 0.05 / 0.02 / 0.94 |
| Layer 0 | -3.48 ± 3.65 | +15.67 ± 2.07 | -0.21 ± 4.78 | 0.17 / 0.83 / 0.00 | 1.00 / 0.00 / 0.00 | 0.05 / 0.02 / 0.94 |
| Embedding | -15.33 ± 2.03 | +15.67 ± 2.09 | +15.67 ± 2.09 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 5 (shared verb), 0.94: a word absent from the original 0.88, another verb of the original's sentence 0.06. Most frequent: `escorts` 0.16 (a word absent from the original), `tenderly` 0.16 (a word absent from the original), `upsets` 0.08 (a word absent from the original).
- Layer 0 at 5 (shared verb), 0.94: a word absent from the original 0.89, another verb of the original's sentence 0.05. Most frequent: `escorts` 0.16 (a word absent from the original), `tenderly` 0.14 (a word absent from the original), `drags` 0.06 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.24 ± 2.03 in the original, +25.05 ± 4.84 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.11 ± 0.04 |
| Layer 1 | 0.14 ± 0.07 | 0.00 ± 0.00 | 0.41 ± 0.09 |
| Layer 0 | 0.13 ± 0.06 | 0.00 ± 0.00 | 0.41 ± 0.09 |
| Embedding | 0.36 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_bare_verb_into_adj_offset0](C1-trained_bare_verb_into_adj_offset0.png)

#### C1-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog touches tiger which pushes jaguar who waits` -> `dog kicks who iguana waits who jaguar pushes which tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog touches watches tiger which pushes jaguar who waits` -> `zany dog touches who iguana waits who jaguar pushes which tiger watches`.
- M2 is read at position 13 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.48 ± 2.04 in the original, -15.67 ± 2.09 in the counterfactual. Unpatched raw difference in the original's favour: +15.48 ± 2.04. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.65 ± 0.16; position 5 (shared verb): Layer 0 0.64 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 0 0.48 ± 0.18, Layer 1 0.48 ± 0.17, Layer 2 0.35 ± 0.14; position 5 (shared verb): Layer 1 0.35 ± 0.10.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.91 ± 0.03 in the original, +9.85 ± 0.06 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 0 0.91 ± 0.06, Layer 1 0.80 ± 0.10, Layer 2 0.65 ± 0.13, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: +23.35 ± 4.25 in the original, -23.80 ± 4.36 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.35 ± 0.14 | 0.00 ± 0.00 | 0.14 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.65 ± 0.13 | 0.44 ± 0.05 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.48 ± 0.17 | 0.00 ± 0.00 | 0.35 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.80 ± 0.10 | 0.74 ± 0.09 | -0.01 ± 0.02 | 0.00 ± 0.00 | 0.09 |
| Layer 0 | 0.48 ± 0.18 | 0.00 ± 0.00 | 0.64 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.91 ± 0.06 | 1.00 ± 0.00 | -0.02 ± 0.02 | -0.02 ± 0.01 | 0.86 |
| Embedding | 0.65 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.61 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 13 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.48 ± 2.04 | +15.48 ± 2.04 | +15.48 ± 2.04 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +4.68 ± 4.42 | +15.50 ± 2.04 | +11.11 ± 2.99 | 0.48 / 0.06 / 0.45 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +0.50 ± 5.34 | +15.53 ± 2.07 | +4.79 ± 3.59 | 0.00 / 0.02 / 0.98 | 1.00 / 0.00 / 0.00 | 0.91 / 0.09 / 0.00 |
| Layer 0 | +0.54 ± 5.62 | +15.54 ± 2.07 | -4.56 ± 4.22 | 0.00 / 0.02 / 0.98 | 1.00 / 0.00 / 0.00 | 0.14 / 0.86 / 0.00 |
| Embedding | -4.75 ± 4.97 | +15.48 ± 2.04 | +15.48 ± 2.04 | 0.00 / 0.12 / 0.88 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 3 (swapped word), 0.45: a word absent from the original 0.42, the noun 0.03. Most frequent: `hugs` 0.11 (a word absent from the original), `sees` 0.08 (a word absent from the original), `touches` 0.08 (a word absent from the original).
- Layer 1 at 3 (swapped word), 0.98: the noun 0.94, a word absent from the original 0.05. Most frequent: `aardvark` 0.08 (the noun), `iguana` 0.08 (the noun), `mole` 0.08 (the noun).
- Layer 0 at 3 (swapped word), 0.98: the noun 0.97, a word absent from the original 0.02. Most frequent: `aardvark` 0.08 (the noun), `iguana` 0.08 (the noun), `mole` 0.08 (the noun).
- Embedding at 3 (swapped word), 0.88: another verb of the original's sentence 0.88. Most frequent: `questions` 0.08, `hugs` 0.06, `pushes` 0.06.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.05 ± 4.84 in the original, -20.24 ± 2.03 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.10 |
| Embedding | 0.09 ± 0.21 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_bare_adj_into_verb_offset0](C1-trained_bare_adj_into_verb_offset0.png)

#### C1-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog touches watches this tiger which pushes the jaguar who waits` -> `this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog touches this tiger which pushes the jaguar who waits` -> `this dog kicks who iguana this the waits who jaguar pushes which tiger touches`.
- M2 is read at position 19 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 17). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.73 ± 1.99 in the original, +15.81 ± 2.09 in the counterfactual. Unpatched raw difference in the original's favour: +15.73 ± 1.99. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.74 ± 0.07, Layer 1 0.75 ± 0.07.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 2 0.40 ± 0.08; position 6 (shared verb): Layer 0 0.42 ± 0.16, Layer 1 0.40 ± 0.16.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +9.79 ± 0.06 in the original, -8.93 ± 0.03 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(noun) - logit(adjective)`: -24.65 ± 4.26 in the original, +23.43 ± 4.28 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.40 ± 0.08 | 0.00 ± 0.00 | 0.14 ± 0.10 | 0.00 ± 0.00 | 0.05 ± 0.01 | 1.00 ± 0.00 | 0.55 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.75 ± 0.07 | 0.00 ± 0.00 | 0.40 ± 0.16 | 0.00 ± 0.00 | 0.04 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.01 | 0.05 ± 0.03 | 0.00 ± 0.00 | 0.03 |
| Layer 0 | 0.74 ± 0.07 | 0.00 ± 0.00 | 0.42 ± 0.16 | 0.00 ± 0.00 | 0.04 ± 0.01 | 1.00 ± 0.00 | 1.01 ± 0.01 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.03 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 19 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.73 ± 1.99 | +15.73 ± 1.99 | +15.73 ± 1.99 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +2.96 ± 2.68 | +15.73 ± 1.99 | +11.34 ± 3.70 | 0.84 / 0.16 / 0.00 | 1.00 / 0.00 / 0.00 | 0.98 / 0.00 / 0.02 |
| Layer 1 | -8.04 ± 3.09 | +15.71 ± 2.00 | +3.39 ± 4.95 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.33 / 0.03 / 0.64 |
| Layer 0 | -7.77 ± 3.17 | +15.72 ± 1.99 | +2.74 ± 4.85 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.22 / 0.03 / 0.75 |
| Embedding | -15.65 ± 2.07 | +15.73 ± 1.99 | +15.73 ± 1.99 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 6 (shared verb), 0.64: a word absent from the original 0.50, another verb of the original's sentence 0.14. Most frequent: `escorts` 0.08 (a word absent from the original), `drags` 0.06 (a word absent from the original), `upsets` 0.06 (another verb of the original's sentence).
- Layer 0 at 6 (shared verb), 0.75: a word absent from the original 0.64, another verb of the original's sentence 0.11. Most frequent: `escorts` 0.12 (a word absent from the original), `upsets` 0.08 (a word absent from the original), `drags` 0.06 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.28 ± 2.09 in the original, +25.21 ± 4.70 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.07 ± 0.04 |
| Layer 1 | 0.20 ± 0.07 | 0.00 ± 0.00 | 0.30 ± 0.10 |
| Layer 0 | 0.20 ± 0.07 | 0.00 ± 0.00 | 0.32 ± 0.09 |
| Embedding | 0.36 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_det_verb_into_adj_offset0](C1-trained_det_verb_into_adj_offset0.png)

#### C1-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog touches this tiger which pushes the jaguar who waits` -> `this dog kicks who iguana this the waits who jaguar pushes which tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog touches watches this tiger which pushes the jaguar who waits` -> `this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`.
- M2 is read at position 17 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 19). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.81 ± 2.09 in the original, -15.73 ± 1.99 in the counterfactual. Unpatched raw difference in the original's favour: +15.81 ± 2.09. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 0.55 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 0 0.49 ± 0.17, Layer 1 0.49 ± 0.16, Layer 2 0.36 ± 0.13; position 6 (shared verb): Layer 0 0.48 ± 0.12, Layer 1 0.25 ± 0.07.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.93 ± 0.03 in the original, +9.79 ± 0.06 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 0 0.86 ± 0.11, Layer 1 0.73 ± 0.14, Layer 3 1.00 ± 0.00.
- M1 partial: position 6 (shared verb): Layer 2 0.47 ± 0.13.
- M0, the control, is read at position 16 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: +23.43 ± 4.28 in the original, -24.65 ± 4.26 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.36 ± 0.13 | 0.00 ± 0.00 | 0.10 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.47 ± 0.13 | 0.44 ± 0.03 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.49 ± 0.16 | 0.00 ± 0.00 | 0.25 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.73 ± 0.14 | 0.95 ± 0.03 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.49 ± 0.17 | 0.00 ± 0.00 | 0.48 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.86 ± 0.11 | 1.01 ± 0.00 | -0.02 ± 0.01 | 0.00 ± 0.01 | 0.50 |
| Embedding | 0.55 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.53 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 17 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.81 ± 2.09 | +15.81 ± 2.09 | +15.81 ± 2.09 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +4.59 ± 4.27 | +15.81 ± 2.08 | +12.82 ± 2.71 | 0.52 / 0.05 / 0.44 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +0.41 ± 4.99 | +15.83 ± 2.10 | +7.86 ± 3.15 | 0.00 / 0.03 / 0.97 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | +0.45 ± 5.24 | +15.83 ± 2.10 | +0.84 ± 4.02 | 0.00 / 0.02 / 0.98 | 1.00 / 0.00 / 0.00 | 0.50 / 0.50 / 0.00 |
| Embedding | -1.51 ± 3.69 | +15.81 ± 2.09 | +15.81 ± 2.09 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 4 (swapped word), 0.44: a word absent from the original 0.42, another verb of the original's sentence 0.02. Most frequent: `sees` 0.11 (a word absent from the original), `chases` 0.05 (a word absent from the original), `escorts` 0.05 (a word absent from the original).
- Layer 1 at 4 (swapped word), 0.97: the noun 0.73, a word absent from the original 0.22, another verb of the original's sentence 0.02. Most frequent: `aardvark` 0.08 (the noun), `mole` 0.08 (the noun), `cat` 0.06 (the noun).
- Layer 0 at 4 (swapped word), 0.98: the noun 0.92, a word absent from the original 0.06. Most frequent: `aardvark` 0.08 (the noun), `iguana` 0.08 (the noun), `mole` 0.08 (the noun).
- Embedding at 4 (swapped word), 1.00: another verb of the original's sentence 1.00. Most frequent: `questions` 0.09, `touches` 0.08, `grabs` 0.06.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 18 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.21 ± 4.70 in the original, -20.28 ± 2.09 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.00 |
| Embedding | 0.14 ± 0.17 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_det_adj_into_verb_offset0](C1-trained_det_adj_into_verb_offset0.png)

### C2-trained: the shared verb closes relative clause 1 / matrix clause; as C2, inside (2,1)

Adjective sentence F062 `N [N [_ V] V _] V N [_ V]` with an adjective, verb sentence F061 `N [_ V N [_ V]] V N [_ V]`.

#### C2-trained, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog which pauses touches watches tiger who waits` -> `pauses which zany dog touches who iguana waits who tiger watches`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog which pauses touches tiger who waits` -> `pauses which dog kicks who iguana waits who tiger touches`.
- M2 is read at position 16 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.77 ± 1.99 in the original, +15.40 ± 2.04 in the counterfactual. Unpatched raw difference in the original's favour: +15.77 ± 1.99. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.84 ± 0.10, Layer 1 0.84 ± 0.10, Layer 2 0.57 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): position 7 (shared verb): Layer 0 0.27 ± 0.14, Layer 1 0.30 ± 0.15, Layer 2 0.21 ± 0.14.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.52 ± 0.11 in the original, -8.86 ± 0.05 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 0.98 ± 0.09, Layer 1 0.99 ± 0.10, Layer 2 1.00 ± 0.01, Layer 3 1.00 ± 0.00.
- M1 partial: position 4: Layer 0 0.20 ± 0.14, Layer 1 0.31 ± 0.15, Layer 2 0.47 ± 0.14.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: -24.33 ± 4.28 in the original, +22.90 ± 4.35 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.57 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.21 ± 0.14 | 0.00 ± 0.00 | 0.47 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.68 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.84 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.30 ± 0.15 | 0.00 ± 0.00 | 0.31 ± 0.15 | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.10 | 1.01 ± 0.02 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.84 ± 0.10 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.02 ± 0.02 | 0.27 ± 0.14 | 0.01 ± 0.00 | 0.20 ± 0.14 | 0.01 ± 0.00 | -0.01 ± 0.01 | 0.98 ± 0.09 | 1.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.77 ± 1.99 | +15.77 ± 1.99 | +15.77 ± 1.99 | +15.77 ± 1.99 | +15.77 ± 1.99 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -1.91 ± 4.61 | +15.76 ± 1.99 | +15.77 ± 1.99 | +15.77 ± 1.99 | +9.16 ± 4.50 | 0.38 / 0.62 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.44 / 0.00 / 0.56 |
| Layer 1 | -10.50 ± 3.73 | +15.74 ± 2.00 | +15.66 ± 2.03 | +15.76 ± 1.99 | +6.33 ± 4.76 | 0.02 / 0.98 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.22 / 0.00 / 0.78 |
| Layer 0 | -10.43 ± 3.75 | +15.74 ± 2.01 | +15.53 ± 2.04 | +15.26 ± 1.99 | +7.29 ± 4.42 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.31 / 0.00 / 0.69 |
| Embedding | -15.26 ± 2.05 | +15.77 ± 1.99 | +15.77 ± 1.99 | +15.77 ± 1.99 | +15.77 ± 1.99 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 7 (shared verb), 0.56: another verb of the original's sentence 0.55, a word absent from the original 0.02. Most frequent: `admires` 0.08 (another verb of the original's sentence), `zaps` 0.08 (another verb of the original's sentence), `upsets` 0.06 (another verb of the original's sentence).
- Layer 1 at 7 (shared verb), 0.78: another verb of the original's sentence 0.78. Most frequent: `zaps` 0.11, `admires` 0.08, `joins` 0.06.
- Layer 0 at 7 (shared verb), 0.69: another verb of the original's sentence 0.69. Most frequent: `zaps` 0.11, `admires` 0.08, `joins` 0.06.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.70 ± 2.14 in the original, +24.95 ± 4.87 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.09 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.09 ± 0.07 |
| Layer 1 | 0.23 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.09 |
| Layer 0 | 0.23 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.14 ± 0.08 |
| Embedding | 0.33 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_bare_verb_into_adj_offset0](C2-trained_bare_verb_into_adj_offset0.png)

#### C2-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog which pauses touches tiger who waits` -> `pauses which dog kicks who iguana waits who tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog which pauses touches watches tiger who waits` -> `pauses which zany dog touches who iguana waits who tiger watches`.
- M2 is read at position 14 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.40 ± 2.04 in the original, -15.77 ± 1.99 in the counterfactual. Unpatched raw difference in the original's favour: +15.40 ± 2.04. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.99 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 0 0.48 ± 0.13, Layer 1 0.49 ± 0.13, Layer 2 0.38 ± 0.12.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.86 ± 0.05 in the original, +8.52 ± 0.11 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 0.99 ± 0.01, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: +22.90 ± 4.35 in the original, -24.33 ± 4.28 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.38 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.12 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.18 ± 0.04 | 0.59 ± 0.04 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.49 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.02 | 0.97 ± 0.01 | -0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.48 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 1.00 ± 0.00 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.40 ± 2.04 | +15.40 ± 2.04 | +15.40 ± 2.04 | +15.40 ± 2.04 | +15.40 ± 2.04 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +3.66 ± 3.91 | +15.40 ± 2.04 | +15.40 ± 2.04 | +15.40 ± 2.04 | +11.64 ± 3.70 | 0.45 / 0.06 / 0.48 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +0.30 ± 4.09 | +15.40 ± 2.05 | +15.39 ± 2.04 | +15.39 ± 2.04 | +13.36 ± 2.37 | 0.02 / 0.03 / 0.95 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | +0.33 ± 4.16 | +15.41 ± 2.05 | +15.35 ± 2.03 | +15.40 ± 2.04 | +15.26 ± 2.06 | 0.02 / 0.05 / 0.94 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.58 ± 2.01 | +15.40 ± 2.04 | +15.40 ± 2.04 | +15.40 ± 2.04 | +15.40 ± 2.04 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 3 (swapped word), 0.48: a word absent from the original 0.48. Most frequent: `sees` 0.11, `hugs` 0.09, `nudges` 0.06.
- Layer 1 at 3 (swapped word), 0.95: a word absent from the original 0.52, the noun 0.44. Most frequent: `aardvark` 0.08 (the noun), `upsets` 0.08 (a word absent from the original), `cat` 0.06 (the noun).
- Layer 0 at 3 (swapped word), 0.94: the noun 0.64, a word absent from the original 0.30. Most frequent: `aardvark` 0.08 (the noun), `upsets` 0.08 (a word absent from the original), `cat` 0.06 (the noun).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +24.95 ± 4.87 in the original, -19.70 ± 2.14 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_bare_adj_into_verb_offset0](C2-trained_bare_adj_into_verb_offset0.png)

#### C2-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog which pauses touches watches this tiger who waits` -> `this pauses which zany dog touches who iguana this waits who tiger watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog which pauses touches this tiger who waits` -> `this pauses which dog kicks who iguana this waits who tiger touches`.
- M2 is read at position 19 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 17). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.75 ± 1.98 in the original, +15.73 ± 2.10 in the counterfactual. Unpatched raw difference in the original's favour: +15.75 ± 1.98. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.76 ± 0.12, Layer 1 0.76 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 2 0.45 ± 0.14; position 8 (shared verb): Layer 0 0.21 ± 0.12, Layer 1 0.20 ± 0.12.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.61 ± 0.07 in the original, -8.85 ± 0.05 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.89 ± 0.24, Layer 1 0.91 ± 0.24, Layer 2 0.97 ± 0.14, Layer 3 1.00 ± 0.00.
- M1 partial: position 5: Layer 2 0.24 ± 0.16.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(noun) - logit(adjective)`: -24.93 ± 4.27 in the original, +22.85 ± 4.32 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.45 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.14 ± 0.11 | 0.00 ± 0.00 | 0.24 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.97 ± 0.14 | 0.72 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.76 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.20 ± 0.12 | 0.00 ± 0.00 | 0.12 ± 0.10 | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.91 ± 0.24 | 1.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.76 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.02 ± 0.02 | 0.21 ± 0.12 | 0.01 ± 0.00 | 0.06 ± 0.04 | 0.01 ± 0.00 | -0.01 ± 0.01 | 0.89 ± 0.24 | 1.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 19 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.75 ± 1.98 | +15.75 ± 1.98 | +15.75 ± 1.98 | +15.75 ± 1.98 | +15.75 ± 1.98 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +1.40 ± 4.77 | +15.75 ± 1.98 | +15.75 ± 1.98 | +15.75 ± 1.98 | +11.29 ± 3.92 | 0.62 / 0.38 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.67 / 0.00 / 0.33 |
| Layer 1 | -8.11 ± 4.38 | +15.72 ± 2.00 | +15.69 ± 2.01 | +15.74 ± 1.98 | +9.46 ± 4.17 | 0.03 / 0.97 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.53 / 0.00 / 0.47 |
| Layer 0 | -8.14 ± 4.32 | +15.72 ± 2.00 | +15.68 ± 2.00 | +15.25 ± 1.97 | +9.13 ± 4.13 | 0.03 / 0.97 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.53 / 0.00 / 0.47 |
| Embedding | -15.68 ± 2.11 | +15.75 ± 1.98 | +15.75 ± 1.98 | +15.75 ± 1.98 | +15.75 ± 1.98 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 8 (shared verb), 0.33: another verb of the original's sentence 0.30, a word absent from the original 0.03. Most frequent: `grabs` 0.05 (another verb of the original's sentence), `upsets` 0.05 (another verb of the original's sentence), `warns` 0.05 (another verb of the original's sentence).
- Layer 1 at 8 (shared verb), 0.47: another verb of the original's sentence 0.42, a word absent from the original 0.05. Most frequent: `warns` 0.09 (another verb of the original's sentence), `joins` 0.05 (another verb of the original's sentence), `upsets` 0.05 (another verb of the original's sentence).
- Layer 0 at 8 (shared verb), 0.47: another verb of the original's sentence 0.44, a word absent from the original 0.03. Most frequent: `warns` 0.08 (another verb of the original's sentence), `joins` 0.05 (another verb of the original's sentence), `upsets` 0.05 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.76 ± 2.14 in the original, +24.91 ± 4.77 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.06 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.05 |
| Layer 1 | 0.20 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.07 |
| Layer 0 | 0.20 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.09 ± 0.07 |
| Embedding | 0.35 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_det_verb_into_adj_offset0](C2-trained_det_verb_into_adj_offset0.png)

#### C2-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog which pauses touches this tiger who waits` -> `this pauses which dog kicks who iguana this waits who tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog which pauses touches watches this tiger who waits` -> `this pauses which zany dog touches who iguana this waits who tiger watches`.
- M2 is read at position 17 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 19). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.73 ± 2.10 in the original, -15.75 ± 1.98 in the counterfactual. Unpatched raw difference in the original's favour: +15.73 ± 2.10. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.50 ± 0.15, Layer 1 0.50 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 2 0.38 ± 0.13; position 8 (shared verb): Layer 2 0.20 ± 0.12.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.85 ± 0.05 in the original, +8.61 ± 0.07 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 1.00 ± 0.01, Layer 3 1.00 ± 0.00.
- M1 partial: position 8 (shared verb): Layer 2 0.21 ± 0.03.
- M0, the control, is read at position 16 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: +22.85 ± 4.32 in the original, -24.93 ± 4.27 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.38 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.20 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.21 ± 0.03 | 0.63 ± 0.03 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 1 | 0.50 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.16 ± 0.02 | 0.98 ± 0.01 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.50 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 1.00 ± 0.00 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 17 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.73 ± 2.10 | +15.73 ± 2.10 | +15.73 ± 2.10 | +15.73 ± 2.10 | +15.73 ± 2.10 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +3.76 ± 4.25 | +15.73 ± 2.10 | +15.73 ± 2.10 | +15.73 ± 2.10 | +9.44 ± 4.33 | 0.48 / 0.09 / 0.42 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| Layer 1 | -0.10 ± 4.58 | +15.73 ± 2.11 | +15.72 ± 2.09 | +15.72 ± 2.10 | +12.72 ± 2.70 | 0.00 / 0.05 / 0.95 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -0.03 ± 4.64 | +15.73 ± 2.11 | +15.71 ± 2.08 | +15.73 ± 2.11 | +15.61 ± 2.12 | 0.00 / 0.05 / 0.95 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.60 ± 1.99 | +15.73 ± 2.10 | +15.73 ± 2.10 | +15.73 ± 2.10 | +15.73 ± 2.10 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 4 (swapped word), 0.42: a word absent from the original 0.41, the noun 0.02. Most frequent: `sees` 0.11 (a word absent from the original), `chases` 0.05 (a word absent from the original), `hugs` 0.05 (a word absent from the original).
- Layer 1 at 4 (swapped word), 0.95: the noun 0.69, a word absent from the original 0.27. Most frequent: `aardvark` 0.08 (the noun), `cat` 0.06 (the noun), `mole` 0.06 (the noun).
- Layer 0 at 4 (swapped word), 0.95: the noun 0.81, a word absent from the original 0.14. Most frequent: `aardvark` 0.08 (the noun), `mole` 0.08 (the noun), `cat` 0.06 (the noun).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 18 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +24.91 ± 4.77 in the original, -19.76 ± 2.14 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_det_adj_into_verb_offset0](C2-trained_det_adj_into_verb_offset0.png)

### C3-trained: the shared verb closes relative clause 2 / matrix clause; as C3, inside (2,1)

Adjective sentence F068 `N [_ V N [N V _]] V N [_ V]` with an adjective, verb sentence F067 `N [_ V N [_ V N]] V N [_ V]`.

#### C3-trained, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who lifts dog which zany tiger touches watches jaguar who waits` -> `zany tiger touches which dog lifts who iguana waits who jaguar watches`.
- Pair 0, counterfactual (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar who waits` -> `tiger kicks which dog lifts who iguana waits who jaguar touches`.
- M2 is read at position 15 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 13). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.60 ± 2.00 in the original, +15.68 ± 2.01 in the counterfactual. Unpatched raw difference in the original's favour: +15.60 ± 2.00. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 0.99 ± 0.01, Layer 0 0.81 ± 0.10, Layer 1 0.72 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 6 (swapped word): Layer 2 0.36 ± 0.11; position 8 (shared verb): Layer 0 0.29 ± 0.13, Layer 1 0.36 ± 0.13.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.54 ± 0.10 in the original, -8.87 ± 0.04 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: -22.07 ± 4.10 in the original, +22.20 ± 3.85 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.36 ± 0.11 | 0.00 ± 0.00 | 0.10 ± 0.06 | 0.00 ± 0.00 | 0.06 ± 0.04 | 1.00 ± 0.00 | 0.55 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.72 ± 0.12 | 0.00 ± 0.00 | 0.36 ± 0.13 | 0.00 ± 0.00 | 0.07 ± 0.05 | 1.00 ± 0.00 | 1.03 ± 0.01 | 0.04 ± 0.03 | 0.00 ± 0.00 | 0.05 |
| Layer 0 | 0.81 ± 0.10 | 0.00 ± 0.00 | 0.29 ± 0.13 | 0.00 ± 0.00 | 0.05 ± 0.03 | 1.00 ± 0.00 | 1.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.60 ± 2.00 | +15.60 ± 2.00 | +15.60 ± 2.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +4.29 ± 3.40 | +15.60 ± 2.00 | +12.41 ± 2.51 | 0.91 / 0.09 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -7.04 ± 4.32 | +15.60 ± 2.00 | +4.13 ± 4.24 | 0.06 / 0.94 / 0.00 | 1.00 / 0.00 / 0.00 | 0.34 / 0.05 / 0.61 |
| Layer 0 | -9.84 ± 3.72 | +15.60 ± 2.00 | +6.48 ± 4.09 | 0.02 / 0.98 / 0.00 | 1.00 / 0.00 / 0.00 | 0.66 / 0.02 / 0.33 |
| Embedding | -15.43 ± 1.98 | +15.60 ± 2.00 | +15.60 ± 2.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 8 (shared verb), 0.61: a word absent from the original 0.53, another verb of the original's sentence 0.08. Most frequent: `grabs` 0.16 (a word absent from the original), `nicely` 0.12 (a word absent from the original), `drags` 0.11 (a word absent from the original).
- Layer 0 at 8 (shared verb), 0.33: another verb of the original's sentence 0.17, a word absent from the original 0.16. Most frequent: `joins` 0.11 (another verb of the original's sentence), `pushes` 0.05 (another verb of the original's sentence), `drags` 0.03 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.16 ± 2.38 in the original, +25.73 ± 4.78 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.07 ± 0.03 |
| Layer 1 | 0.19 ± 0.08 | 0.00 ± 0.00 | 0.25 ± 0.09 |
| Layer 0 | 0.24 ± 0.08 | 0.00 ± 0.00 | 0.18 ± 0.09 |
| Embedding | 0.36 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_bare_verb_into_adj_offset0](C3-trained_bare_verb_into_adj_offset0.png)

#### C3-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar who waits` -> `tiger kicks which dog lifts who iguana waits who jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who lifts dog which zany tiger touches watches jaguar who waits` -> `zany tiger touches which dog lifts who iguana waits who jaguar watches`.
- M2 is read at position 13 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.68 ± 2.01 in the original, -15.60 ± 2.00 in the counterfactual. Unpatched raw difference in the original's favour: +15.68 ± 2.01. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.55 ± 0.14, Layer 1 0.52 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): position 6 (swapped word): Layer 2 0.25 ± 0.11; position 8 (shared verb): Layer 0 0.24 ± 0.12, Layer 1 0.30 ± 0.12.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.87 ± 0.04 in the original, +8.54 ± 0.10 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 3 1.00 ± 0.00.
- M1 partial: position 8 (shared verb): Layer 0 0.46 ± 0.12, Layer 1 0.42 ± 0.11, Layer 2 0.43 ± 0.11.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: +22.20 ± 3.85 in the original, -22.07 ± 4.10 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.25 ± 0.11 | 0.00 ± 0.00 | 0.16 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.43 ± 0.11 | 0.49 ± 0.03 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.52 ± 0.13 | 0.00 ± 0.00 | 0.30 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.42 ± 0.11 | 0.96 ± 0.03 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.06 |
| Layer 0 | 0.55 ± 0.14 | 0.00 ± 0.00 | 0.24 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.46 ± 0.12 | 1.00 ± 0.00 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.03 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 13 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.68 ± 2.01 | +15.68 ± 2.01 | +15.68 ± 2.01 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +7.82 ± 3.91 | +15.68 ± 2.01 | +10.87 ± 3.16 | 0.91 / 0.00 / 0.09 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.39 ± 4.31 | +15.68 ± 2.01 | +6.43 ± 4.42 | 0.00 / 0.02 / 0.98 | 1.00 / 0.00 / 0.00 | 0.94 / 0.06 / 0.00 |
| Layer 0 | -1.50 ± 4.44 | +15.68 ± 2.01 | +8.18 ± 4.25 | 0.02 / 0.09 / 0.89 | 1.00 / 0.00 / 0.00 | 0.97 / 0.03 / 0.00 |
| Embedding | -15.73 ± 2.00 | +15.68 ± 2.01 | +15.68 ± 2.01 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 6 (swapped word), 0.09: a word absent from the original 0.09. Most frequent: `drags` 0.03, `touches` 0.03, `grabs` 0.02.
- Layer 1 at 6 (swapped word), 0.98: a word absent from the original 0.95, the noun 0.03. Most frequent: `nicely` 0.23 (a word absent from the original), `warmly` 0.09 (a word absent from the original), `upsets` 0.08 (a word absent from the original).
- Layer 0 at 6 (swapped word), 0.89: a word absent from the original 0.80, the noun 0.08, another verb of the original's sentence 0.02. Most frequent: `nicely` 0.14 (a word absent from the original), `warmly` 0.09 (a word absent from the original), `escorts` 0.08 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.73 ± 4.78 in the original, -20.16 ± 2.38 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_bare_adj_into_verb_offset0](C3-trained_bare_adj_into_verb_offset0.png)

#### C3-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who lifts the dog which zany tiger touches watches the jaguar who waits` -> `this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar who waits` -> `this the tiger kicks which dog lifts who iguana the waits who jaguar touches`.
- M2 is read at position 20 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 18). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.71 ± 1.95 in the original, +15.47 ± 2.01 in the counterfactual. Unpatched raw difference in the original's favour: +15.71 ± 1.95. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.85 ± 0.07, Layer 1 0.70 ± 0.11.
- M2 partial (mean at least 0.2, below 0.5): position 8 (swapped word): Layer 2 0.32 ± 0.09; position 10 (shared verb): Layer 1 0.23 ± 0.11.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.58 ± 0.06 in the original, -8.88 ± 0.06 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 18 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: -23.07 ± 4.06 in the original, +21.68 ± 3.95 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.32 ± 0.09 | 0.00 ± 0.00 | 0.07 ± 0.05 | 0.00 ± 0.00 | 0.05 ± 0.03 | 1.00 ± 0.00 | 0.35 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.70 ± 0.11 | 0.00 ± 0.00 | 0.23 ± 0.11 | 0.00 ± 0.00 | 0.05 ± 0.03 | 1.00 ± 0.00 | 1.03 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.85 ± 0.07 | 0.00 ± 0.00 | 0.17 ± 0.10 | 0.00 ± 0.00 | 0.04 ± 0.02 | 1.00 ± 0.00 | 1.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 20 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.71 ± 1.95 | +15.71 ± 1.95 | +15.71 ± 1.95 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +5.85 ± 2.92 | +15.71 ± 1.95 | +13.67 ± 2.23 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -6.18 ± 4.05 | +15.71 ± 1.95 | +8.52 ± 3.53 | 0.06 / 0.94 / 0.00 | 1.00 / 0.00 / 0.00 | 0.83 / 0.00 / 0.17 |
| Layer 0 | -10.79 ± 3.13 | +15.70 ± 1.95 | +10.23 ± 3.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.83 / 0.00 / 0.17 |
| Embedding | -15.37 ± 1.99 | +15.71 ± 1.95 | +15.71 ± 1.95 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 10 (shared verb), 0.17: another verb of the original's sentence 0.12, a word absent from the original 0.05. Most frequent: `yanks` 0.05 (another verb of the original's sentence), `joins` 0.03 (another verb of the original's sentence), `lifts` 0.03 (a word absent from the original).
- Layer 0 at 10 (shared verb), 0.17: another verb of the original's sentence 0.16, a word absent from the original 0.02. Most frequent: `joins` 0.03 (another verb of the original's sentence), `warns` 0.03 (another verb of the original's sentence), `yanks` 0.03 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 20 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.98 ± 2.35 in the original, +25.75 ± 4.78 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.03 ± 0.02 |
| Layer 1 | 0.17 ± 0.07 | 0.00 ± 0.00 | 0.12 ± 0.07 |
| Layer 0 | 0.25 ± 0.07 | 0.00 ± 0.00 | 0.08 ± 0.06 |
| Embedding | 0.35 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_det_verb_into_adj_offset0](C3-trained_det_verb_into_adj_offset0.png)

#### C3-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar who waits` -> `this the tiger kicks which dog lifts who iguana the waits who jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who lifts the dog which zany tiger touches watches the jaguar who waits` -> `this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`.
- M2 is read at position 18 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 20). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.47 ± 2.01 in the original, -15.71 ± 1.95 in the counterfactual. Unpatched raw difference in the original's favour: +15.47 ± 2.01. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.75 ± 0.12, Layer 1 0.61 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): position 8 (swapped word): Layer 2 0.33 ± 0.12; position 10 (shared verb): Layer 0 0.21 ± 0.10, Layer 1 0.32 ± 0.12.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.88 ± 0.06 in the original, +8.58 ± 0.06 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 3 1.00 ± 0.00.
- M1 partial: position 10 (shared verb): Layer 0 0.41 ± 0.12, Layer 1 0.39 ± 0.11, Layer 2 0.39 ± 0.11.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(noun) - logit(adjective)`: +21.68 ± 3.95 in the original, -23.07 ± 4.06 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.33 ± 0.12 | 0.00 ± 0.00 | 0.18 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.39 ± 0.11 | 0.39 ± 0.03 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.61 ± 0.13 | 0.00 ± 0.00 | 0.32 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.39 ± 0.11 | 0.99 ± 0.01 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.09 |
| Layer 0 | 0.75 ± 0.12 | 0.00 ± 0.00 | 0.21 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.41 ± 0.12 | 1.00 ± 0.00 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.02 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 18 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.47 ± 2.01 | +15.47 ± 2.01 | +15.47 ± 2.01 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +5.13 ± 4.08 | +15.47 ± 2.01 | +9.84 ± 3.12 | 0.84 / 0.09 / 0.06 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -3.40 ± 4.18 | +15.47 ± 2.01 | +5.59 ± 4.15 | 0.02 / 0.34 / 0.64 | 1.00 / 0.00 / 0.00 | 0.91 / 0.09 / 0.00 |
| Layer 0 | -7.66 ± 3.73 | +15.47 ± 2.01 | +9.13 ± 3.66 | 0.00 / 0.73 / 0.27 | 1.00 / 0.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| Embedding | -15.77 ± 1.98 | +15.47 ± 2.01 | +15.47 ± 2.01 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 8 (swapped word), 0.06: a word absent from the original 0.06. Most frequent: `touches` 0.03, `drags` 0.02, `sees` 0.02.
- Layer 1 at 8 (swapped word), 0.64: a word absent from the original 0.56, another verb of the original's sentence 0.05, the noun 0.03. Most frequent: `escorts` 0.06 (a word absent from the original), `nudges` 0.06 (a word absent from the original), `touches` 0.06 (a word absent from the original).
- Layer 0 at 8 (swapped word), 0.27: a word absent from the original 0.25, another verb of the original's sentence 0.02. Most frequent: `drags` 0.03 (a word absent from the original), `lifts` 0.03 (a word absent from the original), `nudges` 0.03 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 20). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.75 ± 4.78 in the original, -20.98 ± 2.35 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_det_adj_into_verb_offset0](C3-trained_det_adj_into_verb_offset0.png)

## Other offsets against offset 0

Largest absolute difference, over all cells, between the mean at the offset and the mean at offset 0, with the cell where it is.

| Grid | Kept at offset 0 | Kept at offset 50 | Kept at offset 99 | M2, offset 50 | M2, offset 99 | M1, offset 50 | M1, offset 99 |
|---|---|---|---|---|---|---|---|
| C1, bare, verb_into_adj | 5/64 | 50/64 | 56/64 | – | – | – | – |
| C1, bare, adj_into_verb | 5/64 | 50/64 | 56/64 | – | – | – | – |
| C1, det, verb_into_adj | 9/64 | 55/64 | 45/64 | – | – | – | – |
| C1, det, adj_into_verb | 9/64 | 55/64 | 45/64 | – | – | – | – |
| C2, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.083 (Layer 2, position 3) | 0.142 (Layer 2, position 3) | 0.077 (Layer 2, position 4) | 0.614 (Layer 1, position 7) |
| C2, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.062 (Layer 2, position 7) | 0.091 (Layer 2, position 7) | 0.048 (Layer 2, position 7) | 0.077 (Layer 2, position 7) |
| C2, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.118 (Layer 2, position 4) | 0.032 (Layer 0, position 8) | 0.486 (Layer 1, position 8) | 0.279 (Layer 0, position 8) |
| C2, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.099 (Layer 2, position 8) | 0.110 (Layer 1, position 4) | 0.031 (Layer 2, position 8) | 0.024 (Layer 2, position 8) |
| C3, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.067 (Layer 1, position 6) | 0.121 (Layer 1, position 8) | 0.008 (Layer 0, position 7) | 0.037 (Layer 1, position 7) |
| C3, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.090 (Layer 0, position 6) | 0.207 (Layer 0, position 6) | 0.014 (Layer 1, position 8) | 0.016 (Layer 0, position 8) |
| C3, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.110 (Layer 1, position 10) | 0.158 (Layer 1, position 10) | 0.018 (Layer 0, position 9) | 0.018 (Layer 1, position 9) |
| C3, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.127 (Layer 1, position 8) | 0.145 (Layer 1, position 8) | 0.194 (Layer 1, position 10) | 0.124 (Layer 2, position 10) |
| C4, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.170 (Layer 1, position 5) | 0.221 (Layer 1, position 5) | – | – |
| C4, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.130 (Layer 1, position 7) | 0.248 (Layer 1, position 7) | – | – |
| C4, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.210 (Layer 1, position 7) | 0.203 (Layer 1, position 9) | – | – |
| C4, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.250 (Layer 1, position 9) | 0.130 (Layer 1, position 7) | – | – |
| C5, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.052 (Layer 1, position 7) | 0.168 (Layer 1, position 9) | – | – |
| C5, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.105 (Layer 1, position 7) | 0.257 (Layer 1, position 7) | – | – |
| C5, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.141 (Layer 1, position 10) | 0.194 (Layer 1, position 10) | – | – |
| C5, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.083 (Layer 1, position 12) | 0.173 (Layer 2, position 10) | – | – |
| C1-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.105 (Layer 0, position 3) | 0.100 (Layer 1, position 3) | 0.009 (Layer 2, position 4) | 0.007 (Layer 0, position 4) |
| C1-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.102 (Embedding, position 3) | 0.121 (Layer 0, position 5) | 0.232 (Layer 2, position 5) | 0.138 (Layer 2, position 5) |
| C1-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.079 (Layer 0, position 4) | 0.111 (Layer 2, position 4) | 0.002 (Layer 0, position 4) | 0.003 (Layer 2, position 5) |
| C1-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.106 (Layer 0, position 6) | 0.230 (Layer 0, position 6) | 0.048 (Layer 0, position 6) | 0.097 (Layer 2, position 6) |
| C2-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.087 (Layer 2, position 3) | 0.145 (Layer 2, position 3) | 0.077 (Layer 2, position 4) | 0.614 (Layer 1, position 7) |
| C2-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.065 (Layer 2, position 7) | 0.108 (Layer 2, position 7) | 0.048 (Layer 2, position 7) | 0.077 (Layer 2, position 7) |
| C2-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.130 (Layer 1, position 4) | 0.055 (Layer 0, position 8) | 0.486 (Layer 1, position 8) | 0.279 (Layer 0, position 8) |
| C2-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.108 (Layer 2, position 8) | 0.016 (Layer 2, position 4) | 0.031 (Layer 2, position 8) | 0.024 (Layer 2, position 8) |
| C3-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.111 (Layer 0, position 8) | 0.208 (Layer 0, position 8) | 0.008 (Layer 0, position 7) | 0.037 (Layer 1, position 7) |
| C3-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.066 (Layer 1, position 8) | 0.052 (Layer 0, position 6) | 0.014 (Layer 1, position 8) | 0.016 (Layer 0, position 8) |
| C3-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.133 (Layer 1, position 10) | 0.068 (Layer 1, position 10) | 0.018 (Layer 0, position 9) | 0.018 (Layer 1, position 9) |
| C3-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.076 (Layer 0, position 8) | 0.068 (Layer 0, position 8) | 0.194 (Layer 1, position 10) | 0.124 (Layer 2, position 10) |

## Construction checks

Before the swapped word the two runs are identical, so every cell there must be 0, for M2, M0, M1 and the relativizer measurement. After the last layer the logits at the shared verb are the counterfactual's, so M1 there must be 1. Both are taken over the kept pairs one by one, not over their mean.

92 of 96 grids are reported; all of them pass both checks (tolerance 0.001).

| Grid | Largest absolute M2 before the swapped word | Largest absolute M0 before the swapped word | Largest absolute M1 before the swapped word | Largest absolute relativizer measurement before the swapped word | M1 at the shared verb after Layer 3, smallest to largest | Passes |
|---|---|---|---|---|---|---|
| C1, bare, verb_into_adj, offset 0 | – | – | – | – | – | not reported |
| C1, bare, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, bare, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, bare, adj_into_verb, offset 0 | – | – | – | – | – | not reported |
| C1, bare, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, bare, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, det, verb_into_adj, offset 0 | – | – | – | – | – | not reported |
| C1, det, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, det, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, det, adj_into_verb, offset 0 | – | – | – | – | – | not reported |
| C1, det, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, det, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, bare, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, bare, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, bare, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, bare, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, bare, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, bare, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, det, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, det, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, det, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, det, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, det, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C2, det, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, bare, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, bare, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, bare, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, bare, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, bare, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, bare, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, det, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, det, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, det, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, det, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, det, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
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
