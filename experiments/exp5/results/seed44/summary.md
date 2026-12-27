# Experiment 5, seed 44: residual-stream grids

Written by `run_closure_grids.py` from `grids.json` (96 grids, step 75,000). The residual stream of the counterfactual run is written into the original run at one head-initial position (1 to the shared verb) and one of five sites. A cell is the mean ± population standard deviation, over the kept pairs, of the normalized measurement: 0 = the original's value, 1 = the counterfactual's. A pair is kept when the model translates both of its sentences at the offset of the run; a grid with fewer than 16 kept pairs is not reported.

- **M2**, the primary measurement: the normalized `LD = logit(swapped verb) - logit(shared verb)`, read where the relative clause's noun has just been written and its verb comes next. That is the position that predicts the shared verb in the adjective sentence and the one that predicts the swapped verb in the verb sentence, so the two sentences are aligned by the noun. The patched run and the original are read at the original's position, the counterfactual at its own. A cell carries at a mean of at least 0.5 and is partial from 0.2. In `verb_into_adj` the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused; `adj_into_verb`, where both verbs are in the original, is the cleaner direction for the shared verb's column. The swapped word's own column mixes the clause decision with the identity of the swapped word.
- **The raw difference** is `logit(the original's gold word) - logit(the counterfactual's gold word)` at the M2 position, positive when unpatched. The gold word is the shared verb in the adjective sentence and the swapped verb in the verb sentence.
- **The top prediction** at the M2 position is given as the fractions of the kept pairs for which it is the original's gold word, the counterfactual's gold word (the flip rate) and another word. Where another word is the top prediction of at least 5% of the kept pairs, the page says what those words are in their pairs (a relativizer of the original's sentence, the noun, the adjective, another verb of the original's sentence, a word absent from the original, another word of the original) and names the 3 most frequent. The shares per kind of word count each pair with what the word is in that pair; a named word has the kind it is in most of the pairs that predict it.
- **M1**: the normalized `log P(verb) - log P(Det, Adj, N)` of the next word at the shared verb, with the same cut-offs.
- **M0**, a control that the patch works: the normalized `LD = logit(noun) - logit(adjective)` where the first head-final word on which the two translations differ is predicted. It is expected near 1 at the swapped word at the Embedding and after Layer 0, and near 0 at the shared verb at every site; at the swapped word it falls in the upper layers and is 0 after Layer 3 by construction. It has no part in the reading of the shared verb.
- **The relativizer measurement**, the first design's M2, for the record only and without verdicts: the normalized `LD = logit(relativizer) - logit(shared verb)` where head-final word `j` is predicted in both sentences. At that position the two sentences have already been given different head-final words, so no head-initial patch can bring it near 1.

## Grids at offset 0

32 of 32 grids are reported.

### C1: the shared verb closes relative clause 1 / matrix clause

Adjective sentence F005 `N [N V _] V` with an adjective, verb sentence F007 `N [_ V N] V N`.

#### C1, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog touches waits` -> `zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog touches tiger` -> `dog kicks who iguana tiger touches`.
- M2 is read at position 9 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 8). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.83 ± 3.30 in the original, +16.94 ± 3.23 in the counterfactual. Unpatched raw difference in the original's favour: +16.83 ± 3.30. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +9.56 ± 0.05 in the original, -8.56 ± 0.02 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.67 ± 0.05; position 5 (shared verb): Layer 1 1.01 ± 0.00, Layer 2 1.01 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: position 5 (shared verb): Layer 0 0.30 ± 0.17.
- M0, the control, is read at position 7 of the original (the counterfactual's own value at its position 7). Unpatched `LD = logit(noun) - logit(adjective)`: -23.64 ± 4.15 in the original, +23.22 ± 4.18 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.08 ± 0.12 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 0.98 ± 0.03 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.07 ± 0.11 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 1.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.03 ± 0.07 | 0.00 ± 0.01 | 0.00 ± 0.02 | 0.67 ± 0.05 | 0.01 ± 0.00 | 0.30 ± 0.17 | 1.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.97 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 9 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.83 ± 3.30 | +16.83 ± 3.30 | +16.83 ± 3.30 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +14.01 ± 5.38 | +16.83 ± 3.30 | +16.48 ± 3.19 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +14.30 ± 5.18 | +16.87 ± 3.30 | +16.37 ± 3.15 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | +15.67 ± 3.82 | +16.87 ± 3.33 | +16.80 ± 3.23 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.80 ± 3.24 | +16.83 ± 3.30 | +16.83 ± 3.30 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones: none.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 9 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.60 ± 2.33 in the original, +23.55 ± 4.27 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| Layer 1 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| Layer 0 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| Embedding | 0.37 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_bare_verb_into_adj_offset0](C1_bare_verb_into_adj_offset0.png)

#### C1, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog touches tiger` -> `dog kicks who iguana tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog touches waits` -> `zany dog touches who iguana waits`.
- M2 is read at position 8 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 9). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.94 ± 3.23 in the original, -16.83 ± 3.30 in the counterfactual. Unpatched raw difference in the original's favour: +16.94 ± 3.23. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.01, Layer 0 1.00 ± 0.02, Layer 1 0.99 ± 0.02, Layer 2 1.00 ± 0.02; position 5 (shared verb): Layer 0 0.97 ± 0.08, Layer 1 0.98 ± 0.04, Layer 2 0.85 ± 0.17.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.56 ± 0.02 in the original, +9.56 ± 0.05 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: position 5 (shared verb): Layer 1 0.48 ± 0.08.
- M0, the control, is read at position 7 of the original (the counterfactual's own value at its position 7). Unpatched `LD = logit(noun) - logit(adjective)`: +23.22 ± 4.18 in the original, -23.64 ± 4.15 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 1.00 ± 0.02 | 0.00 ± 0.00 | 0.85 ± 0.17 | -0.01 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.93 ± 0.08 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.95 |
| Layer 1 | 0.99 ± 0.02 | 0.00 ± 0.00 | 0.98 ± 0.04 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.48 ± 0.08 | 0.99 ± 0.00 | -0.03 ± 0.02 | 0.00 ± 0.00 | 1.00 |
| Layer 0 | 1.00 ± 0.02 | 0.00 ± 0.01 | 0.97 ± 0.08 | 0.11 ± 0.22 | 0.00 ± 0.00 | 0.20 ± 0.04 | 1.00 ± 0.01 | -0.03 ± 0.02 | 0.00 ± 0.01 | 0.98 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 8 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.94 ± 3.23 | +16.94 ± 3.23 | +16.94 ± 3.23 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -16.72 ± 3.28 | +16.94 ± 3.23 | -11.60 ± 6.75 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.05 / 0.95 / 0.00 |
| Layer 1 | -16.32 ± 3.15 | +16.86 ± 3.19 | -16.03 ± 3.41 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 0 | -16.78 ± 3.23 | +16.79 ± 3.17 | -15.67 ± 4.21 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.02 / 0.98 / 0.00 |
| Embedding | -16.77 ± 3.31 | +16.94 ± 3.23 | +16.94 ± 3.23 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones: none.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 9 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +23.55 ± 4.27 in the original, -19.60 ± 2.33 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | -0.02 ± 0.01 | 0.02 ± 0.01 | 0.01 ± 0.00 |
| Layer 0 | -0.04 ± 0.02 | 0.05 ± 0.01 | 0.03 ± 0.01 |
| Embedding | -0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_bare_adj_into_verb_offset0](C1_bare_adj_into_verb_offset0.png)

#### C1, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog touches waits` -> `this zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog touches this tiger` -> `this dog kicks who iguana this tiger touches`.
- M2 is read at position 11 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 11). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.83 ± 3.12 in the original, +16.97 ± 3.25 in the counterfactual. Unpatched raw difference in the original's favour: +16.83 ± 3.12. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +9.46 ± 0.06 in the original, -8.52 ± 0.02 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.77 ± 0.06; position 6 (shared verb): Layer 0 0.84 ± 0.26, Layer 1 1.01 ± 0.00, Layer 2 1.01 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 9 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: -25.27 ± 4.01 in the original, +24.55 ± 4.48 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.03 ± 0.07 | 0.00 ± 0.00 | 0.05 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 0.97 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.04 ± 0.08 | 0.00 ± 0.00 | 0.06 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.13 ± 0.22 | 0.00 ± 0.01 | 0.03 ± 0.02 | 0.77 ± 0.06 | 0.01 ± 0.00 | 0.84 ± 0.26 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 11 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.83 ± 3.12 | +16.83 ± 3.12 | +16.83 ± 3.12 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.66 ± 3.92 | +16.83 ± 3.12 | +15.20 ± 2.84 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +15.56 ± 4.17 | +16.93 ± 3.14 | +14.89 ± 2.78 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | +12.46 ± 8.17 | +16.93 ± 3.16 | +15.83 ± 2.94 | 0.91 / 0.09 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.82 ± 3.25 | +16.83 ± 3.12 | +16.83 ± 3.12 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones: none.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.20 ± 2.40 in the original, +24.99 ± 4.74 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.03 ± 0.02 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.04 ± 0.03 |
| Layer 0 | 0.01 ± 0.07 | 0.01 ± 0.00 | 0.00 ± 0.02 |
| Embedding | 0.36 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_det_verb_into_adj_offset0](C1_det_verb_into_adj_offset0.png)

#### C1, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog touches this tiger` -> `this dog kicks who iguana this tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog touches waits` -> `this zany dog touches who iguana waits`.
- M2 is read at position 11 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 11). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.97 ± 3.25 in the original, -16.83 ± 3.12 in the counterfactual. Unpatched raw difference in the original's favour: +16.97 ± 3.25. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.97 ± 0.02, Layer 1 0.95 ± 0.02, Layer 2 0.85 ± 0.17; position 6 (shared verb): Layer 0 0.80 ± 0.27, Layer 1 0.99 ± 0.04, Layer 2 0.91 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.52 ± 0.02 in the original, +9.46 ± 0.06 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: position 6 (shared verb): Layer 1 0.41 ± 0.03.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(noun) - logit(adjective)`: +24.55 ± 4.48 in the original, -25.27 ± 4.01 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.85 ± 0.17 | 0.00 ± 0.00 | 0.91 ± 0.14 | -0.01 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.99 ± 0.01 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.98 |
| Layer 1 | 0.95 ± 0.02 | 0.00 ± 0.00 | 0.99 ± 0.04 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.41 ± 0.03 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 1.00 |
| Layer 0 | 0.97 ± 0.02 | 0.00 ± 0.00 | 0.80 ± 0.27 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.12 ± 0.04 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.89 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 11 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.97 ± 3.25 | +16.97 ± 3.25 | +16.97 ± 3.25 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -11.58 ± 6.25 | +16.97 ± 3.25 | -13.67 ± 6.03 | 0.00 / 0.77 / 0.23 | 1.00 / 0.00 / 0.00 | 0.02 / 0.98 / 0.00 |
| Layer 1 | -15.00 ± 2.79 | +16.95 ± 3.23 | -16.38 ± 3.23 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 0 | -15.69 ± 2.90 | +16.89 ± 3.22 | -10.13 ± 9.67 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.11 / 0.89 / 0.00 |
| Embedding | -16.80 ± 3.14 | +16.97 ± 3.25 | +16.97 ± 3.25 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 4 (swapped word), 0.23: a word absent from the original 0.20, the noun 0.03. Most frequent: `touches` 0.05 (a word absent from the original), `observes` 0.03 (a word absent from the original), `pushes` 0.03 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +24.99 ± 4.74 in the original, -20.20 ± 2.40 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | -0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.00 |
| Embedding | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_det_adj_into_verb_offset0](C1_det_adj_into_verb_offset0.png)

### C2: the shared verb closes relative clause 1 / matrix clause; after an inner clause

Adjective sentence F030 `N [N [_ V] V _] V` with an adjective, verb sentence F037 `N [_ V N [_ V]] V N`.

#### C2, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog which pauses touches waits` -> `pauses which zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog which pauses touches tiger` -> `pauses which dog kicks who iguana tiger touches`.
- M2 is read at position 13 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -17.06 ± 3.22 in the original, +16.93 ± 3.22 in the counterfactual. Unpatched raw difference in the original's favour: +17.06 ± 3.22. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.01; position 7 (shared verb): Layer 1 0.51 ± 0.11, Layer 2 0.51 ± 0.11.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 0 0.26 ± 0.34.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.56 ± 0.05 in the original, -8.54 ± 0.02 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: position 3 (swapped word): Layer 0 0.22 ± 0.21.
- M0, the control, is read at position 11 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(noun) - logit(adjective)`: -25.00 ± 4.17 in the original, +24.78 ± 4.39 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.04 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.51 ± 0.11 | 0.04 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.95 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 1 | 0.04 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.51 ± 0.11 | 0.04 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.00 | 1.00 ± 0.00 | 0.99 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.26 ± 0.34 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.01 ± 0.02 | 0.22 ± 0.21 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.14 ± 0.05 | 0.99 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 13 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +17.06 ± 3.22 | +17.06 ± 3.22 | +17.06 ± 3.22 | +17.06 ± 3.22 | +17.06 ± 3.22 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.85 ± 5.27 | +17.06 ± 3.22 | +17.06 ± 3.22 | +17.06 ± 3.22 | -0.20 ± 3.87 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.02 / 0.02 / 0.97 |
| Layer 1 | +15.86 ± 5.24 | +17.06 ± 3.22 | +17.03 ± 3.19 | +16.68 ± 3.20 | -0.21 ± 3.78 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.02 / 0.02 / 0.97 |
| Layer 0 | +8.28 ± 11.33 | +17.07 ± 3.23 | +17.01 ± 3.21 | +17.02 ± 3.15 | +16.59 ± 3.23 | 0.80 / 0.20 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.91 ± 3.20 | +17.06 ± 3.22 | +17.06 ± 3.22 | +17.06 ± 3.22 | +17.06 ± 3.22 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 7 (shared verb), 0.97: a word absent from the original 0.91, the noun 0.05, a relativizer of the original's sentence 0.02. Most frequent: `hug` 0.25 (a word absent from the original), `touches` 0.22 (a word absent from the original), `escort` 0.05 (a word absent from the original).
- Layer 1 at 7 (shared verb), 0.97: a word absent from the original 0.81, the noun 0.09, a relativizer of the original's sentence 0.06. Most frequent: `touches` 0.23 (a word absent from the original), `hug` 0.09 (a word absent from the original), `see` 0.09 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 13 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.59 ± 2.28 in the original, +24.97 ± 4.70 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.49 ± 0.08 |
| Layer 1 | 0.00 ± 0.03 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.01 ± 0.01 | 0.48 ± 0.07 |
| Layer 0 | 0.04 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.01 ± 0.01 |
| Embedding | 0.36 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_bare_verb_into_adj_offset0](C2_bare_verb_into_adj_offset0.png)

#### C2, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog which pauses touches tiger` -> `pauses which dog kicks who iguana tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog which pauses touches waits` -> `pauses which zany dog touches who iguana waits`.
- M2 is read at position 12 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 13). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.93 ± 3.22 in the original, -17.06 ± 3.22 in the counterfactual. Unpatched raw difference in the original's favour: +16.93 ± 3.22. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.54 ± 0.23, Layer 1 0.51 ± 0.20; position 7 (shared verb): Layer 2 0.85 ± 0.24.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 2 0.48 ± 0.19.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.54 ± 0.02 in the original, +8.56 ± 0.05 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 0.89 ± 0.16, Layer 1 0.98 ± 0.00, Layer 2 0.96 ± 0.11, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 11 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(noun) - logit(adjective)`: +24.78 ± 4.39 in the original, -25.00 ± 4.17 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.48 ± 0.19 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.85 ± 0.24 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.96 ± 0.11 | 1.00 ± 0.01 | 0.05 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.88 |
| Layer 1 | 0.51 ± 0.20 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.54 ± 0.23 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.89 ± 0.16 | 1.00 ± 0.00 | 0.00 ± 0.02 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +16.93 ± 3.22 | +16.93 ± 3.22 | +16.93 ± 3.22 | +16.93 ± 3.22 | +16.93 ± 3.22 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +0.79 ± 6.73 | +16.93 ± 3.22 | +16.93 ± 3.22 | +16.93 ± 3.22 | -12.33 ± 8.37 | 0.00 / 0.02 / 0.98 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.12 / 0.88 / 0.00 |
| Layer 1 | -0.46 ± 7.20 | +16.93 ± 3.22 | +16.97 ± 3.23 | +16.97 ± 3.24 | +16.92 ± 3.22 | 0.02 / 0.11 / 0.88 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -1.45 ± 7.73 | +16.92 ± 3.22 | +16.89 ± 3.23 | +16.96 ± 3.25 | +16.91 ± 3.22 | 0.00 / 0.14 / 0.86 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -17.00 ± 3.23 | +16.93 ± 3.22 | +16.93 ± 3.22 | +16.93 ± 3.22 | +16.93 ± 3.22 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 3 (swapped word), 0.98: the noun 0.73, a word absent from the original 0.25. Most frequent: `aardvark` 0.08 (the noun), `iguana` 0.08 (the noun), `nudges` 0.08 (a word absent from the original).
- Layer 1 at 3 (swapped word), 0.88: the noun 0.58, a word absent from the original 0.30. Most frequent: `iguana` 0.08 (the noun), `nudges` 0.08 (a word absent from the original), `aardvark` 0.06 (the noun).
- Layer 0 at 3 (swapped word), 0.86: the noun 0.53, a word absent from the original 0.33. Most frequent: `aardvark` 0.08 (the noun), `iguana` 0.08 (the noun), `nudges` 0.08 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 13 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +24.97 ± 4.70 in the original, -20.59 ± 2.28 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_bare_adj_into_verb_offset0](C2_bare_adj_into_verb_offset0.png)

#### C2, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog which pauses touches waits` -> `this pauses which zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog which pauses touches this tiger` -> `this pauses which dog kicks who iguana this tiger touches`.
- M2 is read at position 15 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.83 ± 3.27 in the original, +16.96 ± 3.25 in the counterfactual. Unpatched raw difference in the original's favour: +16.83 ± 3.27. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.70 ± 0.35; position 8 (shared verb): Layer 1 0.51 ± 0.05.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 1 0.25 ± 0.35, Layer 2 0.26 ± 0.35; position 8 (shared verb): Layer 2 0.50 ± 0.09.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.49 ± 0.04 in the original, -8.51 ± 0.03 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 1 1.00 ± 0.00, Layer 2 1.01 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: -25.05 ± 4.09 in the original, +25.06 ± 4.41 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.26 ± 0.35 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.50 ± 0.09 | 0.01 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 0.96 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.25 ± 0.35 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.51 ± 0.05 | 0.01 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.70 ± 0.35 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.01 ± 0.01 | 0.02 ± 0.02 | 0.11 ± 0.20 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.00 | 0.14 ± 0.05 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +16.83 ± 3.27 | +16.83 ± 3.27 | +16.83 ± 3.27 | +16.83 ± 3.27 | +16.83 ± 3.27 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +8.49 ± 11.72 | +16.83 ± 3.27 | +16.83 ± 3.27 | +16.83 ± 3.27 | +0.12 ± 3.00 | 0.78 / 0.22 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.08 / 0.00 / 0.92 |
| Layer 1 | +8.54 ± 11.71 | +16.83 ± 3.27 | +16.78 ± 3.24 | +16.13 ± 3.19 | -0.28 ± 1.90 | 0.78 / 0.22 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.03 / 0.00 / 0.97 |
| Layer 0 | -6.72 ± 12.48 | +16.83 ± 3.27 | +16.74 ± 3.26 | +16.59 ± 3.18 | +16.13 ± 3.36 | 0.30 / 0.70 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.91 ± 3.25 | +16.83 ± 3.27 | +16.83 ± 3.27 | +16.83 ± 3.27 | +16.83 ± 3.27 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 8 (shared verb), 0.92: a word absent from the original 0.64, a relativizer of the original's sentence 0.28. Most frequent: `touches` 0.28 (a word absent from the original), `which` 0.22 (a relativizer of the original's sentence), `escort` 0.09 (a word absent from the original).
- Layer 1 at 8 (shared verb), 0.97: a relativizer of the original's sentence 0.61, a word absent from the original 0.36. Most frequent: `which` 0.41 (a relativizer of the original's sentence), `touches` 0.20 (a word absent from the original), `who` 0.20 (a relativizer of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.87 ± 2.34 in the original, +25.47 ± 4.80 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.05 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.51 ± 0.07 |
| Layer 1 | 0.05 ± 0.11 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.02 ± 0.01 | 0.53 ± 0.04 |
| Layer 0 | 0.20 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| Embedding | 0.36 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_det_verb_into_adj_offset0](C2_det_verb_into_adj_offset0.png)

#### C2, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog which pauses touches this tiger` -> `this pauses which dog kicks who iguana this tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog which pauses touches waits` -> `this pauses which zany dog touches who iguana waits`.
- M2 is read at position 15 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.96 ± 3.25 in the original, -16.83 ± 3.27 in the counterfactual. Unpatched raw difference in the original's favour: +16.96 ± 3.25. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.60 ± 0.25; position 8 (shared verb): Layer 2 0.56 ± 0.37.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 1 0.50 ± 0.19, Layer 2 0.48 ± 0.19.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.51 ± 0.03 in the original, +8.49 ± 0.04 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.90 ± 0.14, Layer 1 0.98 ± 0.00, Layer 2 0.99 ± 0.06, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: +25.06 ± 4.41 in the original, -25.05 ± 4.09 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.48 ± 0.19 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.56 ± 0.37 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.06 | 1.00 ± 0.00 | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.59 |
| Layer 1 | 0.50 ± 0.19 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.00 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.60 ± 0.25 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.04 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.90 ± 0.14 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +16.96 ± 3.25 | +16.96 ± 3.25 | +16.96 ± 3.25 | +16.96 ± 3.25 | +16.96 ± 3.25 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +0.87 ± 6.73 | +16.96 ± 3.25 | +16.96 ± 3.25 | +16.96 ± 3.25 | -1.92 ± 12.64 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.41 / 0.59 / 0.00 |
| Layer 1 | +0.14 ± 6.88 | +16.96 ± 3.25 | +17.00 ± 3.26 | +17.00 ± 3.26 | +16.96 ± 3.25 | 0.00 / 0.03 / 0.97 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -3.11 ± 8.51 | +16.96 ± 3.25 | +16.94 ± 3.26 | +17.01 ± 3.26 | +16.94 ± 3.25 | 0.00 / 0.23 / 0.77 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.68 ± 3.26 | +16.96 ± 3.25 | +16.96 ± 3.25 | +16.96 ± 3.25 | +16.96 ± 3.25 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 4 (swapped word), 1.00: the noun 0.77, a word absent from the original 0.23. Most frequent: `aardvark` 0.08 (the noun), `iguana` 0.08 (the noun), `nudges` 0.08 (a word absent from the original).
- Layer 1 at 4 (swapped word), 0.97: the noun 0.73, a word absent from the original 0.23. Most frequent: `aardvark` 0.08 (the noun), `iguana` 0.08 (the noun), `nudges` 0.08 (a word absent from the original).
- Layer 0 at 4 (swapped word), 0.77: the noun 0.55, a word absent from the original 0.22. Most frequent: `iguana` 0.08 (the noun), `nudges` 0.08 (a word absent from the original), `aardvark` 0.06 (the noun).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.47 ± 4.80 in the original, -20.87 ± 2.34 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_det_adj_into_verb_offset0](C2_det_adj_into_verb_offset0.png)

### C3: the shared verb closes relative clause 2 / matrix clause

Adjective sentence F032 `N [_ V N [N V _]] V` with an adjective, verb sentence F039 `N [_ V N [_ V N]] V N`.

#### C3, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- M2 is read at position 12 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 11). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.82 ± 3.33 in the original, +16.84 ± 3.25 in the counterfactual. Unpatched raw difference in the original's favour: +16.82 ± 3.33. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01, Layer 0 1.00 ± 0.01, Layer 1 0.99 ± 0.01, Layer 2 0.98 ± 0.03; position 8 (shared verb): Layer 1 0.54 ± 0.13, Layer 2 0.54 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): position 8 (shared verb): Layer 0 0.36 ± 0.24.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.42 ± 0.04 in the original, -8.50 ± 0.02 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.93 ± 0.05, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: -23.50 ± 4.62 in the original, +23.22 ± 4.39 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.98 ± 0.03 | 0.00 ± 0.00 | 0.54 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.97 ± 0.02 | 0.12 ± 0.19 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.99 ± 0.01 | 0.00 ± 0.01 | 0.54 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 1.00 ± 0.01 | 0.00 ± 0.01 | 0.36 ± 0.24 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.93 ± 0.05 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.82 ± 3.33 | +16.82 ± 3.33 | +16.82 ± 3.33 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -16.21 ± 3.35 | +16.82 ± 3.33 | -1.28 ± 4.59 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 1 | -16.62 ± 3.22 | +16.87 ± 3.31 | -1.28 ± 4.49 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 0 | -16.76 ± 3.23 | +16.85 ± 3.31 | +4.64 ± 8.02 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.30 / 0.00 / 0.70 |
| Embedding | -16.78 ± 3.27 | +16.82 ± 3.33 | +16.82 ± 3.33 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 8 (shared verb), 1.00: a word absent from the original 1.00. Most frequent: `nudge` 0.52, `escort` 0.48.
- Layer 1 at 8 (shared verb), 1.00: a word absent from the original 1.00. Most frequent: `nudge` 0.52, `escort` 0.48.
- Layer 0 at 8 (shared verb), 0.70: a word absent from the original 0.70. Most frequent: `nudge` 0.41, `escort` 0.28, `mocks` 0.02.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.14 ± 2.66 in the original, +23.78 ± 4.26 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.36 ± 0.09 | 0.00 ± 0.00 | 0.35 ± 0.08 |
| Layer 1 | 0.37 ± 0.09 | 0.00 ± 0.01 | 0.35 ± 0.08 |
| Layer 0 | 0.37 ± 0.09 | 0.00 ± 0.00 | 0.23 ± 0.14 |
| Embedding | 0.38 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_bare_verb_into_adj_offset0](C3_bare_verb_into_adj_offset0.png)

#### C3, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- M2 is read at position 11 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.84 ± 3.25 in the original, -16.82 ± 3.33 in the counterfactual. Unpatched raw difference in the original's favour: +16.84 ± 3.25. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): position 6 (swapped word): Layer 0 0.49 ± 0.14, Layer 1 0.47 ± 0.15, Layer 2 0.46 ± 0.14.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.50 ± 0.02 in the original, +8.42 ± 0.04 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.82 ± 0.23, Layer 1 0.97 ± 0.01, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: +23.22 ± 4.39 in the original, -23.50 ± 4.62 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.46 ± 0.14 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.84 ± 0.22 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.47 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.97 ± 0.01 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.49 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.03 | 0.00 ± 0.00 | 0.82 ± 0.23 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 11 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.84 ± 3.25 | +16.84 ± 3.25 | +16.84 ± 3.25 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +1.41 ± 5.14 | +16.84 ± 3.25 | +16.14 ± 3.45 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +1.13 ± 5.39 | +16.84 ± 3.24 | +16.82 ± 3.25 | 0.02 / 0.00 / 0.98 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | +0.57 ± 4.88 | +16.85 ± 3.25 | +16.85 ± 3.25 | 0.00 / 0.02 / 0.98 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.82 ± 3.37 | +16.84 ± 3.25 | +16.84 ± 3.25 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 6 (swapped word), 1.00: a word absent from the original 1.00. Most frequent: `nudge` 0.52, `escort` 0.48.
- Layer 1 at 6 (swapped word), 0.98: a word absent from the original 0.89, the noun 0.09. Most frequent: `nudge` 0.33 (a word absent from the original), `escort` 0.20 (a word absent from the original), `hug` 0.08 (a word absent from the original).
- Layer 0 at 6 (swapped word), 0.98: a word absent from the original 0.98. Most frequent: `nudge` 0.50, `escort` 0.45, `bite` 0.02.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +23.78 ± 4.26 in the original, -20.14 ± 2.66 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_bare_adj_into_verb_offset0](C3_bare_adj_into_verb_offset0.png)

#### C3, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who lifts the dog which zany tiger touches waits` -> `this the zany tiger touches which dog lifts who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar` -> `this the tiger kicks which dog lifts who iguana the jaguar touches`.
- M2 is read at position 16 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.78 ± 3.12 in the original, +16.89 ± 3.27 in the counterfactual. Unpatched raw difference in the original's favour: +16.78 ± 3.12. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.00, Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.01; position 10 (shared verb): Layer 0 0.52 ± 0.09, Layer 1 0.52 ± 0.09, Layer 2 0.52 ± 0.10.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.37 ± 0.04 in the original, -8.45 ± 0.03 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 0 0.96 ± 0.03, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(noun) - logit(adjective)`: -25.49 ± 4.54 in the original, +24.42 ± 4.68 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.52 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.98 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.52 ± 0.09 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.52 ± 0.09 | 0.03 ± 0.04 | 0.01 ± 0.01 | 0.96 ± 0.03 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.78 ± 3.12 | +16.78 ± 3.12 | +16.78 ± 3.12 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -16.77 ± 3.26 | +16.78 ± 3.12 | -0.78 ± 3.52 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 1 | -16.86 ± 3.27 | +16.80 ± 3.13 | -0.75 ± 3.27 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 0 | -16.90 ± 3.27 | +16.81 ± 3.13 | -0.72 ± 3.29 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Embedding | -16.86 ± 3.27 | +16.78 ± 3.12 | +16.78 ± 3.12 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 10 (shared verb), 1.00: a word absent from the original 1.00. Most frequent: `nudge` 0.52, `escort` 0.48.
- Layer 1 at 10 (shared verb), 1.00: a word absent from the original 1.00. Most frequent: `nudge` 0.52, `escort` 0.48.
- Layer 0 at 10 (shared verb), 1.00: a word absent from the original 1.00. Most frequent: `nudge` 0.52, `escort` 0.48.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -21.19 ± 2.71 in the original, +25.63 ± 4.88 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.37 ± 0.09 | 0.00 ± 0.00 | 0.25 ± 0.07 |
| Layer 1 | 0.37 ± 0.09 | 0.00 ± 0.01 | 0.25 ± 0.07 |
| Layer 0 | 0.37 ± 0.09 | 0.00 ± 0.01 | 0.25 ± 0.07 |
| Embedding | 0.37 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_det_verb_into_adj_offset0](C3_det_verb_into_adj_offset0.png)

#### C3, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar` -> `this the tiger kicks which dog lifts who iguana the jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who lifts the dog which zany tiger touches waits` -> `this the zany tiger touches which dog lifts who iguana waits`.
- M2 is read at position 16 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.89 ± 3.27 in the original, -16.78 ± 3.12 in the counterfactual. Unpatched raw difference in the original's favour: +16.89 ± 3.27. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.00.
- M2 partial (mean at least 0.2, below 0.5): position 8 (swapped word): Layer 0 0.49 ± 0.10, Layer 1 0.48 ± 0.11, Layer 2 0.48 ± 0.11.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.45 ± 0.03 in the original, +8.37 ± 0.04 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 1 0.96 ± 0.01, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: position 10 (shared verb): Layer 0 0.49 ± 0.27.
- M0, the control, is read at position 15 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: +24.42 ± 4.68 in the original, -25.49 ± 4.54 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.48 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.48 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.96 ± 0.01 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.49 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.49 ± 0.27 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.95 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.89 ± 3.27 | +16.89 ± 3.27 | +16.89 ± 3.27 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +0.91 ± 3.79 | +16.89 ± 3.27 | +16.77 ± 3.30 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +0.70 ± 4.00 | +16.90 ± 3.27 | +16.88 ± 3.27 | 0.02 / 0.02 / 0.97 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | +0.60 ± 3.52 | +16.90 ± 3.27 | +16.90 ± 3.27 | 0.00 / 0.02 / 0.98 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.73 ± 3.14 | +16.89 ± 3.27 | +16.89 ± 3.27 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 8 (swapped word), 1.00: a word absent from the original 0.98, another verb of the original's sentence 0.02. Most frequent: `nudge` 0.41 (a word absent from the original), `escort` 0.33 (a word absent from the original), `grab` 0.09 (a word absent from the original).
- Layer 1 at 8 (swapped word), 0.97: a word absent from the original 0.92, the noun 0.03, another verb of the original's sentence 0.02. Most frequent: `nudge` 0.33 (a word absent from the original), `escort` 0.19 (a word absent from the original), `warns` 0.09 (a word absent from the original).
- Layer 0 at 8 (swapped word), 0.98: a word absent from the original 0.97, another verb of the original's sentence 0.02. Most frequent: `nudge` 0.44 (a word absent from the original), `escort` 0.38 (a word absent from the original), `drags` 0.05 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 17 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.63 ± 4.88 in the original, -21.19 ± 2.71 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_det_adj_into_verb_offset0](C3_det_adj_into_verb_offset0.png)

### C4: the shared verb closes relative clause 2 / relative clause 1; on the subject

Adjective sentence F034 `N [N [N V _] V _] V` with an adjective, verb sentence F033 `N [N [_ V N] V _] V`.

#### C4, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who dog which zany tiger touches admires waits` -> `zany tiger touches which dog admires who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who dog which kicks tiger touches waits` -> `tiger kicks which dog touches who iguana waits`.
- M2 is read at position 12 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 10). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.92 ± 3.22 in the original, +17.04 ± 3.38 in the counterfactual. Unpatched raw difference in the original's favour: +16.92 ± 3.22. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 5 (swapped word): Embedding 1.00 ± 0.01, Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 0.99 ± 0.01; position 7 (shared verb): Layer 2 0.51 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 7 (shared verb): Layer 1 0.20 ± 0.23.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(noun) - logit(adjective)`: -23.31 ± 4.70 in the original, +22.97 ± 4.54 in the counterfactual.

| Site | M2 at 5 (swapped word) | M2 at 6 | M2 at 7 (shared verb) | M0 at 5 (swapped word) | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.51 ± 0.12 | 1.02 ± 0.02 | 0.89 ± 0.12 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.20 ± 0.23 | 1.04 ± 0.02 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 1.04 ± 0.02 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 5 (swapped word) | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 5 (swapped word) | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.92 ± 3.22 | +16.92 ± 3.22 | +16.92 ± 3.22 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -16.87 ± 3.34 | +16.92 ± 3.22 | -0.45 ± 4.43 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 1 | -16.89 ± 3.37 | +16.96 ± 3.23 | +9.85 ± 8.03 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.64 / 0.00 / 0.36 |
| Layer 0 | -16.93 ± 3.38 | +16.96 ± 3.24 | +16.74 ± 3.26 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.93 ± 3.40 | +16.92 ± 3.22 | +16.92 ± 3.22 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 7 (shared verb), 1.00: a word absent from the original 0.98, another verb of the original's sentence 0.02. Most frequent: `nudge` 0.50 (a word absent from the original), `escort` 0.47 (a word absent from the original), `hug` 0.02 (a word absent from the original).
- Layer 1 at 7 (shared verb), 0.36: a word absent from the original 0.34, another verb of the original's sentence 0.02. Most frequent: `nudge` 0.17 (a word absent from the original), `escort` 0.14 (a word absent from the original), `follow` 0.02 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.03 ± 2.53 in the original, +26.28 ± 4.51 in the counterfactual.

| Site | Relativizer measurement at 5 (swapped word) | at 6 | at 7 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.36 ± 0.09 | 0.00 ± 0.00 | 0.28 ± 0.08 |
| Layer 1 | 0.36 ± 0.09 | 0.00 ± 0.00 | 0.09 ± 0.15 |
| Layer 0 | 0.36 ± 0.09 | 0.01 ± 0.01 | -0.03 ± 0.01 |
| Embedding | 0.36 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_bare_verb_into_adj_offset0](C4_bare_verb_into_adj_offset0.png)

#### C4, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who dog which kicks tiger touches waits` -> `tiger kicks which dog touches who iguana waits`.
- Pair 0, counterfactual (adjective sentence): `iguana who dog which zany tiger touches admires waits` -> `zany tiger touches which dog admires who iguana waits`.
- M2 is read at position 10 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +17.04 ± 3.38 in the original, -16.92 ± 3.22 in the counterfactual. Unpatched raw difference in the original's favour: +17.04 ± 3.38. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 5 (swapped word): Embedding 1.00 ± 0.01, Layer 0 1.00 ± 0.01, Layer 1 0.99 ± 0.04.
- M2 partial (mean at least 0.2, below 0.5): position 5 (swapped word): Layer 2 0.50 ± 0.13.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 9 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: +22.97 ± 4.54 in the original, -23.31 ± 4.70 in the counterfactual.

| Site | M2 at 5 (swapped word) | M2 at 6 | M2 at 7 (shared verb) | M0 at 5 (swapped word) | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.50 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.10 ± 0.12 | -0.03 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.99 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | -0.04 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | -0.04 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.97 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 10 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 5 (swapped word) | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 5 (swapped word) | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +17.04 ± 3.38 | +17.04 ± 3.38 | +17.04 ± 3.38 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +0.24 ± 4.57 | +17.04 ± 3.38 | +16.90 ± 3.35 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -16.50 ± 3.34 | +17.06 ± 3.38 | +17.03 ± 3.37 | 0.00 / 0.98 / 0.02 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -16.95 ± 3.30 | +17.05 ± 3.38 | +17.02 ± 3.37 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.93 ± 3.25 | +17.04 ± 3.38 | +17.04 ± 3.38 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 5 (swapped word), 1.00: a word absent from the original 0.94, the noun 0.06. Most frequent: `nudge` 0.38 (a word absent from the original), `escort` 0.33 (a word absent from the original), `follow` 0.05 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +26.28 ± 4.51 in the original, -20.03 ± 2.53 in the counterfactual.

| Site | Relativizer measurement at 5 (swapped word) | at 6 | at 7 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.04 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_bare_adj_into_verb_offset0](C4_bare_adj_into_verb_offset0.png)

#### C4, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who the dog which zany tiger touches admires waits` -> `this the zany tiger touches which dog admires who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who the dog which kicks tiger touches waits` -> `this the tiger kicks which dog touches who iguana waits`.
- M2 is read at position 16 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.84 ± 3.11 in the original, +16.75 ± 3.26 in the counterfactual. Unpatched raw difference in the original's favour: +16.84 ± 3.11. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.01, Layer 0 1.00 ± 0.00, Layer 1 0.97 ± 0.04, Layer 2 0.96 ± 0.06; position 9 (shared verb): Layer 2 0.52 ± 0.09.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: -24.86 ± 4.53 in the original, +24.89 ± 4.58 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.96 ± 0.06 | 0.00 ± 0.00 | 0.52 ± 0.09 | 1.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.97 ± 0.04 | 0.00 ± 0.01 | 0.11 ± 0.18 | 1.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.01 ± 0.01 | 1.03 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.84 ± 3.11 | +16.84 ± 3.11 | +16.84 ± 3.11 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -15.46 ± 3.94 | +16.84 ± 3.11 | -0.60 ± 2.99 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 1 | -15.76 ± 3.65 | +16.88 ± 3.14 | +13.05 ± 6.29 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.84 / 0.00 / 0.16 |
| Layer 0 | -16.73 ± 3.27 | +16.89 ± 3.15 | +16.51 ± 3.22 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.67 ± 3.29 | +16.84 ± 3.11 | +16.84 ± 3.11 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 9 (shared verb), 1.00: a word absent from the original 0.98, another verb of the original's sentence 0.02. Most frequent: `fear` 0.72 (a word absent from the original), `say` 0.20 (a word absent from the original), `writes` 0.05 (a word absent from the original).
- Layer 1 at 9 (shared verb), 0.16: another verb of the original's sentence 0.08, a word absent from the original 0.08. Most frequent: `writes` 0.05 (a word absent from the original), `escorts` 0.02 (another verb of the original's sentence), `ignores` 0.02 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -21.08 ± 2.59 in the original, +26.56 ± 4.83 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.32 ± 0.10 | 0.00 ± 0.00 | 0.17 ± 0.07 |
| Layer 1 | 0.33 ± 0.10 | 0.00 ± 0.01 | -0.01 ± 0.09 |
| Layer 0 | 0.35 ± 0.09 | 0.01 ± 0.01 | -0.03 ± 0.01 |
| Embedding | 0.35 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_det_verb_into_adj_offset0](C4_det_verb_into_adj_offset0.png)

#### C4, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who the dog which kicks tiger touches waits` -> `this the tiger kicks which dog touches who iguana waits`.
- Pair 0, counterfactual (adjective sentence): `this iguana who the dog which zany tiger touches admires waits` -> `this the zany tiger touches which dog admires who iguana waits`.
- M2 is read at position 14 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.75 ± 3.26 in the original, -16.84 ± 3.11 in the counterfactual. Unpatched raw difference in the original's favour: +16.75 ± 3.26. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.99 ± 0.01, Layer 1 0.99 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): position 7 (swapped word): Layer 2 0.50 ± 0.18.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: +24.89 ± 4.58 in the original, -24.86 ± 4.53 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.50 ± 0.18 | 0.00 ± 0.00 | 0.04 ± 0.06 | 1.00 ± 0.00 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.04 | 1.01 ± 0.00 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | -0.03 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.75 ± 3.26 | +16.75 ± 3.26 | +16.75 ± 3.26 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +0.20 ± 6.12 | +16.75 ± 3.26 | +15.42 ± 3.93 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -16.50 ± 3.21 | +16.77 ± 3.26 | +16.05 ± 3.53 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -16.66 ± 3.23 | +16.76 ± 3.26 | +16.75 ± 3.25 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.86 ± 3.12 | +16.75 ± 3.26 | +16.75 ± 3.26 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 7 (swapped word), 1.00: the noun 0.75, a word absent from the original 0.25. Most frequent: `iguana` 0.09 (the noun), `elephant` 0.06 (the noun), `wombat` 0.06 (the noun).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +26.56 ± 4.83 in the original, -21.08 ± 2.59 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_det_adj_into_verb_offset0](C4_det_adj_into_verb_offset0.png)

### C5: the shared verb closes relative clause 2 / relative clause 1; on the object

Adjective sentence F050 `N V N [N [N V _] V _]` with an adjective, verb sentence F049 `N V N [N [_ V N] V _]`.

#### C5, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana lifts dog who tiger which zany jaguar touches admires` -> `iguana zany jaguar touches which tiger admires who dog lifts`.
- Pair 0, counterfactual (verb sentence): `iguana lifts dog who tiger which kicks jaguar touches` -> `iguana jaguar kicks which tiger touches who dog lifts`.
- M2 is read at position 14 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.35 ± 3.14 in the original, +16.51 ± 3.18 in the counterfactual. Unpatched raw difference in the original's favour: +16.35 ± 3.14. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.01, Layer 0 1.00 ± 0.01, Layer 1 0.89 ± 0.17, Layer 2 0.82 ± 0.23; position 9 (shared verb): Layer 2 0.50 ± 0.06.
- M2 partial (mean at least 0.2, below 0.5): position 9 (shared verb): Layer 1 0.42 ± 0.16.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(noun) - logit(adjective)`: -24.58 ± 4.90 in the original, +25.25 ± 4.67 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.82 ± 0.23 | 0.00 ± 0.00 | 0.50 ± 0.06 | 0.96 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.89 ± 0.17 | 0.00 ± 0.01 | 0.42 ± 0.16 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 1.00 ± 0.01 | 0.00 ± 0.01 | 0.02 ± 0.08 | 0.98 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.35 ± 3.14 | +16.35 ± 3.14 | +16.35 ± 3.14 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -10.76 ± 8.22 | +16.35 ± 3.14 | -0.15 ± 2.22 | 0.12 / 0.88 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 1 | -13.14 ± 6.39 | +16.35 ± 3.19 | +2.27 ± 4.91 | 0.03 / 0.97 / 0.00 | 1.00 / 0.00 / 0.00 | 0.17 / 0.00 / 0.83 |
| Layer 0 | -16.67 ± 3.24 | +16.34 ± 3.16 | +15.55 ± 3.81 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.95 / 0.00 / 0.05 |
| Embedding | -16.67 ± 3.24 | +16.35 ± 3.14 | +16.35 ± 3.14 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 9 (shared verb), 1.00: a word absent from the original 1.00. Most frequent: `fear` 0.50, `fears` 0.42, `assumes` 0.06.
- Layer 1 at 9 (shared verb), 0.83: a word absent from the original 0.83. Most frequent: `fears` 0.38, `fear` 0.31, `expect` 0.06.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -21.66 ± 2.51 in the original, +26.86 ± 4.61 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.25 ± 0.14 | 0.00 ± 0.00 | 0.18 ± 0.07 |
| Layer 1 | 0.28 ± 0.12 | 0.00 ± 0.01 | 0.14 ± 0.10 |
| Layer 0 | 0.35 ± 0.09 | 0.00 ± 0.01 | -0.03 ± 0.04 |
| Embedding | 0.35 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_bare_verb_into_adj_offset0](C5_bare_verb_into_adj_offset0.png)

#### C5, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana lifts dog who tiger which kicks jaguar touches` -> `iguana jaguar kicks which tiger touches who dog lifts`.
- Pair 0, counterfactual (adjective sentence): `iguana lifts dog who tiger which zany jaguar touches admires` -> `iguana zany jaguar touches which tiger admires who dog lifts`.
- M2 is read at position 12 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.51 ± 3.18 in the original, -16.35 ± 3.14 in the counterfactual. Unpatched raw difference in the original's favour: +16.51 ± 3.18. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.00, Layer 0 1.00 ± 0.02, Layer 1 0.99 ± 0.02, Layer 2 0.50 ± 0.05.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: +25.25 ± 4.67 in the original, -24.58 ± 4.90 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.50 ± 0.05 | 0.00 ± 0.00 | 0.09 ± 0.13 | 1.00 ± 0.00 | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.03 |
| Layer 1 | 0.99 ± 0.02 | 0.00 ± 0.00 | 0.16 ± 0.22 | 1.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.09 |
| Layer 0 | 1.00 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.51 ± 3.18 | +16.51 ± 3.18 | +16.51 ± 3.18 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +0.09 ± 1.86 | +16.51 ± 3.18 | +13.58 ± 5.32 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.97 / 0.03 / 0.00 |
| Layer 1 | -15.88 ± 3.00 | +16.40 ± 3.16 | +11.34 ± 7.95 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.91 / 0.09 / 0.00 |
| Layer 0 | -16.44 ± 3.11 | +16.43 ± 3.16 | +16.33 ± 3.16 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.40 ± 3.14 | +16.51 ± 3.18 | +16.51 ± 3.18 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 7 (swapped word), 1.00: a word absent from the original 1.00. Most frequent: `fear` 0.94, `expect` 0.06.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +26.86 ± 4.61 in the original, -21.66 ± 2.51 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_bare_adj_into_verb_offset0](C5_bare_adj_into_verb_offset0.png)

#### C5, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana lifts the dog who this tiger which zany jaguar touches admires` -> `this iguana the this zany jaguar touches which tiger admires who dog lifts`.
- Pair 0, counterfactual (verb sentence): `this iguana lifts the dog who this tiger which kicks jaguar touches` -> `this iguana the this jaguar kicks which tiger touches who dog lifts`.
- M2 is read at position 20 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 18). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.85 ± 3.15 in the original, +16.78 ± 3.22 in the counterfactual. Unpatched raw difference in the original's favour: +16.85 ± 3.15. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 10 (swapped word): Embedding 1.00 ± 0.00, Layer 0 1.00 ± 0.00, Layer 1 0.58 ± 0.33, Layer 2 0.55 ± 0.33; position 12 (shared verb): Layer 2 0.51 ± 0.08.
- M2 partial (mean at least 0.2, below 0.5): position 12 (shared verb): Layer 1 0.50 ± 0.10.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 18 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: -25.51 ± 4.85 in the original, +24.58 ± 4.75 in the counterfactual.

| Site | M2 at 10 (swapped word) | M2 at 11 | M2 at 12 (shared verb) | M0 at 10 (swapped word) | M0 at 11 | M0 at 12 (shared verb) | Flip rate at 12 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.55 ± 0.33 | 0.00 ± 0.00 | 0.51 ± 0.08 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.58 ± 0.33 | 0.00 ± 0.01 | 0.50 ± 0.10 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.02 ± 0.07 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 20 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 10 (swapped word) | Raw difference at 11 | Raw difference at 12 (shared verb) | Top prediction at 10 (swapped word) | Top prediction at 11 | Top prediction at 12 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.85 ± 3.15 | +16.85 ± 3.15 | +16.85 ± 3.15 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -2.04 ± 11.47 | +16.85 ± 3.15 | -0.26 ± 2.72 | 0.45 / 0.55 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 1 | -3.06 ± 11.34 | +16.93 ± 3.21 | +0.06 ± 3.34 | 0.38 / 0.62 / 0.00 | 1.00 / 0.00 / 0.00 | 0.05 / 0.02 / 0.94 |
| Layer 0 | -16.84 ± 3.23 | +16.90 ± 3.19 | +16.07 ± 3.93 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.95 / 0.00 / 0.05 |
| Embedding | -16.80 ± 3.23 | +16.85 ± 3.15 | +16.85 ± 3.15 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 12 (shared verb), 1.00: a word absent from the original 1.00. Most frequent: `fears` 0.91, `expect` 0.08, `visits` 0.02.
- Layer 1 at 12 (shared verb), 0.94: a word absent from the original 0.92, another verb of the original's sentence 0.02. Most frequent: `fears` 0.62 (a word absent from the original), `visits` 0.25 (a word absent from the original), `observes` 0.03 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 20 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -21.00 ± 2.62 in the original, +26.85 ± 4.80 in the counterfactual.

| Site | Relativizer measurement at 10 (swapped word) | at 11 | at 12 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.14 ± 0.14 | 0.00 ± 0.00 | 0.17 ± 0.07 |
| Layer 1 | 0.15 ± 0.14 | 0.00 ± 0.01 | 0.18 ± 0.08 |
| Layer 0 | 0.36 ± 0.09 | 0.00 ± 0.00 | -0.01 ± 0.04 |
| Embedding | 0.36 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_det_verb_into_adj_offset0](C5_det_verb_into_adj_offset0.png)

#### C5, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana lifts the dog who this tiger which kicks jaguar touches` -> `this iguana the this jaguar kicks which tiger touches who dog lifts`.
- Pair 0, counterfactual (adjective sentence): `this iguana lifts the dog who this tiger which zany jaguar touches admires` -> `this iguana the this zany jaguar touches which tiger admires who dog lifts`.
- M2 is read at position 18 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 20). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.78 ± 3.22 in the original, -16.85 ± 3.15 in the counterfactual. Unpatched raw difference in the original's favour: +16.78 ± 3.22. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 10 (swapped word): Embedding 1.00 ± 0.00, Layer 0 1.00 ± 0.01, Layer 1 0.98 ± 0.05; position 12 (shared verb): Layer 1 0.84 ± 0.24.
- M2 partial (mean at least 0.2, below 0.5): position 10 (swapped word): Layer 2 0.49 ± 0.09; position 12 (shared verb): Layer 2 0.35 ± 0.32.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(noun) - logit(adjective)`: +24.58 ± 4.75 in the original, -25.51 ± 4.85 in the counterfactual.

| Site | M2 at 10 (swapped word) | M2 at 11 | M2 at 12 (shared verb) | M0 at 10 (swapped word) | M0 at 11 | M0 at 12 (shared verb) | Flip rate at 12 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.49 ± 0.09 | 0.00 ± 0.00 | 0.35 ± 0.32 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.30 |
| Layer 1 | 0.98 ± 0.05 | 0.00 ± 0.00 | 0.84 ± 0.24 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.86 |
| Layer 0 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 18 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 10 (swapped word) | Raw difference at 11 | Raw difference at 12 (shared verb) | Top prediction at 10 (swapped word) | Top prediction at 11 | Top prediction at 12 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.78 ± 3.22 | +16.78 ± 3.22 | +16.78 ± 3.22 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +0.27 ± 2.94 | +16.78 ± 3.22 | +5.50 ± 10.95 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.70 / 0.30 / 0.00 |
| Layer 1 | -16.26 ± 3.36 | +16.76 ± 3.22 | -11.53 ± 8.41 | 0.00 / 0.98 / 0.02 | 1.00 / 0.00 / 0.00 | 0.14 / 0.86 / 0.00 |
| Layer 0 | -16.77 ± 3.20 | +16.77 ± 3.22 | +16.78 ± 3.22 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.76 ± 3.16 | +16.78 ± 3.22 | +16.78 ± 3.22 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 10 (swapped word), 1.00: a word absent from the original 1.00. Most frequent: `fears` 0.61, `expect` 0.38, `visits` 0.02.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 20). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +26.85 ± 4.80 in the original, -21.00 ± 2.62 in the counterfactual.

| Site | Relativizer measurement at 10 (swapped word) | at 11 | at 12 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_det_adj_into_verb_offset0](C5_det_adj_into_verb_offset0.png)

### C1-trained: the shared verb closes relative clause 1 / matrix clause; as C1, inside (1,2)

Adjective sentence F081 `N [N V _] V N [_ V N [_ V]]` with an adjective, verb sentence F079 `N [_ V N] V N [_ V N [_ V]]`.

#### C1-trained, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog touches watches tiger which pushes jaguar who waits` -> `zany dog touches who iguana waits who jaguar pushes which tiger watches`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog touches tiger which pushes jaguar who waits` -> `dog kicks who iguana waits who jaguar pushes which tiger touches`.
- M2 is read at position 15 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 13). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.82 ± 3.33 in the original, +16.96 ± 3.22 in the counterfactual. Unpatched raw difference in the original's favour: +16.82 ± 3.33. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.99 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +9.56 ± 0.05 in the original, -8.56 ± 0.02 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.67 ± 0.05; position 5 (shared verb): Layer 1 1.01 ± 0.00, Layer 2 1.01 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: position 5 (shared verb): Layer 0 0.30 ± 0.17.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: -24.25 ± 4.16 in the original, +23.66 ± 4.41 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.06 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 0.98 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.09 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 1.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.04 ± 0.11 | 0.00 ± 0.01 | 0.00 ± 0.02 | 0.67 ± 0.05 | 0.01 ± 0.00 | 0.30 ± 0.17 | 1.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.82 ± 3.33 | +16.82 ± 3.33 | +16.82 ± 3.33 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +16.73 ± 3.28 | +16.82 ± 3.33 | +14.59 ± 4.47 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.91 / 0.00 / 0.09 |
| Layer 1 | +16.70 ± 3.27 | +16.88 ± 3.34 | +13.81 ± 4.81 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.86 / 0.00 / 0.14 |
| Layer 0 | +15.35 ± 5.23 | +16.87 ± 3.37 | +16.75 ± 3.29 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.77 ± 3.21 | +16.82 ± 3.33 | +16.82 ± 3.33 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 5 (shared verb), 0.09: another verb of the original's sentence 0.05, a word absent from the original 0.05. Most frequent: `touches` 0.05 (a word absent from the original), `questions` 0.03 (another verb of the original's sentence), `escort` 0.02 (a word absent from the original).
- Layer 1 at 5 (shared verb), 0.14: another verb of the original's sentence 0.11, a word absent from the original 0.03. Most frequent: `questions` 0.03 (another verb of the original's sentence), `touches` 0.03 (another verb of the original's sentence), `hugs` 0.02 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.41 ± 2.37 in the original, +25.30 ± 4.78 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.11 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.07 ± 0.10 |
| Layer 0 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| Embedding | 0.38 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_bare_verb_into_adj_offset0](C1-trained_bare_verb_into_adj_offset0.png)

#### C1-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog touches tiger which pushes jaguar who waits` -> `dog kicks who iguana waits who jaguar pushes which tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog touches watches tiger which pushes jaguar who waits` -> `zany dog touches who iguana waits who jaguar pushes which tiger watches`.
- M2 is read at position 13 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.96 ± 3.22 in the original, -16.82 ± 3.33 in the counterfactual. Unpatched raw difference in the original's favour: +16.96 ± 3.22. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Layer 0 1.00 ± 0.02, Layer 1 0.92 ± 0.12, Layer 2 0.54 ± 0.12; position 5 (shared verb): Layer 0 0.94 ± 0.14, Layer 1 0.99 ± 0.02, Layer 2 0.98 ± 0.04.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Embedding 0.47 ± 0.15.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.56 ± 0.02 in the original, +9.56 ± 0.05 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: position 5 (shared verb): Layer 1 0.48 ± 0.08.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: +23.66 ± 4.41 in the original, -24.25 ± 4.16 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.54 ± 0.12 | 0.00 ± 0.00 | 0.98 ± 0.04 | -0.01 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.87 ± 0.15 | 0.03 ± 0.02 | 0.00 ± 0.00 | 1.00 |
| Layer 1 | 0.92 ± 0.12 | 0.00 ± 0.00 | 0.99 ± 0.02 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.48 ± 0.08 | 1.00 ± 0.00 | -0.02 ± 0.02 | 0.00 ± 0.00 | 1.00 |
| Layer 0 | 1.00 ± 0.02 | 0.00 ± 0.01 | 0.94 ± 0.14 | 0.11 ± 0.22 | 0.00 ± 0.00 | 0.20 ± 0.04 | 1.00 ± 0.00 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.97 |
| Embedding | 0.47 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.80 ± 0.30 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 13 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.96 ± 3.22 | +16.96 ± 3.22 | +16.96 ± 3.22 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -1.25 ± 4.38 | +16.96 ± 3.22 | -16.19 ± 3.48 | 0.02 / 0.08 / 0.91 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | -13.97 ± 5.00 | +16.91 ± 3.19 | -16.65 ± 3.33 | 0.02 / 0.91 / 0.08 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 0 | -16.77 ± 3.26 | +16.86 ± 3.17 | -14.68 ± 6.26 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.03 / 0.97 / 0.00 |
| Embedding | +1.16 ± 5.09 | +16.96 ± 3.22 | +16.96 ± 3.22 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 3 (swapped word), 0.91: a relativizer of the original's sentence 0.50, a word absent from the original 0.41. Most frequent: `which` 0.44 (a relativizer of the original's sentence), `touches` 0.34 (a word absent from the original), `who` 0.06 (a relativizer of the original's sentence).
- Layer 1 at 3 (swapped word), 0.08: a word absent from the original 0.08. Most frequent: `touches` 0.08.
- Embedding at 3 (swapped word), 1.00: another verb of the original's sentence 1.00. Most frequent: `questions` 0.09, `touches` 0.08, `grabs` 0.06.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.30 ± 4.78 in the original, -19.41 ± 2.37 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.18 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_bare_adj_into_verb_offset0](C1-trained_bare_adj_into_verb_offset0.png)

#### C1-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog touches watches this tiger which pushes the jaguar who waits` -> `this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog touches this tiger which pushes the jaguar who waits` -> `this dog kicks who iguana this the waits who jaguar pushes which tiger touches`.
- M2 is read at position 19 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 17). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.81 ± 3.15 in the original, +16.89 ± 3.24 in the counterfactual. Unpatched raw difference in the original's favour: +16.81 ± 3.15. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 0 0.27 ± 0.29; position 6 (shared verb): Layer 1 0.43 ± 0.14, Layer 2 0.48 ± 0.10.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +9.46 ± 0.06 in the original, -8.52 ± 0.02 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.77 ± 0.06; position 6 (shared verb): Layer 0 0.84 ± 0.26, Layer 1 1.01 ± 0.00, Layer 2 1.01 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(noun) - logit(adjective)`: -24.77 ± 4.05 in the original, +24.44 ± 4.48 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.48 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 0.97 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 1 | 0.01 ± 0.04 | 0.00 ± 0.00 | 0.43 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.27 ± 0.29 | 0.00 ± 0.01 | 0.03 ± 0.06 | 0.77 ± 0.06 | 0.01 ± 0.00 | 0.84 ± 0.26 | 1.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 19 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.81 ± 3.15 | +16.81 ± 3.15 | +16.81 ± 3.15 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +16.46 ± 3.12 | +16.81 ± 3.15 | +0.70 ± 3.57 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.08 / 0.02 / 0.91 |
| Layer 1 | +16.30 ± 3.27 | +16.91 ± 3.17 | +2.35 ± 4.86 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.20 / 0.02 / 0.78 |
| Layer 0 | +7.98 ± 10.39 | +16.93 ± 3.20 | +15.75 ± 3.65 | 0.80 / 0.20 / 0.00 | 1.00 / 0.00 / 0.00 | 0.97 / 0.00 / 0.03 |
| Embedding | -16.92 ± 3.30 | +16.81 ± 3.15 | +16.81 ± 3.15 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 6 (shared verb), 0.91: a word absent from the original 0.48, a relativizer of the original's sentence 0.42. Most frequent: `which` 0.42 (a relativizer of the original's sentence), `touches` 0.39 (a word absent from the original), `warns` 0.08 (a word absent from the original).
- Layer 1 at 6 (shared verb), 0.78: a word absent from the original 0.61, a relativizer of the original's sentence 0.14, another verb of the original's sentence 0.03. Most frequent: `touches` 0.34 (a word absent from the original), `warns` 0.17 (a word absent from the original), `which` 0.14 (a relativizer of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.86 ± 2.44 in the original, +25.38 ± 4.79 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.53 ± 0.06 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.47 ± 0.12 |
| Layer 0 | 0.04 ± 0.10 | 0.01 ± 0.01 | 0.00 ± 0.04 |
| Embedding | 0.36 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_det_verb_into_adj_offset0](C1-trained_det_verb_into_adj_offset0.png)

#### C1-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog touches this tiger which pushes the jaguar who waits` -> `this dog kicks who iguana this the waits who jaguar pushes which tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog touches watches this tiger which pushes the jaguar who waits` -> `this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`.
- M2 is read at position 17 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 19). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.89 ± 3.24 in the original, -16.81 ± 3.15 in the counterfactual. Unpatched raw difference in the original's favour: +16.89 ± 3.24. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Layer 0 0.98 ± 0.02, Layer 1 0.86 ± 0.14; position 6 (shared verb): Layer 0 0.63 ± 0.34, Layer 1 1.00 ± 0.02, Layer 2 0.98 ± 0.05.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Embedding 0.47 ± 0.14, Layer 2 0.49 ± 0.07.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.52 ± 0.02 in the original, +9.46 ± 0.06 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: position 6 (shared verb): Layer 1 0.41 ± 0.03.
- M0, the control, is read at position 16 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: +24.44 ± 4.48 in the original, -24.77 ± 4.05 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.49 ± 0.07 | 0.00 ± 0.00 | 0.98 ± 0.05 | -0.01 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | 0.02 ± 0.02 | 0.00 ± 0.00 | 1.00 |
| Layer 1 | 0.86 ± 0.14 | 0.00 ± 0.00 | 1.00 ± 0.02 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.41 ± 0.03 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 1.00 |
| Layer 0 | 0.98 ± 0.02 | 0.00 ± 0.00 | 0.63 ± 0.34 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.12 ± 0.04 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.66 |
| Embedding | 0.47 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.66 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 17 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.89 ± 3.24 | +16.89 ± 3.24 | +16.89 ± 3.24 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +0.15 ± 2.58 | +16.89 ± 3.24 | -16.12 ± 3.55 | 0.00 / 0.02 / 0.98 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | -12.07 ± 5.39 | +16.87 ± 3.22 | -16.67 ± 3.10 | 0.00 / 0.86 / 0.14 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 0 | -16.14 ± 3.00 | +16.84 ± 3.21 | -4.71 ± 11.84 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.34 / 0.66 / 0.00 |
| Embedding | +1.03 ± 4.86 | +16.89 ± 3.24 | +16.89 ± 3.24 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 4 (swapped word), 0.98: a relativizer of the original's sentence 0.88, a word absent from the original 0.11. Most frequent: `which` 0.55 (a relativizer of the original's sentence), `who` 0.33 (a relativizer of the original's sentence), `touches` 0.11 (a word absent from the original).
- Layer 1 at 4 (swapped word), 0.14: a word absent from the original 0.14. Most frequent: `touches` 0.09, `warns` 0.05.
- Embedding at 4 (swapped word), 1.00: another verb of the original's sentence 1.00. Most frequent: `questions` 0.09, `touches` 0.08, `grabs` 0.06.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 18 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.38 ± 4.79 in the original, -19.86 ± 2.44 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.20 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_det_adj_into_verb_offset0](C1-trained_det_adj_into_verb_offset0.png)

### C2-trained: the shared verb closes relative clause 1 / matrix clause; as C2, inside (2,1)

Adjective sentence F062 `N [N [_ V] V _] V N [_ V]` with an adjective, verb sentence F061 `N [_ V N [_ V]] V N [_ V]`.

#### C2-trained, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog which pauses touches watches tiger who waits` -> `pauses which zany dog touches who iguana waits who tiger watches`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog which pauses touches tiger who waits` -> `pauses which dog kicks who iguana waits who tiger touches`.
- M2 is read at position 16 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -17.04 ± 3.24 in the original, +16.91 ± 3.22 in the counterfactual. Unpatched raw difference in the original's favour: +17.04 ± 3.24. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.01; position 7 (shared verb): Layer 1 0.52 ± 0.11, Layer 2 0.52 ± 0.11.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 0 0.29 ± 0.35.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.56 ± 0.05 in the original, -8.54 ± 0.02 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: position 3 (swapped word): Layer 0 0.22 ± 0.21.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: -25.49 ± 4.21 in the original, +24.74 ± 4.39 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.05 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.52 ± 0.11 | 0.04 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.95 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.05 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.52 ± 0.11 | 0.04 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.29 ± 0.35 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.04 ± 0.08 | 0.22 ± 0.21 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.14 ± 0.05 | 0.99 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +17.04 ± 3.24 | +17.04 ± 3.24 | +17.04 ± 3.24 | +17.04 ± 3.24 | +17.04 ± 3.24 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.56 ± 5.66 | +17.04 ± 3.24 | +17.04 ± 3.24 | +17.04 ± 3.24 | -0.72 ± 3.87 | 0.97 / 0.03 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 1 | +15.57 ± 5.64 | +17.04 ± 3.24 | +17.01 ± 3.21 | +16.65 ± 3.21 | -0.55 ± 3.70 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 0 | +7.33 ± 11.85 | +17.04 ± 3.25 | +17.00 ± 3.23 | +17.02 ± 3.16 | +15.83 ± 4.17 | 0.78 / 0.22 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.97 / 0.00 / 0.03 |
| Embedding | -16.89 ± 3.22 | +17.04 ± 3.24 | +17.04 ± 3.24 | +17.04 ± 3.24 | +17.04 ± 3.24 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 7 (shared verb), 1.00: a word absent from the original 0.95, the noun 0.03, another verb of the original's sentence 0.02. Most frequent: `hug` 0.55 (a word absent from the original), `touch` 0.11 (a word absent from the original), `touches` 0.11 (a word absent from the original).
- Layer 1 at 7 (shared verb), 1.00: a word absent from the original 0.95, the noun 0.03, another verb of the original's sentence 0.02. Most frequent: `hug` 0.48 (a word absent from the original), `touches` 0.14 (a word absent from the original), `touch` 0.09 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.58 ± 2.28 in the original, +25.01 ± 4.77 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.53 ± 0.08 |
| Layer 1 | 0.00 ± 0.03 | 0.00 ± 0.00 | -0.01 ± 0.00 | 0.01 ± 0.01 | 0.52 ± 0.08 |
| Layer 0 | 0.05 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.02 ± 0.05 |
| Embedding | 0.36 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_bare_verb_into_adj_offset0](C2-trained_bare_verb_into_adj_offset0.png)

#### C2-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog which pauses touches tiger who waits` -> `pauses which dog kicks who iguana waits who tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog which pauses touches watches tiger who waits` -> `pauses which zany dog touches who iguana waits who tiger watches`.
- M2 is read at position 14 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.91 ± 3.22 in the original, -17.04 ± 3.24 in the counterfactual. Unpatched raw difference in the original's favour: +16.91 ± 3.22. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.01; position 7 (shared verb): Layer 2 0.85 ± 0.25.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 0 0.49 ± 0.19, Layer 1 0.48 ± 0.19, Layer 2 0.48 ± 0.19.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.54 ± 0.02 in the original, +8.56 ± 0.05 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 0.89 ± 0.16, Layer 1 0.98 ± 0.00, Layer 2 0.96 ± 0.11, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: +24.74 ± 4.39 in the original, -25.49 ± 4.21 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.48 ± 0.19 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.85 ± 0.25 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.96 ± 0.11 | 0.99 ± 0.01 | 0.05 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.89 |
| Layer 1 | 0.48 ± 0.19 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.00 | 0.99 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.49 ± 0.19 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.89 ± 0.16 | 0.99 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +16.91 ± 3.22 | +16.91 ± 3.22 | +16.91 ± 3.22 | +16.91 ± 3.22 | +16.91 ± 3.22 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +0.81 ± 6.77 | +16.91 ± 3.22 | +16.91 ± 3.22 | +16.91 ± 3.22 | -12.20 ± 8.49 | 0.00 / 0.02 / 0.98 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.11 / 0.89 / 0.00 |
| Layer 1 | +0.69 ± 6.83 | +16.91 ± 3.22 | +16.95 ± 3.23 | +16.95 ± 3.23 | +16.91 ± 3.22 | 0.00 / 0.02 / 0.98 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | +0.37 ± 6.73 | +16.91 ± 3.22 | +16.87 ± 3.23 | +16.95 ± 3.24 | +16.90 ± 3.23 | 0.00 / 0.02 / 0.98 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.95 ± 3.23 | +16.91 ± 3.22 | +16.91 ± 3.22 | +16.91 ± 3.22 | +16.91 ± 3.22 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 3 (swapped word), 0.98: the noun 0.78, a word absent from the original 0.20. Most frequent: `aardvark` 0.08 (the noun), `iguana` 0.08 (the noun), `nudges` 0.08 (a word absent from the original).
- Layer 1 at 3 (swapped word), 0.98: the noun 0.75, a word absent from the original 0.23. Most frequent: `aardvark` 0.08 (the noun), `iguana` 0.08 (the noun), `nudges` 0.08 (a word absent from the original).
- Layer 0 at 3 (swapped word), 0.98: the noun 0.72, a word absent from the original 0.27. Most frequent: `aardvark` 0.08 (the noun), `iguana` 0.08 (the noun), `nudges` 0.08 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.01 ± 4.77 in the original, -20.58 ± 2.28 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_bare_adj_into_verb_offset0](C2-trained_bare_adj_into_verb_offset0.png)

#### C2-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog which pauses touches watches this tiger who waits` -> `this pauses which zany dog touches who iguana this waits who tiger watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog which pauses touches this tiger who waits` -> `this pauses which dog kicks who iguana this waits who tiger touches`.
- M2 is read at position 19 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 17). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.86 ± 3.31 in the original, +16.92 ± 3.24 in the counterfactual. Unpatched raw difference in the original's favour: +16.86 ± 3.31. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.64 ± 0.38; position 8 (shared verb): Layer 1 0.51 ± 0.06, Layer 2 0.51 ± 0.07.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 1 0.21 ± 0.33, Layer 2 0.21 ± 0.33.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.49 ± 0.04 in the original, -8.51 ± 0.03 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 1 1.00 ± 0.00, Layer 2 1.01 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(noun) - logit(adjective)`: -25.24 ± 4.13 in the original, +25.00 ± 4.43 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.21 ± 0.33 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.51 ± 0.07 | 0.01 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 0.96 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.21 ± 0.33 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.51 ± 0.06 | 0.01 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.64 ± 0.38 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.01 ± 0.01 | 0.04 ± 0.07 | 0.11 ± 0.20 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.00 | 0.14 ± 0.05 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 19 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +16.86 ± 3.31 | +16.86 ± 3.31 | +16.86 ± 3.31 | +16.86 ± 3.31 | +16.86 ± 3.31 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +10.15 ± 11.18 | +16.86 ± 3.31 | +16.86 ± 3.31 | +16.86 ± 3.31 | -0.31 ± 2.32 | 0.81 / 0.19 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.03 / 0.00 / 0.97 |
| Layer 1 | +10.19 ± 11.16 | +16.86 ± 3.31 | +16.82 ± 3.28 | +15.93 ± 3.19 | -0.32 ± 1.99 | 0.81 / 0.19 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.03 / 0.00 / 0.97 |
| Layer 0 | -4.80 ± 13.19 | +16.86 ± 3.32 | +16.76 ± 3.30 | +16.53 ± 3.20 | +15.55 ± 4.15 | 0.34 / 0.66 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.95 / 0.00 / 0.05 |
| Embedding | -16.99 ± 3.26 | +16.86 ± 3.31 | +16.86 ± 3.31 | +16.86 ± 3.31 | +16.86 ± 3.31 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 8 (shared verb), 0.97: a word absent from the original 0.58, a relativizer of the original's sentence 0.39. Most frequent: `which` 0.25 (a relativizer of the original's sentence), `touches` 0.23 (a word absent from the original), `who` 0.14 (a relativizer of the original's sentence).
- Layer 1 at 8 (shared verb), 0.97: a relativizer of the original's sentence 0.66, a word absent from the original 0.30, another verb of the original's sentence 0.02. Most frequent: `which` 0.38 (a relativizer of the original's sentence), `who` 0.28 (a relativizer of the original's sentence), `touches` 0.11 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.54 ± 2.33 in the original, +25.17 ± 4.81 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.04 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.52 ± 0.05 |
| Layer 1 | 0.04 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.52 ± 0.04 |
| Layer 0 | 0.18 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.02 ± 0.05 |
| Embedding | 0.36 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_det_verb_into_adj_offset0](C2-trained_det_verb_into_adj_offset0.png)

#### C2-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog which pauses touches this tiger who waits` -> `this pauses which dog kicks who iguana this waits who tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog which pauses touches watches this tiger who waits` -> `this pauses which zany dog touches who iguana this waits who tiger watches`.
- M2 is read at position 17 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 19). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.92 ± 3.24 in the original, -16.86 ± 3.31 in the counterfactual. Unpatched raw difference in the original's favour: +16.92 ± 3.24. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 0.99 ± 0.01, Layer 0 0.60 ± 0.25, Layer 1 0.50 ± 0.19; position 8 (shared verb): Layer 2 0.59 ± 0.37.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 2 0.48 ± 0.19.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.51 ± 0.03 in the original, +8.49 ± 0.04 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.90 ± 0.14, Layer 1 0.98 ± 0.00, Layer 2 0.99 ± 0.06, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 16 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: +25.00 ± 4.43 in the original, -25.24 ± 4.13 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.48 ± 0.19 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.59 ± 0.37 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.06 | 1.00 ± 0.00 | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.64 |
| Layer 1 | 0.50 ± 0.19 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.00 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.60 ± 0.25 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.04 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.90 ± 0.14 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 17 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +16.92 ± 3.24 | +16.92 ± 3.24 | +16.92 ± 3.24 | +16.92 ± 3.24 | +16.92 ± 3.24 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +0.87 ± 6.75 | +16.92 ± 3.24 | +16.92 ± 3.24 | +16.92 ± 3.24 | -2.87 ± 12.58 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.36 / 0.64 / 0.00 |
| Layer 1 | +0.08 ± 6.93 | +16.92 ± 3.23 | +16.96 ± 3.24 | +16.96 ± 3.24 | +16.91 ± 3.23 | 0.00 / 0.06 / 0.94 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -3.33 ± 8.64 | +16.92 ± 3.24 | +16.92 ± 3.24 | +16.97 ± 3.25 | +16.91 ± 3.23 | 0.00 / 0.25 / 0.75 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.67 ± 3.27 | +16.92 ± 3.24 | +16.92 ± 3.24 | +16.92 ± 3.24 | +16.92 ± 3.24 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 4 (swapped word), 1.00: the noun 0.73, a word absent from the original 0.27. Most frequent: `aardvark` 0.08 (the noun), `iguana` 0.08 (the noun), `nudges` 0.08 (a word absent from the original).
- Layer 1 at 4 (swapped word), 0.94: the noun 0.64, a word absent from the original 0.30. Most frequent: `aardvark` 0.08 (the noun), `iguana` 0.08 (the noun), `nudges` 0.08 (a word absent from the original).
- Layer 0 at 4 (swapped word), 0.75: the noun 0.52, a word absent from the original 0.23. Most frequent: `iguana` 0.08 (the noun), `nudges` 0.08 (a word absent from the original), `aardvark` 0.06 (the noun).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 18 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.17 ± 4.81 in the original, -20.54 ± 2.33 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_det_adj_into_verb_offset0](C2-trained_det_adj_into_verb_offset0.png)

### C3-trained: the shared verb closes relative clause 2 / matrix clause; as C3, inside (2,1)

Adjective sentence F068 `N [_ V N [N V _]] V N [_ V]` with an adjective, verb sentence F067 `N [_ V N [_ V N]] V N [_ V]`.

#### C3-trained, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who lifts dog which zany tiger touches watches jaguar who waits` -> `zany tiger touches which dog lifts who iguana waits who jaguar watches`.
- Pair 0, counterfactual (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar who waits` -> `tiger kicks which dog lifts who iguana waits who jaguar touches`.
- M2 is read at position 15 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 13). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.85 ± 3.33 in the original, +16.76 ± 3.23 in the counterfactual. Unpatched raw difference in the original's favour: +16.85 ± 3.33. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01, Layer 0 1.00 ± 0.00, Layer 1 0.99 ± 0.01, Layer 2 0.98 ± 0.04; position 8 (shared verb): Layer 1 0.54 ± 0.14, Layer 2 0.54 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): position 8 (shared verb): Layer 0 0.49 ± 0.18.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.42 ± 0.04 in the original, -8.50 ± 0.02 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.93 ± 0.05, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: -23.69 ± 4.57 in the original, +23.26 ± 4.39 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.98 ± 0.04 | 0.00 ± 0.00 | 0.54 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.97 ± 0.02 | 0.22 ± 0.28 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.99 ± 0.01 | 0.00 ± 0.01 | 0.54 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.49 ± 0.18 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.93 ± 0.05 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.85 ± 3.33 | +16.85 ± 3.33 | +16.85 ± 3.33 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -16.08 ± 3.44 | +16.85 ± 3.33 | -1.36 ± 5.04 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 1 | -16.59 ± 3.24 | +16.90 ± 3.31 | -1.37 ± 4.96 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 0 | -16.75 ± 3.24 | +16.88 ± 3.32 | +0.20 ± 5.93 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.06 / 0.00 / 0.94 |
| Embedding | -16.77 ± 3.28 | +16.85 ± 3.33 | +16.85 ± 3.33 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 8 (shared verb), 1.00: a word absent from the original 1.00. Most frequent: `nudge` 0.52, `escort` 0.48.
- Layer 1 at 8 (shared verb), 1.00: a word absent from the original 1.00. Most frequent: `nudge` 0.52, `escort` 0.48.
- Layer 0 at 8 (shared verb), 0.94: a word absent from the original 0.94. Most frequent: `nudge` 0.48, `escort` 0.42, `hug` 0.03.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.22 ± 2.67 in the original, +25.00 ± 4.60 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.35 ± 0.09 | 0.00 ± 0.00 | 0.37 ± 0.08 |
| Layer 1 | 0.36 ± 0.09 | 0.00 ± 0.01 | 0.37 ± 0.08 |
| Layer 0 | 0.36 ± 0.09 | 0.00 ± 0.00 | 0.35 ± 0.11 |
| Embedding | 0.37 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_bare_verb_into_adj_offset0](C3-trained_bare_verb_into_adj_offset0.png)

#### C3-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar who waits` -> `tiger kicks which dog lifts who iguana waits who jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who lifts dog which zany tiger touches watches jaguar who waits` -> `zany tiger touches which dog lifts who iguana waits who jaguar watches`.
- M2 is read at position 13 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.76 ± 3.23 in the original, -16.85 ± 3.33 in the counterfactual. Unpatched raw difference in the original's favour: +16.76 ± 3.23. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): position 6 (swapped word): Layer 0 0.47 ± 0.12, Layer 1 0.47 ± 0.13, Layer 2 0.46 ± 0.14.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.50 ± 0.02 in the original, +8.42 ± 0.04 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.82 ± 0.23, Layer 1 0.97 ± 0.01, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: +23.26 ± 4.39 in the original, -23.69 ± 4.57 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.46 ± 0.14 | 0.00 ± 0.00 | 0.02 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.78 ± 0.27 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.47 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.97 ± 0.01 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.47 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.03 | 0.00 ± 0.00 | 0.82 ± 0.23 | 1.00 ± 0.00 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 13 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.76 ± 3.23 | +16.76 ± 3.23 | +16.76 ± 3.23 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +1.40 ± 5.10 | +16.76 ± 3.23 | +15.97 ± 3.51 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +1.16 ± 4.70 | +16.76 ± 3.23 | +16.75 ± 3.23 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | +1.16 ± 4.24 | +16.77 ± 3.23 | +16.77 ± 3.23 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.76 ± 3.36 | +16.76 ± 3.23 | +16.76 ± 3.23 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 6 (swapped word), 1.00: a word absent from the original 1.00. Most frequent: `nudge` 0.52, `escort` 0.48.
- Layer 1 at 6 (swapped word), 1.00: a word absent from the original 0.97, the noun 0.03. Most frequent: `nudge` 0.41 (a word absent from the original), `escort` 0.33 (a word absent from the original), `grab` 0.03 (a word absent from the original).
- Layer 0 at 6 (swapped word), 1.00: a word absent from the original 1.00. Most frequent: `nudge` 0.52, `escort` 0.48.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.00 ± 4.60 in the original, -20.22 ± 2.67 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_bare_adj_into_verb_offset0](C3-trained_bare_adj_into_verb_offset0.png)

#### C3-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who lifts the dog which zany tiger touches watches the jaguar who waits` -> `this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar who waits` -> `this the tiger kicks which dog lifts who iguana the waits who jaguar touches`.
- M2 is read at position 20 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 18). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.83 ± 3.13 in the original, +16.88 ± 3.26 in the counterfactual. Unpatched raw difference in the original's favour: +16.83 ± 3.13. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.00, Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.01; position 10 (shared verb): Layer 0 0.52 ± 0.10, Layer 1 0.52 ± 0.10, Layer 2 0.52 ± 0.11.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.37 ± 0.04 in the original, -8.45 ± 0.03 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 0 0.96 ± 0.03, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 18 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: -25.47 ± 4.56 in the original, +24.36 ± 4.69 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.52 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.98 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.52 ± 0.10 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.52 ± 0.10 | 0.03 ± 0.04 | 0.01 ± 0.01 | 0.96 ± 0.03 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 20 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.83 ± 3.13 | +16.83 ± 3.13 | +16.83 ± 3.13 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -16.78 ± 3.27 | +16.83 ± 3.13 | -0.84 ± 3.81 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 1 | -16.89 ± 3.27 | +16.85 ± 3.14 | -0.79 ± 3.51 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 0 | -16.93 ± 3.27 | +16.86 ± 3.14 | -0.80 ± 3.56 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Embedding | -16.91 ± 3.27 | +16.83 ± 3.13 | +16.83 ± 3.13 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 10 (shared verb), 1.00: a word absent from the original 1.00. Most frequent: `nudge` 0.52, `escort` 0.41, `grab` 0.08.
- Layer 1 at 10 (shared verb), 1.00: a word absent from the original 1.00. Most frequent: `nudge` 0.52, `escort` 0.48.
- Layer 0 at 10 (shared verb), 1.00: a word absent from the original 1.00. Most frequent: `nudge` 0.52, `escort` 0.48.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 20 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -21.19 ± 2.70 in the original, +25.69 ± 4.90 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.37 ± 0.09 | 0.00 ± 0.00 | 0.26 ± 0.07 |
| Layer 1 | 0.37 ± 0.09 | 0.00 ± 0.01 | 0.25 ± 0.07 |
| Layer 0 | 0.37 ± 0.09 | 0.00 ± 0.01 | 0.26 ± 0.07 |
| Embedding | 0.37 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_det_verb_into_adj_offset0](C3-trained_det_verb_into_adj_offset0.png)

#### C3-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar who waits` -> `this the tiger kicks which dog lifts who iguana the waits who jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who lifts the dog which zany tiger touches watches the jaguar who waits` -> `this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`.
- M2 is read at position 18 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 20). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.88 ± 3.26 in the original, -16.83 ± 3.13 in the counterfactual. Unpatched raw difference in the original's favour: +16.88 ± 3.26. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.00.
- M2 partial (mean at least 0.2, below 0.5): position 8 (swapped word): Layer 0 0.48 ± 0.10, Layer 1 0.48 ± 0.11, Layer 2 0.48 ± 0.11.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.45 ± 0.03 in the original, +8.37 ± 0.04 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 1 0.96 ± 0.01, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: position 10 (shared verb): Layer 0 0.49 ± 0.27.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(noun) - logit(adjective)`: +24.36 ± 4.69 in the original, -25.47 ± 4.56 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.48 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.48 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.96 ± 0.01 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.48 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.49 ± 0.27 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.95 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 18 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.88 ± 3.26 | +16.88 ± 3.26 | +16.88 ± 3.26 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +0.88 ± 3.86 | +16.88 ± 3.26 | +16.74 ± 3.30 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +0.79 ± 3.83 | +16.90 ± 3.26 | +16.87 ± 3.26 | 0.02 / 0.00 / 0.98 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | +0.80 ± 3.37 | +16.90 ± 3.26 | +16.89 ± 3.27 | 0.02 / 0.00 / 0.98 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.77 ± 3.16 | +16.88 ± 3.26 | +16.88 ± 3.26 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 8 (swapped word), 1.00: a word absent from the original 0.98, another verb of the original's sentence 0.02. Most frequent: `nudge` 0.44 (a word absent from the original), `grab` 0.27 (a word absent from the original), `escort` 0.20 (a word absent from the original).
- Layer 1 at 8 (swapped word), 0.98: a word absent from the original 0.95, the noun 0.03. Most frequent: `nudge` 0.38 (a word absent from the original), `escort` 0.22 (a word absent from the original), `grab` 0.09 (a word absent from the original).
- Layer 0 at 8 (swapped word), 0.98: a word absent from the original 0.97, another verb of the original's sentence 0.02. Most frequent: `nudge` 0.45 (a word absent from the original), `escort` 0.33 (a word absent from the original), `grab` 0.09 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 20). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +25.69 ± 4.90 in the original, -21.19 ± 2.70 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_det_adj_into_verb_offset0](C3-trained_det_adj_into_verb_offset0.png)

## Other offsets against offset 0

Largest absolute difference, over all cells, between the mean at the offset and the mean at offset 0, with the cell where it is.

| Grid | Kept at offset 0 | Kept at offset 50 | Kept at offset 99 | M2, offset 50 | M2, offset 99 | M1, offset 50 | M1, offset 99 |
|---|---|---|---|---|---|---|---|
| C1, bare, verb_into_adj | 64/64 | 64/64 | 63/64 | 0.152 (Layer 2, position 3) | 0.035 (Layer 2, position 3) | 0.280 (Layer 0, position 5) | 0.344 (Layer 0, position 5) |
| C1, bare, adj_into_verb | 64/64 | 64/64 | 63/64 | 0.172 (Layer 2, position 5) | 0.071 (Layer 0, position 5) | 0.095 (Layer 0, position 3) | 0.107 (Layer 0, position 3) |
| C1, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.054 (Layer 0, position 4) | 0.030 (Layer 2, position 4) | 0.591 (Layer 0, position 6) | 0.033 (Layer 0, position 6) |
| C1, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.087 (Layer 0, position 6) | 0.210 (Layer 2, position 4) | 0.239 (Layer 0, position 4) | 0.010 (Layer 0, position 6) |
| C2, bare, verb_into_adj | 64/64 | 64/64 | 63/64 | 0.161 (Layer 0, position 3) | 0.158 (Layer 2, position 7) | 0.178 (Layer 0, position 3) | 0.154 (Layer 0, position 3) |
| C2, bare, adj_into_verb | 64/64 | 64/64 | 63/64 | 0.168 (Layer 0, position 3) | 0.106 (Layer 0, position 3) | 0.145 (Layer 0, position 3) | 0.103 (Layer 0, position 3) |
| C2, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.059 (Layer 0, position 4) | 0.017 (Layer 0, position 4) | 0.055 (Layer 0, position 8) | 0.010 (Layer 0, position 8) |
| C2, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.059 (Layer 2, position 8) | 0.108 (Layer 0, position 4) | 0.100 (Layer 0, position 4) | 0.053 (Layer 0, position 8) |
| C3, bare, verb_into_adj | 64/64 | 63/64 | 62/64 | 0.013 (Layer 2, position 6) | 0.117 (Layer 0, position 8) | 0.018 (Layer 0, position 8) | 0.044 (Layer 0, position 6) |
| C3, bare, adj_into_verb | 64/64 | 63/64 | 62/64 | 0.081 (Layer 0, position 6) | 0.026 (Layer 0, position 6) | 0.110 (Layer 0, position 8) | 0.250 (Layer 0, position 8) |
| C3, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.003 (Layer 0, position 10) | 0.002 (Layer 1, position 10) | 0.053 (Layer 0, position 8) | 0.007 (Layer 0, position 10) |
| C3, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.008 (Layer 2, position 8) | 0.004 (Layer 1, position 8) | 0.102 (Layer 0, position 10) | 0.176 (Layer 0, position 10) |
| C4, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.009 (Layer 2, position 5) | 0.162 (Layer 1, position 7) | – | – |
| C4, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.041 (Layer 1, position 5) | 0.026 (Layer 2, position 7) | – | – |
| C4, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.106 (Layer 1, position 9) | 0.078 (Layer 1, position 9) | – | – |
| C4, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.035 (Layer 2, position 9) | 0.026 (Layer 2, position 9) | – | – |
| C5, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.064 (Layer 2, position 7) | 0.151 (Layer 1, position 9) | – | – |
| C5, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.103 (Layer 1, position 9) | 0.130 (Layer 1, position 9) | – | – |
| C5, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.231 (Layer 1, position 10) | 0.121 (Layer 2, position 10) | – | – |
| C5, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.218 (Layer 2, position 12) | 0.079 (Layer 2, position 12) | – | – |
| C1-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.161 (Layer 2, position 5) | 0.077 (Layer 0, position 3) | 0.280 (Layer 0, position 5) | 0.350 (Layer 0, position 5) |
| C1-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.284 (Layer 1, position 3) | 0.140 (Layer 0, position 5) | 0.095 (Layer 0, position 3) | 0.107 (Layer 0, position 3) |
| C1-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.123 (Layer 0, position 4) | 0.060 (Layer 0, position 4) | 0.591 (Layer 0, position 6) | 0.033 (Layer 0, position 6) |
| C1-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.139 (Layer 0, position 6) | 0.141 (Layer 1, position 4) | 0.239 (Layer 0, position 4) | 0.010 (Layer 0, position 6) |
| C2-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.197 (Layer 0, position 3) | 0.091 (Layer 2, position 7) | 0.178 (Layer 0, position 3) | 0.155 (Layer 0, position 3) |
| C2-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.075 (Layer 2, position 7) | 0.075 (Layer 0, position 3) | 0.145 (Layer 0, position 3) | 0.102 (Layer 0, position 3) |
| C2-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.087 (Layer 0, position 4) | 0.074 (Layer 0, position 4) | 0.055 (Layer 0, position 8) | 0.010 (Layer 0, position 8) |
| C2-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.105 (Layer 0, position 4) | 0.121 (Layer 0, position 4) | 0.100 (Layer 0, position 4) | 0.053 (Layer 0, position 8) |
| C3-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.028 (Layer 0, position 8) | 0.048 (Layer 0, position 8) | 0.018 (Layer 0, position 8) | 0.049 (Layer 0, position 6) |
| C3-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.018 (Layer 2, position 8) | 0.022 (Layer 2, position 8) | 0.112 (Layer 0, position 8) | 0.261 (Layer 0, position 8) |
| C3-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.003 (Embedding, position 8) | 0.004 (Layer 2, position 10) | 0.053 (Layer 0, position 8) | 0.007 (Layer 0, position 10) |
| C3-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.012 (Layer 1, position 8) | 0.010 (Layer 1, position 8) | 0.102 (Layer 0, position 10) | 0.176 (Layer 0, position 10) |

## Construction checks

Before the swapped word the two runs are identical, so every cell there must be 0, for M2, M0, M1 and the relativizer measurement. After the last layer the logits at the shared verb are the counterfactual's, so M1 there must be 1. Both are taken over the kept pairs one by one, not over their mean.

96 of 96 grids are reported; all of them pass both checks (tolerance 0.001).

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
