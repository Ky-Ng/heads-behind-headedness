# Experiment 5, seed 42: residual-stream grids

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
- M2 is read at position 9 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 8). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.93 ± 1.96 in the original, +15.80 ± 2.21 in the counterfactual. Unpatched raw difference in the original's favour: +15.93 ± 1.96. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.80 ± 0.08, Layer 0 0.59 ± 0.09, Layer 1 0.87 ± 0.05.
- M2 partial (mean at least 0.2, below 0.5): position 5 (shared verb): Layer 0 0.39 ± 0.14, Layer 1 0.31 ± 0.16.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +10.13 ± 0.08 in the original, -8.94 ± 0.03 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 7 of the original (the counterfactual's own value at its position 7). Unpatched `LD = logit(noun) - logit(adjective)`: -21.86 ± 3.72 in the original, +22.67 ± 3.61 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.13 ± 0.04 | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.12 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.87 ± 0.05 | 0.00 ± 0.00 | 0.31 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.02 ± 0.02 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.59 ± 0.09 | 0.01 ± 0.02 | 0.39 ± 0.14 | 0.02 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.02 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Embedding | 0.80 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 9 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.93 ± 1.96 | +15.93 ± 1.96 | +15.93 ± 1.96 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +11.86 ± 2.37 | +15.92 ± 1.96 | +15.52 ± 2.17 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -11.72 ± 2.57 | +15.88 ± 1.96 | +6.20 ± 4.92 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.56 / 0.02 / 0.42 |
| Layer 0 | -2.94 ± 3.21 | +15.67 ± 1.86 | +3.49 ± 4.35 | 0.16 / 0.84 / 0.00 | 1.00 / 0.00 / 0.00 | 0.31 / 0.02 / 0.67 |
| Embedding | -9.61 ± 3.43 | +15.93 ± 1.96 | +15.93 ± 1.96 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 5 (shared verb), 0.42: a word absent from the original 0.42. Most frequent: `upsets` 0.09, `ignores` 0.05, `bites` 0.03.
- Layer 0 at 5 (shared verb), 0.67: a word absent from the original 0.67. Most frequent: `upsets` 0.17, `drags` 0.06, `chases` 0.05.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 9 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.27 ± 1.72 in the original, +24.71 ± 2.84 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.01 |
| Layer 1 | 0.27 ± 0.06 | 0.00 ± 0.00 | 0.23 ± 0.13 |
| Layer 0 | 0.12 ± 0.05 | 0.01 ± 0.01 | 0.31 ± 0.12 |
| Embedding | 0.27 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_bare_verb_into_adj_offset0](C1_bare_verb_into_adj_offset0.png)

#### C1, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog touches tiger` -> `dog kicks who iguana tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog touches waits` -> `zany dog touches who iguana waits`.
- M2 is read at position 8 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 9). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.80 ± 2.21 in the original, -15.93 ± 1.96 in the counterfactual. Unpatched raw difference in the original's favour: +15.80 ± 2.21. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.99 ± 0.02, Layer 0 0.55 ± 0.14, Layer 1 0.57 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 5 (shared verb): Layer 0 0.39 ± 0.10, Layer 1 0.22 ± 0.07.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.94 ± 0.03 in the original, +10.13 ± 0.08 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 0 0.99 ± 0.01, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 7 of the original (the counterfactual's own value at its position 7). Unpatched `LD = logit(noun) - logit(adjective)`: +22.67 ± 3.61 in the original, -21.86 ± 3.72 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.10 ± 0.04 | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.14 ± 0.03 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.57 ± 0.12 | 0.00 ± 0.00 | 0.22 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | -0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.55 ± 0.14 | 0.00 ± 0.00 | 0.39 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 1.01 ± 0.01 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.12 |
| Embedding | 0.99 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 8 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.80 ± 2.21 | +15.80 ± 2.21 | +15.80 ± 2.21 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +12.78 ± 2.37 | +15.80 ± 2.21 | +14.77 ± 2.17 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -2.45 ± 3.65 | +15.81 ± 2.21 | +8.90 ± 2.71 | 0.03 / 0.19 / 0.78 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -1.62 ± 4.32 | +15.80 ± 2.21 | +3.34 ± 3.42 | 0.02 / 0.09 / 0.89 | 1.00 / 0.00 / 0.00 | 0.88 / 0.12 / 0.00 |
| Embedding | -15.63 ± 2.02 | +15.80 ± 2.21 | +15.80 ± 2.21 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 3 (swapped word), 0.78: a word absent from the original 0.78. Most frequent: `upsets` 0.08, `bites` 0.06, `ignores` 0.06.
- Layer 0 at 3 (swapped word), 0.89: a word absent from the original 0.75, the adjective 0.14. Most frequent: `joins` 0.08 (a word absent from the original), `escort` 0.06 (a word absent from the original), `visit` 0.06 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 9 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +24.71 ± 2.84 in the original, -19.27 ± 1.72 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| Layer 0 | 0.02 ± 0.02 | 0.00 ± 0.01 | 0.03 ± 0.01 |
| Embedding | 0.08 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_bare_adj_into_verb_offset0](C1_bare_adj_into_verb_offset0.png)

#### C1, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog touches waits` -> `this zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog touches this tiger` -> `this dog kicks who iguana this tiger touches`.
- M2 is read at position 11 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 11). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.01 ± 1.93 in the original, +15.88 ± 2.19 in the counterfactual. Unpatched raw difference in the original's favour: +16.01 ± 1.93. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 0.94 ± 0.05, Layer 0 0.60 ± 0.08, Layer 1 0.86 ± 0.04.
- M2 partial (mean at least 0.2, below 0.5): position 6 (shared verb): Layer 0 0.47 ± 0.12, Layer 1 0.43 ± 0.14.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +10.25 ± 0.07 in the original, -9.00 ± 0.03 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 9 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: -21.15 ± 3.79 in the original, +22.16 ± 3.65 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.13 ± 0.04 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.19 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.86 ± 0.04 | 0.00 ± 0.00 | 0.43 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.02 | 0.04 ± 0.03 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.60 ± 0.08 | 0.01 ± 0.02 | 0.47 ± 0.12 | 0.02 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.02 ± 0.02 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.02 |
| Embedding | 0.94 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 11 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.01 ± 1.93 | +16.01 ± 1.93 | +16.01 ± 1.93 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +12.01 ± 2.11 | +16.01 ± 1.93 | +15.70 ± 2.08 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -11.38 ± 2.35 | +15.98 ± 1.91 | +2.15 ± 4.36 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.17 / 0.02 / 0.81 |
| Layer 0 | -3.11 ± 2.81 | +15.61 ± 1.92 | +1.06 ± 3.81 | 0.09 / 0.91 / 0.00 | 1.00 / 0.00 / 0.00 | 0.08 / 0.02 / 0.91 |
| Embedding | -13.95 ± 2.66 | +16.01 ± 1.93 | +16.01 ± 1.93 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 6 (shared verb), 0.81: a word absent from the original 0.81. Most frequent: `upsets` 0.09, `drags` 0.08, `hug` 0.08.
- Layer 0 at 6 (shared verb), 0.91: a word absent from the original 0.91. Most frequent: `watch` 0.11, `hug` 0.09, `escort` 0.08.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -18.76 ± 1.67 in the original, +23.23 ± 2.54 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| Layer 1 | 0.27 ± 0.06 | 0.00 ± 0.00 | 0.36 ± 0.10 |
| Layer 0 | 0.12 ± 0.05 | 0.02 ± 0.02 | 0.40 ± 0.08 |
| Embedding | 0.35 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_det_verb_into_adj_offset0](C1_det_verb_into_adj_offset0.png)

#### C1, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog touches this tiger` -> `this dog kicks who iguana this tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog touches waits` -> `this zany dog touches who iguana waits`.
- M2 is read at position 11 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 11). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.88 ± 2.19 in the original, -16.01 ± 1.93 in the counterfactual. Unpatched raw difference in the original's favour: +15.88 ± 2.19. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.64 ± 0.15, Layer 1 0.71 ± 0.15.
- M2 partial (mean at least 0.2, below 0.5): position 6 (shared verb): Layer 0 0.30 ± 0.08, Layer 1 0.38 ± 0.09.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -9.00 ± 0.03 in the original, +10.25 ± 0.07 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 0 0.98 ± 0.01, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(noun) - logit(adjective)`: +22.16 ± 3.65 in the original, -21.15 ± 3.79 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.10 ± 0.04 | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.17 ± 0.03 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.71 ± 0.15 | 0.00 ± 0.00 | 0.38 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.97 ± 0.02 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.09 |
| Layer 0 | 0.64 ± 0.15 | 0.00 ± 0.00 | 0.30 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 1.02 ± 0.01 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.02 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 11 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.88 ± 2.19 | +15.88 ± 2.19 | +15.88 ± 2.19 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +12.87 ± 2.36 | +15.88 ± 2.18 | +15.00 ± 2.13 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -6.61 ± 4.81 | +15.88 ± 2.18 | +3.69 ± 2.91 | 0.02 / 0.58 / 0.41 | 1.00 / 0.00 / 0.00 | 0.91 / 0.09 / 0.00 |
| Layer 0 | -4.38 ± 4.69 | +15.89 ± 2.18 | +6.24 ± 3.04 | 0.00 / 0.28 / 0.72 | 1.00 / 0.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| Embedding | -15.96 ± 2.03 | +15.88 ± 2.19 | +15.88 ± 2.19 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 4 (swapped word), 0.41: a word absent from the original 0.41. Most frequent: `upsets` 0.06, `ignores` 0.05, `mocks` 0.05.
- Layer 0 at 4 (swapped word), 0.72: a word absent from the original 0.72. Most frequent: `upsets` 0.06, `escorts` 0.05, `idly` 0.05.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +23.23 ± 2.54 in the original, -18.76 ± 1.67 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.01 |
| Layer 0 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.01 |
| Embedding | 0.07 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_det_adj_into_verb_offset0](C1_det_adj_into_verb_offset0.png)

### C2: the shared verb closes relative clause 1 / matrix clause; after an inner clause

Adjective sentence F030 `N [N [_ V] V _] V` with an adjective, verb sentence F037 `N [_ V N [_ V]] V N`.

#### C2, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog which pauses touches waits` -> `pauses which zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog which pauses touches tiger` -> `pauses which dog kicks who iguana tiger touches`.
- M2 is read at position 13 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.80 ± 2.14 in the original, +16.01 ± 2.23 in the counterfactual. Unpatched raw difference in the original's favour: +15.80 ± 2.14. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.93 ± 0.06, Layer 0 0.65 ± 0.10, Layer 1 0.62 ± 0.09.
- M2 partial (mean at least 0.2, below 0.5): position 7 (shared verb): Layer 0 0.33 ± 0.17, Layer 1 0.37 ± 0.17.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.42 ± 0.05 in the original, -8.86 ± 0.03 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 11 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(noun) - logit(adjective)`: -22.82 ± 3.77 in the original, +22.13 ± 3.54 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.13 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 0.13 ± 0.03 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.62 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.37 ± 0.17 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.02 | 0.11 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.11 |
| Layer 0 | 0.65 ± 0.10 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.04 | 0.33 ± 0.17 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 1.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.09 |
| Embedding | 0.93 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 13 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.80 ± 2.14 | +15.80 ± 2.14 | +15.80 ± 2.14 | +15.80 ± 2.14 | +15.80 ± 2.14 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +11.62 ± 2.79 | +15.80 ± 2.13 | +15.80 ± 2.14 | +15.80 ± 2.14 | +15.56 ± 2.41 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -3.95 ± 3.22 | +15.79 ± 2.14 | +15.80 ± 2.14 | +15.80 ± 2.13 | +3.95 ± 5.46 | 0.12 / 0.88 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.33 / 0.11 / 0.56 |
| Layer 0 | -4.92 ± 3.40 | +15.84 ± 2.14 | +14.98 ± 2.00 | +15.30 ± 2.38 | +5.43 ± 5.49 | 0.11 / 0.89 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.44 / 0.09 / 0.47 |
| Embedding | -13.80 ± 2.88 | +15.80 ± 2.14 | +15.80 ± 2.14 | +15.80 ± 2.14 | +15.80 ± 2.14 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 7 (shared verb), 0.56: a word absent from the original 0.56. Most frequent: `upsets` 0.14, `grabs` 0.09, `yanks` 0.09.
- Layer 0 at 7 (shared verb), 0.47: a word absent from the original 0.47. Most frequent: `grabs` 0.08, `upsets` 0.08, `yanks` 0.08.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 13 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.48 ± 1.70 in the original, +24.07 ± 2.67 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.01 |
| Layer 1 | 0.14 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.24 ± 0.10 |
| Layer 0 | 0.15 ± 0.06 | 0.00 ± 0.00 | 0.02 ± 0.03 | -0.01 ± 0.01 | 0.20 ± 0.10 |
| Embedding | 0.35 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_bare_verb_into_adj_offset0](C2_bare_verb_into_adj_offset0.png)

#### C2, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog which pauses touches tiger` -> `pauses which dog kicks who iguana tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog which pauses touches waits` -> `pauses which zany dog touches who iguana waits`.
- M2 is read at position 12 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 13). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.01 ± 2.23 in the original, -15.80 ± 2.14 in the counterfactual. Unpatched raw difference in the original's favour: +16.01 ± 2.23. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.51 ± 0.14, Layer 1 0.50 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): position 7 (shared verb): Layer 1 0.49 ± 0.10.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.86 ± 0.03 in the original, +8.42 ± 0.05 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 0.99 ± 0.01, Layer 1 0.99 ± 0.00, Layer 2 0.99 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 11 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(noun) - logit(adjective)`: +22.13 ± 3.54 in the original, -22.82 ± 3.77 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.06 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.04 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.03 ± 0.02 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.50 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.49 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.71 ± 0.11 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.45 |
| Layer 0 | 0.51 ± 0.14 | 0.00 ± 0.00 | 0.06 ± 0.06 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.99 ± 0.01 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +16.01 ± 2.23 | +16.01 ± 2.23 | +16.01 ± 2.23 | +16.01 ± 2.23 | +16.01 ± 2.23 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +14.09 ± 2.77 | +16.01 ± 2.23 | +16.01 ± 2.23 | +16.01 ± 2.22 | +14.86 ± 2.40 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.03 ± 4.45 | +16.02 ± 2.23 | +16.01 ± 2.23 | +16.01 ± 2.23 | +0.49 ± 3.41 | 0.09 / 0.02 / 0.89 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.55 / 0.45 / 0.00 |
| Layer 0 | -0.14 ± 4.40 | +15.97 ± 2.23 | +14.22 ± 2.97 | +15.96 ± 2.23 | +15.77 ± 2.25 | 0.05 / 0.02 / 0.94 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.78 ± 2.16 | +16.01 ± 2.23 | +16.01 ± 2.23 | +16.01 ± 2.23 | +16.01 ± 2.23 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 3 (swapped word), 0.89: a word absent from the original 0.89. Most frequent: `grabs` 0.12, `rescues` 0.12, `mocks` 0.11.
- Layer 0 at 3 (swapped word), 0.94: a word absent from the original 0.92, another verb of the original's sentence 0.02. Most frequent: `mocks` 0.14 (a word absent from the original), `rescues` 0.09 (a word absent from the original), `upsets` 0.09 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 13 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +24.07 ± 2.67 in the original, -20.48 ± 1.70 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| Layer 0 | -0.02 ± 0.03 | 0.01 ± 0.01 | -0.01 ± 0.02 | 0.01 ± 0.00 | 0.01 ± 0.00 |
| Embedding | 0.06 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_bare_adj_into_verb_offset0](C2_bare_adj_into_verb_offset0.png)

#### C2, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog which pauses touches waits` -> `this pauses which zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog which pauses touches this tiger` -> `this pauses which dog kicks who iguana this tiger touches`.
- M2 is read at position 15 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.78 ± 2.15 in the original, +15.99 ± 2.18 in the counterfactual. Unpatched raw difference in the original's favour: +15.78 ± 2.15. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 0.97 ± 0.03, Layer 0 0.54 ± 0.11, Layer 1 0.52 ± 0.11.
- M2 partial (mean at least 0.2, below 0.5): position 8 (shared verb): Layer 0 0.35 ± 0.19, Layer 1 0.39 ± 0.18.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.46 ± 0.05 in the original, -8.88 ± 0.03 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: -22.64 ± 3.72 in the original, +22.05 ± 3.61 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.14 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 0.14 ± 0.03 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.52 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.39 ± 0.18 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.02 | 0.16 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 |
| Layer 0 | 0.54 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.01 ± 0.02 | 0.35 ± 0.19 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.06 |
| Embedding | 0.97 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.78 ± 2.15 | +15.78 ± 2.15 | +15.78 ± 2.15 | +15.78 ± 2.15 | +15.78 ± 2.15 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +11.50 ± 2.75 | +15.78 ± 2.15 | +15.78 ± 2.15 | +15.78 ± 2.16 | +15.52 ± 2.39 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.68 ± 3.72 | +15.78 ± 2.15 | +15.78 ± 2.15 | +15.77 ± 2.16 | +3.50 ± 5.85 | 0.41 / 0.59 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.23 / 0.05 / 0.72 |
| Layer 0 | -1.43 ± 3.95 | +15.82 ± 2.15 | +15.73 ± 2.07 | +15.60 ± 2.25 | +4.80 ± 5.97 | 0.34 / 0.66 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.36 / 0.06 / 0.58 |
| Embedding | -14.93 ± 2.46 | +15.78 ± 2.15 | +15.78 ± 2.15 | +15.78 ± 2.15 | +15.78 ± 2.15 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 8 (shared verb), 0.72: a word absent from the original 0.72. Most frequent: `yanks` 0.12, `grabs` 0.09, `bites` 0.08.
- Layer 0 at 8 (shared verb), 0.58: a word absent from the original 0.58. Most frequent: `yanks` 0.09, `grabs` 0.06, `watches` 0.06.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.61 ± 1.67 in the original, +23.13 ± 2.46 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.06 ± 0.01 |
| Layer 1 | 0.10 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.25 ± 0.09 |
| Layer 0 | 0.11 ± 0.06 | 0.00 ± 0.00 | 0.02 ± 0.01 | -0.01 ± 0.01 | 0.22 ± 0.10 |
| Embedding | 0.37 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_det_verb_into_adj_offset0](C2_det_verb_into_adj_offset0.png)

#### C2, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog which pauses touches this tiger` -> `this pauses which dog kicks who iguana this tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog which pauses touches waits` -> `this pauses which zany dog touches who iguana waits`.
- M2 is read at position 15 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.99 ± 2.18 in the original, -15.78 ± 2.15 in the counterfactual. Unpatched raw difference in the original's favour: +15.99 ± 2.18. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.54 ± 0.17, Layer 1 0.55 ± 0.17.
- M2 partial (mean at least 0.2, below 0.5): position 8 (shared verb): Layer 1 0.47 ± 0.11.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.88 ± 0.03 in the original, +8.46 ± 0.05 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.98 ± 0.01, Layer 1 0.99 ± 0.00, Layer 2 0.99 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: +22.05 ± 3.61 in the original, -22.64 ± 3.72 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.05 ± 0.02 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.55 ± 0.17 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.47 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.73 ± 0.10 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.36 |
| Layer 0 | 0.54 ± 0.17 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 0.99 ± 0.01 | -0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.99 ± 2.18 | +15.99 ± 2.18 | +15.99 ± 2.18 | +15.99 ± 2.18 | +15.99 ± 2.18 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +14.64 ± 2.60 | +16.01 ± 2.18 | +15.99 ± 2.18 | +15.99 ± 2.18 | +15.32 ± 2.25 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -1.41 ± 5.44 | +16.01 ± 2.18 | +15.99 ± 2.18 | +15.99 ± 2.18 | +0.91 ± 3.79 | 0.08 / 0.09 / 0.83 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.64 / 0.36 / 0.00 |
| Layer 0 | -1.18 ± 5.52 | +15.99 ± 2.17 | +15.93 ± 2.23 | +15.97 ± 2.17 | +15.47 ± 2.31 | 0.06 / 0.06 / 0.88 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.75 ± 2.16 | +15.99 ± 2.18 | +15.99 ± 2.18 | +15.99 ± 2.18 | +15.99 ± 2.18 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 4 (swapped word), 0.83: a word absent from the original 0.80, another verb of the original's sentence 0.03. Most frequent: `rescues` 0.11 (a word absent from the original), `yanks` 0.11 (a word absent from the original), `joins` 0.09 (a word absent from the original).
- Layer 0 at 4 (swapped word), 0.88: a word absent from the original 0.83, another verb of the original's sentence 0.05. Most frequent: `yanks` 0.14 (a word absent from the original), `upsets` 0.08 (a word absent from the original), `bites` 0.06 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +23.13 ± 2.46 in the original, -20.61 ± 1.67 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.04 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_det_adj_into_verb_offset0](C2_det_adj_into_verb_offset0.png)

### C3: the shared verb closes relative clause 2 / matrix clause

Adjective sentence F032 `N [_ V N [N V _]] V` with an adjective, verb sentence F039 `N [_ V N [_ V N]] V N`.

#### C3, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- M2 is read at position 12 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 11). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.53 ± 1.91 in the original, +15.82 ± 2.05 in the counterfactual. Unpatched raw difference in the original's favour: +15.53 ± 1.91. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.63 ± 0.11, Layer 1 0.53 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): position 8 (shared verb): Layer 0 0.49 ± 0.11, Layer 1 0.48 ± 0.12.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.32 ± 0.05 in the original, -8.94 ± 0.03 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: -22.16 ± 4.28 in the original, +21.86 ± 4.11 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.13 ± 0.06 | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.21 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.53 ± 0.13 | 0.00 ± 0.00 | 0.48 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.04 ± 0.01 | 0.05 ± 0.03 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.63 ± 0.11 | 0.00 ± 0.00 | 0.49 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.05 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.53 ± 1.91 | +15.53 ± 1.91 | +15.53 ± 1.91 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +11.42 ± 2.62 | +15.52 ± 1.89 | +15.26 ± 2.25 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -1.20 ± 4.20 | +15.52 ± 1.89 | +0.64 ± 3.64 | 0.41 / 0.59 / 0.00 | 1.00 / 0.00 / 0.00 | 0.03 / 0.02 / 0.95 |
| Layer 0 | -4.32 ± 3.53 | +15.50 ± 1.88 | +0.28 ± 3.52 | 0.11 / 0.89 / 0.00 | 1.00 / 0.00 / 0.00 | 0.02 / 0.02 / 0.97 |
| Embedding | -15.82 ± 2.09 | +15.53 ± 1.91 | +15.53 ± 1.91 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 8 (shared verb), 0.95: another verb of the original's sentence 0.69, a word absent from the original 0.27. Most frequent: `watches` 0.12 (a word absent from the original), `bites` 0.09 (another verb of the original's sentence), `follows` 0.09 (a word absent from the original).
- Layer 0 at 8 (shared verb), 0.97: another verb of the original's sentence 0.72, a word absent from the original 0.25. Most frequent: `watches` 0.11 (a word absent from the original), `bites` 0.09 (another verb of the original's sentence), `follows` 0.09 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.42 ± 1.65 in the original, +23.34 ± 2.39 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.02 ± 0.03 |
| Layer 1 | 0.11 ± 0.07 | 0.00 ± 0.00 | 0.26 ± 0.08 |
| Layer 0 | 0.14 ± 0.07 | 0.00 ± 0.00 | 0.28 ± 0.08 |
| Embedding | 0.40 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_bare_verb_into_adj_offset0](C3_bare_verb_into_adj_offset0.png)

#### C3, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- M2 is read at position 11 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.82 ± 2.05 in the original, -15.53 ± 1.91 in the counterfactual. Unpatched raw difference in the original's favour: +15.82 ± 2.05. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 0.99 ± 0.01, Layer 0 0.51 ± 0.12, Layer 1 0.53 ± 0.13; position 8 (shared verb): Layer 1 0.52 ± 0.15.
- M2 partial (mean at least 0.2, below 0.5): position 8 (shared verb): Layer 0 0.38 ± 0.12.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.94 ± 0.03 in the original, +8.32 ± 0.05 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: +21.86 ± 4.11 in the original, -22.16 ± 4.28 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.05 ± 0.04 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.20 ± 0.04 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.53 ± 0.13 | 0.00 ± 0.00 | 0.52 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.95 ± 0.03 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.55 |
| Layer 0 | 0.51 ± 0.12 | 0.00 ± 0.00 | 0.38 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.00 | -0.05 ± 0.02 | 0.00 ± 0.00 | 0.17 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 11 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.82 ± 2.05 | +15.82 ± 2.05 | +15.82 ± 2.05 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +14.10 ± 2.06 | +15.82 ± 2.05 | +15.41 ± 2.13 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.93 ± 4.08 | +15.83 ± 2.05 | -0.58 ± 4.62 | 0.00 / 0.02 / 0.98 | 1.00 / 0.00 / 0.00 | 0.45 / 0.55 / 0.00 |
| Layer 0 | -0.27 ± 3.78 | +15.82 ± 2.04 | +4.07 ± 3.76 | 0.02 / 0.02 / 0.97 | 1.00 / 0.00 / 0.00 | 0.83 / 0.17 / 0.00 |
| Embedding | -15.33 ± 1.95 | +15.82 ± 2.05 | +15.82 ± 2.05 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 6 (swapped word), 0.98: another verb of the original's sentence 0.70, a word absent from the original 0.28. Most frequent: `drags` 0.11 (another verb of the original's sentence), `admires` 0.09 (another verb of the original's sentence), `bites` 0.08 (another verb of the original's sentence).
- Layer 0 at 6 (swapped word), 0.97: another verb of the original's sentence 0.70, a word absent from the original 0.27. Most frequent: `admires` 0.12 (another verb of the original's sentence), `drags` 0.09 (another verb of the original's sentence), `bites` 0.08 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +23.34 ± 2.39 in the original, -20.42 ± 1.65 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.02 ± 0.02 |
| Layer 0 | 0.04 ± 0.01 | 0.00 ± 0.01 | 0.03 ± 0.02 |
| Embedding | 0.07 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_bare_adj_into_verb_offset0](C3_bare_adj_into_verb_offset0.png)

#### C3, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who lifts the dog which zany tiger touches waits` -> `this the zany tiger touches which dog lifts who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar` -> `this the tiger kicks which dog lifts who iguana the jaguar touches`.
- M2 is read at position 16 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.72 ± 1.92 in the original, +16.01 ± 2.13 in the counterfactual. Unpatched raw difference in the original's favour: +15.72 ± 1.92. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.59 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): position 8 (swapped word): Layer 1 0.42 ± 0.13; position 10 (shared verb): Layer 0 0.49 ± 0.11, Layer 1 0.48 ± 0.11.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.40 ± 0.05 in the original, -8.89 ± 0.03 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(noun) - logit(adjective)`: -23.06 ± 4.17 in the original, +23.17 ± 4.28 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.15 ± 0.05 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.19 ± 0.04 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.42 ± 0.13 | 0.00 ± 0.00 | 0.48 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.02 ± 0.01 | 0.06 ± 0.04 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.59 ± 0.13 | 0.00 ± 0.00 | 0.49 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.04 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.72 ± 1.92 | +15.72 ± 1.92 | +15.72 ± 1.92 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +11.12 ± 2.52 | +15.70 ± 1.90 | +15.04 ± 2.28 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +2.37 ± 4.27 | +15.71 ± 1.90 | +0.51 ± 3.54 | 0.70 / 0.30 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 0 | -3.20 ± 4.32 | +15.74 ± 1.90 | +0.33 ± 3.54 | 0.28 / 0.72 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Embedding | -16.06 ± 2.15 | +15.72 ± 1.92 | +15.72 ± 1.92 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 10 (shared verb), 1.00: another verb of the original's sentence 1.00. Most frequent: `drags` 0.11, `pushes` 0.09, `admires` 0.08.
- Layer 0 at 10 (shared verb), 1.00: another verb of the original's sentence 1.00. Most frequent: `drags` 0.11, `pushes` 0.09, `admires` 0.08.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.31 ± 1.66 in the original, +22.49 ± 2.37 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.01 ± 0.02 | 0.00 ± 0.00 | -0.01 ± 0.02 |
| Layer 1 | 0.07 ± 0.06 | 0.00 ± 0.00 | 0.28 ± 0.06 |
| Layer 0 | 0.13 ± 0.08 | 0.00 ± 0.00 | 0.29 ± 0.06 |
| Embedding | 0.41 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_det_verb_into_adj_offset0](C3_det_verb_into_adj_offset0.png)

#### C3, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar` -> `this the tiger kicks which dog lifts who iguana the jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who lifts the dog which zany tiger touches waits` -> `this the zany tiger touches which dog lifts who iguana waits`.
- M2 is read at position 16 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.01 ± 2.13 in the original, -15.72 ± 1.92 in the counterfactual. Unpatched raw difference in the original's favour: +16.01 ± 2.13. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.52 ± 0.13, Layer 1 0.52 ± 0.12; position 10 (shared verb): Layer 1 0.62 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): position 10 (shared verb): Layer 0 0.38 ± 0.13.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.89 ± 0.03 in the original, +8.40 ± 0.05 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 15 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: +23.17 ± 4.28 in the original, -23.06 ± 4.17 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.05 ± 0.04 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.14 ± 0.04 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.52 ± 0.12 | 0.00 ± 0.00 | 0.62 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.91 ± 0.05 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.77 |
| Layer 0 | 0.52 ± 0.13 | 0.00 ± 0.00 | 0.38 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.00 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.20 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.01 ± 2.13 | +16.01 ± 2.13 | +16.01 ± 2.13 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +14.56 ± 2.13 | +16.02 ± 2.13 | +15.73 ± 2.17 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.59 ± 3.81 | +16.02 ± 2.13 | -3.66 ± 4.47 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.23 / 0.77 / 0.00 |
| Layer 0 | -0.55 ± 3.97 | +16.01 ± 2.13 | +3.96 ± 4.44 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.80 / 0.20 / 0.00 |
| Embedding | -15.73 ± 1.95 | +16.01 ± 2.13 | +16.01 ± 2.13 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 8 (swapped word), 1.00: another verb of the original's sentence 0.97, a word absent from the original 0.03. Most frequent: `drags` 0.11 (another verb of the original's sentence), `admires` 0.08 (another verb of the original's sentence), `pushes` 0.08 (another verb of the original's sentence).
- Layer 0 at 8 (swapped word), 1.00: another verb of the original's sentence 0.92, a word absent from the original 0.08. Most frequent: `drags` 0.11 (another verb of the original's sentence), `admires` 0.08 (another verb of the original's sentence), `pushes` 0.08 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 17 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +22.49 ± 2.37 in the original, -20.31 ± 1.66 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| Layer 0 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| Embedding | 0.05 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_det_adj_into_verb_offset0](C3_det_adj_into_verb_offset0.png)

### C4: the shared verb closes relative clause 2 / relative clause 1; on the subject

Adjective sentence F034 `N [N [N V _] V _] V` with an adjective, verb sentence F033 `N [N [_ V N] V _] V`.

#### C4, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who dog which zany tiger touches admires waits` -> `zany tiger touches which dog admires who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who dog which kicks tiger touches waits` -> `tiger kicks which dog touches who iguana waits`.
- M2 is read at position 12 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 10). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.85 ± 1.96 in the original, +15.43 ± 2.09 in the counterfactual. Unpatched raw difference in the original's favour: +15.85 ± 1.96. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 5 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.84 ± 0.08, Layer 1 0.86 ± 0.08.
- M2 partial (mean at least 0.2, below 0.5): position 7 (shared verb): Layer 0 0.38 ± 0.10, Layer 1 0.38 ± 0.10.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(noun) - logit(adjective)`: -21.95 ± 4.31 in the original, +23.82 ± 4.27 in the counterfactual.

| Site | M2 at 5 (swapped word) | M2 at 6 | M2 at 7 (shared verb) | M0 at 5 (swapped word) | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.15 ± 0.06 | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.20 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.86 ± 0.08 | 0.00 ± 0.00 | 0.38 ± 0.10 | 0.98 ± 0.03 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.84 ± 0.08 | 0.00 ± 0.00 | 0.38 ± 0.10 | 0.99 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 5 (swapped word) | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 5 (swapped word) | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.85 ± 1.96 | +15.85 ± 1.96 | +15.85 ± 1.96 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +11.25 ± 2.70 | +15.87 ± 1.96 | +15.03 ± 2.04 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -10.99 ± 3.23 | +15.85 ± 1.96 | +3.96 ± 3.12 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.44 / 0.00 / 0.56 |
| Layer 0 | -10.40 ± 3.06 | +15.86 ± 1.96 | +4.10 ± 3.07 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.44 / 0.00 / 0.56 |
| Embedding | -15.58 ± 2.17 | +15.85 ± 1.96 | +15.85 ± 1.96 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 7 (shared verb), 0.56: a word absent from the original 0.34, another verb of the original's sentence 0.22. Most frequent: `bites` 0.08 (a word absent from the original), `watches` 0.08 (a word absent from the original), `sees` 0.06 (a word absent from the original).
- Layer 0 at 7 (shared verb), 0.56: a word absent from the original 0.36, another verb of the original's sentence 0.20. Most frequent: `bites` 0.11 (a word absent from the original), `watches` 0.08 (a word absent from the original), `joins` 0.05 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.51 ± 1.63 in the original, +23.27 ± 2.46 in the counterfactual.

| Site | Relativizer measurement at 5 (swapped word) | at 6 | at 7 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.07 ± 0.03 |
| Layer 1 | 0.24 ± 0.08 | 0.00 ± 0.00 | 0.12 ± 0.06 |
| Layer 0 | 0.22 ± 0.07 | 0.00 ± 0.00 | 0.12 ± 0.06 |
| Embedding | 0.38 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_bare_verb_into_adj_offset0](C4_bare_verb_into_adj_offset0.png)

#### C4, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who dog which kicks tiger touches waits` -> `tiger kicks which dog touches who iguana waits`.
- Pair 0, counterfactual (adjective sentence): `iguana who dog which zany tiger touches admires waits` -> `zany tiger touches which dog admires who iguana waits`.
- M2 is read at position 10 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.43 ± 2.09 in the original, -15.85 ± 1.96 in the counterfactual. Unpatched raw difference in the original's favour: +15.43 ± 2.09. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 5 (swapped word): Embedding 0.99 ± 0.01, Layer 0 0.66 ± 0.11, Layer 1 0.72 ± 0.09.
- M2 partial (mean at least 0.2, below 0.5): none.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 9 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: +23.82 ± 4.27 in the original, -21.95 ± 4.31 in the counterfactual.

| Site | M2 at 5 (swapped word) | M2 at 6 | M2 at 7 (shared verb) | M0 at 5 (swapped word) | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.08 ± 0.05 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.23 ± 0.03 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.72 ± 0.09 | 0.00 ± 0.00 | 0.13 ± 0.08 | 1.00 ± 0.00 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.66 ± 0.11 | 0.00 ± 0.00 | 0.10 ± 0.06 | 1.01 ± 0.00 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.00 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 10 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 5 (swapped word) | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 5 (swapped word) | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.43 ± 2.09 | +15.43 ± 2.09 | +15.43 ± 2.09 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +12.99 ± 2.30 | +15.44 ± 2.09 | +14.92 ± 2.07 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -7.08 ± 2.87 | +15.42 ± 2.08 | +11.34 ± 3.21 | 0.00 / 0.83 / 0.17 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -5.29 ± 3.24 | +15.42 ± 2.08 | +12.30 ± 2.66 | 0.00 / 0.64 / 0.36 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.68 ± 1.98 | +15.43 ± 2.09 | +15.43 ± 2.09 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 5 (swapped word), 0.17: a word absent from the original 0.17. Most frequent: `touches` 0.05, `bites` 0.03, `sees` 0.03.
- Layer 0 at 5 (swapped word), 0.36: a word absent from the original 0.36. Most frequent: `bites` 0.08, `watches` 0.08, `joins` 0.03.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +23.27 ± 2.46 in the original, -19.51 ± 1.63 in the counterfactual.

| Site | Relativizer measurement at 5 (swapped word) | at 6 | at 7 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.03 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 |
| Layer 0 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.07 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_bare_adj_into_verb_offset0](C4_bare_adj_into_verb_offset0.png)

#### C4, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who the dog which zany tiger touches admires waits` -> `this the zany tiger touches which dog admires who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who the dog which kicks tiger touches waits` -> `this the tiger kicks which dog touches who iguana waits`.
- M2 is read at position 16 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.82 ± 2.10 in the original, +15.87 ± 2.14 in the counterfactual. Unpatched raw difference in the original's favour: +15.82 ± 2.10. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.79 ± 0.10, Layer 1 0.73 ± 0.11.
- M2 partial (mean at least 0.2, below 0.5): position 9 (shared verb): Layer 0 0.29 ± 0.11, Layer 1 0.32 ± 0.11.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: -23.24 ± 4.33 in the original, +24.33 ± 4.31 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.16 ± 0.05 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.19 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.73 ± 0.11 | 0.00 ± 0.00 | 0.32 ± 0.11 | 0.98 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.79 ± 0.10 | 0.00 ± 0.00 | 0.29 ± 0.11 | 0.99 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.82 ± 2.10 | +15.82 ± 2.10 | +15.82 ± 2.10 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +10.91 ± 2.66 | +15.83 ± 2.11 | +15.20 ± 2.18 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -7.40 ± 3.80 | +15.83 ± 2.11 | +5.68 ± 3.36 | 0.02 / 0.98 / 0.00 | 1.00 / 0.00 / 0.00 | 0.28 / 0.00 / 0.72 |
| Layer 0 | -9.14 ± 3.55 | +15.83 ± 2.10 | +6.70 ± 3.29 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.72 / 0.00 / 0.28 |
| Embedding | -15.93 ± 2.16 | +15.82 ± 2.10 | +15.82 ± 2.10 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 9 (shared verb), 0.72: another verb of the original's sentence 0.67, a word absent from the original 0.05. Most frequent: `grabs` 0.08 (another verb of the original's sentence), `admires` 0.06 (another verb of the original's sentence), `joins` 0.06 (another verb of the original's sentence).
- Layer 0 at 9 (shared verb), 0.28: another verb of the original's sentence 0.22, a word absent from the original 0.06. Most frequent: `bites` 0.03 (another verb of the original's sentence), `grabs` 0.03 (another verb of the original's sentence), `visits` 0.03 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.18 ± 1.63 in the original, +22.90 ± 2.44 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.03 ± 0.03 |
| Layer 1 | 0.18 ± 0.08 | 0.00 ± 0.00 | 0.07 ± 0.08 |
| Layer 0 | 0.21 ± 0.08 | 0.00 ± 0.00 | 0.09 ± 0.09 |
| Embedding | 0.39 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_det_verb_into_adj_offset0](C4_det_verb_into_adj_offset0.png)

#### C4, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who the dog which kicks tiger touches waits` -> `this the tiger kicks which dog touches who iguana waits`.
- Pair 0, counterfactual (adjective sentence): `this iguana who the dog which zany tiger touches admires waits` -> `this the zany tiger touches which dog admires who iguana waits`.
- M2 is read at position 14 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.87 ± 2.14 in the original, -15.82 ± 2.10 in the counterfactual. Unpatched raw difference in the original's favour: +15.87 ± 2.14. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.72 ± 0.08, Layer 1 0.78 ± 0.09.
- M2 partial (mean at least 0.2, below 0.5): position 9 (shared verb): Layer 1 0.25 ± 0.12.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: +24.33 ± 4.31 in the original, -23.24 ± 4.33 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.11 ± 0.05 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.21 ± 0.03 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.78 ± 0.09 | 0.00 ± 0.00 | 0.25 ± 0.12 | 1.00 ± 0.00 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.72 ± 0.08 | 0.00 ± 0.00 | 0.15 ± 0.08 | 1.00 ± 0.00 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.87 ± 2.14 | +15.87 ± 2.14 | +15.87 ± 2.14 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +12.45 ± 2.35 | +15.87 ± 2.14 | +15.28 ± 2.12 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -8.80 ± 2.90 | +15.85 ± 2.14 | +8.01 ± 4.10 | 0.00 / 0.97 / 0.03 | 1.00 / 0.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| Layer 0 | -7.03 ± 2.79 | +15.86 ± 2.14 | +11.15 ± 3.27 | 0.00 / 0.73 / 0.27 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.79 ± 2.13 | +15.87 ± 2.14 | +15.87 ± 2.14 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 0 at 7 (swapped word), 0.27: a word absent from the original 0.27. Most frequent: `calmly` 0.08, `lazily` 0.03, `boldly` 0.02.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +22.90 ± 2.44 in the original, -19.18 ± 1.63 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.06 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_det_adj_into_verb_offset0](C4_det_adj_into_verb_offset0.png)

### C5: the shared verb closes relative clause 2 / relative clause 1; on the object

Adjective sentence F050 `N V N [N [N V _] V _]` with an adjective, verb sentence F049 `N V N [N [_ V N] V _]`.

#### C5, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana lifts dog who tiger which zany jaguar touches admires` -> `iguana zany jaguar touches which tiger admires who dog lifts`.
- Pair 0, counterfactual (verb sentence): `iguana lifts dog who tiger which kicks jaguar touches` -> `iguana jaguar kicks which tiger touches who dog lifts`.
- M2 is read at position 14 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.46 ± 2.11 in the original, +15.79 ± 2.06 in the counterfactual. Unpatched raw difference in the original's favour: +15.46 ± 2.11. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 0.96 ± 0.03, Layer 0 0.71 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 7 (swapped word): Layer 1 0.43 ± 0.13; position 9 (shared verb): Layer 0 0.29 ± 0.13, Layer 1 0.32 ± 0.13.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(noun) - logit(adjective)`: -19.72 ± 3.44 in the original, +22.09 ± 3.86 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.09 ± 0.04 | 0.00 ± 0.00 | 0.04 ± 0.04 | 0.38 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.43 ± 0.13 | 0.00 ± 0.00 | 0.32 ± 0.13 | 0.99 ± 0.02 | -0.05 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.71 ± 0.12 | 0.00 ± 0.00 | 0.29 ± 0.13 | 1.01 ± 0.02 | -0.05 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Embedding | 0.96 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.46 ± 2.11 | +15.46 ± 2.11 | +15.46 ± 2.11 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +12.54 ± 2.53 | +15.47 ± 2.11 | +14.32 ± 2.34 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +1.95 ± 4.31 | +15.47 ± 2.11 | +5.48 ± 3.98 | 0.66 / 0.34 / 0.00 | 1.00 / 0.00 / 0.00 | 0.38 / 0.00 / 0.62 |
| Layer 0 | -6.89 ± 4.28 | +15.45 ± 2.12 | +6.21 ± 3.90 | 0.06 / 0.94 / 0.00 | 1.00 / 0.00 / 0.00 | 0.30 / 0.00 / 0.70 |
| Embedding | -14.43 ± 2.16 | +15.46 ± 2.11 | +15.46 ± 2.11 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 9 (shared verb), 0.62: another verb of the original's sentence 0.45, a word absent from the original 0.17. Most frequent: `bites` 0.06 (a word absent from the original), `drags` 0.06 (another verb of the original's sentence), `rescues` 0.06 (another verb of the original's sentence).
- Layer 0 at 9 (shared verb), 0.70: another verb of the original's sentence 0.64, a word absent from the original 0.06. Most frequent: `drags` 0.09 (another verb of the original's sentence), `rescues` 0.08 (another verb of the original's sentence), `chases` 0.06 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.09 ± 1.66 in the original, +22.99 ± 2.34 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.07 ± 0.02 |
| Layer 1 | 0.08 ± 0.06 | 0.00 ± 0.00 | 0.24 ± 0.08 |
| Layer 0 | 0.20 ± 0.08 | 0.00 ± 0.00 | 0.22 ± 0.07 |
| Embedding | 0.49 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_bare_verb_into_adj_offset0](C5_bare_verb_into_adj_offset0.png)

#### C5, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana lifts dog who tiger which kicks jaguar touches` -> `iguana jaguar kicks which tiger touches who dog lifts`.
- Pair 0, counterfactual (adjective sentence): `iguana lifts dog who tiger which zany jaguar touches admires` -> `iguana zany jaguar touches which tiger admires who dog lifts`.
- M2 is read at position 12 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.79 ± 2.06 in the original, -15.46 ± 2.11 in the counterfactual. Unpatched raw difference in the original's favour: +15.79 ± 2.06. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.87 ± 0.09, Layer 1 0.80 ± 0.11; position 9 (shared verb): Layer 1 0.57 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): position 9 (shared verb): Layer 0 0.30 ± 0.13.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: +22.09 ± 3.86 in the original, -19.72 ± 3.44 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.08 ± 0.05 | 0.00 ± 0.00 | 0.04 ± 0.03 | 0.42 ± 0.07 | -0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.80 ± 0.11 | 0.00 ± 0.00 | 0.57 ± 0.14 | 1.05 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.69 |
| Layer 0 | 0.87 ± 0.09 | 0.00 ± 0.00 | 0.30 ± 0.13 | 1.05 ± 0.02 | 0.00 ± 0.02 | 0.00 ± 0.01 | 0.08 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.79 ± 2.06 | +15.79 ± 2.06 | +15.79 ± 2.06 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +13.26 ± 2.32 | +15.79 ± 2.06 | +14.51 ± 2.15 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -9.29 ± 3.41 | +15.76 ± 2.07 | -2.11 ± 4.46 | 0.00 / 0.91 / 0.09 | 1.00 / 0.00 / 0.00 | 0.31 / 0.69 / 0.00 |
| Layer 0 | -11.35 ± 3.06 | +15.79 ± 2.07 | +6.41 ± 4.27 | 0.00 / 0.97 / 0.03 | 1.00 / 0.00 / 0.00 | 0.92 / 0.08 / 0.00 |
| Embedding | -15.34 ± 2.13 | +15.79 ± 2.06 | +15.79 ± 2.06 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 7 (swapped word), 0.09: a word absent from the original 0.08, another verb of the original's sentence 0.02. Most frequent: `drags` 0.02 (another verb of the original's sentence), `rescues` 0.02 (a word absent from the original), `urgently` 0.02 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +22.99 ± 2.34 in the original, -20.09 ± 1.66 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| Layer 1 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| Layer 0 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| Embedding | 0.07 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_bare_adj_into_verb_offset0](C5_bare_adj_into_verb_offset0.png)

#### C5, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana lifts the dog who this tiger which zany jaguar touches admires` -> `this iguana the this zany jaguar touches which tiger admires who dog lifts`.
- Pair 0, counterfactual (verb sentence): `this iguana lifts the dog who this tiger which kicks jaguar touches` -> `this iguana the this jaguar kicks which tiger touches who dog lifts`.
- M2 is read at position 20 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 18). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.62 ± 2.03 in the original, +15.93 ± 2.08 in the counterfactual. Unpatched raw difference in the original's favour: +15.62 ± 2.03. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 10 (swapped word): Embedding 0.99 ± 0.01, Layer 0 0.83 ± 0.09, Layer 1 0.56 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): position 12 (shared verb): Layer 0 0.23 ± 0.12, Layer 1 0.32 ± 0.12.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 18 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: -22.62 ± 3.71 in the original, +23.25 ± 3.90 in the counterfactual.

| Site | M2 at 10 (swapped word) | M2 at 11 | M2 at 12 (shared verb) | M0 at 10 (swapped word) | M0 at 11 | M0 at 12 (shared verb) | Flip rate at 12 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.16 ± 0.06 | 0.00 ± 0.00 | 0.07 ± 0.05 | 0.18 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.56 ± 0.14 | 0.00 ± 0.00 | 0.32 ± 0.12 | 0.98 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.83 ± 0.09 | 0.00 ± 0.00 | 0.23 ± 0.12 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 20 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 10 (swapped word) | Raw difference at 11 | Raw difference at 12 (shared verb) | Top prediction at 10 (swapped word) | Top prediction at 11 | Top prediction at 12 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.62 ± 2.03 | +15.62 ± 2.03 | +15.62 ± 2.03 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +10.71 ± 2.75 | +15.62 ± 2.03 | +13.46 ± 2.59 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -2.04 ± 4.75 | +15.62 ± 2.03 | +5.52 ± 3.64 | 0.27 / 0.73 / 0.00 | 1.00 / 0.00 / 0.00 | 0.39 / 0.02 / 0.59 |
| Layer 0 | -10.67 ± 3.54 | +15.63 ± 2.05 | +8.18 ± 3.60 | 0.02 / 0.98 / 0.00 | 1.00 / 0.00 / 0.00 | 0.62 / 0.00 / 0.38 |
| Embedding | -15.50 ± 2.05 | +15.62 ± 2.03 | +15.62 ± 2.03 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 12 (shared verb), 0.59: another verb of the original's sentence 0.36, a word absent from the original 0.23. Most frequent: `yanks` 0.08 (another verb of the original's sentence), `bites` 0.06 (a word absent from the original), `watches` 0.06 (another verb of the original's sentence).
- Layer 0 at 12 (shared verb), 0.38: another verb of the original's sentence 0.36, a word absent from the original 0.02. Most frequent: `bites` 0.05 (another verb of the original's sentence), `chases` 0.05 (another verb of the original's sentence), `drags` 0.03 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 20 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.95 ± 1.64 in the original, +23.05 ± 2.43 in the counterfactual.

| Site | Relativizer measurement at 10 (swapped word) | at 11 | at 12 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.10 ± 0.02 |
| Layer 1 | 0.12 ± 0.07 | 0.00 ± 0.00 | 0.22 ± 0.07 |
| Layer 0 | 0.26 ± 0.07 | 0.00 ± 0.00 | 0.16 ± 0.07 |
| Embedding | 0.40 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_det_verb_into_adj_offset0](C5_det_verb_into_adj_offset0.png)

#### C5, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana lifts the dog who this tiger which kicks jaguar touches` -> `this iguana the this jaguar kicks which tiger touches who dog lifts`.
- Pair 0, counterfactual (adjective sentence): `this iguana lifts the dog who this tiger which zany jaguar touches admires` -> `this iguana the this zany jaguar touches which tiger admires who dog lifts`.
- M2 is read at position 18 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 20). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.93 ± 2.08 in the original, -15.62 ± 2.03 in the counterfactual. Unpatched raw difference in the original's favour: +15.93 ± 2.08. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 10 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.91 ± 0.08, Layer 1 0.83 ± 0.10.
- M2 partial (mean at least 0.2, below 0.5): position 12 (shared verb): Layer 1 0.44 ± 0.15.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(noun) - logit(adjective)`: +23.25 ± 3.90 in the original, -22.62 ± 3.71 in the counterfactual.

| Site | M2 at 10 (swapped word) | M2 at 11 | M2 at 12 (shared verb) | M0 at 10 (swapped word) | M0 at 11 | M0 at 12 (shared verb) | Flip rate at 12 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.10 ± 0.04 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.24 ± 0.04 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.83 ± 0.10 | 0.00 ± 0.00 | 0.44 ± 0.15 | 1.00 ± 0.00 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.30 |
| Layer 0 | 0.91 ± 0.08 | 0.00 ± 0.00 | 0.18 ± 0.09 | 1.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.02 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 18 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 10 (swapped word) | Raw difference at 11 | Raw difference at 12 (shared verb) | Top prediction at 10 (swapped word) | Top prediction at 11 | Top prediction at 12 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.93 ± 2.08 | +15.93 ± 2.08 | +15.93 ± 2.08 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +12.92 ± 2.21 | +15.93 ± 2.07 | +15.41 ± 2.12 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -10.05 ± 3.12 | +15.92 ± 2.07 | +2.00 ± 4.90 | 0.00 / 0.94 / 0.06 | 1.00 / 0.00 / 0.00 | 0.70 / 0.30 / 0.00 |
| Layer 0 | -12.72 ± 2.78 | +15.93 ± 2.07 | +10.43 ± 3.59 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| Embedding | -15.67 ± 2.04 | +15.93 ± 2.08 | +15.93 ± 2.08 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 10 (swapped word), 0.06: a word absent from the original 0.06. Most frequent: `escorts` 0.02, `lazily` 0.02, `urgently` 0.02.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 20). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +23.05 ± 2.43 in the original, -20.95 ± 1.64 in the counterfactual.

| Site | Relativizer measurement at 10 (swapped word) | at 11 | at 12 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.01 |
| Layer 0 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| Embedding | 0.05 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_det_adj_into_verb_offset0](C5_det_adj_into_verb_offset0.png)

### C1-trained: the shared verb closes relative clause 1 / matrix clause; as C1, inside (1,2)

Adjective sentence F081 `N [N V _] V N [_ V N [_ V]]` with an adjective, verb sentence F079 `N [_ V N] V N [_ V N [_ V]]`.

#### C1-trained, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog touches watches tiger which pushes jaguar who waits` -> `zany dog touches who iguana waits who jaguar pushes which tiger watches`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog touches tiger which pushes jaguar who waits` -> `dog kicks who iguana waits who jaguar pushes which tiger touches`.
- M2 is read at position 15 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 13). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.82 ± 1.94 in the original, +15.77 ± 2.19 in the counterfactual. Unpatched raw difference in the original's favour: +15.82 ± 1.94. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.99 ± 0.01, Layer 0 0.70 ± 0.09, Layer 1 0.85 ± 0.05.
- M2 partial (mean at least 0.2, below 0.5): position 5 (shared verb): Layer 0 0.49 ± 0.13, Layer 1 0.49 ± 0.13.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +10.13 ± 0.08 in the original, -8.94 ± 0.03 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: -22.52 ± 3.74 in the original, +22.75 ± 3.60 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.16 ± 0.05 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.15 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.85 ± 0.05 | 0.00 ± 0.00 | 0.49 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.70 ± 0.09 | 0.00 ± 0.01 | 0.49 ± 0.13 | 0.02 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.82 ± 1.94 | +15.82 ± 1.94 | +15.82 ± 1.94 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +10.78 ± 2.44 | +15.82 ± 1.94 | +15.15 ± 2.09 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -10.93 ± 2.47 | +15.83 ± 1.94 | +0.43 ± 4.10 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.06 / 0.02 / 0.92 |
| Layer 0 | -6.17 ± 3.04 | +15.77 ± 1.86 | +0.26 ± 3.93 | 0.02 / 0.98 / 0.00 | 1.00 / 0.00 / 0.00 | 0.02 / 0.02 / 0.97 |
| Embedding | -15.56 ± 2.17 | +15.82 ± 1.94 | +15.82 ± 1.94 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 5 (shared verb), 0.92: a word absent from the original 0.81, another verb of the original's sentence 0.11. Most frequent: `joins` 0.11 (a word absent from the original), `nicely` 0.09 (a word absent from the original), `mocks` 0.08 (a word absent from the original).
- Layer 0 at 5 (shared verb), 0.97: a word absent from the original 0.94, another verb of the original's sentence 0.03. Most frequent: `nicely` 0.12 (a word absent from the original), `joins` 0.09 (a word absent from the original), `escorts` 0.05 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.04 ± 1.63 in the original, +24.79 ± 2.95 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.01 |
| Layer 1 | 0.25 ± 0.06 | 0.00 ± 0.00 | 0.40 ± 0.07 |
| Layer 0 | 0.16 ± 0.06 | 0.01 ± 0.01 | 0.43 ± 0.06 |
| Embedding | 0.38 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_bare_verb_into_adj_offset0](C1-trained_bare_verb_into_adj_offset0.png)

#### C1-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog touches tiger which pushes jaguar who waits` -> `dog kicks who iguana waits who jaguar pushes which tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog touches watches tiger which pushes jaguar who waits` -> `zany dog touches who iguana waits who jaguar pushes which tiger watches`.
- M2 is read at position 13 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.77 ± 2.19 in the original, -15.82 ± 1.94 in the counterfactual. Unpatched raw difference in the original's favour: +15.77 ± 2.19. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.96 ± 0.05.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 0 0.49 ± 0.13, Layer 1 0.50 ± 0.13.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.94 ± 0.03 in the original, +10.13 ± 0.08 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 0 0.99 ± 0.01, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: +22.75 ± 3.60 in the original, -22.52 ± 3.74 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.04 ± 0.03 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.22 ± 0.04 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.50 ± 0.13 | 0.00 ± 0.00 | 0.19 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.98 ± 0.01 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.49 ± 0.13 | 0.00 ± 0.00 | 0.20 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 1.00 ± 0.00 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Embedding | 0.96 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 13 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.77 ± 2.19 | +15.77 ± 2.19 | +15.77 ± 2.19 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +14.42 ± 2.24 | +15.78 ± 2.19 | +15.49 ± 2.17 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +0.04 ± 4.11 | +15.77 ± 2.19 | +9.81 ± 2.55 | 0.03 / 0.05 / 0.92 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | +0.36 ± 3.99 | +15.76 ± 2.19 | +9.63 ± 2.78 | 0.03 / 0.03 / 0.94 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -14.38 ± 2.27 | +15.77 ± 2.19 | +15.77 ± 2.19 | 0.00 / 0.98 / 0.02 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 3 (swapped word), 0.92: a word absent from the original 0.89, another verb of the original's sentence 0.03. Most frequent: `grabs` 0.09 (a word absent from the original), `ignores` 0.08 (a word absent from the original), `joins` 0.08 (a word absent from the original).
- Layer 0 at 3 (swapped word), 0.94: a word absent from the original 0.92, another verb of the original's sentence 0.02. Most frequent: `nicely` 0.09 (a word absent from the original), `warn` 0.08 (a word absent from the original), `escort` 0.06 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +24.79 ± 2.95 in the original, -20.04 ± 1.63 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.04 ± 0.02 | -0.01 ± 0.01 | 0.01 ± 0.01 |
| Layer 0 | 0.05 ± 0.02 | -0.01 ± 0.01 | 0.00 ± 0.01 |
| Embedding | 0.06 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_bare_adj_into_verb_offset0](C1-trained_bare_adj_into_verb_offset0.png)

#### C1-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog touches watches this tiger which pushes the jaguar who waits` -> `this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog touches this tiger which pushes the jaguar who waits` -> `this dog kicks who iguana this the waits who jaguar pushes which tiger touches`.
- M2 is read at position 19 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 17). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.96 ± 1.99 in the original, +15.85 ± 2.17 in the counterfactual. Unpatched raw difference in the original's favour: +15.96 ± 1.99. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.56 ± 0.09, Layer 1 0.56 ± 0.10.
- M2 partial (mean at least 0.2, below 0.5): position 6 (shared verb): Layer 0 0.49 ± 0.14, Layer 1 0.49 ± 0.15.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +10.25 ± 0.07 in the original, -9.00 ± 0.03 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(noun) - logit(adjective)`: -21.46 ± 3.80 in the original, +21.91 ± 3.65 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.11 ± 0.04 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.18 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.56 ± 0.10 | 0.00 ± 0.00 | 0.49 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.02 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.05 |
| Layer 0 | 0.56 ± 0.09 | 0.00 ± 0.00 | 0.49 ± 0.14 | 0.02 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.02 ± 0.02 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.03 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 19 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.96 ± 1.99 | +15.96 ± 1.99 | +15.96 ± 1.99 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +12.66 ± 2.29 | +15.95 ± 1.99 | +15.55 ± 2.14 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -1.79 ± 3.17 | +15.95 ± 1.99 | +0.47 ± 4.76 | 0.23 / 0.77 / 0.00 | 1.00 / 0.00 / 0.00 | 0.03 / 0.05 / 0.92 |
| Layer 0 | -1.86 ± 3.04 | +15.97 ± 1.97 | +0.39 ± 4.58 | 0.27 / 0.73 / 0.00 | 1.00 / 0.00 / 0.00 | 0.03 / 0.03 / 0.94 |
| Embedding | -15.81 ± 2.13 | +15.96 ± 1.99 | +15.96 ± 1.99 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 6 (shared verb), 0.92: a word absent from the original 0.83, another verb of the original's sentence 0.09. Most frequent: `upsets` 0.11 (a word absent from the original), `ignores` 0.08 (a word absent from the original), `nicely` 0.08 (a word absent from the original).
- Layer 0 at 6 (shared verb), 0.94: a word absent from the original 0.86, another verb of the original's sentence 0.08. Most frequent: `nicely` 0.09 (a word absent from the original), `ignores` 0.08 (a word absent from the original), `kindly` 0.08 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.30 ± 1.59 in the original, +23.02 ± 2.48 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.01 |
| Layer 1 | 0.10 ± 0.05 | 0.00 ± 0.00 | 0.42 ± 0.09 |
| Layer 0 | 0.10 ± 0.05 | 0.01 ± 0.00 | 0.43 ± 0.08 |
| Embedding | 0.38 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_det_verb_into_adj_offset0](C1-trained_det_verb_into_adj_offset0.png)

#### C1-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog touches this tiger which pushes the jaguar who waits` -> `this dog kicks who iguana this the waits who jaguar pushes which tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog touches watches this tiger which pushes the jaguar who waits` -> `this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`.
- M2 is read at position 17 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 19). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.85 ± 2.17 in the original, -15.96 ± 1.99 in the counterfactual. Unpatched raw difference in the original's favour: +15.85 ± 2.17. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 1 0.51 ± 0.15.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 0 0.49 ± 0.15; position 6 (shared verb): Layer 0 0.28 ± 0.10, Layer 1 0.47 ± 0.11.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -9.00 ± 0.03 in the original, +10.25 ± 0.07 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 0 0.98 ± 0.01, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 16 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: +21.91 ± 3.65 in the original, -21.46 ± 3.80 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.18 ± 0.03 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.51 ± 0.15 | 0.00 ± 0.00 | 0.47 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.96 ± 0.02 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.31 |
| Layer 0 | 0.49 ± 0.15 | 0.00 ± 0.00 | 0.28 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 1.02 ± 0.01 | -0.01 ± 0.02 | 0.00 ± 0.00 | 0.05 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 17 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.85 ± 2.17 | +15.85 ± 2.17 | +15.85 ± 2.17 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +14.52 ± 2.20 | +15.85 ± 2.17 | +14.92 ± 2.15 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.27 ± 4.83 | +15.85 ± 2.17 | +0.84 ± 3.46 | 0.03 / 0.06 / 0.91 | 1.00 / 0.00 / 0.00 | 0.69 / 0.31 / 0.00 |
| Layer 0 | +0.18 ± 4.75 | +15.85 ± 2.17 | +7.07 ± 3.55 | 0.03 / 0.03 / 0.94 | 1.00 / 0.00 / 0.00 | 0.95 / 0.05 / 0.00 |
| Embedding | -15.83 ± 1.99 | +15.85 ± 2.17 | +15.85 ± 2.17 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 4 (swapped word), 0.91: a word absent from the original 0.86, another verb of the original's sentence 0.03, the noun 0.02. Most frequent: `joins` 0.08 (a word absent from the original), `grabs` 0.06 (a word absent from the original), `mocks` 0.06 (a word absent from the original).
- Layer 0 at 4 (swapped word), 0.94: a word absent from the original 0.92, the noun 0.02. Most frequent: `nicely` 0.08 (a word absent from the original), `joins` 0.06 (a word absent from the original), `ignores` 0.05 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 18 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +23.02 ± 2.48 in the original, -19.30 ± 1.59 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| Layer 0 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| Embedding | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_det_adj_into_verb_offset0](C1-trained_det_adj_into_verb_offset0.png)

### C2-trained: the shared verb closes relative clause 1 / matrix clause; as C2, inside (2,1)

Adjective sentence F062 `N [N [_ V] V _] V N [_ V]` with an adjective, verb sentence F061 `N [_ V N [_ V]] V N [_ V]`.

#### C2-trained, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog which pauses touches watches tiger who waits` -> `pauses which zany dog touches who iguana waits who tiger watches`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog which pauses touches tiger who waits` -> `pauses which dog kicks who iguana waits who tiger touches`.
- M2 is read at position 16 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.92 ± 2.10 in the original, +15.96 ± 2.20 in the counterfactual. Unpatched raw difference in the original's favour: +15.92 ± 2.10. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.99 ± 0.02, Layer 0 0.61 ± 0.11, Layer 1 0.55 ± 0.11.
- M2 partial (mean at least 0.2, below 0.5): position 7 (shared verb): Layer 0 0.47 ± 0.13, Layer 1 0.48 ± 0.13.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.42 ± 0.05 in the original, -8.86 ± 0.03 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: -22.82 ± 3.71 in the original, +22.28 ± 3.54 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.11 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 0.12 ± 0.03 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.55 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.48 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.02 | 0.31 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.06 |
| Layer 0 | 0.61 ± 0.11 | 0.00 ± 0.00 | 0.05 ± 0.05 | 0.04 ± 0.05 | 0.47 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 1.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.08 |
| Embedding | 0.99 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.92 ± 2.10 | +15.92 ± 2.10 | +15.92 ± 2.10 | +15.92 ± 2.10 | +15.92 ± 2.10 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +12.38 ± 2.82 | +15.92 ± 2.10 | +15.92 ± 2.10 | +15.91 ± 2.11 | +15.21 ± 2.36 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -1.71 ± 3.69 | +15.91 ± 2.09 | +15.92 ± 2.10 | +15.88 ± 2.09 | +0.56 ± 4.16 | 0.27 / 0.73 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.05 / 0.06 / 0.89 |
| Layer 0 | -3.51 ± 3.87 | +15.95 ± 2.09 | +14.17 ± 2.36 | +14.70 ± 2.53 | +0.86 ± 4.11 | 0.19 / 0.81 / 0.00 | 1.00 / 0.00 / 0.00 | 0.98 / 0.00 / 0.02 | 1.00 / 0.00 / 0.00 | 0.06 / 0.08 / 0.86 |
| Embedding | -15.55 ± 2.28 | +15.92 ± 2.10 | +15.92 ± 2.10 | +15.92 ± 2.10 | +15.92 ± 2.10 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 7 (shared verb), 0.89: a word absent from the original 0.83, another verb of the original's sentence 0.06. Most frequent: `sees` 0.11 (a word absent from the original), `bites` 0.08 (a word absent from the original), `grabs` 0.08 (a word absent from the original).
- Layer 0 at 7 (shared verb), 0.86: a word absent from the original 0.81, another verb of the original's sentence 0.05. Most frequent: `bites` 0.11 (a word absent from the original), `sees` 0.09 (a word absent from the original), `mocks` 0.08 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.30 ± 1.72 in the original, +24.10 ± 2.61 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.06 ± 0.01 |
| Layer 1 | 0.11 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.30 ± 0.07 |
| Layer 0 | 0.13 ± 0.06 | 0.00 ± 0.00 | 0.02 ± 0.05 | 0.00 ± 0.02 | 0.31 ± 0.07 |
| Embedding | 0.38 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_bare_verb_into_adj_offset0](C2-trained_bare_verb_into_adj_offset0.png)

#### C2-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog which pauses touches tiger who waits` -> `pauses which dog kicks who iguana waits who tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog which pauses touches watches tiger who waits` -> `pauses which zany dog touches who iguana waits who tiger watches`.
- M2 is read at position 14 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.96 ± 2.20 in the original, -15.92 ± 2.10 in the counterfactual. Unpatched raw difference in the original's favour: +15.96 ± 2.20. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.99 ± 0.01.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 0 0.50 ± 0.12, Layer 1 0.50 ± 0.13; position 7 (shared verb): Layer 1 0.43 ± 0.11.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.86 ± 0.03 in the original, +8.42 ± 0.05 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 0.99 ± 0.01, Layer 1 0.99 ± 0.00, Layer 2 0.99 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: +22.28 ± 3.54 in the original, -22.82 ± 3.71 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.06 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.02 ± 0.02 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.50 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.43 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.65 ± 0.12 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.20 |
| Layer 0 | 0.50 ± 0.12 | 0.00 ± 0.00 | 0.05 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.99 ± 0.00 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.96 ± 2.20 | +15.96 ± 2.20 | +15.96 ± 2.20 | +15.96 ± 2.20 | +15.96 ± 2.20 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +13.98 ± 2.72 | +15.96 ± 2.20 | +15.96 ± 2.20 | +15.96 ± 2.20 | +14.89 ± 2.40 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +0.12 ± 4.07 | +15.97 ± 2.20 | +15.96 ± 2.20 | +15.96 ± 2.20 | +2.25 ± 3.60 | 0.08 / 0.02 / 0.91 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.80 / 0.20 / 0.00 |
| Layer 0 | +0.07 ± 3.99 | +15.94 ± 2.20 | +14.42 ± 2.80 | +15.93 ± 2.20 | +15.80 ± 2.21 | 0.08 / 0.00 / 0.92 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.70 ± 2.10 | +15.96 ± 2.20 | +15.96 ± 2.20 | +15.96 ± 2.20 | +15.96 ± 2.20 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 3 (swapped word), 0.91: a word absent from the original 0.91. Most frequent: `grabs` 0.12, `rescues` 0.12, `mocks` 0.09.
- Layer 0 at 3 (swapped word), 0.92: a word absent from the original 0.92. Most frequent: `mocks` 0.11, `yanks` 0.09, `escorts` 0.08.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +24.10 ± 2.61 in the original, -20.30 ± 1.72 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| Layer 0 | 0.01 ± 0.02 | 0.00 ± 0.00 | -0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.05 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_bare_adj_into_verb_offset0](C2-trained_bare_adj_into_verb_offset0.png)

#### C2-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog which pauses touches watches this tiger who waits` -> `this pauses which zany dog touches who iguana this waits who tiger watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog which pauses touches this tiger who waits` -> `this pauses which dog kicks who iguana this waits who tiger touches`.
- M2 is read at position 19 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 17). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.84 ± 2.12 in the original, +15.98 ± 2.17 in the counterfactual. Unpatched raw difference in the original's favour: +15.84 ± 2.12. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 0.99 ± 0.02, Layer 0 0.65 ± 0.13, Layer 1 0.60 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): position 8 (shared verb): Layer 0 0.45 ± 0.16, Layer 1 0.47 ± 0.16.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.46 ± 0.05 in the original, -8.88 ± 0.03 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(noun) - logit(adjective)`: -22.57 ± 3.71 in the original, +22.22 ± 3.61 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.14 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 0.15 ± 0.03 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.60 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.47 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.02 | 0.25 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.06 |
| Layer 0 | 0.65 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.01 ± 0.02 | 0.45 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.02 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.06 |
| Embedding | 0.99 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 19 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.84 ± 2.12 | +15.84 ± 2.12 | +15.84 ± 2.12 | +15.84 ± 2.12 | +15.84 ± 2.12 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +11.41 ± 2.76 | +15.84 ± 2.11 | +15.84 ± 2.12 | +15.83 ± 2.14 | +15.36 ± 2.32 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -3.32 ± 4.40 | +15.84 ± 2.11 | +15.84 ± 2.11 | +15.83 ± 2.13 | +0.82 ± 5.15 | 0.20 / 0.80 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.06 / 0.06 / 0.88 |
| Layer 0 | -4.83 ± 4.43 | +15.87 ± 2.11 | +15.77 ± 2.06 | +15.66 ± 2.24 | +1.43 ± 5.22 | 0.12 / 0.88 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.08 / 0.06 / 0.86 |
| Embedding | -15.64 ± 2.29 | +15.84 ± 2.12 | +15.84 ± 2.12 | +15.84 ± 2.12 | +15.84 ± 2.12 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 8 (shared verb), 0.88: a word absent from the original 0.81, another verb of the original's sentence 0.06. Most frequent: `yanks` 0.14 (a word absent from the original), `bites` 0.09 (a word absent from the original), `grabs` 0.06 (another verb of the original's sentence).
- Layer 0 at 8 (shared verb), 0.86: a word absent from the original 0.80, another verb of the original's sentence 0.06. Most frequent: `yanks` 0.14 (a word absent from the original), `bites` 0.08 (a word absent from the original), `kicks` 0.08 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.46 ± 1.67 in the original, +23.10 ± 2.44 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.01 |
| Layer 1 | 0.14 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.33 ± 0.08 |
| Layer 0 | 0.16 ± 0.07 | 0.00 ± 0.00 | 0.01 ± 0.01 | -0.01 ± 0.01 | 0.33 ± 0.08 |
| Embedding | 0.39 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_det_verb_into_adj_offset0](C2-trained_det_verb_into_adj_offset0.png)

#### C2-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog which pauses touches this tiger who waits` -> `this pauses which dog kicks who iguana this waits who tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog which pauses touches watches this tiger who waits` -> `this pauses which zany dog touches who iguana this waits who tiger watches`.
- M2 is read at position 17 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 19). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.98 ± 2.17 in the original, -15.84 ± 2.12 in the counterfactual. Unpatched raw difference in the original's favour: +15.98 ± 2.17. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.51 ± 0.17, Layer 1 0.51 ± 0.16.
- M2 partial (mean at least 0.2, below 0.5): position 8 (shared verb): Layer 1 0.41 ± 0.12.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.88 ± 0.03 in the original, +8.46 ± 0.05 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.98 ± 0.01, Layer 1 0.99 ± 0.00, Layer 2 0.99 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 16 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: +22.22 ± 3.61 in the original, -22.57 ± 3.71 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.05 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.06 ± 0.03 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.51 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.41 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.70 ± 0.10 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.19 |
| Layer 0 | 0.51 ± 0.17 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 0.99 ± 0.01 | -0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 17 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +15.98 ± 2.17 | +15.98 ± 2.17 | +15.98 ± 2.17 | +15.98 ± 2.17 | +15.98 ± 2.17 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +14.37 ± 2.70 | +15.99 ± 2.17 | +15.98 ± 2.17 | +15.99 ± 2.17 | +15.21 ± 2.29 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.30 ± 5.29 | +16.00 ± 2.17 | +15.99 ± 2.17 | +15.98 ± 2.17 | +2.82 ± 3.99 | 0.06 / 0.06 / 0.88 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.81 / 0.19 / 0.00 |
| Layer 0 | -0.34 ± 5.33 | +15.98 ± 2.17 | +15.91 ± 2.18 | +15.96 ± 2.17 | +15.46 ± 2.24 | 0.06 / 0.03 / 0.91 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -15.77 ± 2.15 | +15.98 ± 2.17 | +15.98 ± 2.17 | +15.98 ± 2.17 | +15.98 ± 2.17 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 4 (swapped word), 0.88: a word absent from the original 0.84, another verb of the original's sentence 0.03. Most frequent: `yanks` 0.12 (a word absent from the original), `rescues` 0.11 (a word absent from the original), `joins` 0.09 (a word absent from the original).
- Layer 0 at 4 (swapped word), 0.91: a word absent from the original 0.88, another verb of the original's sentence 0.03. Most frequent: `yanks` 0.16 (a word absent from the original), `joins` 0.08 (a word absent from the original), `upsets` 0.08 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 18 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +23.10 ± 2.44 in the original, -20.46 ± 1.67 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.04 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_det_adj_into_verb_offset0](C2-trained_det_adj_into_verb_offset0.png)

### C3-trained: the shared verb closes relative clause 2 / matrix clause; as C3, inside (2,1)

Adjective sentence F068 `N [_ V N [N V _]] V N [_ V]` with an adjective, verb sentence F067 `N [_ V N [_ V N]] V N [_ V]`.

#### C3-trained, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who lifts dog which zany tiger touches watches jaguar who waits` -> `zany tiger touches which dog lifts who iguana waits who jaguar watches`.
- Pair 0, counterfactual (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar who waits` -> `tiger kicks which dog lifts who iguana waits who jaguar touches`.
- M2 is read at position 15 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 13). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.57 ± 1.93 in the original, +15.79 ± 2.06 in the counterfactual. Unpatched raw difference in the original's favour: +15.57 ± 1.93. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.59 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 6 (swapped word): Layer 1 0.41 ± 0.14; position 8 (shared verb): Layer 0 0.48 ± 0.12, Layer 1 0.47 ± 0.12.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.32 ± 0.05 in the original, -8.94 ± 0.03 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: -22.71 ± 4.32 in the original, +21.61 ± 4.11 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.14 ± 0.06 | 0.00 ± 0.00 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.23 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.41 ± 0.14 | 0.00 ± 0.00 | 0.47 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.04 ± 0.01 | 0.05 ± 0.03 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.59 ± 0.12 | 0.00 ± 0.00 | 0.48 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.05 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.57 ± 1.93 | +15.57 ± 1.93 | +15.57 ± 1.93 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +11.22 ± 2.64 | +15.57 ± 1.93 | +15.20 ± 2.29 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +2.61 ± 4.32 | +15.57 ± 1.92 | +0.79 ± 3.64 | 0.70 / 0.30 / 0.00 | 1.00 / 0.00 / 0.00 | 0.03 / 0.02 / 0.95 |
| Layer 0 | -3.05 ± 3.85 | +15.57 ± 1.91 | +0.50 ± 3.57 | 0.27 / 0.73 / 0.00 | 1.00 / 0.00 / 0.00 | 0.02 / 0.02 / 0.97 |
| Embedding | -15.85 ± 2.10 | +15.57 ± 1.93 | +15.57 ± 1.93 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 8 (shared verb), 0.95: another verb of the original's sentence 0.69, a word absent from the original 0.27. Most frequent: `admires` 0.09 (another verb of the original's sentence), `drags` 0.09 (another verb of the original's sentence), `watches` 0.09 (another verb of the original's sentence).
- Layer 0 at 8 (shared verb), 0.97: another verb of the original's sentence 0.69, a word absent from the original 0.28. Most frequent: `admires` 0.09 (another verb of the original's sentence), `drags` 0.09 (another verb of the original's sentence), `watches` 0.09 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.66 ± 1.60 in the original, +23.97 ± 2.42 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.04 ± 0.03 |
| Layer 1 | 0.07 ± 0.05 | 0.00 ± 0.00 | 0.26 ± 0.07 |
| Layer 0 | 0.13 ± 0.07 | 0.00 ± 0.00 | 0.28 ± 0.07 |
| Embedding | 0.40 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_bare_verb_into_adj_offset0](C3-trained_bare_verb_into_adj_offset0.png)

#### C3-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar who waits` -> `tiger kicks which dog lifts who iguana waits who jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who lifts dog which zany tiger touches watches jaguar who waits` -> `zany tiger touches which dog lifts who iguana waits who jaguar watches`.
- M2 is read at position 13 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.79 ± 2.06 in the original, -15.57 ± 1.93 in the counterfactual. Unpatched raw difference in the original's favour: +15.79 ± 2.06. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 0.99 ± 0.01, Layer 0 0.52 ± 0.14, Layer 1 0.53 ± 0.14; position 8 (shared verb): Layer 1 0.59 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): position 8 (shared verb): Layer 0 0.38 ± 0.12.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.94 ± 0.03 in the original, +8.32 ± 0.05 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: +21.61 ± 4.11 in the original, -22.71 ± 4.32 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.04 ± 0.03 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.21 ± 0.04 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.53 ± 0.14 | 0.00 ± 0.00 | 0.59 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.96 ± 0.02 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.66 |
| Layer 0 | 0.52 ± 0.14 | 0.00 ± 0.00 | 0.38 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | -0.05 ± 0.02 | 0.00 ± 0.00 | 0.22 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 13 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.79 ± 2.06 | +15.79 ± 2.06 | +15.79 ± 2.06 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +14.48 ± 2.04 | +15.79 ± 2.06 | +15.53 ± 2.11 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.79 ± 4.24 | +15.80 ± 2.06 | -2.71 ± 4.54 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.34 / 0.66 / 0.00 |
| Layer 0 | -0.71 ± 4.43 | +15.79 ± 2.05 | +4.01 ± 3.99 | 0.02 / 0.02 / 0.97 | 1.00 / 0.00 / 0.00 | 0.78 / 0.22 / 0.00 |
| Embedding | -15.33 ± 1.97 | +15.79 ± 2.06 | +15.79 ± 2.06 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 6 (swapped word), 1.00: a word absent from the original 0.53, another verb of the original's sentence 0.47. Most frequent: `admires` 0.09 (another verb of the original's sentence), `bites` 0.09 (another verb of the original's sentence), `drags` 0.09 (another verb of the original's sentence).
- Layer 0 at 6 (swapped word), 0.97: a word absent from the original 0.67, another verb of the original's sentence 0.27, the noun 0.03. Most frequent: `watches` 0.09 (a word absent from the original), `joins` 0.08 (a word absent from the original), `bites` 0.06 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +23.97 ± 2.42 in the original, -20.66 ± 1.60 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.02 ± 0.01 | -0.01 ± 0.02 | 0.02 ± 0.02 |
| Layer 0 | 0.04 ± 0.01 | 0.00 ± 0.01 | 0.02 ± 0.01 |
| Embedding | 0.05 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_bare_adj_into_verb_offset0](C3-trained_bare_adj_into_verb_offset0.png)

#### C3-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who lifts the dog which zany tiger touches watches the jaguar who waits` -> `this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar who waits` -> `this the tiger kicks which dog lifts who iguana the waits who jaguar touches`.
- M2 is read at position 20 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 18). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -15.77 ± 1.95 in the original, +16.04 ± 2.15 in the counterfactual. Unpatched raw difference in the original's favour: +15.77 ± 1.95. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.52 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): position 8 (swapped word): Layer 1 0.30 ± 0.12; position 10 (shared verb): Layer 0 0.48 ± 0.12, Layer 1 0.48 ± 0.12.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.40 ± 0.05 in the original, -8.89 ± 0.03 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 18 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: -23.24 ± 4.19 in the original, +23.29 ± 4.28 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.14 ± 0.06 | 0.00 ± 0.00 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.22 ± 0.04 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.30 ± 0.12 | 0.00 ± 0.00 | 0.48 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.02 ± 0.01 | 0.09 ± 0.05 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.52 ± 0.14 | 0.00 ± 0.00 | 0.48 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.03 ± 0.01 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 20 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.77 ± 1.95 | +15.77 ± 1.95 | +15.77 ± 1.95 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +11.23 ± 2.63 | +15.77 ± 1.94 | +15.21 ± 2.31 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +6.17 ± 3.98 | +15.77 ± 1.93 | +0.54 ± 3.74 | 0.94 / 0.06 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Layer 0 | -0.91 ± 4.60 | +15.80 ± 1.93 | +0.52 ± 3.73 | 0.42 / 0.58 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 |
| Embedding | -16.11 ± 2.16 | +15.77 ± 1.95 | +15.77 ± 1.95 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 10 (shared verb), 1.00: another verb of the original's sentence 0.95, a word absent from the original 0.05. Most frequent: `drags` 0.11 (another verb of the original's sentence), `admires` 0.08 (another verb of the original's sentence), `pushes` 0.08 (another verb of the original's sentence).
- Layer 0 at 10 (shared verb), 1.00: another verb of the original's sentence 0.94, a word absent from the original 0.06. Most frequent: `drags` 0.11 (another verb of the original's sentence), `admires` 0.08 (another verb of the original's sentence), `pushes` 0.08 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 20 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.43 ± 1.60 in the original, +22.82 ± 2.37 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.03 ± 0.03 |
| Layer 1 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.29 ± 0.07 |
| Layer 0 | 0.11 ± 0.07 | 0.00 ± 0.00 | 0.30 ± 0.07 |
| Embedding | 0.41 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_det_verb_into_adj_offset0](C3-trained_det_verb_into_adj_offset0.png)

#### C3-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar who waits` -> `this the tiger kicks which dog lifts who iguana the waits who jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who lifts the dog which zany tiger touches watches the jaguar who waits` -> `this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`.
- M2 is read at position 18 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 20). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.04 ± 2.15 in the original, -15.77 ± 1.95 in the counterfactual. Unpatched raw difference in the original's favour: +16.04 ± 2.15. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.53 ± 0.14, Layer 1 0.52 ± 0.13; position 10 (shared verb): Layer 1 0.71 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 10 (shared verb): Layer 0 0.45 ± 0.15.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.89 ± 0.03 in the original, +8.40 ± 0.05 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(noun) - logit(adjective)`: +23.29 ± 4.28 in the original, -23.24 ± 4.19 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.14 ± 0.04 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.52 ± 0.13 | 0.00 ± 0.00 | 0.71 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.89 ± 0.05 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.94 |
| Layer 0 | 0.53 ± 0.14 | 0.00 ± 0.00 | 0.45 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.00 | -0.03 ± 0.01 | 0.00 ± 0.00 | 0.38 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 18 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.04 ± 2.15 | +16.04 ± 2.15 | +16.04 ± 2.15 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +14.88 ± 2.17 | +16.05 ± 2.15 | +15.71 ± 2.22 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.49 ± 4.00 | +16.05 ± 2.15 | -6.61 ± 4.18 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.06 / 0.94 / 0.00 |
| Layer 0 | -0.77 ± 4.60 | +16.04 ± 2.14 | +1.77 ± 4.77 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.62 / 0.38 / 0.00 |
| Embedding | -15.66 ± 1.98 | +16.04 ± 2.15 | +16.04 ± 2.15 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 8 (swapped word), 1.00: another verb of the original's sentence 0.88, a word absent from the original 0.12. Most frequent: `drags` 0.11 (another verb of the original's sentence), `admires` 0.08 (another verb of the original's sentence), `bites` 0.06 (another verb of the original's sentence).
- Layer 0 at 8 (swapped word), 1.00: another verb of the original's sentence 0.58, a word absent from the original 0.41, the noun 0.02. Most frequent: `drags` 0.09 (another verb of the original's sentence), `joins` 0.09 (a word absent from the original), `bites` 0.06 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 20). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +22.82 ± 2.37 in the original, -20.43 ± 1.60 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 |
| Embedding | 0.04 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_det_adj_into_verb_offset0](C3-trained_det_adj_into_verb_offset0.png)

## Other offsets against offset 0

Largest absolute difference, over all cells, between the mean at the offset and the mean at offset 0, with the cell where it is.

| Grid | Kept at offset 0 | Kept at offset 50 | Kept at offset 99 | M2, offset 50 | M2, offset 99 | M1, offset 50 | M1, offset 99 |
|---|---|---|---|---|---|---|---|
| C1, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.139 (Layer 1, position 5) | 0.172 (Layer 1, position 5) | 0.005 (Layer 0, position 3) | 0.004 (Layer 0, position 4) |
| C1, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.067 (Layer 0, position 5) | 0.088 (Embedding, position 3) | 0.007 (Layer 0, position 5) | 0.002 (Layer 0, position 5) |
| C1, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.150 (Layer 0, position 4) | 0.062 (Layer 0, position 4) | 0.009 (Layer 0, position 4) | 0.002 (Layer 0, position 5) |
| C1, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.118 (Layer 1, position 4) | 0.119 (Layer 1, position 4) | 0.010 (Layer 0, position 6) | 0.001 (Layer 0, position 6) |
| C2, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.086 (Layer 0, position 7) | 0.129 (Layer 0, position 7) | 0.003 (Layer 2, position 6) | 0.013 (Layer 0, position 5) |
| C2, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.069 (Layer 1, position 7) | 0.030 (Layer 0, position 5) | 0.003 (Layer 1, position 7) | 0.015 (Layer 0, position 7) |
| C2, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.041 (Layer 2, position 4) | 0.076 (Layer 0, position 8) | 0.002 (Layer 0, position 6) | 0.005 (Layer 1, position 7) |
| C2, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.084 (Layer 1, position 8) | 0.042 (Layer 1, position 8) | 0.004 (Layer 0, position 8) | 0.004 (Layer 1, position 8) |
| C3, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.160 (Layer 0, position 6) | 0.219 (Layer 1, position 6) | 0.001 (Layer 0, position 7) | 0.001 (Layer 0, position 6) |
| C3, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.182 (Layer 1, position 8) | 0.241 (Layer 1, position 8) | 0.001 (Layer 0, position 8) | 0.001 (Layer 0, position 8) |
| C3, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.147 (Layer 0, position 8) | 0.199 (Layer 0, position 8) | 0.001 (Layer 0, position 9) | 0.001 (Layer 0, position 8) |
| C3, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.168 (Layer 0, position 10) | 0.202 (Layer 0, position 10) | 0.000 (Layer 0, position 8) | 0.001 (Layer 0, position 10) |
| C4, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.100 (Layer 0, position 5) | 0.087 (Layer 0, position 5) | – | – |
| C4, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.111 (Layer 1, position 7) | 0.098 (Layer 0, position 5) | – | – |
| C4, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.176 (Layer 1, position 7) | 0.108 (Layer 1, position 7) | – | – |
| C4, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.165 (Layer 1, position 9) | 0.092 (Layer 1, position 9) | – | – |
| C5, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.151 (Layer 1, position 7) | 0.095 (Layer 1, position 7) | – | – |
| C5, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.134 (Layer 1, position 9) | 0.139 (Layer 1, position 7) | – | – |
| C5, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.099 (Layer 1, position 10) | 0.112 (Layer 1, position 10) | – | – |
| C5, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.115 (Layer 1, position 10) | 0.125 (Layer 1, position 10) | – | – |
| C1-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.042 (Layer 2, position 3) | 0.018 (Layer 0, position 3) | 0.005 (Layer 0, position 3) | 0.004 (Layer 0, position 4) |
| C1-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.057 (Layer 1, position 5) | 0.098 (Layer 0, position 5) | 0.007 (Layer 0, position 5) | 0.002 (Layer 0, position 5) |
| C1-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.050 (Layer 0, position 4) | 0.048 (Layer 0, position 4) | 0.009 (Layer 0, position 4) | 0.002 (Layer 0, position 5) |
| C1-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.017 (Layer 2, position 6) | 0.016 (Layer 2, position 6) | 0.010 (Layer 0, position 6) | 0.001 (Layer 0, position 6) |
| C2-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.040 (Layer 0, position 3) | 0.102 (Layer 0, position 3) | 0.003 (Layer 2, position 6) | 0.013 (Layer 0, position 5) |
| C2-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.057 (Layer 1, position 7) | 0.125 (Layer 1, position 7) | 0.003 (Layer 1, position 7) | 0.015 (Layer 0, position 7) |
| C2-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.047 (Layer 0, position 4) | 0.069 (Layer 0, position 4) | 0.002 (Layer 0, position 6) | 0.005 (Layer 1, position 7) |
| C2-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.061 (Layer 1, position 8) | 0.028 (Layer 2, position 4) | 0.004 (Layer 0, position 8) | 0.004 (Layer 1, position 8) |
| C3-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.101 (Layer 1, position 6) | 0.236 (Layer 0, position 6) | 0.001 (Layer 0, position 7) | 0.001 (Layer 0, position 6) |
| C3-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.160 (Layer 1, position 8) | 0.258 (Layer 0, position 8) | 0.001 (Layer 0, position 8) | 0.001 (Layer 0, position 8) |
| C3-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.218 (Layer 0, position 8) | 0.128 (Layer 0, position 8) | 0.001 (Layer 0, position 9) | 0.001 (Layer 0, position 8) |
| C3-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.209 (Layer 0, position 10) | 0.126 (Layer 0, position 10) | 0.000 (Layer 0, position 8) | 0.001 (Layer 0, position 10) |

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
