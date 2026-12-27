# Experiment 5, seed 46: residual-stream grids

Written by `run_closure_grids.py` from `grids.json` (96 grids, step 75,000). The residual stream of the counterfactual run is written into the original run at one head-initial position (1 to the shared verb) and one of five sites. A cell is the mean ± population standard deviation, over the kept pairs, of the normalized measurement: 0 = the original's value, 1 = the counterfactual's. A pair is kept when the model translates both of its sentences at the offset of the run; a grid with fewer than 16 kept pairs is not reported.

- **M2**, the primary measurement: the normalized `LD = logit(swapped verb) - logit(shared verb)`, read where the relative clause's noun has just been written and its verb comes next. That is the position that predicts the shared verb in the adjective sentence and the one that predicts the swapped verb in the verb sentence, so the two sentences are aligned by the noun. The patched run and the original are read at the original's position, the counterfactual at its own. A cell carries at a mean of at least 0.5 and is partial from 0.2. In `verb_into_adj` the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused; `adj_into_verb`, where both verbs are in the original, is the cleaner direction for the shared verb's column. The swapped word's own column mixes the clause decision with the identity of the swapped word.
- **The raw difference** is `logit(the original's gold word) - logit(the counterfactual's gold word)` at the M2 position, positive when unpatched. The gold word is the shared verb in the adjective sentence and the swapped verb in the verb sentence.
- **The top prediction** at the M2 position is given as the fractions of the kept pairs for which it is the original's gold word, the counterfactual's gold word (the flip rate) and another word. Where another word is the top prediction of at least 5% of the kept pairs, the page says what those words are in their pairs (a relativizer of the original's sentence, the noun, the adjective, another verb of the original's sentence, a word absent from the original, another word of the original) and names the 3 most frequent. The shares per kind of word count each pair with what the word is in that pair; a named word has the kind it is in most of the pairs that predict it.
- **M1**: the normalized `log P(verb) - log P(Det, Adj, N)` of the next word at the shared verb, with the same cut-offs.
- **M0**, a control that the patch works: the normalized `LD = logit(noun) - logit(adjective)` where the first head-final word on which the two translations differ is predicted. It is expected near 1 at the swapped word at the Embedding and after Layer 0, and near 0 at the shared verb at every site; at the swapped word it falls in the upper layers and is 0 after Layer 3 by construction. It has no part in the reading of the shared verb.
- **The relativizer measurement**, the first design's M2, for the record only and without verdicts: the normalized `LD = logit(relativizer) - logit(shared verb)` where head-final word `j` is predicted in both sentences. At that position the two sentences have already been given different head-final words, so no head-initial patch can bring it near 1.

## Grids at offset 0

28 of 32 grids are reported. Not reported: C2 det verb_into_adj (0 of 64 pairs translated); C2 det adj_into_verb (0 of 64 pairs translated); C3 det verb_into_adj (10 of 64 pairs translated); C3 det adj_into_verb (10 of 64 pairs translated).

### C1: the shared verb closes relative clause 1 / matrix clause

Adjective sentence F005 `N [N V _] V` with an adjective, verb sentence F007 `N [_ V N] V N`.

#### C1, bare, verb_into_adj

- Kept: 23 of 64 pairs translated (original 64, counterfactual 23).
- Pair 0, original (adjective sentence): `iguana who zany dog touches waits` -> `zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog touches tiger` -> `dog kicks who iguana tiger touches`.
- M2 is read at position 9 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 8). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.88 ± 3.77 in the original, +12.38 ± 4.66 in the counterfactual. Unpatched raw difference in the original's favour: +16.88 ± 3.77. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.16 ± 0.14, Layer 1 0.56 ± 0.23; position 5 (shared verb): Layer 1 0.51 ± 0.19.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 0 0.35 ± 0.18, Layer 2 0.35 ± 0.15; position 5 (shared verb): Layer 0 0.49 ± 0.18.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +9.85 ± 0.05 in the original, -8.72 ± 0.03 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 7 of the original (the counterfactual's own value at its position 7). Unpatched `LD = logit(noun) - logit(adjective)`: -24.49 ± 3.74 in the original, +25.09 ± 4.09 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.35 ± 0.15 | 0.01 ± 0.02 | 0.16 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.89 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.56 ± 0.23 | 0.00 ± 0.01 | 0.51 ± 0.19 | 0.00 ± 0.00 | 0.03 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.35 ± 0.18 | 0.00 ± 0.01 | 0.49 ± 0.18 | 0.01 ± 0.00 | 0.04 ± 0.00 | 1.00 ± 0.00 | 1.01 ± 0.01 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.04 |
| Embedding | 1.16 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 9 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.88 ± 3.77 | +16.88 ± 3.77 | +16.88 ± 3.77 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +6.86 ± 3.88 | +16.62 ± 3.84 | +12.09 ± 3.05 | 0.96 / 0.04 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +0.44 ± 6.53 | +16.82 ± 3.78 | +1.69 ± 6.02 | 0.57 / 0.43 / 0.00 | 1.00 / 0.00 / 0.00 | 0.13 / 0.00 / 0.87 |
| Layer 0 | +6.72 ± 4.49 | +16.89 ± 3.75 | +2.46 ± 5.78 | 0.91 / 0.04 / 0.04 | 1.00 / 0.00 / 0.00 | 0.09 / 0.04 / 0.87 |
| Embedding | -16.44 ± 3.87 | +16.88 ± 3.77 | +16.88 ± 3.77 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 5 (shared verb), 0.87: another verb of the original's sentence 0.78, a word absent from the original 0.09. Most frequent: `dances` 0.13 (another verb of the original's sentence), `unwinds` 0.13 (another verb of the original's sentence), `rests` 0.09 (another verb of the original's sentence).
- Layer 0 at 5 (shared verb), 0.87: another verb of the original's sentence 0.43, a word absent from the original 0.39, the adjective 0.04. Most frequent: `dances` 0.09 (another verb of the original's sentence), `drags` 0.09 (a word absent from the original), `hugs` 0.09 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 9 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.30 ± 1.67 in the original, +21.01 ± 1.71 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.05 ± 0.04 | 0.00 ± 0.01 | 0.06 ± 0.05 |
| Layer 1 | 0.14 ± 0.10 | 0.00 ± 0.00 | 0.40 ± 0.15 |
| Layer 0 | 0.06 ± 0.05 | 0.00 ± 0.00 | 0.36 ± 0.14 |
| Embedding | 0.42 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_bare_verb_into_adj_offset0](C1_bare_verb_into_adj_offset0.png)

#### C1, bare, adj_into_verb

- Kept: 23 of 64 pairs translated (original 23, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog touches tiger` -> `dog kicks who iguana tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog touches waits` -> `zany dog touches who iguana waits`.
- M2 is read at position 8 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 9). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +12.38 ± 4.66 in the original, -16.88 ± 3.77 in the counterfactual. Unpatched raw difference in the original's favour: +12.38 ± 4.66. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.73 ± 0.14; position 5 (shared verb): Layer 0 0.72 ± 0.12, Layer 1 0.56 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 0 0.44 ± 0.20, Layer 1 0.45 ± 0.20.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.72 ± 0.03 in the original, +9.85 ± 0.05 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 0 0.92 ± 0.01, Layer 1 0.93 ± 0.01, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 7 of the original (the counterfactual's own value at its position 7). Unpatched `LD = logit(noun) - logit(adjective)`: +25.09 ± 4.09 in the original, -24.49 ± 3.74 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.06 ± 0.06 | -0.17 ± 0.14 | 0.08 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.89 ± 0.03 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.45 ± 0.20 | -0.17 ± 0.13 | 0.56 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.93 ± 0.01 | 0.99 ± 0.01 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.61 |
| Layer 0 | 0.44 ± 0.20 | -0.12 ± 0.08 | 0.72 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.92 ± 0.01 | 1.01 ± 0.00 | -0.01 ± 0.02 | 0.00 ± 0.00 | 0.96 |
| Embedding | 0.73 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 8 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +12.38 ± 4.66 | +12.38 ± 4.66 | +12.38 ± 4.66 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +10.57 ± 3.86 | +16.94 ± 3.94 | +10.12 ± 4.84 | 0.57 / 0.00 / 0.43 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.60 ± 6.27 | +17.01 ± 4.01 | -3.78 ± 4.68 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.22 / 0.61 / 0.17 |
| Layer 0 | -0.35 ± 6.44 | +15.52 ± 4.42 | -9.01 ± 4.38 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.96 / 0.04 |
| Embedding | -8.82 ± 4.14 | +12.38 ± 4.66 | +12.38 ± 4.66 | 0.00 / 0.09 / 0.91 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 3 (swapped word), 0.43: the noun 0.43. Most frequent: `iguana` 0.13, `vulture` 0.13, `aardvark` 0.04.
- Layer 1 at 3 (swapped word), 1.00: the adjective 0.83, a word absent from the original 0.17. Most frequent: `calm` 0.09 (the adjective), `gentle` 0.09 (the adjective), `nice` 0.09 (the adjective).
- Layer 0 at 3 (swapped word), 1.00: the adjective 1.00. Most frequent: `jolly` 0.13, `calm` 0.09, `gentle` 0.09.
- Embedding at 3 (swapped word), 0.91: the adjective 0.83, a word absent from the original 0.09. Most frequent: `jolly` 0.13 (the adjective), `calm` 0.09 (the adjective), `gentle` 0.09 (the adjective).
- Layer 1 at 5 (shared verb), 0.17: the noun 0.13, a word absent from the original 0.04. Most frequent: `admires` 0.04 (a word absent from the original), `iguana` 0.04 (the noun), `mole` 0.04 (the noun).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 9 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.01 ± 1.71 in the original, -19.30 ± 1.67 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | -0.01 ± 0.02 | 0.00 ± 0.01 | 0.02 ± 0.01 |
| Layer 0 | -0.01 ± 0.02 | 0.00 ± 0.01 | 0.02 ± 0.01 |
| Embedding | 0.05 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_bare_adj_into_verb_offset0](C1_bare_adj_into_verb_offset0.png)

#### C1, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog touches waits` -> `this zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog touches this tiger` -> `this dog kicks who iguana this tiger touches`.
- M2 is read at position 11 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 11). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.78 ± 3.27 in the original, +16.59 ± 3.23 in the counterfactual. Unpatched raw difference in the original's favour: +16.78 ± 3.27. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 0.98 ± 0.02.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 0 0.34 ± 0.10, Layer 1 0.47 ± 0.13, Layer 2 0.29 ± 0.10; position 6 (shared verb): Layer 0 0.46 ± 0.16, Layer 1 0.49 ± 0.17.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +9.72 ± 0.10 in the original, -8.71 ± 0.03 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 9 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: -24.14 ± 4.57 in the original, +24.26 ± 4.60 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.29 ± 0.10 | 0.01 ± 0.01 | 0.16 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.85 ± 0.04 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.47 ± 0.13 | 0.00 ± 0.01 | 0.49 ± 0.17 | 0.00 ± 0.00 | 0.04 ± 0.01 | 1.00 ± 0.00 | 1.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.34 ± 0.10 | 0.00 ± 0.01 | 0.46 ± 0.16 | 0.01 ± 0.00 | 0.04 ± 0.00 | 1.00 ± 0.00 | 1.02 ± 0.02 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Embedding | 0.98 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 11 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.78 ± 3.27 | +16.78 ± 3.27 | +16.78 ± 3.27 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +7.13 ± 3.83 | +16.58 ± 3.26 | +11.34 ± 3.76 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 0.75 / 0.00 / 0.25 |
| Layer 1 | +0.82 ± 4.98 | +16.75 ± 3.29 | +0.55 ± 5.96 | 0.69 / 0.31 / 0.00 | 1.00 / 0.00 / 0.00 | 0.03 / 0.02 / 0.95 |
| Layer 0 | +5.48 ± 3.82 | +16.70 ± 3.32 | +1.56 ± 5.66 | 0.89 / 0.09 / 0.02 | 1.00 / 0.00 / 0.00 | 0.05 / 0.02 / 0.94 |
| Embedding | -15.91 ± 3.37 | +16.78 ± 3.27 | +16.78 ± 3.27 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 6 (shared verb), 0.25: another verb of the original's sentence 0.23, a word absent from the original 0.02. Most frequent: `blinks` 0.03 (another verb of the original's sentence), `dances` 0.03 (another verb of the original's sentence), `meditates` 0.03 (another verb of the original's sentence).
- Layer 1 at 6 (shared verb), 0.95: another verb of the original's sentence 0.89, a word absent from the original 0.06. Most frequent: `unwinds` 0.08 (another verb of the original's sentence), `yawns` 0.08 (another verb of the original's sentence), `dances` 0.06 (another verb of the original's sentence).
- Layer 0 at 6 (shared verb), 0.94: another verb of the original's sentence 0.80, a word absent from the original 0.12, the adjective 0.02. Most frequent: `unwinds` 0.08 (another verb of the original's sentence), `dances` 0.06 (another verb of the original's sentence), `zooms` 0.06 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.07 ± 1.76 in the original, +21.13 ± 1.58 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.05 ± 0.04 | 0.00 ± 0.00 | 0.09 ± 0.07 |
| Layer 1 | 0.12 ± 0.08 | 0.00 ± 0.00 | 0.41 ± 0.14 |
| Layer 0 | 0.06 ± 0.05 | 0.00 ± 0.01 | 0.38 ± 0.13 |
| Embedding | 0.42 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_det_verb_into_adj_offset0](C1_det_verb_into_adj_offset0.png)

#### C1, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog touches this tiger` -> `this dog kicks who iguana this tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog touches waits` -> `this zany dog touches who iguana waits`.
- M2 is read at position 11 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 11). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.59 ± 3.23 in the original, -16.78 ± 3.27 in the counterfactual. Unpatched raw difference in the original's favour: +16.59 ± 3.23. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 0.87 ± 0.12, Layer 0 0.61 ± 0.12, Layer 1 0.60 ± 0.15; position 6 (shared verb): Layer 0 0.69 ± 0.09, Layer 1 0.53 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 2 0.22 ± 0.11.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.71 ± 0.03 in the original, +9.72 ± 0.10 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 0 0.90 ± 0.05, Layer 1 0.90 ± 0.04, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(noun) - logit(adjective)`: +24.26 ± 4.60 in the original, -24.14 ± 4.57 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.22 ± 0.11 | 0.00 ± 0.00 | 0.19 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.87 ± 0.03 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.60 ± 0.15 | 0.00 ± 0.00 | 0.53 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.90 ± 0.04 | 0.99 ± 0.00 | -0.01 ± 0.02 | 0.00 ± 0.00 | 0.67 |
| Layer 0 | 0.61 ± 0.12 | 0.00 ± 0.00 | 0.69 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.90 ± 0.05 | 1.00 ± 0.00 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.94 |
| Embedding | 0.87 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 11 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.59 ± 3.23 | +16.59 ± 3.23 | +16.59 ± 3.23 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +9.31 ± 4.06 | +16.60 ± 3.23 | +10.54 ± 4.31 | 0.81 / 0.02 / 0.17 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -3.43 ± 4.82 | +16.59 ± 3.24 | -0.87 ± 4.80 | 0.03 / 0.17 / 0.80 | 1.00 / 0.00 / 0.00 | 0.33 / 0.67 / 0.00 |
| Layer 0 | -3.63 ± 3.72 | +16.58 ± 3.25 | -6.61 ± 3.40 | 0.00 / 0.25 / 0.75 | 1.00 / 0.00 / 0.00 | 0.06 / 0.94 / 0.00 |
| Embedding | -12.34 ± 4.54 | +16.59 ± 3.23 | +16.59 ± 3.23 | 0.00 / 0.59 / 0.41 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 4 (swapped word), 0.17: a word absent from the original 0.17. Most frequent: `ignores` 0.03, `upsets` 0.03, `admires` 0.02.
- Layer 1 at 4 (swapped word), 0.80: a word absent from the original 0.47, the noun 0.25, another word of the original 0.08. Most frequent: `the` 0.08 (another word of the original), `bird` 0.05 (the noun), `grabs` 0.05 (a word absent from the original).
- Layer 0 at 4 (swapped word), 0.75: a word absent from the original 0.39, another word of the original 0.36. Most frequent: `the` 0.30 (another word of the original), `upsets` 0.08 (a word absent from the original), `grabs` 0.06 (a word absent from the original).
- Embedding at 4 (swapped word), 0.41: another word of the original 0.41. Most frequent: `the` 0.38, `this` 0.03.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.13 ± 1.58 in the original, -19.07 ± 1.76 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.00 |
| Embedding | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1_det_adj_into_verb_offset0](C1_det_adj_into_verb_offset0.png)

### C2: the shared verb closes relative clause 1 / matrix clause; after an inner clause

Adjective sentence F030 `N [N [_ V] V _] V` with an adjective, verb sentence F037 `N [_ V N [_ V]] V N`.

#### C2, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog which pauses touches waits` -> `pauses which zany dog touches who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog which pauses touches tiger` -> `pauses which dog kicks who iguana tiger touches`.
- M2 is read at position 13 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.34 ± 3.27 in the original, +16.47 ± 3.18 in the counterfactual. Unpatched raw difference in the original's favour: +16.34 ± 3.27. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.84 ± 0.10, Layer 1 0.70 ± 0.17.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 2 0.37 ± 0.15; position 7 (shared verb): Layer 0 0.27 ± 0.18, Layer 1 0.23 ± 0.17.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.78 ± 0.05 in the original, -8.65 ± 0.03 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 0.78 ± 0.35, Layer 1 0.75 ± 0.36, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 11 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(noun) - logit(adjective)`: -24.73 ± 4.37 in the original, +25.30 ± 4.57 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.37 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.19 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.93 ± 0.03 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.70 ± 0.17 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.23 ± 0.17 | 0.00 ± 0.00 | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.75 ± 0.36 | 1.00 ± 0.02 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.84 ± 0.10 | 0.00 ± 0.01 | 0.02 ± 0.02 | 0.00 ± 0.01 | 0.27 ± 0.18 | 0.01 ± 0.00 | 0.02 ± 0.00 | 0.01 ± 0.00 | 0.02 ± 0.00 | 0.78 ± 0.35 | 1.00 ± 0.02 | -0.01 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 13 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +16.34 ± 3.27 | +16.34 ± 3.27 | +16.34 ± 3.27 | +16.34 ± 3.27 | +16.34 ± 3.27 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +4.20 ± 5.79 | +16.34 ± 3.29 | +16.34 ± 3.27 | +16.34 ± 3.27 | +10.23 ± 3.35 | 0.80 / 0.20 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -6.82 ± 6.68 | +16.31 ± 3.27 | +16.31 ± 3.30 | +16.33 ± 3.27 | +8.90 ± 6.15 | 0.17 / 0.83 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.80 / 0.02 / 0.19 |
| Layer 0 | -11.34 ± 4.55 | +16.29 ± 3.27 | +15.84 ± 3.19 | +16.27 ± 3.31 | +7.43 ± 6.20 | 0.02 / 0.98 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.73 / 0.02 / 0.25 |
| Embedding | -16.42 ± 3.20 | +16.34 ± 3.27 | +16.34 ± 3.27 | +16.34 ± 3.27 | +16.34 ± 3.27 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 7 (shared verb), 0.19: a word absent from the original 0.19. Most frequent: `observes` 0.03, `upsets` 0.03, `bites` 0.02.
- Layer 0 at 7 (shared verb), 0.25: a word absent from the original 0.25. Most frequent: `hugs` 0.05, `observes` 0.03, `upsets` 0.03.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 13 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.38 ± 1.72 in the original, +21.20 ± 1.67 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.08 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.13 ± 0.05 |
| Layer 1 | 0.23 ± 0.12 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.17 ± 0.12 |
| Layer 0 | 0.31 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.20 ± 0.13 |
| Embedding | 0.42 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_bare_verb_into_adj_offset0](C2_bare_verb_into_adj_offset0.png)

#### C2, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog which pauses touches tiger` -> `pauses which dog kicks who iguana tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog which pauses touches waits` -> `pauses which zany dog touches who iguana waits`.
- M2 is read at position 12 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 13). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.47 ± 3.18 in the original, -16.34 ± 3.27 in the counterfactual. Unpatched raw difference in the original's favour: +16.47 ± 3.18. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.63 ± 0.17, Layer 1 0.55 ± 0.16.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 2 0.37 ± 0.10.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.65 ± 0.03 in the original, +8.78 ± 0.05 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 0.95 ± 0.01, Layer 1 0.95 ± 0.01, Layer 2 0.99 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 11 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(noun) - logit(adjective)`: +25.30 ± 4.57 in the original, -24.73 ± 4.37 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.37 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.81 ± 0.10 | -0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.55 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.05 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.95 ± 0.01 | 1.00 ± 0.01 | -0.02 ± 0.02 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.63 ± 0.17 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.95 ± 0.01 | 1.01 ± 0.01 | -0.03 ± 0.02 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +16.47 ± 3.18 | +16.47 ± 3.18 | +16.47 ± 3.18 | +16.47 ± 3.18 | +16.47 ± 3.18 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +4.23 ± 3.26 | +16.45 ± 3.17 | +16.47 ± 3.18 | +16.47 ± 3.18 | +14.25 ± 3.52 | 0.47 / 0.02 / 0.52 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -1.66 ± 4.78 | +16.44 ± 3.18 | +16.51 ± 3.18 | +16.47 ± 3.18 | +14.86 ± 3.38 | 0.05 / 0.08 / 0.88 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -4.28 ± 5.44 | +16.43 ± 3.18 | +16.51 ± 3.19 | +16.46 ± 3.18 | +16.05 ± 3.26 | 0.03 / 0.36 / 0.61 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.30 ± 3.27 | +16.47 ± 3.18 | +16.47 ± 3.18 | +16.47 ± 3.18 | +16.47 ± 3.18 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 3 (swapped word), 0.52: a word absent from the original 0.52. Most frequent: `ignores` 0.05, `lifts` 0.05, `touches` 0.05.
- Layer 1 at 3 (swapped word), 0.88: a word absent from the original 0.84, the noun 0.03. Most frequent: `grabs` 0.20 (a word absent from the original), `hugs` 0.12 (a word absent from the original), `sees` 0.08 (a word absent from the original).
- Layer 0 at 3 (swapped word), 0.61: a word absent from the original 0.61. Most frequent: `grabs` 0.17, `hugs` 0.11, `upsets` 0.08.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 13 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.20 ± 1.67 in the original, -20.38 ± 1.72 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2_bare_adj_into_verb_offset0](C2_bare_adj_into_verb_offset0.png)

#### C2, det, verb_into_adj

Not reported: 0 of 64 pairs translated (original 64, counterfactual 0), fewer than 16.

![C2_det_verb_into_adj_offset0](C2_det_verb_into_adj_offset0.png)

#### C2, det, adj_into_verb

Not reported: 0 of 64 pairs translated (original 0, counterfactual 64), fewer than 16.

![C2_det_adj_into_verb_offset0](C2_det_adj_into_verb_offset0.png)

### C3: the shared verb closes relative clause 2 / matrix clause

Adjective sentence F032 `N [_ V N [N V _]] V` with an adjective, verb sentence F039 `N [_ V N [_ V N]] V N`.

#### C3, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- M2 is read at position 12 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 11). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.13 ± 3.17 in the original, +15.99 ± 3.14 in the counterfactual. Unpatched raw difference in the original's favour: +16.13 ± 3.17. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.01 ± 0.01; position 8 (shared verb): Layer 0 0.54 ± 0.10, Layer 1 0.54 ± 0.11.
- M2 partial (mean at least 0.2, below 0.5): position 6 (swapped word): Layer 0 0.21 ± 0.09; position 8 (shared verb): Layer 2 0.30 ± 0.09.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.70 ± 0.05 in the original, -8.65 ± 0.03 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: -23.53 ± 4.38 in the original, +23.82 ± 4.35 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.30 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.93 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 1 | 0.16 ± 0.07 | 0.00 ± 0.01 | 0.54 ± 0.11 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 1.03 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 |
| Layer 0 | 0.21 ± 0.09 | 0.00 ± 0.00 | 0.54 ± 0.10 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 1.02 ± 0.02 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.08 |
| Embedding | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.13 ± 3.17 | +16.13 ± 3.17 | +16.13 ± 3.17 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +14.97 ± 3.39 | +16.09 ± 3.17 | +6.63 ± 3.31 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.88 / 0.02 / 0.11 |
| Layer 1 | +11.21 ± 3.67 | +16.21 ± 3.18 | -1.10 ± 3.36 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.08 / 0.92 |
| Layer 0 | +9.60 ± 4.13 | +16.18 ± 3.17 | -1.04 ± 3.19 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.08 / 0.92 |
| Embedding | -16.20 ± 3.15 | +16.13 ± 3.17 | +16.13 ± 3.17 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 8 (shared verb), 0.11: a word absent from the original 0.11. Most frequent: `escorts` 0.03, `grabs` 0.02, `ignores` 0.02.
- Layer 1 at 8 (shared verb), 0.92: a word absent from the original 0.83, another verb of the original's sentence 0.09. Most frequent: `escorts` 0.25 (a word absent from the original), `upsets` 0.17 (a word absent from the original), `grabs` 0.14 (a word absent from the original).
- Layer 0 at 8 (shared verb), 0.92: a word absent from the original 0.81, another verb of the original's sentence 0.11. Most frequent: `escorts` 0.22 (a word absent from the original), `upsets` 0.16 (a word absent from the original), `grabs` 0.14 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.30 ± 1.39 in the original, +20.58 ± 1.54 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.31 ± 0.05 |
| Layer 1 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.52 ± 0.06 |
| Layer 0 | 0.02 ± 0.03 | -0.01 ± 0.00 | 0.51 ± 0.05 |
| Embedding | 0.43 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_bare_verb_into_adj_offset0](C3_bare_verb_into_adj_offset0.png)

#### C3, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar` -> `tiger kicks which dog lifts who iguana jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who lifts dog which zany tiger touches waits` -> `zany tiger touches which dog lifts who iguana waits`.
- M2 is read at position 11 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +15.99 ± 3.14 in the original, -16.13 ± 3.17 in the counterfactual. Unpatched raw difference in the original's favour: +15.99 ± 3.14. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01; position 8 (shared verb): Layer 0 0.63 ± 0.16, Layer 1 0.74 ± 0.15, Layer 2 0.75 ± 0.05.
- M2 partial (mean at least 0.2, below 0.5): position 6 (swapped word): Layer 0 0.46 ± 0.16, Layer 1 0.47 ± 0.17, Layer 2 0.31 ± 0.15.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.65 ± 0.03 in the original, +8.70 ± 0.05 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.97 ± 0.01, Layer 1 0.96 ± 0.01, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: +23.82 ± 4.35 in the original, -23.53 ± 4.38 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.31 ± 0.15 | 0.00 ± 0.01 | 0.75 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.86 ± 0.05 | -0.03 ± 0.02 | 0.00 ± 0.00 | 1.00 |
| Layer 1 | 0.47 ± 0.17 | 0.00 ± 0.01 | 0.74 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.96 ± 0.01 | 1.00 ± 0.00 | -0.03 ± 0.02 | 0.00 ± 0.00 | 0.92 |
| Layer 0 | 0.46 ± 0.16 | 0.00 ± 0.01 | 0.63 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.97 ± 0.01 | 1.01 ± 0.00 | -0.03 ± 0.02 | 0.00 ± 0.00 | 0.84 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 11 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +15.99 ± 3.14 | +15.99 ± 3.14 | +15.99 ± 3.14 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +6.12 ± 4.67 | +16.10 ± 3.15 | -8.17 ± 3.24 | 0.25 / 0.02 / 0.73 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | +0.96 ± 5.25 | +16.09 ± 3.15 | -7.84 ± 5.55 | 0.02 / 0.00 / 0.98 | 1.00 / 0.00 / 0.00 | 0.08 / 0.92 / 0.00 |
| Layer 0 | +1.19 ± 4.97 | +16.04 ± 3.14 | -4.36 ± 5.81 | 0.03 / 0.00 / 0.97 | 1.00 / 0.00 / 0.00 | 0.16 / 0.84 / 0.00 |
| Embedding | -16.09 ± 3.19 | +15.99 ± 3.14 | +15.99 ± 3.14 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 6 (swapped word), 0.73: a word absent from the original 0.53, the noun 0.17, another verb of the original's sentence 0.03. Most frequent: `observes` 0.08 (a word absent from the original), `grabs` 0.06 (a word absent from the original), `ignores` 0.05 (a word absent from the original).
- Layer 1 at 6 (swapped word), 0.98: a word absent from the original 0.61, the noun 0.34, another verb of the original's sentence 0.03. Most frequent: `upsets` 0.11 (a word absent from the original), `rescues` 0.09 (a word absent from the original), `warns` 0.08 (a word absent from the original).
- Layer 0 at 6 (swapped word), 0.97: a word absent from the original 0.81, another verb of the original's sentence 0.09, the noun 0.06. Most frequent: `upsets` 0.16 (a word absent from the original), `grabs` 0.12 (a word absent from the original), `escorts` 0.11 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +20.58 ± 1.54 in the original, -20.30 ± 1.39 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3_bare_adj_into_verb_offset0](C3_bare_adj_into_verb_offset0.png)

#### C3, det, verb_into_adj

Not reported: 10 of 64 pairs translated (original 64, counterfactual 10), fewer than 16.

![C3_det_verb_into_adj_offset0](C3_det_verb_into_adj_offset0.png)

#### C3, det, adj_into_verb

Not reported: 10 of 64 pairs translated (original 10, counterfactual 64), fewer than 16.

![C3_det_adj_into_verb_offset0](C3_det_adj_into_verb_offset0.png)

### C4: the shared verb closes relative clause 2 / relative clause 1; on the subject

Adjective sentence F034 `N [N [N V _] V _] V` with an adjective, verb sentence F033 `N [N [_ V N] V _] V`.

#### C4, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who dog which zany tiger touches admires waits` -> `zany tiger touches which dog admires who iguana waits`.
- Pair 0, counterfactual (verb sentence): `iguana who dog which kicks tiger touches waits` -> `tiger kicks which dog touches who iguana waits`.
- M2 is read at position 12 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 10). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.27 ± 3.22 in the original, +16.47 ± 3.26 in the counterfactual. Unpatched raw difference in the original's favour: +16.27 ± 3.22. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 5 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.82 ± 0.08, Layer 1 0.71 ± 0.12; position 7 (shared verb): Layer 0 0.50 ± 0.13, Layer 1 0.50 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): position 7 (shared verb): Layer 2 0.29 ± 0.10.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 10 of the original (the counterfactual's own value at its position 9). Unpatched `LD = logit(noun) - logit(adjective)`: -24.58 ± 4.35 in the original, +24.64 ± 4.35 in the counterfactual.

| Site | M2 at 5 (swapped word) | M2 at 6 | M2 at 7 (shared verb) | M0 at 5 (swapped word) | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.15 ± 0.06 | 0.00 ± 0.00 | 0.29 ± 0.10 | 0.91 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.71 ± 0.12 | 0.00 ± 0.01 | 0.50 ± 0.13 | 1.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 |
| Layer 0 | 0.82 ± 0.08 | 0.00 ± 0.01 | 0.50 ± 0.13 | 1.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 5 (swapped word) | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 5 (swapped word) | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.27 ± 3.22 | +16.27 ± 3.22 | +16.27 ± 3.22 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +11.58 ± 3.81 | +16.24 ± 3.22 | +6.74 ± 3.74 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.81 / 0.00 / 0.19 |
| Layer 1 | -7.06 ± 4.66 | +16.33 ± 3.24 | -0.12 ± 4.03 | 0.06 / 0.94 / 0.00 | 1.00 / 0.00 / 0.00 | 0.02 / 0.03 / 0.95 |
| Layer 0 | -10.58 ± 3.94 | +16.31 ± 3.22 | -0.10 ± 4.02 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.02 / 0.03 / 0.95 |
| Embedding | -16.35 ± 3.23 | +16.27 ± 3.22 | +16.27 ± 3.22 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 7 (shared verb), 0.19: a word absent from the original 0.19. Most frequent: `escorts` 0.03, `ignores` 0.03, `mocks` 0.03.
- Layer 1 at 7 (shared verb), 0.95: a word absent from the original 0.95. Most frequent: `upsets` 0.22, `hugs` 0.14, `pushes` 0.14.
- Layer 0 at 7 (shared verb), 0.95: a word absent from the original 0.95. Most frequent: `upsets` 0.16, `pushes` 0.14, `hugs` 0.12.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 12 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.50 ± 1.48 in the original, +21.00 ± 1.45 in the counterfactual.

| Site | Relativizer measurement at 5 (swapped word) | at 6 | at 7 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.02 ± 0.02 | -0.01 ± 0.00 | 0.29 ± 0.06 |
| Layer 1 | 0.24 ± 0.11 | 0.00 ± 0.00 | 0.50 ± 0.07 |
| Layer 0 | 0.31 ± 0.11 | 0.00 ± 0.00 | 0.49 ± 0.07 |
| Embedding | 0.45 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_bare_verb_into_adj_offset0](C4_bare_verb_into_adj_offset0.png)

#### C4, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who dog which kicks tiger touches waits` -> `tiger kicks which dog touches who iguana waits`.
- Pair 0, counterfactual (adjective sentence): `iguana who dog which zany tiger touches admires waits` -> `zany tiger touches which dog admires who iguana waits`.
- M2 is read at position 10 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.47 ± 3.26 in the original, -16.27 ± 3.22 in the counterfactual. Unpatched raw difference in the original's favour: +16.47 ± 3.26. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 5 (swapped word): Embedding 1.00 ± 0.01; position 7 (shared verb): Layer 2 0.56 ± 0.09.
- M2 partial (mean at least 0.2, below 0.5): position 5 (swapped word): Layer 0 0.48 ± 0.14, Layer 1 0.47 ± 0.15, Layer 2 0.29 ± 0.14.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 9 of the original (the counterfactual's own value at its position 10). Unpatched `LD = logit(noun) - logit(adjective)`: +24.64 ± 4.35 in the original, -24.58 ± 4.35 in the counterfactual.

| Site | M2 at 5 (swapped word) | M2 at 6 | M2 at 7 (shared verb) | M0 at 5 (swapped word) | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.29 ± 0.14 | 0.00 ± 0.01 | 0.56 ± 0.09 | 0.93 ± 0.02 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.80 |
| Layer 1 | 0.47 ± 0.15 | 0.00 ± 0.00 | 0.13 ± 0.05 | 1.00 ± 0.00 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.48 ± 0.14 | 0.00 ± 0.00 | 0.14 ± 0.05 | 1.00 ± 0.00 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 10 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 5 (swapped word) | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 5 (swapped word) | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.47 ± 3.26 | +16.47 ± 3.26 | +16.47 ± 3.26 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +6.86 ± 4.43 | +16.41 ± 3.28 | -1.85 ± 3.52 | 0.45 / 0.03 / 0.52 | 1.00 / 0.00 / 0.00 | 0.20 / 0.80 / 0.00 |
| Layer 1 | +1.02 ± 4.74 | +16.45 ± 3.27 | +12.39 ± 3.61 | 0.03 / 0.02 / 0.95 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | +0.80 ± 4.50 | +16.45 ± 3.27 | +12.10 ± 3.59 | 0.05 / 0.02 / 0.94 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.24 ± 3.22 | +16.47 ± 3.26 | +16.47 ± 3.26 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 5 (swapped word), 0.52: a word absent from the original 0.52. Most frequent: `upsets` 0.11, `hugs` 0.09, `pushes` 0.06.
- Layer 1 at 5 (swapped word), 0.95: a word absent from the original 0.91, a relativizer of the original's sentence 0.05. Most frequent: `upsets` 0.27 (a word absent from the original), `hugs` 0.20 (a word absent from the original), `escorts` 0.11 (a word absent from the original).
- Layer 0 at 5 (swapped word), 0.94: a word absent from the original 0.89, a relativizer of the original's sentence 0.05. Most frequent: `upsets` 0.27 (a word absent from the original), `hugs` 0.22 (a word absent from the original), `escorts` 0.14 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.00 ± 1.45 in the original, -19.50 ± 1.48 in the counterfactual.

| Site | Relativizer measurement at 5 (swapped word) | at 6 | at 7 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_bare_adj_into_verb_offset0](C4_bare_adj_into_verb_offset0.png)

#### C4, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who the dog which zany tiger touches admires waits` -> `this the zany tiger touches which dog admires who iguana waits`.
- Pair 0, counterfactual (verb sentence): `this iguana who the dog which kicks tiger touches waits` -> `this the tiger kicks which dog touches who iguana waits`.
- M2 is read at position 16 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.41 ± 3.16 in the original, +16.51 ± 3.14 in the counterfactual. Unpatched raw difference in the original's favour: +16.41 ± 3.16. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 0.99 ± 0.01, Layer 0 0.78 ± 0.10, Layer 1 0.53 ± 0.16; position 9 (shared verb): Layer 0 0.51 ± 0.11, Layer 1 0.51 ± 0.11.
- M2 partial (mean at least 0.2, below 0.5): position 9 (shared verb): Layer 2 0.33 ± 0.09.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: -24.04 ± 4.35 in the original, +24.79 ± 4.32 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.08 ± 0.04 | 0.00 ± 0.00 | 0.33 ± 0.09 | 0.93 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.53 ± 0.16 | 0.00 ± 0.01 | 0.51 ± 0.11 | 1.01 ± 0.01 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.05 |
| Layer 0 | 0.78 ± 0.10 | 0.00 ± 0.01 | 0.51 ± 0.11 | 1.01 ± 0.01 | -0.02 ± 0.00 | 0.00 ± 0.00 | 0.05 |
| Embedding | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.41 ± 3.16 | +16.41 ± 3.16 | +16.41 ± 3.16 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +13.80 ± 3.44 | +16.38 ± 3.16 | +5.57 ± 3.19 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.83 / 0.00 / 0.17 |
| Layer 1 | -0.97 ± 5.70 | +16.50 ± 3.17 | -0.33 ± 3.52 | 0.42 / 0.58 / 0.00 | 1.00 / 0.00 / 0.00 | 0.03 / 0.05 / 0.92 |
| Layer 0 | -9.48 ± 3.94 | +16.47 ± 3.16 | -0.15 ± 3.54 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.02 / 0.05 / 0.94 |
| Embedding | -16.34 ± 3.07 | +16.41 ± 3.16 | +16.41 ± 3.16 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 9 (shared verb), 0.17: a word absent from the original 0.17. Most frequent: `escorts` 0.05, `ignores` 0.03, `follows` 0.02.
- Layer 1 at 9 (shared verb), 0.92: a word absent from the original 0.92. Most frequent: `escorts` 0.20, `upsets` 0.20, `hugs` 0.16.
- Layer 0 at 9 (shared verb), 0.94: a word absent from the original 0.94. Most frequent: `upsets` 0.19, `escorts` 0.16, `hugs` 0.16.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.70 ± 1.43 in the original, +21.66 ± 1.60 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.32 ± 0.05 |
| Layer 1 | 0.14 ± 0.09 | 0.00 ± 0.00 | 0.50 ± 0.06 |
| Layer 0 | 0.27 ± 0.10 | 0.00 ± 0.00 | 0.49 ± 0.06 |
| Embedding | 0.42 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_det_verb_into_adj_offset0](C4_det_verb_into_adj_offset0.png)

#### C4, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who the dog which kicks tiger touches waits` -> `this the tiger kicks which dog touches who iguana waits`.
- Pair 0, counterfactual (adjective sentence): `this iguana who the dog which zany tiger touches admires waits` -> `this the zany tiger touches which dog admires who iguana waits`.
- M2 is read at position 14 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.51 ± 3.14 in the original, -16.41 ± 3.16 in the counterfactual. Unpatched raw difference in the original's favour: +16.51 ± 3.14. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.52 ± 0.15; position 9 (shared verb): Layer 2 0.65 ± 0.06.
- M2 partial (mean at least 0.2, below 0.5): position 7 (swapped word): Layer 1 0.48 ± 0.13, Layer 2 0.30 ± 0.11.
- M1 is not reported: a verb follows the shared verb in both sentences.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: +24.79 ± 4.32 in the original, -24.04 ± 4.35 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.30 ± 0.11 | 0.00 ± 0.00 | 0.65 ± 0.06 | 0.92 ± 0.01 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.98 |
| Layer 1 | 0.48 ± 0.13 | 0.00 ± 0.00 | 0.20 ± 0.08 | 1.01 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.52 ± 0.15 | 0.00 ± 0.00 | 0.15 ± 0.05 | 1.01 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.51 ± 3.14 | +16.51 ± 3.14 | +16.51 ± 3.14 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +6.42 ± 3.53 | +16.51 ± 3.15 | -5.15 ± 3.30 | 0.58 / 0.00 / 0.42 | 1.00 / 0.00 / 0.00 | 0.02 / 0.98 / 0.00 |
| Layer 1 | +0.71 ± 4.26 | +16.51 ± 3.14 | +10.10 ± 3.56 | 0.05 / 0.03 / 0.92 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -0.84 ± 4.77 | +16.52 ± 3.14 | +11.78 ± 3.44 | 0.03 / 0.09 / 0.88 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.44 ± 3.16 | +16.51 ± 3.14 | +16.51 ± 3.14 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 7 (swapped word), 0.42: a word absent from the original 0.42. Most frequent: `escorts` 0.06, `hugs` 0.06, `pushes` 0.06.
- Layer 1 at 7 (swapped word), 0.92: a word absent from the original 0.92. Most frequent: `escorts` 0.28, `upsets` 0.19, `hugs` 0.14.
- Layer 0 at 7 (swapped word), 0.88: a word absent from the original 0.88. Most frequent: `escorts` 0.27, `upsets` 0.14, `bite` 0.11.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.66 ± 1.60 in the original, -19.70 ± 1.43 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C4_det_adj_into_verb_offset0](C4_det_adj_into_verb_offset0.png)

### C5: the shared verb closes relative clause 2 / relative clause 1; on the object

Adjective sentence F050 `N V N [N [N V _] V _]` with an adjective, verb sentence F049 `N V N [N [_ V N] V _]`.

#### C5, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana lifts dog who tiger which zany jaguar touches admires` -> `iguana zany jaguar touches which tiger admires who dog lifts`.
- Pair 0, counterfactual (verb sentence): `iguana lifts dog who tiger which kicks jaguar touches` -> `iguana jaguar kicks which tiger touches who dog lifts`.
- M2 is read at position 14 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.19 ± 3.17 in the original, +16.25 ± 3.16 in the counterfactual. Unpatched raw difference in the original's favour: +16.19 ± 3.17. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.91 ± 0.08, Layer 1 0.54 ± 0.23.
- M2 partial (mean at least 0.2, below 0.5): position 9 (shared verb): Layer 0 0.22 ± 0.17, Layer 1 0.42 ± 0.13, Layer 2 0.40 ± 0.09.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 11). Unpatched `LD = logit(noun) - logit(adjective)`: -24.96 ± 4.87 in the original, +24.59 ± 4.57 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.09 ± 0.08 | 0.00 ± 0.00 | 0.40 ± 0.09 | 0.93 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 1 | 0.54 ± 0.23 | 0.00 ± 0.01 | 0.42 ± 0.13 | 1.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 |
| Layer 0 | 0.91 ± 0.08 | 0.00 ± 0.00 | 0.22 ± 0.17 | 1.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.19 ± 3.17 | +16.19 ± 3.17 | +16.19 ± 3.17 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +13.41 ± 3.86 | +16.18 ± 3.16 | +3.47 ± 3.09 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 0.38 / 0.02 / 0.61 |
| Layer 1 | -1.18 ± 7.77 | +16.26 ± 3.17 | +2.47 ± 4.17 | 0.39 / 0.61 / 0.00 | 1.00 / 0.00 / 0.00 | 0.11 / 0.05 / 0.84 |
| Layer 0 | -13.49 ± 4.00 | +16.26 ± 3.17 | +8.81 ± 5.73 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.66 / 0.00 / 0.34 |
| Embedding | -16.14 ± 3.15 | +16.19 ± 3.17 | +16.19 ± 3.17 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 9 (shared verb), 0.61: a word absent from the original 0.58, another verb of the original's sentence 0.03. Most frequent: `escorts` 0.22 (a word absent from the original), `zaps` 0.17 (a word absent from the original), `grabs` 0.11 (a word absent from the original).
- Layer 1 at 9 (shared verb), 0.84: a word absent from the original 0.73, another verb of the original's sentence 0.08, a relativizer of the original's sentence 0.03. Most frequent: `zaps` 0.45 (a word absent from the original), `escorts` 0.30 (a word absent from the original), `grabs` 0.05 (a word absent from the original).
- Layer 0 at 9 (shared verb), 0.34: a word absent from the original 0.28, another verb of the original's sentence 0.06. Most frequent: `zaps` 0.17 (a word absent from the original), `escorts` 0.09 (a word absent from the original), `pushes` 0.03 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -19.83 ± 1.45 in the original, +21.25 ± 1.58 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.43 ± 0.05 |
| Layer 1 | 0.14 ± 0.10 | 0.00 ± 0.00 | 0.45 ± 0.11 |
| Layer 0 | 0.34 ± 0.10 | 0.00 ± 0.00 | 0.23 ± 0.17 |
| Embedding | 0.42 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_bare_verb_into_adj_offset0](C5_bare_verb_into_adj_offset0.png)

#### C5, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana lifts dog who tiger which kicks jaguar touches` -> `iguana jaguar kicks which tiger touches who dog lifts`.
- Pair 0, counterfactual (adjective sentence): `iguana lifts dog who tiger which zany jaguar touches admires` -> `iguana zany jaguar touches which tiger admires who dog lifts`.
- M2 is read at position 12 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.25 ± 3.16 in the original, -16.19 ± 3.17 in the counterfactual. Unpatched raw difference in the original's favour: +16.25 ± 3.16. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 7 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.97 ± 0.06, Layer 1 0.77 ± 0.18; position 9 (shared verb): Layer 2 0.78 ± 0.10.
- M2 partial (mean at least 0.2, below 0.5): position 7 (swapped word): Layer 2 0.40 ± 0.09.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: +24.59 ± 4.57 in the original, -24.96 ± 4.87 in the counterfactual.

| Site | M2 at 7 (swapped word) | M2 at 8 | M2 at 9 (shared verb) | M0 at 7 (swapped word) | M0 at 8 | M0 at 9 (shared verb) | Flip rate at 9 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.40 ± 0.09 | 0.00 ± 0.00 | 0.78 ± 0.10 | 0.97 ± 0.01 | 0.03 ± 0.02 | 0.00 ± 0.00 | 0.97 |
| Layer 1 | 0.77 ± 0.18 | 0.00 ± 0.00 | 0.12 ± 0.06 | 1.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 |
| Layer 0 | 0.97 ± 0.06 | 0.00 ± 0.00 | 0.05 ± 0.02 | 1.00 ± 0.00 | 0.00 ± 0.01 | -0.01 ± 0.01 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 12 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 7 (swapped word) | Raw difference at 8 | Raw difference at 9 (shared verb) | Top prediction at 7 (swapped word) | Top prediction at 8 | Top prediction at 9 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.25 ± 3.16 | +16.25 ± 3.16 | +16.25 ± 3.16 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +3.06 ± 2.91 | +16.25 ± 3.15 | -9.12 ± 4.32 | 0.42 / 0.00 / 0.58 | 1.00 / 0.00 / 0.00 | 0.03 / 0.97 / 0.00 |
| Layer 1 | -8.56 ± 6.08 | +16.25 ± 3.16 | +12.51 ± 3.49 | 0.00 / 0.70 / 0.30 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -15.26 ± 3.73 | +16.26 ± 3.15 | +14.68 ± 3.20 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.18 ± 3.17 | +16.25 ± 3.16 | +16.25 ± 3.16 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 7 (swapped word), 0.58: a word absent from the original 0.50, a relativizer of the original's sentence 0.08. Most frequent: `escorts` 0.22 (a word absent from the original), `grabs` 0.09 (a word absent from the original), `zaps` 0.09 (a word absent from the original).
- Layer 1 at 7 (swapped word), 0.30: a word absent from the original 0.27, a relativizer of the original's sentence 0.02, another verb of the original's sentence 0.02. Most frequent: `escorts` 0.12 (a word absent from the original), `zaps` 0.12 (a word absent from the original), `pushes` 0.02 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.25 ± 1.58 in the original, -19.83 ± 1.45 in the counterfactual.

| Site | Relativizer measurement at 7 (swapped word) | at 8 | at 9 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_bare_adj_into_verb_offset0](C5_bare_adj_into_verb_offset0.png)

#### C5, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana lifts the dog who this tiger which zany jaguar touches admires` -> `this iguana the this zany jaguar touches which tiger admires who dog lifts`.
- Pair 0, counterfactual (verb sentence): `this iguana lifts the dog who this tiger which kicks jaguar touches` -> `this iguana the this jaguar kicks which tiger touches who dog lifts`.
- M2 is read at position 20 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 18). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.43 ± 3.14 in the original, +16.17 ± 3.20 in the counterfactual. Unpatched raw difference in the original's favour: +16.43 ± 3.14. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 10 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.83 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): position 10 (swapped word): Layer 1 0.40 ± 0.25; position 12 (shared verb): Layer 2 0.37 ± 0.11.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 18 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: -25.57 ± 4.85 in the original, +25.79 ± 4.71 in the counterfactual.

| Site | M2 at 10 (swapped word) | M2 at 11 | M2 at 12 (shared verb) | M0 at 10 (swapped word) | M0 at 11 | M0 at 12 (shared verb) | Flip rate at 12 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.11 ± 0.10 | 0.00 ± 0.00 | 0.37 ± 0.11 | 0.91 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 1 | 0.40 ± 0.25 | 0.00 ± 0.01 | 0.04 ± 0.06 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.83 ± 0.14 | 0.00 ± 0.01 | 0.04 ± 0.06 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 20 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 10 (swapped word) | Raw difference at 11 | Raw difference at 12 (shared verb) | Top prediction at 10 (swapped word) | Top prediction at 11 | Top prediction at 12 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.43 ± 3.14 | +16.43 ± 3.14 | +16.43 ± 3.14 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +12.93 ± 4.40 | +16.43 ± 3.13 | +4.49 ± 3.61 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.44 / 0.02 / 0.55 |
| Layer 1 | +3.50 ± 8.55 | +16.48 ± 3.14 | +15.22 ± 3.33 | 0.64 / 0.36 / 0.00 | 1.00 / 0.00 / 0.00 | 0.97 / 0.00 / 0.03 |
| Layer 0 | -10.91 ± 5.64 | +16.47 ± 3.14 | +15.19 ± 3.38 | 0.03 / 0.97 / 0.00 | 1.00 / 0.00 / 0.00 | 0.95 / 0.00 / 0.05 |
| Embedding | -16.12 ± 3.17 | +16.43 ± 3.14 | +16.43 ± 3.14 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 12 (shared verb), 0.55: a word absent from the original 0.50, another verb of the original's sentence 0.05. Most frequent: `rescues` 0.09 (a word absent from the original), `escorts` 0.08 (a word absent from the original), `grabs` 0.06 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 20 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.47 ± 1.41 in the original, +21.03 ± 1.52 in the counterfactual.

| Site | Relativizer measurement at 10 (swapped word) | at 11 | at 12 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.36 ± 0.08 |
| Layer 1 | 0.08 ± 0.10 | 0.00 ± 0.00 | 0.02 ± 0.04 |
| Layer 0 | 0.28 ± 0.12 | 0.00 ± 0.00 | 0.02 ± 0.04 |
| Embedding | 0.40 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_det_verb_into_adj_offset0](C5_det_verb_into_adj_offset0.png)

#### C5, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana lifts the dog who this tiger which kicks jaguar touches` -> `this iguana the this jaguar kicks which tiger touches who dog lifts`.
- Pair 0, counterfactual (adjective sentence): `this iguana lifts the dog who this tiger which zany jaguar touches admires` -> `this iguana the this zany jaguar touches which tiger admires who dog lifts`.
- M2 is read at position 18 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at its position 20). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.17 ± 3.20 in the original, -16.43 ± 3.14 in the counterfactual. Unpatched raw difference in the original's favour: +16.17 ± 3.20. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 10 (swapped word): Embedding 1.00 ± 0.00, Layer 0 1.00 ± 0.01, Layer 1 1.00 ± 0.02; position 12 (shared verb): Layer 2 0.79 ± 0.12.
- M2 partial (mean at least 0.2, below 0.5): position 10 (swapped word): Layer 2 0.44 ± 0.13; position 12 (shared verb): Layer 1 0.28 ± 0.16.
- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(noun) - logit(adjective)`: +25.79 ± 4.71 in the original, -25.57 ± 4.85 in the counterfactual.

| Site | M2 at 10 (swapped word) | M2 at 11 | M2 at 12 (shared verb) | M0 at 10 (swapped word) | M0 at 11 | M0 at 12 (shared verb) | Flip rate at 12 |
|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.44 ± 0.13 | 0.00 ± 0.00 | 0.79 ± 0.12 | 0.95 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.95 |
| Layer 1 | 1.00 ± 0.02 | 0.00 ± 0.00 | 0.28 ± 0.16 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.09 |
| Layer 0 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.09 ± 0.05 | 1.00 ± 0.00 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 18 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 10 (swapped word) | Raw difference at 11 | Raw difference at 12 (shared verb) | Top prediction at 10 (swapped word) | Top prediction at 11 | Top prediction at 12 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.17 ± 3.20 | +16.17 ± 3.20 | +16.17 ± 3.20 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +1.72 ± 4.32 | +16.17 ± 3.20 | -9.60 ± 4.86 | 0.27 / 0.11 / 0.62 | 1.00 / 0.00 / 0.00 | 0.05 / 0.95 / 0.00 |
| Layer 1 | -16.49 ± 3.35 | +16.17 ± 3.20 | +7.24 ± 5.85 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.91 / 0.09 / 0.00 |
| Layer 0 | -16.53 ± 3.30 | +16.19 ± 3.20 | +13.35 ± 3.62 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.46 ± 3.15 | +16.17 ± 3.20 | +16.17 ± 3.20 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 10 (swapped word), 0.62: a word absent from the original 0.61, another verb of the original's sentence 0.02. Most frequent: `escorts` 0.44 (a word absent from the original), `zaps` 0.06 (a word absent from the original), `pushes` 0.05 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 20). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.03 ± 1.52 in the original, -20.47 ± 1.41 in the counterfactual.

| Site | Relativizer measurement at 10 (swapped word) | at 11 | at 12 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C5_det_adj_into_verb_offset0](C5_det_adj_into_verb_offset0.png)

### C1-trained: the shared verb closes relative clause 1 / matrix clause; as C1, inside (1,2)

Adjective sentence F081 `N [N V _] V N [_ V N [_ V]]` with an adjective, verb sentence F079 `N [_ V N] V N [_ V N [_ V]]`.

#### C1-trained, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog touches watches tiger which pushes jaguar who waits` -> `zany dog touches who iguana waits who jaguar pushes which tiger watches`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog touches tiger which pushes jaguar who waits` -> `dog kicks who iguana waits who jaguar pushes which tiger touches`.
- M2 is read at position 15 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 13). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.18 ± 3.12 in the original, +16.43 ± 3.20 in the counterfactual. Unpatched raw difference in the original's favour: +16.18 ± 3.12. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.73 ± 0.12, Layer 1 0.83 ± 0.08, Layer 2 0.57 ± 0.07.
- M2 partial (mean at least 0.2, below 0.5): position 5 (shared verb): Layer 0 0.48 ± 0.13, Layer 1 0.48 ± 0.13.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +9.85 ± 0.07 in the original, -8.72 ± 0.03 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: -24.59 ± 4.33 in the original, +23.71 ± 4.59 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.57 ± 0.07 | 0.00 ± 0.00 | 0.09 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.91 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.83 ± 0.08 | 0.00 ± 0.01 | 0.48 ± 0.13 | 0.00 ± 0.00 | 0.03 ± 0.00 | 1.00 ± 0.00 | 1.03 ± 0.02 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.05 |
| Layer 0 | 0.73 ± 0.12 | 0.00 ± 0.01 | 0.48 ± 0.13 | 0.01 ± 0.00 | 0.04 ± 0.00 | 1.00 ± 0.00 | 1.03 ± 0.02 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.05 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.18 ± 3.12 | +16.18 ± 3.12 | +16.18 ± 3.12 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -2.58 ± 2.77 | +16.16 ± 3.13 | +13.20 ± 2.92 | 0.17 / 0.83 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -11.11 ± 4.24 | +16.21 ± 3.15 | +0.46 ± 3.87 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.03 / 0.05 / 0.92 |
| Layer 0 | -7.96 ± 5.14 | +16.22 ± 3.14 | +0.48 ± 3.83 | 0.05 / 0.95 / 0.00 | 1.00 / 0.00 / 0.00 | 0.03 / 0.05 / 0.92 |
| Embedding | -16.27 ± 3.19 | +16.18 ± 3.12 | +16.18 ± 3.12 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 5 (shared verb), 0.92: a word absent from the original 0.81, another verb of the original's sentence 0.11. Most frequent: `grabs` 0.42 (a word absent from the original), `upsets` 0.11 (a word absent from the original), `hugs` 0.08 (a word absent from the original).
- Layer 0 at 5 (shared verb), 0.92: a word absent from the original 0.81, another verb of the original's sentence 0.11. Most frequent: `grabs` 0.42 (a word absent from the original), `rescues` 0.09 (a word absent from the original), `upsets` 0.09 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.27 ± 1.69 in the original, +21.14 ± 1.59 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.15 ± 0.07 | 0.00 ± 0.00 | 0.06 ± 0.02 |
| Layer 1 | 0.29 ± 0.11 | 0.00 ± 0.00 | 0.40 ± 0.09 |
| Layer 0 | 0.24 ± 0.12 | 0.00 ± 0.00 | 0.39 ± 0.08 |
| Embedding | 0.40 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_bare_verb_into_adj_offset0](C1-trained_bare_verb_into_adj_offset0.png)

#### C1-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog touches tiger which pushes jaguar who waits` -> `dog kicks who iguana waits who jaguar pushes which tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog touches watches tiger which pushes jaguar who waits` -> `zany dog touches who iguana waits who jaguar pushes which tiger watches`.
- M2 is read at position 13 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.43 ± 3.20 in the original, -16.18 ± 3.12 in the counterfactual. Unpatched raw difference in the original's favour: +16.43 ± 3.20. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 0.97 ± 0.09, Layer 0 0.51 ± 0.16, Layer 1 0.51 ± 0.15.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 2 0.26 ± 0.11; position 5 (shared verb): Layer 0 0.39 ± 0.17.
- M1 is read at position 5. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.72 ± 0.03 in the original, +9.85 ± 0.07 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 5 (shared verb): Layer 0 0.92 ± 0.02, Layer 1 0.93 ± 0.01, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: +23.71 ± 4.59 in the original, -24.59 ± 4.33 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.26 ± 0.11 | 0.00 ± 0.00 | 0.09 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.87 ± 0.04 | -0.01 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.51 ± 0.15 | 0.00 ± 0.00 | 0.19 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.93 ± 0.01 | 0.99 ± 0.01 | -0.03 ± 0.02 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.51 ± 0.16 | 0.00 ± 0.00 | 0.39 ± 0.17 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.92 ± 0.02 | 1.01 ± 0.00 | -0.03 ± 0.02 | 0.00 ± 0.00 | 0.27 |
| Embedding | 0.97 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 13 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.43 ± 3.20 | +16.43 ± 3.20 | +16.43 ± 3.20 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +8.04 ± 3.63 | +16.41 ± 3.19 | +13.60 ± 4.47 | 0.83 / 0.00 / 0.17 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.21 ± 4.48 | +16.39 ± 3.19 | +10.48 ± 4.83 | 0.02 / 0.00 / 0.98 | 1.00 / 0.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| Layer 0 | -0.19 ± 4.79 | +16.40 ± 3.19 | +4.10 ± 6.06 | 0.03 / 0.02 / 0.95 | 1.00 / 0.00 / 0.00 | 0.73 / 0.27 / 0.00 |
| Embedding | -15.18 ± 4.03 | +16.43 ± 3.20 | +16.43 ± 3.20 | 0.00 / 0.95 / 0.05 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 3 (swapped word), 0.17: a word absent from the original 0.17. Most frequent: `touches` 0.03, `admires` 0.02, `chases` 0.02.
- Layer 1 at 3 (swapped word), 0.98: a word absent from the original 0.62, the noun 0.33, another verb of the original's sentence 0.03. Most frequent: `grabs` 0.09 (a word absent from the original), `yanks` 0.08 (a word absent from the original), `hugs` 0.06 (a word absent from the original).
- Layer 0 at 3 (swapped word), 0.95: a word absent from the original 0.84, the noun 0.08, another verb of the original's sentence 0.03. Most frequent: `grabs` 0.17 (a word absent from the original), `hugs` 0.09 (a word absent from the original), `yanks` 0.06 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.14 ± 1.59 in the original, -20.27 ± 1.69 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_bare_adj_into_verb_offset0](C1-trained_bare_adj_into_verb_offset0.png)

#### C1-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog touches watches this tiger which pushes the jaguar who waits` -> `this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog touches this tiger which pushes the jaguar who waits` -> `this dog kicks who iguana this the waits who jaguar pushes which tiger touches`.
- M2 is read at position 19 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 17). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.44 ± 3.19 in the original, +16.41 ± 3.26 in the counterfactual. Unpatched raw difference in the original's favour: +16.44 ± 3.19. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.68 ± 0.14, Layer 1 0.81 ± 0.10, Layer 2 0.54 ± 0.09.
- M2 partial (mean at least 0.2, below 0.5): position 6 (shared verb): Layer 0 0.50 ± 0.13, Layer 1 0.50 ± 0.13.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +9.72 ± 0.10 in the original, -8.71 ± 0.03 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(noun) - logit(adjective)`: -24.55 ± 4.51 in the original, +24.53 ± 4.57 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.54 ± 0.09 | 0.00 ± 0.00 | 0.09 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.86 ± 0.03 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.81 ± 0.10 | 0.00 ± 0.01 | 0.50 ± 0.13 | 0.00 ± 0.00 | 0.04 ± 0.01 | 1.00 ± 0.00 | 1.02 ± 0.02 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.05 |
| Layer 0 | 0.68 ± 0.14 | 0.00 ± 0.00 | 0.50 ± 0.13 | 0.01 ± 0.00 | 0.04 ± 0.00 | 1.00 ± 0.00 | 1.03 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 19 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.44 ± 3.19 | +16.44 ± 3.19 | +16.44 ± 3.19 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | -1.41 ± 3.64 | +16.43 ± 3.20 | +13.66 ± 3.25 | 0.34 / 0.66 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -10.24 ± 4.66 | +16.49 ± 3.22 | +0.11 ± 4.09 | 0.02 / 0.98 / 0.00 | 1.00 / 0.00 / 0.00 | 0.02 / 0.05 / 0.94 |
| Layer 0 | -6.13 ± 5.55 | +16.48 ± 3.20 | +0.13 ± 4.05 | 0.11 / 0.89 / 0.00 | 1.00 / 0.00 / 0.00 | 0.02 / 0.05 / 0.94 |
| Embedding | -16.27 ± 3.27 | +16.44 ± 3.19 | +16.44 ± 3.19 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 6 (shared verb), 0.94: a word absent from the original 0.88, another verb of the original's sentence 0.06. Most frequent: `grabs` 0.48 (a word absent from the original), `joyfully` 0.08 (a word absent from the original), `eagerly` 0.06 (a word absent from the original).
- Layer 0 at 6 (shared verb), 0.94: a word absent from the original 0.88, another verb of the original's sentence 0.06. Most frequent: `grabs` 0.47 (a word absent from the original), `joyfully` 0.09 (a word absent from the original), `eagerly` 0.06 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.70 ± 1.70 in the original, +21.76 ± 1.64 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.13 ± 0.07 | 0.00 ± 0.00 | 0.06 ± 0.01 |
| Layer 1 | 0.27 ± 0.11 | 0.01 ± 0.00 | 0.41 ± 0.08 |
| Layer 0 | 0.20 ± 0.11 | 0.01 ± 0.00 | 0.41 ± 0.08 |
| Embedding | 0.39 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_det_verb_into_adj_offset0](C1-trained_det_verb_into_adj_offset0.png)

#### C1-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog touches this tiger which pushes the jaguar who waits` -> `this dog kicks who iguana this the waits who jaguar pushes which tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog touches watches this tiger which pushes the jaguar who waits` -> `this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`.
- M2 is read at position 17 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 19). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.41 ± 3.26 in the original, -16.44 ± 3.19 in the counterfactual. Unpatched raw difference in the original's favour: +16.41 ± 3.26. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 1 0.50 ± 0.15.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 0 0.50 ± 0.14; position 6 (shared verb): Layer 0 0.37 ± 0.15, Layer 1 0.22 ± 0.12.
- M1 is read at position 6. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.71 ± 0.03 in the original, +9.72 ± 0.10 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 6 (shared verb): Layer 0 0.90 ± 0.05, Layer 1 0.90 ± 0.04, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 16 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: +24.53 ± 4.57 in the original, -24.55 ± 4.51 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 (shared verb) | Flip rate at 6 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.09 ± 0.05 | 0.00 ± 0.00 | 0.10 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.87 ± 0.03 | -0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.50 ± 0.15 | 0.00 ± 0.00 | 0.22 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.90 ± 0.04 | 1.00 ± 0.00 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.50 ± 0.14 | 0.00 ± 0.00 | 0.37 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.90 ± 0.05 | 1.01 ± 0.00 | -0.03 ± 0.02 | 0.00 ± 0.00 | 0.22 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 17 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.41 ± 3.26 | +16.41 ± 3.26 | +16.41 ± 3.26 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +13.46 ± 3.20 | +16.39 ± 3.25 | +13.40 ± 4.31 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | +0.04 ± 4.51 | +16.40 ± 3.26 | +9.42 ± 4.99 | 0.09 / 0.02 / 0.89 | 1.00 / 0.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| Layer 0 | +0.07 ± 4.45 | +16.39 ± 3.26 | +4.56 ± 5.81 | 0.09 / 0.02 / 0.89 | 1.00 / 0.00 / 0.00 | 0.78 / 0.22 / 0.00 |
| Embedding | -16.56 ± 3.15 | +16.41 ± 3.26 | +16.41 ± 3.26 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 4 (swapped word), 0.89: a word absent from the original 0.88, another verb of the original's sentence 0.02. Most frequent: `grabs` 0.33 (a word absent from the original), `upsets` 0.16 (a word absent from the original), `hugs` 0.08 (a word absent from the original).
- Layer 0 at 4 (swapped word), 0.89: a word absent from the original 0.88, another verb of the original's sentence 0.02. Most frequent: `grabs` 0.28 (a word absent from the original), `upsets` 0.16 (a word absent from the original), `hugs` 0.08 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 18 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.76 ± 1.64 in the original, -20.70 ± 1.70 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C1-trained_det_adj_into_verb_offset0](C1-trained_det_adj_into_verb_offset0.png)

### C2-trained: the shared verb closes relative clause 1 / matrix clause; as C2, inside (2,1)

Adjective sentence F062 `N [N [_ V] V _] V N [_ V]` with an adjective, verb sentence F061 `N [_ V N [_ V]] V N [_ V]`.

#### C2-trained, bare, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `iguana who zany dog which pauses touches watches tiger who waits` -> `pauses which zany dog touches who iguana waits who tiger watches`.
- Pair 0, counterfactual (verb sentence): `iguana who kicks dog which pauses touches tiger who waits` -> `pauses which dog kicks who iguana waits who tiger touches`.
- M2 is read at position 16 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.30 ± 3.28 in the original, +16.51 ± 3.19 in the counterfactual. Unpatched raw difference in the original's favour: +16.30 ± 3.28. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.88 ± 0.09, Layer 1 0.79 ± 0.16.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 2 0.46 ± 0.16; position 7 (shared verb): Layer 0 0.37 ± 0.16, Layer 1 0.31 ± 0.18, Layer 2 0.21 ± 0.09.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.78 ± 0.05 in the original, -8.65 ± 0.03 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 0.78 ± 0.35, Layer 1 0.75 ± 0.36, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 14 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: -24.47 ± 4.38 in the original, +24.70 ± 4.54 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.46 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.21 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.94 ± 0.03 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.79 ± 0.16 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.31 ± 0.18 | 0.00 ± 0.00 | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.75 ± 0.36 | 1.01 ± 0.02 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.88 ± 0.09 | 0.00 ± 0.01 | 0.01 ± 0.02 | 0.00 ± 0.01 | 0.37 ± 0.16 | 0.01 ± 0.00 | 0.02 ± 0.00 | 0.01 ± 0.00 | 0.02 ± 0.00 | 0.78 ± 0.35 | 1.01 ± 0.02 | -0.01 ± 0.00 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 16 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +16.30 ± 3.28 | +16.30 ± 3.28 | +16.30 ± 3.28 | +16.30 ± 3.28 | +16.30 ± 3.28 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +1.10 ± 6.24 | +16.30 ± 3.30 | +16.30 ± 3.28 | +16.30 ± 3.28 | +9.56 ± 3.46 | 0.55 / 0.45 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.97 / 0.00 / 0.03 |
| Layer 1 | -9.82 ± 6.06 | +16.27 ± 3.28 | +16.32 ± 3.31 | +16.30 ± 3.28 | +6.33 ± 6.16 | 0.08 / 0.92 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.53 / 0.02 / 0.45 |
| Layer 0 | -12.66 ± 4.20 | +16.26 ± 3.28 | +15.88 ± 3.21 | +16.25 ± 3.31 | +4.31 ± 5.40 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.39 / 0.03 / 0.58 |
| Embedding | -16.44 ± 3.18 | +16.30 ± 3.28 | +16.30 ± 3.28 | +16.30 ± 3.28 | +16.30 ± 3.28 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 7 (shared verb), 0.45: a word absent from the original 0.27, another verb of the original's sentence 0.19. Most frequent: `hugs` 0.06 (a word absent from the original), `questions` 0.06 (another verb of the original's sentence), `lifts` 0.05 (a word absent from the original).
- Layer 0 at 7 (shared verb), 0.58: another verb of the original's sentence 0.33, a word absent from the original 0.25. Most frequent: `hugs` 0.08 (a word absent from the original), `questions` 0.06 (another verb of the original's sentence), `observes` 0.05 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 16 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.91 ± 1.67 in the original, +20.99 ± 1.66 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.11 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.13 ± 0.06 |
| Layer 1 | 0.28 ± 0.12 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.20 ± 0.13 |
| Layer 0 | 0.33 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.25 ± 0.13 |
| Embedding | 0.42 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_bare_verb_into_adj_offset0](C2-trained_bare_verb_into_adj_offset0.png)

#### C2-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who kicks dog which pauses touches tiger who waits` -> `pauses which dog kicks who iguana waits who tiger touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who zany dog which pauses touches watches tiger who waits` -> `pauses which zany dog touches who iguana waits who tiger watches`.
- M2 is read at position 14 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 16). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.51 ± 3.19 in the original, -16.30 ± 3.28 in the counterfactual. Unpatched raw difference in the original's favour: +16.51 ± 3.19. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 3 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.52 ± 0.14, Layer 1 0.51 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): position 3 (swapped word): Layer 2 0.39 ± 0.09.
- M1 is read at position 7. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.65 ± 0.03 in the original, +8.78 ± 0.05 in the counterfactual.
- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00; position 7 (shared verb): Layer 0 0.95 ± 0.01, Layer 1 0.95 ± 0.01, Layer 2 0.99 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(noun) - logit(adjective)`: +24.70 ± 4.54 in the original, -24.47 ± 4.38 in the counterfactual.

| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 | M2 at 6 | M2 at 7 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 | M1 at 6 | M1 at 7 (shared verb) | M0 at 3 (swapped word) | M0 at 4 | M0 at 5 | M0 at 6 | M0 at 7 (shared verb) | Flip rate at 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.39 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.06 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.00 | 0.85 ± 0.08 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.51 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.95 ± 0.01 | 1.00 ± 0.01 | -0.03 ± 0.02 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.52 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.95 ± 0.01 | 1.02 ± 0.01 | -0.03 ± 0.02 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 14 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 (shared verb) | Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +16.51 ± 3.19 | +16.51 ± 3.19 | +16.51 ± 3.19 | +16.51 ± 3.19 | +16.51 ± 3.19 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +3.70 ± 2.89 | +16.49 ± 3.18 | +16.51 ± 3.19 | +16.51 ± 3.19 | +14.47 ± 3.64 | 0.42 / 0.00 / 0.58 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.17 ± 3.76 | +16.48 ± 3.19 | +16.51 ± 3.19 | +16.51 ± 3.19 | +15.23 ± 3.35 | 0.05 / 0.00 / 0.95 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -0.44 ± 4.35 | +16.48 ± 3.19 | +16.52 ± 3.20 | +16.51 ± 3.19 | +16.07 ± 3.25 | 0.05 / 0.05 / 0.91 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.18 ± 3.27 | +16.51 ± 3.19 | +16.51 ± 3.19 | +16.51 ± 3.19 | +16.51 ± 3.19 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 3 (swapped word), 0.58: a word absent from the original 0.58. Most frequent: `admires` 0.05, `ignores` 0.05, `lifts` 0.05.
- Layer 1 at 3 (swapped word), 0.95: a word absent from the original 0.89, the noun 0.06. Most frequent: `hugs` 0.12 (a word absent from the original), `visits` 0.09 (a word absent from the original), `grabs` 0.08 (a word absent from the original).
- Layer 0 at 3 (swapped word), 0.91: a word absent from the original 0.86, the noun 0.05. Most frequent: `hugs` 0.12 (a word absent from the original), `grabs` 0.09 (a word absent from the original), `sees` 0.09 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +20.99 ± 1.66 in the original, -20.91 ± 1.67 in the counterfactual.

| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 | at 6 | at 7 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_bare_adj_into_verb_offset0](C2-trained_bare_adj_into_verb_offset0.png)

#### C2-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who zany dog which pauses touches watches this tiger who waits` -> `this pauses which zany dog touches who iguana this waits who tiger watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who kicks dog which pauses touches this tiger who waits` -> `this pauses which dog kicks who iguana this waits who tiger touches`.
- M2 is read at position 19 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 17). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.34 ± 3.18 in the original, +16.55 ± 3.28 in the counterfactual. Unpatched raw difference in the original's favour: +16.34 ± 3.18. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.92 ± 0.06, Layer 1 0.81 ± 0.16.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 2 0.46 ± 0.16; position 8 (shared verb): Layer 0 0.37 ± 0.17, Layer 1 0.33 ± 0.19.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.79 ± 0.05 in the original, -8.64 ± 0.03 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.85 ± 0.30, Layer 1 0.84 ± 0.30, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 16). Unpatched `LD = logit(noun) - logit(adjective)`: -24.66 ± 4.46 in the original, +24.64 ± 4.56 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.46 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.12 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.93 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.81 ± 0.16 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.33 ± 0.19 | 0.00 ± 0.00 | 0.02 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.84 ± 0.30 | 1.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.92 ± 0.06 | 0.00 ± 0.01 | 0.01 ± 0.02 | 0.00 ± 0.01 | 0.37 ± 0.17 | 0.01 ± 0.00 | 0.02 ± 0.00 | 0.01 ± 0.00 | 0.02 ± 0.00 | 0.85 ± 0.30 | 1.02 ± 0.02 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 19 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +16.34 ± 3.18 | +16.34 ± 3.18 | +16.34 ± 3.18 | +16.34 ± 3.18 | +16.34 ± 3.18 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +1.05 ± 5.96 | +16.33 ± 3.20 | +16.34 ± 3.18 | +16.34 ± 3.18 | +12.43 ± 3.31 | 0.56 / 0.44 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -10.28 ± 5.99 | +16.33 ± 3.18 | +16.31 ± 3.21 | +16.33 ± 3.18 | +5.60 ± 6.47 | 0.09 / 0.91 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.42 / 0.00 / 0.58 |
| Layer 0 | -13.86 ± 3.79 | +16.31 ± 3.17 | +15.86 ± 3.11 | +16.18 ± 3.19 | +4.35 ± 5.57 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.36 / 0.00 / 0.64 |
| Embedding | -16.44 ± 3.27 | +16.34 ± 3.18 | +16.34 ± 3.18 | +16.34 ± 3.18 | +16.34 ± 3.18 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 1 at 8 (shared verb), 0.58: another verb of the original's sentence 0.55, a word absent from the original 0.03. Most frequent: `zaps` 0.11 (another verb of the original's sentence), `questions` 0.08 (another verb of the original's sentence), `admires` 0.06 (another verb of the original's sentence).
- Layer 0 at 8 (shared verb), 0.64: another verb of the original's sentence 0.61, a word absent from the original 0.03. Most frequent: `zaps` 0.11 (another verb of the original's sentence), `questions` 0.08 (another verb of the original's sentence), `admires` 0.06 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -21.20 ± 1.65 in the original, +21.61 ± 1.72 in the counterfactual.

| Site | Relativizer measurement at 4 (swapped word) | at 5 | at 6 | at 7 | at 8 (shared verb) |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.11 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.03 |
| Layer 1 | 0.28 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.23 ± 0.15 |
| Layer 0 | 0.35 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.25 ± 0.13 |
| Embedding | 0.41 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C2-trained_det_verb_into_adj_offset0](C2-trained_det_verb_into_adj_offset0.png)

#### C2-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who kicks dog which pauses touches this tiger who waits` -> `this pauses which dog kicks who iguana this waits who tiger touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who zany dog which pauses touches watches this tiger who waits` -> `this pauses which zany dog touches who iguana this waits who tiger watches`.
- M2 is read at position 17 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own value at its position 19). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.55 ± 3.28 in the original, -16.34 ± 3.18 in the counterfactual. Unpatched raw difference in the original's favour: +16.55 ± 3.28. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 4 (swapped word): Embedding 1.00 ± 0.01, Layer 0 0.51 ± 0.13, Layer 1 0.51 ± 0.15.
- M2 partial (mean at least 0.2, below 0.5): position 4 (swapped word): Layer 2 0.26 ± 0.12.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.64 ± 0.03 in the original, +8.79 ± 0.05 in the counterfactual.
- M1 carries: position 4 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.94 ± 0.01, Layer 1 0.95 ± 0.01, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 16 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: +24.64 ± 4.56 in the original, -24.66 ± 4.46 in the counterfactual.

| Site | M2 at 4 (swapped word) | M2 at 5 | M2 at 6 | M2 at 7 | M2 at 8 (shared verb) | M1 at 4 (swapped word) | M1 at 5 | M1 at 6 | M1 at 7 | M1 at 8 (shared verb) | M0 at 4 (swapped word) | M0 at 5 | M0 at 6 | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.26 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.88 ± 0.05 | -0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 1 | 0.51 ± 0.15 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.04 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.95 ± 0.01 | 0.99 ± 0.01 | -0.02 ± 0.01 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 0 | 0.51 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.94 ± 0.01 | 1.01 ± 0.00 | -0.03 ± 0.02 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 17 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 4 (swapped word) | Raw difference at 5 | Raw difference at 6 | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 4 (swapped word) | Top prediction at 5 | Top prediction at 6 | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | +16.55 ± 3.28 | +16.55 ± 3.28 | +16.55 ± 3.28 | +16.55 ± 3.28 | +16.55 ± 3.28 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +7.91 ± 4.11 | +16.54 ± 3.28 | +16.55 ± 3.28 | +16.55 ± 3.29 | +13.99 ± 4.06 | 0.77 / 0.00 / 0.23 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 1 | -0.13 ± 4.55 | +16.54 ± 3.28 | +16.57 ± 3.26 | +16.54 ± 3.28 | +15.39 ± 3.44 | 0.08 / 0.03 / 0.89 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | -0.28 ± 3.96 | +16.53 ± 3.29 | +16.56 ± 3.27 | +16.53 ± 3.29 | +16.34 ± 3.31 | 0.08 / 0.05 / 0.88 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.18 ± 3.15 | +16.55 ± 3.28 | +16.55 ± 3.28 | +16.55 ± 3.28 | +16.55 ± 3.28 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 4 (swapped word), 0.23: a word absent from the original 0.23. Most frequent: `grabs` 0.05, `touches` 0.03, `upsets` 0.03.
- Layer 1 at 4 (swapped word), 0.89: a word absent from the original 0.78, the noun 0.11. Most frequent: `grabs` 0.19 (a word absent from the original), `hugs` 0.11 (a word absent from the original), `sees` 0.09 (a word absent from the original).
- Layer 0 at 4 (swapped word), 0.88: a word absent from the original 0.88. Most frequent: `grabs` 0.27, `upsets` 0.14, `hugs` 0.12.

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 18 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +21.61 ± 1.72 in the original, -21.20 ± 1.65 in the counterfactual.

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
- M2 is read at position 15 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 13). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.17 ± 3.19 in the original, +16.22 ± 3.12 in the counterfactual. Unpatched raw difference in the original's favour: +16.17 ± 3.19. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01; position 8 (shared verb): Layer 0 0.55 ± 0.14, Layer 1 0.55 ± 0.14.
- M2 partial (mean at least 0.2, below 0.5): position 8 (shared verb): Layer 2 0.27 ± 0.11.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.70 ± 0.05 in the original, -8.65 ± 0.03 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 13 of the original (the counterfactual's own value at its position 12). Unpatched `LD = logit(noun) - logit(adjective)`: -23.52 ± 4.37 in the original, +23.61 ± 4.36 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.27 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.94 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 1 | 0.14 ± 0.07 | 0.00 ± 0.01 | 0.55 ± 0.14 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 1.04 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 |
| Layer 0 | 0.20 ± 0.10 | 0.00 ± 0.01 | 0.55 ± 0.14 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 1.03 ± 0.02 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.08 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 15 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.17 ± 3.19 | +16.17 ± 3.19 | +16.17 ± 3.19 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +15.09 ± 3.51 | +16.11 ± 3.17 | +7.54 ± 4.02 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.88 / 0.02 / 0.11 |
| Layer 1 | +11.63 ± 3.86 | +16.24 ± 3.18 | -1.53 ± 4.49 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.08 / 0.92 |
| Layer 0 | +9.89 ± 4.24 | +16.21 ± 3.18 | -1.51 ± 4.40 | 0.98 / 0.02 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.08 / 0.92 |
| Embedding | -16.19 ± 3.13 | +16.17 ± 3.19 | +16.17 ± 3.19 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 8 (shared verb), 0.11: a word absent from the original 0.11. Most frequent: `escorts` 0.03, `grabs` 0.02, `hugs` 0.02.
- Layer 1 at 8 (shared verb), 0.92: a word absent from the original 0.84, another verb of the original's sentence 0.08. Most frequent: `escorts` 0.36 (a word absent from the original), `grabs` 0.23 (a word absent from the original), `upsets` 0.12 (a word absent from the original).
- Layer 0 at 8 (shared verb), 0.92: a word absent from the original 0.81, another verb of the original's sentence 0.11. Most frequent: `escorts` 0.34 (a word absent from the original), `grabs` 0.25 (a word absent from the original), `upsets` 0.12 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 15 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.26 ± 1.37 in the original, +20.56 ± 1.65 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.29 ± 0.06 |
| Layer 1 | 0.01 ± 0.02 | -0.01 ± 0.00 | 0.53 ± 0.07 |
| Layer 0 | 0.02 ± 0.03 | -0.01 ± 0.00 | 0.53 ± 0.07 |
| Embedding | 0.42 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_bare_verb_into_adj_offset0](C3-trained_bare_verb_into_adj_offset0.png)

#### C3-trained, bare, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `iguana who lifts dog which kicks tiger touches jaguar who waits` -> `tiger kicks which dog lifts who iguana waits who jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `iguana who lifts dog which zany tiger touches watches jaguar who waits` -> `zany tiger touches which dog lifts who iguana waits who jaguar watches`.
- M2 is read at position 13 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 15). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.22 ± 3.12 in the original, -16.17 ± 3.19 in the counterfactual. Unpatched raw difference in the original's favour: +16.22 ± 3.12. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 6 (swapped word): Embedding 1.00 ± 0.01; position 8 (shared verb): Layer 1 0.62 ± 0.19, Layer 2 0.77 ± 0.06.
- M2 partial (mean at least 0.2, below 0.5): position 6 (swapped word): Layer 0 0.46 ± 0.17, Layer 1 0.46 ± 0.18, Layer 2 0.32 ± 0.16; position 8 (shared verb): Layer 0 0.41 ± 0.18.
- M1 is read at position 8. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.65 ± 0.03 in the original, +8.70 ± 0.05 in the counterfactual.
- M1 carries: position 6 (swapped word): Embedding 1.00 ± 0.00; position 8 (shared verb): Layer 0 0.97 ± 0.01, Layer 1 0.96 ± 0.01, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 12 of the original (the counterfactual's own value at its position 13). Unpatched `LD = logit(noun) - logit(adjective)`: +23.61 ± 4.36 in the original, -23.52 ± 4.37 in the counterfactual.

| Site | M2 at 6 (swapped word) | M2 at 7 | M2 at 8 (shared verb) | M1 at 6 (swapped word) | M1 at 7 | M1 at 8 (shared verb) | M0 at 6 (swapped word) | M0 at 7 | M0 at 8 (shared verb) | Flip rate at 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.32 ± 0.16 | 0.00 ± 0.01 | 0.77 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.86 ± 0.04 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.98 |
| Layer 1 | 0.46 ± 0.18 | 0.00 ± 0.01 | 0.62 ± 0.19 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.96 ± 0.01 | 1.00 ± 0.00 | -0.03 ± 0.02 | 0.00 ± 0.00 | 0.77 |
| Layer 0 | 0.46 ± 0.17 | 0.00 ± 0.00 | 0.41 ± 0.18 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.97 ± 0.01 | 1.01 ± 0.00 | -0.03 ± 0.02 | 0.00 ± 0.00 | 0.33 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 13 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 6 (swapped word) | Raw difference at 7 | Raw difference at 8 (shared verb) | Top prediction at 6 (swapped word) | Top prediction at 7 | Top prediction at 8 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.22 ± 3.12 | +16.22 ± 3.12 | +16.22 ± 3.12 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +5.89 ± 4.91 | +16.21 ± 3.15 | -8.92 ± 3.50 | 0.31 / 0.02 / 0.67 | 1.00 / 0.00 / 0.00 | 0.02 / 0.98 / 0.00 |
| Layer 1 | +1.16 ± 5.40 | +16.23 ± 3.14 | -3.94 ± 6.78 | 0.03 / 0.02 / 0.95 | 1.00 / 0.00 / 0.00 | 0.23 / 0.77 / 0.00 |
| Layer 0 | +1.25 ± 5.34 | +16.22 ± 3.13 | +2.96 ± 6.41 | 0.03 / 0.02 / 0.95 | 1.00 / 0.00 / 0.00 | 0.66 / 0.33 / 0.02 |
| Embedding | -16.13 ± 3.21 | +16.22 ± 3.12 | +16.22 ± 3.12 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 6 (swapped word), 0.67: a word absent from the original 0.58, the noun 0.05, another verb of the original's sentence 0.05. Most frequent: `observes` 0.08 (a word absent from the original), `grabs` 0.06 (a word absent from the original), `ignores` 0.05 (a word absent from the original).
- Layer 1 at 6 (swapped word), 0.95: a word absent from the original 0.75, the noun 0.16, another verb of the original's sentence 0.05. Most frequent: `upsets` 0.12 (a word absent from the original), `grabs` 0.11 (a word absent from the original), `warns` 0.09 (a word absent from the original).
- Layer 0 at 6 (swapped word), 0.95: a word absent from the original 0.80, the noun 0.08, another verb of the original's sentence 0.08. Most frequent: `upsets` 0.14 (a word absent from the original), `escorts` 0.12 (a word absent from the original), `grabs` 0.12 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 14 of the original (the counterfactual's own value at its position 15). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +20.56 ± 1.65 in the original, -20.26 ± 1.37 in the counterfactual.

| Site | Relativizer measurement at 6 (swapped word) | at 7 | at 8 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_bare_adj_into_verb_offset0](C3-trained_bare_adj_into_verb_offset0.png)

#### C3-trained, det, verb_into_adj

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (adjective sentence): `this iguana who lifts the dog which zany tiger touches watches the jaguar who waits` -> `this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`.
- Pair 0, counterfactual (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar who waits` -> `this the tiger kicks which dog lifts who iguana the waits who jaguar touches`.
- M2 is read at position 20 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 18). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -16.32 ± 3.18 in the original, +16.42 ± 3.13 in the counterfactual. Unpatched raw difference in the original's favour: +16.32 ± 3.18. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the shared verb's position unused.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.00, Layer 0 0.66 ± 0.18; position 10 (shared verb): Layer 0 0.54 ± 0.13, Layer 1 0.54 ± 0.13.
- M2 partial (mean at least 0.2, below 0.5): position 8 (swapped word): Layer 1 0.49 ± 0.19, Layer 2 0.20 ± 0.14; position 10 (shared verb): Layer 2 0.31 ± 0.10.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: +8.67 ± 0.04 in the original, -8.63 ± 0.04 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 0 1.00 ± 0.00, Layer 1 1.00 ± 0.00, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 18 of the original (the counterfactual's own value at its position 17). Unpatched `LD = logit(noun) - logit(adjective)`: -23.35 ± 4.38 in the original, +24.08 ± 4.41 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.20 ± 0.14 | 0.00 ± 0.00 | 0.31 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.91 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 |
| Layer 1 | 0.49 ± 0.19 | 0.00 ± 0.01 | 0.54 ± 0.13 | 0.00 ± 0.00 | 0.02 ± 0.01 | 1.00 ± 0.00 | 1.02 ± 0.02 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.06 |
| Layer 0 | 0.66 ± 0.18 | 0.00 ± 0.01 | 0.54 ± 0.13 | 0.00 ± 0.00 | 0.02 ± 0.00 | 1.00 ± 0.00 | 1.02 ± 0.02 | -0.01 ± 0.00 | 0.00 ± 0.00 | 0.06 |
| Embedding | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 20 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.32 ± 3.18 | +16.32 ± 3.18 | +16.32 ± 3.18 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +9.70 ± 5.27 | +16.25 ± 3.16 | +6.12 ± 3.64 | 0.95 / 0.05 / 0.00 | 1.00 / 0.00 / 0.00 | 0.77 / 0.02 / 0.22 |
| Layer 1 | +0.13 ± 6.69 | +16.37 ± 3.18 | -1.43 ± 4.18 | 0.53 / 0.47 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 0.06 / 0.94 |
| Layer 0 | -5.39 ± 6.51 | +16.33 ± 3.17 | -1.39 ± 4.06 | 0.19 / 0.80 / 0.02 | 1.00 / 0.00 / 0.00 | 0.00 / 0.06 / 0.94 |
| Embedding | -16.35 ± 3.12 | +16.32 ± 3.18 | +16.32 ± 3.18 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 10 (shared verb), 0.22: a word absent from the original 0.22. Most frequent: `escorts` 0.08, `nudges` 0.03, `visits` 0.03.
- Layer 1 at 10 (shared verb), 0.94: a word absent from the original 0.81, another verb of the original's sentence 0.12. Most frequent: `escorts` 0.58 (a word absent from the original), `grabs` 0.12 (a word absent from the original), `questions` 0.05 (another verb of the original's sentence).
- Layer 0 at 10 (shared verb), 0.94: a word absent from the original 0.78, another verb of the original's sentence 0.16. Most frequent: `escorts` 0.56 (a word absent from the original), `grabs` 0.11 (a word absent from the original), `questions` 0.05 (another verb of the original's sentence).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 20 of the original (the counterfactual's own value at its position 19). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -20.64 ± 1.39 in the original, +20.72 ± 1.61 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.02 ± 0.04 | 0.00 ± 0.00 | 0.31 ± 0.06 |
| Layer 1 | 0.11 ± 0.09 | 0.00 ± 0.00 | 0.50 ± 0.07 |
| Layer 0 | 0.19 ± 0.10 | 0.00 ± 0.00 | 0.50 ± 0.07 |
| Embedding | 0.40 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_det_verb_into_adj_offset0](C3-trained_det_verb_into_adj_offset0.png)

#### C3-trained, det, adj_into_verb

- Kept: 64 of 64 pairs translated (original 64, counterfactual 64).
- Pair 0, original (verb sentence): `this iguana who lifts the dog which kicks tiger touches the jaguar who waits` -> `this the tiger kicks which dog lifts who iguana the waits who jaguar touches`.
- Pair 0, counterfactual (adjective sentence): `this iguana who lifts the dog which zany tiger touches watches the jaguar who waits` -> `this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`.
- M2 is read at position 18 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value at its position 20). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +16.42 ± 3.13 in the original, -16.32 ± 3.18 in the counterfactual. Unpatched raw difference in the original's favour: +16.42 ± 3.13. Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.
- M2 carries (mean at least 0.5): position 8 (swapped word): Embedding 1.00 ± 0.01; position 10 (shared verb): Layer 2 0.52 ± 0.16.
- M2 partial (mean at least 0.2, below 0.5): position 8 (swapped word): Layer 0 0.46 ± 0.16, Layer 1 0.47 ± 0.16, Layer 2 0.33 ± 0.14.
- M1 is read at position 10. Unpatched `D = log P(verb) - log P(Det, Adj, N)`: -8.63 ± 0.04 in the original, +8.67 ± 0.04 in the counterfactual.
- M1 carries: position 8 (swapped word): Embedding 1.00 ± 0.00; position 10 (shared verb): Layer 0 0.95 ± 0.01, Layer 1 0.95 ± 0.01, Layer 2 1.00 ± 0.00, Layer 3 1.00 ± 0.00.
- M1 partial: none.
- M0, the control, is read at position 17 of the original (the counterfactual's own value at its position 18). Unpatched `LD = logit(noun) - logit(adjective)`: +24.08 ± 4.41 in the original, -23.35 ± 4.38 in the counterfactual.

| Site | M2 at 8 (swapped word) | M2 at 9 | M2 at 10 (shared verb) | M1 at 8 (swapped word) | M1 at 9 | M1 at 10 (shared verb) | M0 at 8 (swapped word) | M0 at 9 | M0 at 10 (shared verb) | Flip rate at 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |
| Layer 2 | 0.33 ± 0.14 | 0.00 ± 0.00 | 0.52 ± 0.16 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.90 ± 0.02 | -0.01 ± 0.02 | 0.00 ± 0.00 | 0.55 |
| Layer 1 | 0.47 ± 0.16 | 0.00 ± 0.00 | 0.13 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.95 ± 0.01 | 1.01 ± 0.00 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.02 |
| Layer 0 | 0.46 ± 0.16 | 0.00 ± 0.00 | 0.06 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.95 ± 0.01 | 1.01 ± 0.00 | -0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 |
| Embedding | 1.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.99 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 |

After the patch, at position 18 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top prediction (original / counterfactual / other).

| Site | Raw difference at 8 (swapped word) | Raw difference at 9 | Raw difference at 10 (shared verb) | Top prediction at 8 (swapped word) | Top prediction at 9 | Top prediction at 10 (shared verb) |
|---|---|---|---|---|---|---|
| Layer 3 | +16.42 ± 3.13 | +16.42 ± 3.13 | +16.42 ± 3.13 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 2 | +5.61 ± 4.27 | +16.46 ± 3.14 | -0.50 ± 5.76 | 0.44 / 0.02 / 0.55 | 1.00 / 0.00 / 0.00 | 0.45 / 0.55 / 0.00 |
| Layer 1 | +1.09 ± 5.08 | +16.43 ± 3.13 | +12.12 ± 4.72 | 0.06 / 0.02 / 0.92 | 1.00 / 0.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| Layer 0 | +1.19 ± 4.93 | +16.44 ± 3.13 | +14.34 ± 3.32 | 0.05 / 0.02 / 0.94 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | -16.34 ± 3.19 | +16.42 ± 3.13 | +16.42 ± 3.13 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs (shares of the kept pairs) and the most frequent ones:

- Layer 2 at 8 (swapped word), 0.55: a word absent from the original 0.48, another verb of the original's sentence 0.06. Most frequent: `grabs` 0.06 (a word absent from the original), `ignores` 0.05 (a word absent from the original), `observes` 0.05 (a word absent from the original).
- Layer 1 at 8 (swapped word), 0.92: a word absent from the original 0.84, another verb of the original's sentence 0.08. Most frequent: `escorts` 0.16 (a word absent from the original), `visits` 0.12 (a word absent from the original), `warns` 0.11 (a word absent from the original).
- Layer 0 at 8 (swapped word), 0.94: a word absent from the original 0.86, another verb of the original's sentence 0.08. Most frequent: `escorts` 0.23 (a word absent from the original), `visits` 0.16 (a word absent from the original), `grabs` 0.09 (a word absent from the original).

The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 19 of the original (the counterfactual's own value at its position 20). Unpatched `LD = logit(relativizer) - logit(shared verb)`: +20.72 ± 1.61 in the original, -20.64 ± 1.39 in the counterfactual.

| Site | Relativizer measurement at 8 (swapped word) | at 9 | at 10 (shared verb) |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |

![C3-trained_det_adj_into_verb_offset0](C3-trained_det_adj_into_verb_offset0.png)

## Other offsets against offset 0

Largest absolute difference, over all cells, between the mean at the offset and the mean at offset 0, with the cell where it is.

| Grid | Kept at offset 0 | Kept at offset 50 | Kept at offset 99 | M2, offset 50 | M2, offset 99 | M1, offset 50 | M1, offset 99 |
|---|---|---|---|---|---|---|---|
| C1, bare, verb_into_adj | 23/64 | 1/64 | 3/64 | – | – | – | – |
| C1, bare, adj_into_verb | 23/64 | 1/64 | 3/64 | – | – | – | – |
| C1, det, verb_into_adj | 64/64 | 63/64 | 62/64 | 0.101 (Layer 1, position 4) | 0.177 (Layer 1, position 4) | 0.005 (Layer 1, position 5) | 0.006 (Layer 0, position 5) |
| C1, det, adj_into_verb | 64/64 | 63/64 | 62/64 | 0.112 (Layer 1, position 6) | 0.145 (Layer 0, position 6) | 0.045 (Layer 1, position 6) | 0.030 (Layer 0, position 6) |
| C2, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.127 (Layer 0, position 7) | 0.158 (Layer 1, position 3) | 0.102 (Layer 0, position 7) | 0.332 (Layer 0, position 7) |
| C2, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.070 (Layer 0, position 3) | 0.105 (Layer 2, position 7) | 0.007 (Layer 1, position 7) | 0.017 (Layer 0, position 3) |
| C2, det, verb_into_adj | 0/64 | 0/64 | 1/64 | – | – | – | – |
| C2, det, adj_into_verb | 0/64 | 0/64 | 1/64 | – | – | – | – |
| C3, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.134 (Layer 0, position 6) | 0.245 (Layer 0, position 6) | 0.002 (Layer 1, position 7) | 0.003 (Layer 0, position 6) |
| C3, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.179 (Layer 0, position 8) | 0.349 (Layer 1, position 8) | 0.000 (Layer 1, position 8) | 0.007 (Layer 0, position 8) |
| C3, det, verb_into_adj | 10/64 | 12/64 | 1/64 | – | – | – | – |
| C3, det, adj_into_verb | 10/64 | 12/64 | 1/64 | – | – | – | – |
| C4, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.115 (Layer 1, position 5) | 0.059 (Layer 2, position 7) | – | – |
| C4, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.084 (Layer 1, position 7) | 0.067 (Layer 0, position 7) | – | – |
| C4, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.160 (Layer 1, position 7) | 0.151 (Layer 1, position 7) | – | – |
| C4, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.080 (Layer 2, position 9) | 0.132 (Layer 2, position 9) | – | – |
| C5, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.256 (Layer 1, position 7) | 0.274 (Layer 1, position 7) | – | – |
| C5, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.076 (Layer 1, position 7) | 0.224 (Layer 1, position 7) | – | – |
| C5, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.329 (Layer 1, position 10) | 0.220 (Layer 1, position 10) | – | – |
| C5, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.179 (Layer 1, position 12) | 0.130 (Layer 1, position 12) | – | – |
| C1-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.148 (Layer 0, position 3) | 0.096 (Layer 0, position 3) | 0.002 (Layer 0, position 3) | 0.003 (Layer 0, position 4) |
| C1-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.151 (Layer 0, position 5) | 0.039 (Layer 2, position 3) | 0.013 (Layer 1, position 5) | 0.013 (Layer 0, position 5) |
| C1-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.062 (Layer 1, position 4) | 0.171 (Layer 0, position 4) | 0.005 (Layer 1, position 5) | 0.006 (Layer 0, position 5) |
| C1-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.095 (Layer 1, position 6) | 0.161 (Layer 0, position 6) | 0.045 (Layer 1, position 6) | 0.030 (Layer 0, position 6) |
| C2-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.168 (Layer 1, position 3) | 0.177 (Layer 1, position 3) | 0.102 (Layer 0, position 7) | 0.332 (Layer 0, position 7) |
| C2-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.093 (Layer 2, position 7) | 0.088 (Layer 2, position 7) | 0.007 (Layer 1, position 7) | 0.017 (Layer 0, position 3) |
| C2-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.261 (Layer 1, position 4) | 0.228 (Layer 0, position 8) | 0.184 (Layer 0, position 8) | 0.168 (Layer 0, position 8) |
| C2-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.165 (Layer 2, position 8) | 0.100 (Layer 0, position 4) | 0.011 (Layer 1, position 8) | 0.016 (Layer 0, position 8) |
| C3-trained, bare, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.153 (Layer 0, position 6) | 0.347 (Layer 0, position 6) | 0.002 (Layer 1, position 7) | 0.003 (Layer 0, position 6) |
| C3-trained, bare, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.161 (Layer 1, position 8) | 0.364 (Layer 1, position 8) | 0.000 (Layer 1, position 8) | 0.007 (Layer 0, position 8) |
| C3-trained, det, verb_into_adj | 64/64 | 64/64 | 64/64 | 0.100 (Layer 1, position 8) | 0.076 (Layer 0, position 8) | 0.004 (Layer 1, position 9) | 0.002 (Layer 0, position 8) |
| C3-trained, det, adj_into_verb | 64/64 | 64/64 | 64/64 | 0.082 (Layer 2, position 10) | 0.024 (Layer 2, position 10) | 0.006 (Layer 1, position 10) | 0.004 (Layer 0, position 10) |

## Construction checks

Before the swapped word the two runs are identical, so every cell there must be 0, for M2, M0, M1 and the relativizer measurement. After the last layer the logits at the shared verb are the counterfactual's, so M1 there must be 1. Both are taken over the kept pairs one by one, not over their mean.

80 of 96 grids are reported; all of them pass both checks (tolerance 0.001).

| Grid | Largest absolute M2 before the swapped word | Largest absolute M0 before the swapped word | Largest absolute M1 before the swapped word | Largest absolute relativizer measurement before the swapped word | M1 at the shared verb after Layer 3, smallest to largest | Passes |
|---|---|---|---|---|---|---|
| C1, bare, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, bare, verb_into_adj, offset 50 | – | – | – | – | – | not reported |
| C1, bare, verb_into_adj, offset 99 | – | – | – | – | – | not reported |
| C1, bare, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C1, bare, adj_into_verb, offset 50 | – | – | – | – | – | not reported |
| C1, bare, adj_into_verb, offset 99 | – | – | – | – | – | not reported |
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
| C2, det, verb_into_adj, offset 0 | – | – | – | – | – | not reported |
| C2, det, verb_into_adj, offset 50 | – | – | – | – | – | not reported |
| C2, det, verb_into_adj, offset 99 | – | – | – | – | – | not reported |
| C2, det, adj_into_verb, offset 0 | – | – | – | – | – | not reported |
| C2, det, adj_into_verb, offset 50 | – | – | – | – | – | not reported |
| C2, det, adj_into_verb, offset 99 | – | – | – | – | – | not reported |
| C3, bare, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, bare, verb_into_adj, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, bare, verb_into_adj, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, bare, adj_into_verb, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, bare, adj_into_verb, offset 50 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, bare, adj_into_verb, offset 99 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |
| C3, det, verb_into_adj, offset 0 | – | – | – | – | – | not reported |
| C3, det, verb_into_adj, offset 50 | – | – | – | – | – | not reported |
| C3, det, verb_into_adj, offset 99 | – | – | – | – | – | not reported |
| C3, det, adj_into_verb, offset 0 | – | – | – | – | – | not reported |
| C3, det, adj_into_verb, offset 50 | – | – | – | – | – | not reported |
| C3, det, adj_into_verb, offset 99 | – | – | – | – | – | not reported |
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
