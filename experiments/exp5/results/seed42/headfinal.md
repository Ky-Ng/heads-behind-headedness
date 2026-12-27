# Experiment 5, seed 42: the head-final residual patch

Written by `run_headfinal.py` from `headfinal.json`. The counterfactual's residual stream is written into the original at one position from `<sep>` on and one site, and M2 (`logit(swapped verb) − logit(shared verb)`, normalized) is read at the M2 reading position, the head-final position that holds the relative clause's noun. The patched positions are `<sep>`, every head-final word before the first one on which the two translations differ, and the M2 reading position itself, each patched from the counterfactual's aligned position. The copied vector is the counterfactual's as it is: where the two positions differ in index it carries the counterfactual's position, at the Embedding as at every other site. The adjective's own head-final position in the adjective sentence has no aligned position in the verb sentence and is not patched. Statistics are over the kept pairs (both sentences translated); a grid with fewer than 16 kept pairs is not reported. Offset 0 only; the other offsets are in `headfinal.json`.

## Grids at offset 0

### C1, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who zany dog touches waits <sep> zany dog touches who iguana waits`
- counterfactual: `<bos> iguana who kicks dog touches tiger <sep> dog kicks who iguana tiger touches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 9 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 8. Not patched: position 8 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 7, from position 7 of the counterfactual | M2 reading position `dog`: position 9, from position 8 of the counterfactual |
|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.74 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.01 ± 0.02 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 9): Layer 2 0.74 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 9 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 7) | M2 reading position (position 9) |
|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C1, bare, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C1_bare_verb_into_adj_offset0.png)

### C1, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who kicks dog touches tiger <sep> dog kicks who iguana tiger touches`
- counterfactual: `<bos> iguana who zany dog touches waits <sep> zany dog touches who iguana waits`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 8 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 9. Not patched from: position 8 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 7, from position 7 of the counterfactual | M2 reading position `dog`: position 8, from position 9 of the counterfactual |
|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.79 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 8): Layer 2 0.79 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 8 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 7) | M2 reading position (position 8) |
|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C1, bare, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C1_bare_adj_into_verb_offset0.png)

### C1, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who zany dog touches waits <sep> this zany dog touches who iguana waits`
- counterfactual: `<bos> this iguana who kicks dog touches this tiger <sep> this dog kicks who iguana this tiger touches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 11 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 11. Not patched: position 10 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: <sep>, head-final word 0. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 8, from position 9 of the counterfactual | head-final word 0 `this`: position 9, from position 10 of the counterfactual | M2 reading position `dog`: position 11, from position 11 of the counterfactual |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.75 ± 0.04 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 11): Layer 2 0.75 ± 0.04, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 11 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 8) | head-final word 0 (position 9) | M2 reading position (position 11) |
|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C1, det, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C1_det_verb_into_adj_offset0.png)

### C1, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who kicks dog touches this tiger <sep> this dog kicks who iguana this tiger touches`
- counterfactual: `<bos> this iguana who zany dog touches waits <sep> this zany dog touches who iguana waits`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 11 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 11. Not patched from: position 10 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: <sep>, head-final word 0. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 9, from position 8 of the counterfactual | head-final word 0 `this`: position 10, from position 9 of the counterfactual | M2 reading position `dog`: position 11, from position 11 of the counterfactual |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.80 ± 0.04 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 11): Layer 2 0.80 ± 0.04, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 11 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 9) | head-final word 0 (position 10) | M2 reading position (position 11) |
|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C1, det, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C1_det_adj_into_verb_offset0.png)

### C2, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who zany dog which pauses touches waits <sep> pauses which zany dog touches who iguana waits`
- counterfactual: `<bos> iguana who kicks dog which pauses touches tiger <sep> pauses which dog kicks who iguana tiger touches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 13 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 12. Not patched: position 12 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 9, from position 9 of the counterfactual | head-final word 0 `pauses`: position 10, from position 10 of the counterfactual | head-final word 1 `which`: position 11, from position 11 of the counterfactual | M2 reading position `dog`: position 13, from position 12 of the counterfactual |
|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.74 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 13): Layer 2 0.74 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 13 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 9) | head-final word 0 (position 10) | head-final word 1 (position 11) | M2 reading position (position 13) |
|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C2, bare, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C2_bare_verb_into_adj_offset0.png)

### C2, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who kicks dog which pauses touches tiger <sep> pauses which dog kicks who iguana tiger touches`
- counterfactual: `<bos> iguana who zany dog which pauses touches waits <sep> pauses which zany dog touches who iguana waits`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 12 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 13. Not patched from: position 12 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 9, from position 9 of the counterfactual | head-final word 0 `pauses`: position 10, from position 10 of the counterfactual | head-final word 1 `which`: position 11, from position 11 of the counterfactual | M2 reading position `dog`: position 12, from position 13 of the counterfactual |
|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.81 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 12): Layer 2 0.81 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 12 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 9) | head-final word 0 (position 10) | head-final word 1 (position 11) | M2 reading position (position 12) |
|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C2, bare, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C2_bare_adj_into_verb_offset0.png)

### C2, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who zany dog which pauses touches waits <sep> this pauses which zany dog touches who iguana waits`
- counterfactual: `<bos> this iguana who kicks dog which pauses touches this tiger <sep> this pauses which dog kicks who iguana this tiger touches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 15 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 15. Not patched: position 14 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: <sep>, head-final word 0, head-final word 1, head-final word 2. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 10, from position 11 of the counterfactual | head-final word 0 `this`: position 11, from position 12 of the counterfactual | head-final word 1 `pauses`: position 12, from position 13 of the counterfactual | head-final word 2 `which`: position 13, from position 14 of the counterfactual | M2 reading position `dog`: position 15, from position 15 of the counterfactual |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.77 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 15): Layer 2 0.77 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 15 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 10) | head-final word 0 (position 11) | head-final word 1 (position 12) | head-final word 2 (position 13) | M2 reading position (position 15) |
|---|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C2, det, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C2_det_verb_into_adj_offset0.png)

### C2, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who kicks dog which pauses touches this tiger <sep> this pauses which dog kicks who iguana this tiger touches`
- counterfactual: `<bos> this iguana who zany dog which pauses touches waits <sep> this pauses which zany dog touches who iguana waits`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 15 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 15. Not patched from: position 14 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: <sep>, head-final word 0, head-final word 1, head-final word 2. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 11, from position 10 of the counterfactual | head-final word 0 `this`: position 12, from position 11 of the counterfactual | head-final word 1 `pauses`: position 13, from position 12 of the counterfactual | head-final word 2 `which`: position 14, from position 13 of the counterfactual | M2 reading position `dog`: position 15, from position 15 of the counterfactual |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.80 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 15): Layer 2 0.80 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 15 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 11) | head-final word 0 (position 12) | head-final word 1 (position 13) | head-final word 2 (position 14) | M2 reading position (position 15) |
|---|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C2, det, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C2_det_adj_into_verb_offset0.png)

### C3, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who lifts dog which zany tiger touches waits <sep> zany tiger touches which dog lifts who iguana waits`
- counterfactual: `<bos> iguana who lifts dog which kicks tiger touches jaguar <sep> tiger kicks which dog lifts who iguana jaguar touches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 12 of the original, the M2 reading position, after the noun `tiger`. The counterfactual's own M2 reading position is 11. Not patched: position 11 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 10, from position 10 of the counterfactual | M2 reading position `tiger`: position 12, from position 11 of the counterfactual |
|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.73 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 12): Layer 2 0.73 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 12 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 10) | M2 reading position (position 12) |
|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C3, bare, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C3_bare_verb_into_adj_offset0.png)

### C3, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who lifts dog which kicks tiger touches jaguar <sep> tiger kicks which dog lifts who iguana jaguar touches`
- counterfactual: `<bos> iguana who lifts dog which zany tiger touches waits <sep> zany tiger touches which dog lifts who iguana waits`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 11 of the original, the M2 reading position, after the noun `tiger`. The counterfactual's own M2 reading position is 12. Not patched from: position 11 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 10, from position 10 of the counterfactual | M2 reading position `tiger`: position 11, from position 12 of the counterfactual |
|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.81 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 11): Layer 2 0.81 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 11 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 10) | M2 reading position (position 11) |
|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C3, bare, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C3_bare_adj_into_verb_offset0.png)

### C3, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who lifts the dog which zany tiger touches waits <sep> this the zany tiger touches which dog lifts who iguana waits`
- counterfactual: `<bos> this iguana who lifts the dog which kicks tiger touches the jaguar <sep> this the tiger kicks which dog lifts who iguana the jaguar touches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 16 of the original, the M2 reading position, after the noun `tiger`. The counterfactual's own M2 reading position is 16. Not patched: position 15 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: <sep>, head-final word 0, head-final word 1. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 12, from position 13 of the counterfactual | head-final word 0 `this`: position 13, from position 14 of the counterfactual | head-final word 1 `the`: position 14, from position 15 of the counterfactual | M2 reading position `tiger`: position 16, from position 16 of the counterfactual |
|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.74 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 16): Layer 2 0.74 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 16 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 12) | head-final word 0 (position 13) | head-final word 1 (position 14) | M2 reading position (position 16) |
|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C3, det, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C3_det_verb_into_adj_offset0.png)

### C3, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who lifts the dog which kicks tiger touches the jaguar <sep> this the tiger kicks which dog lifts who iguana the jaguar touches`
- counterfactual: `<bos> this iguana who lifts the dog which zany tiger touches waits <sep> this the zany tiger touches which dog lifts who iguana waits`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 16 of the original, the M2 reading position, after the noun `tiger`. The counterfactual's own M2 reading position is 16. Not patched from: position 15 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: <sep>, head-final word 0, head-final word 1. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 13, from position 12 of the counterfactual | head-final word 0 `this`: position 14, from position 13 of the counterfactual | head-final word 1 `the`: position 15, from position 14 of the counterfactual | M2 reading position `tiger`: position 16, from position 16 of the counterfactual |
|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.81 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 16): Layer 2 0.81 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 16 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 13) | head-final word 0 (position 14) | head-final word 1 (position 15) | M2 reading position (position 16) |
|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C3, det, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C3_det_adj_into_verb_offset0.png)

### C4, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who dog which zany tiger touches admires waits <sep> zany tiger touches which dog admires who iguana waits`
- counterfactual: `<bos> iguana who dog which kicks tiger touches waits <sep> tiger kicks which dog touches who iguana waits`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 12 of the original, the M2 reading position, after the noun `tiger`. The counterfactual's own M2 reading position is 10. Not patched: position 11 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: <sep>, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 10, from position 9 of the counterfactual | M2 reading position `tiger`: position 12, from position 10 of the counterfactual |
|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.71 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 12): Layer 2 0.71 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 12 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 10) | M2 reading position (position 12) |
|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C4, bare, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C4_bare_verb_into_adj_offset0.png)

### C4, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who dog which kicks tiger touches waits <sep> tiger kicks which dog touches who iguana waits`
- counterfactual: `<bos> iguana who dog which zany tiger touches admires waits <sep> zany tiger touches which dog admires who iguana waits`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 10 of the original, the M2 reading position, after the noun `tiger`. The counterfactual's own M2 reading position is 12. Not patched from: position 11 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: <sep>, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 9, from position 10 of the counterfactual | M2 reading position `tiger`: position 10, from position 12 of the counterfactual |
|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.78 ± 0.06 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 10): Layer 2 0.78 ± 0.06, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 10 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 9) | M2 reading position (position 10) |
|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C4, bare, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C4_bare_adj_into_verb_offset0.png)

### C4, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who the dog which zany tiger touches admires waits <sep> this the zany tiger touches which dog admires who iguana waits`
- counterfactual: `<bos> this iguana who the dog which kicks tiger touches waits <sep> this the tiger kicks which dog touches who iguana waits`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 16 of the original, the M2 reading position, after the noun `tiger`. The counterfactual's own M2 reading position is 14. Not patched: position 15 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: <sep>, head-final word 0, head-final word 1, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 12, from position 11 of the counterfactual | head-final word 0 `this`: position 13, from position 12 of the counterfactual | head-final word 1 `the`: position 14, from position 13 of the counterfactual | M2 reading position `tiger`: position 16, from position 14 of the counterfactual |
|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.74 ± 0.04 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 16): Layer 2 0.74 ± 0.04, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 16 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 12) | head-final word 0 (position 13) | head-final word 1 (position 14) | M2 reading position (position 16) |
|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C4, det, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C4_det_verb_into_adj_offset0.png)

### C4, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who the dog which kicks tiger touches waits <sep> this the tiger kicks which dog touches who iguana waits`
- counterfactual: `<bos> this iguana who the dog which zany tiger touches admires waits <sep> this the zany tiger touches which dog admires who iguana waits`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 14 of the original, the M2 reading position, after the noun `tiger`. The counterfactual's own M2 reading position is 16. Not patched from: position 15 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: <sep>, head-final word 0, head-final word 1, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 11, from position 12 of the counterfactual | head-final word 0 `this`: position 12, from position 13 of the counterfactual | head-final word 1 `the`: position 13, from position 14 of the counterfactual | M2 reading position `tiger`: position 14, from position 16 of the counterfactual |
|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.76 ± 0.06 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 14): Layer 2 0.76 ± 0.06, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 14 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 11) | head-final word 0 (position 12) | head-final word 1 (position 13) | M2 reading position (position 14) |
|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C4, det, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C4_det_adj_into_verb_offset0.png)

### C5, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana lifts dog who tiger which zany jaguar touches admires <sep> iguana zany jaguar touches which tiger admires who dog lifts`
- counterfactual: `<bos> iguana lifts dog who tiger which kicks jaguar touches <sep> iguana jaguar kicks which tiger touches who dog lifts`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 14 of the original, the M2 reading position, after the noun `jaguar`. The counterfactual's own M2 reading position is 12. Not patched: position 13 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: <sep>, head-final word 0, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 11, from position 10 of the counterfactual | head-final word 0 `iguana`: position 12, from position 11 of the counterfactual | M2 reading position `jaguar`: position 14, from position 12 of the counterfactual |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.71 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 14): Layer 2 0.71 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 14 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 11) | head-final word 0 (position 12) | M2 reading position (position 14) |
|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C5, bare, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C5_bare_verb_into_adj_offset0.png)

### C5, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana lifts dog who tiger which kicks jaguar touches <sep> iguana jaguar kicks which tiger touches who dog lifts`
- counterfactual: `<bos> iguana lifts dog who tiger which zany jaguar touches admires <sep> iguana zany jaguar touches which tiger admires who dog lifts`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 12 of the original, the M2 reading position, after the noun `jaguar`. The counterfactual's own M2 reading position is 14. Not patched from: position 13 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: <sep>, head-final word 0, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 10, from position 11 of the counterfactual | head-final word 0 `iguana`: position 11, from position 12 of the counterfactual | M2 reading position `jaguar`: position 12, from position 14 of the counterfactual |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.70 ± 0.08 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 12): Layer 2 0.70 ± 0.08, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 12 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 10) | head-final word 0 (position 11) | M2 reading position (position 12) |
|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.03 / 0.97 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C5, bare, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C5_bare_adj_into_verb_offset0.png)

### C5, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana lifts the dog who this tiger which zany jaguar touches admires <sep> this iguana the this zany jaguar touches which tiger admires who dog lifts`
- counterfactual: `<bos> this iguana lifts the dog who this tiger which kicks jaguar touches <sep> this iguana the this jaguar kicks which tiger touches who dog lifts`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 20 of the original, the M2 reading position, after the noun `jaguar`. The counterfactual's own M2 reading position is 18. Not patched: position 19 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: <sep>, head-final word 0, head-final word 1, head-final word 2, head-final word 3, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 14, from position 13 of the counterfactual | head-final word 0 `this`: position 15, from position 14 of the counterfactual | head-final word 1 `iguana`: position 16, from position 15 of the counterfactual | head-final word 2 `the`: position 17, from position 16 of the counterfactual | head-final word 3 `this`: position 18, from position 17 of the counterfactual | M2 reading position `jaguar`: position 20, from position 18 of the counterfactual |
|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.76 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 20): Layer 2 0.76 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 20 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 14) | head-final word 0 (position 15) | head-final word 1 (position 16) | head-final word 2 (position 17) | head-final word 3 (position 18) | M2 reading position (position 20) |
|---|---|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C5, det, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C5_det_verb_into_adj_offset0.png)

### C5, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana lifts the dog who this tiger which kicks jaguar touches <sep> this iguana the this jaguar kicks which tiger touches who dog lifts`
- counterfactual: `<bos> this iguana lifts the dog who this tiger which zany jaguar touches admires <sep> this iguana the this zany jaguar touches which tiger admires who dog lifts`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 18 of the original, the M2 reading position, after the noun `jaguar`. The counterfactual's own M2 reading position is 20. Not patched from: position 19 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: <sep>, head-final word 0, head-final word 1, head-final word 2, head-final word 3, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 13, from position 14 of the counterfactual | head-final word 0 `this`: position 14, from position 15 of the counterfactual | head-final word 1 `iguana`: position 15, from position 16 of the counterfactual | head-final word 2 `the`: position 16, from position 17 of the counterfactual | head-final word 3 `this`: position 17, from position 18 of the counterfactual | M2 reading position `jaguar`: position 18, from position 20 of the counterfactual |
|---|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.70 ± 0.07 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 18): Layer 2 0.70 ± 0.07, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 18 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 13) | head-final word 0 (position 14) | head-final word 1 (position 15) | head-final word 2 (position 16) | head-final word 3 (position 17) | M2 reading position (position 18) |
|---|---|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.02 / 0.98 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C5, det, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C5_det_adj_into_verb_offset0.png)

### C1-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who zany dog touches watches tiger which pushes jaguar who waits <sep> zany dog touches who iguana waits who jaguar pushes which tiger watches`
- counterfactual: `<bos> iguana who kicks dog touches tiger which pushes jaguar who waits <sep> dog kicks who iguana waits who jaguar pushes which tiger touches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 15 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 13. Not patched: position 14 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: <sep>, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 13, from position 12 of the counterfactual | M2 reading position `dog`: position 15, from position 13 of the counterfactual |
|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.75 ± 0.04 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 15): Layer 2 0.75 ± 0.04, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 15 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 13) | M2 reading position (position 15) |
|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C1-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C1-trained_bare_verb_into_adj_offset0.png)

### C1-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who kicks dog touches tiger which pushes jaguar who waits <sep> dog kicks who iguana waits who jaguar pushes which tiger touches`
- counterfactual: `<bos> iguana who zany dog touches watches tiger which pushes jaguar who waits <sep> zany dog touches who iguana waits who jaguar pushes which tiger watches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 13 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 15. Not patched from: position 14 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: <sep>, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 12, from position 13 of the counterfactual | M2 reading position `dog`: position 13, from position 15 of the counterfactual |
|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.80 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 13): Layer 2 0.80 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 13 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 12) | M2 reading position (position 13) |
|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C1-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C1-trained_bare_adj_into_verb_offset0.png)

### C1-trained, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who zany dog touches watches this tiger which pushes the jaguar who waits <sep> this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`
- counterfactual: `<bos> this iguana who kicks dog touches this tiger which pushes the jaguar who waits <sep> this dog kicks who iguana this the waits who jaguar pushes which tiger touches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 19 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 17. Not patched: position 18 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: <sep>, head-final word 0, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 16, from position 15 of the counterfactual | head-final word 0 `this`: position 17, from position 16 of the counterfactual | M2 reading position `dog`: position 19, from position 17 of the counterfactual |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.75 ± 0.04 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 19): Layer 2 0.75 ± 0.04, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 19 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 16) | head-final word 0 (position 17) | M2 reading position (position 19) |
|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C1-trained, det, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C1-trained_det_verb_into_adj_offset0.png)

### C1-trained, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who kicks dog touches this tiger which pushes the jaguar who waits <sep> this dog kicks who iguana this the waits who jaguar pushes which tiger touches`
- counterfactual: `<bos> this iguana who zany dog touches watches this tiger which pushes the jaguar who waits <sep> this zany dog touches who iguana this the waits who jaguar pushes which tiger watches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 17 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 19. Not patched from: position 18 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: <sep>, head-final word 0, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 15, from position 16 of the counterfactual | head-final word 0 `this`: position 16, from position 17 of the counterfactual | M2 reading position `dog`: position 17, from position 19 of the counterfactual |
|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.80 ± 0.04 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 17): Layer 2 0.80 ± 0.04, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 17 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 15) | head-final word 0 (position 16) | M2 reading position (position 17) |
|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C1-trained, det, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C1-trained_det_adj_into_verb_offset0.png)

### C2-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who zany dog which pauses touches watches tiger who waits <sep> pauses which zany dog touches who iguana waits who tiger watches`
- counterfactual: `<bos> iguana who kicks dog which pauses touches tiger who waits <sep> pauses which dog kicks who iguana waits who tiger touches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 16 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 14. Not patched: position 15 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: <sep>, head-final word 0, head-final word 1, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 12, from position 11 of the counterfactual | head-final word 0 `pauses`: position 13, from position 12 of the counterfactual | head-final word 1 `which`: position 14, from position 13 of the counterfactual | M2 reading position `dog`: position 16, from position 14 of the counterfactual |
|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.75 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 16): Layer 2 0.75 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 16 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 12) | head-final word 0 (position 13) | head-final word 1 (position 14) | M2 reading position (position 16) |
|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C2-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C2-trained_bare_verb_into_adj_offset0.png)

### C2-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who kicks dog which pauses touches tiger who waits <sep> pauses which dog kicks who iguana waits who tiger touches`
- counterfactual: `<bos> iguana who zany dog which pauses touches watches tiger who waits <sep> pauses which zany dog touches who iguana waits who tiger watches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 14 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 16. Not patched from: position 15 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: <sep>, head-final word 0, head-final word 1, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 11, from position 12 of the counterfactual | head-final word 0 `pauses`: position 12, from position 13 of the counterfactual | head-final word 1 `which`: position 13, from position 14 of the counterfactual | M2 reading position `dog`: position 14, from position 16 of the counterfactual |
|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.83 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 14): Layer 2 0.83 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 14 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 11) | head-final word 0 (position 12) | head-final word 1 (position 13) | M2 reading position (position 14) |
|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C2-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C2-trained_bare_adj_into_verb_offset0.png)

### C2-trained, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who zany dog which pauses touches watches this tiger who waits <sep> this pauses which zany dog touches who iguana this waits who tiger watches`
- counterfactual: `<bos> this iguana who kicks dog which pauses touches this tiger who waits <sep> this pauses which dog kicks who iguana this waits who tiger touches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 19 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 17. Not patched: position 18 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: <sep>, head-final word 0, head-final word 1, head-final word 2, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 14, from position 13 of the counterfactual | head-final word 0 `this`: position 15, from position 14 of the counterfactual | head-final word 1 `pauses`: position 16, from position 15 of the counterfactual | head-final word 2 `which`: position 17, from position 16 of the counterfactual | M2 reading position `dog`: position 19, from position 17 of the counterfactual |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.77 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 19): Layer 2 0.77 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 19 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 14) | head-final word 0 (position 15) | head-final word 1 (position 16) | head-final word 2 (position 17) | M2 reading position (position 19) |
|---|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C2-trained, det, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C2-trained_det_verb_into_adj_offset0.png)

### C2-trained, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who kicks dog which pauses touches this tiger who waits <sep> this pauses which dog kicks who iguana this waits who tiger touches`
- counterfactual: `<bos> this iguana who zany dog which pauses touches watches this tiger who waits <sep> this pauses which zany dog touches who iguana this waits who tiger watches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 17 of the original, the M2 reading position, after the noun `dog`. The counterfactual's own M2 reading position is 19. Not patched from: position 18 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: <sep>, head-final word 0, head-final word 1, head-final word 2, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 13, from position 14 of the counterfactual | head-final word 0 `this`: position 14, from position 15 of the counterfactual | head-final word 1 `pauses`: position 15, from position 16 of the counterfactual | head-final word 2 `which`: position 16, from position 17 of the counterfactual | M2 reading position `dog`: position 17, from position 19 of the counterfactual |
|---|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.80 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 17): Layer 2 0.80 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 17 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 13) | head-final word 0 (position 14) | head-final word 1 (position 15) | head-final word 2 (position 16) | M2 reading position (position 17) |
|---|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C2-trained, det, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C2-trained_det_adj_into_verb_offset0.png)

### C3-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> iguana who lifts dog which zany tiger touches watches jaguar who waits <sep> zany tiger touches which dog lifts who iguana waits who jaguar watches`
- counterfactual: `<bos> iguana who lifts dog which kicks tiger touches jaguar who waits <sep> tiger kicks which dog lifts who iguana waits who jaguar touches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 15 of the original, the M2 reading position, after the noun `tiger`. The counterfactual's own M2 reading position is 13. Not patched: position 14 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: <sep>, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 13, from position 12 of the counterfactual | M2 reading position `tiger`: position 15, from position 13 of the counterfactual |
|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.74 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 15): Layer 2 0.74 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 15 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 13) | M2 reading position (position 15) |
|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C3-trained, bare, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C3-trained_bare_verb_into_adj_offset0.png)

### C3-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> iguana who lifts dog which kicks tiger touches jaguar who waits <sep> tiger kicks which dog lifts who iguana waits who jaguar touches`
- counterfactual: `<bos> iguana who lifts dog which zany tiger touches watches jaguar who waits <sep> zany tiger touches which dog lifts who iguana waits who jaguar watches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 13 of the original, the M2 reading position, after the noun `tiger`. The counterfactual's own M2 reading position is 15. Not patched from: position 14 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: <sep>, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 12, from position 13 of the counterfactual | M2 reading position `tiger`: position 13, from position 15 of the counterfactual |
|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.01 | 0.80 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 13): Layer 2 0.80 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 13 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 12) | M2 reading position (position 13) |
|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C3-trained, bare, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C3-trained_bare_adj_into_verb_offset0.png)

### C3-trained, det, verb_into_adj (verb sentence copied into adjective sentence)

64 of 64 pairs translated. Original: adjective sentence; counterfactual: verb sentence. Pair 0:

- original: `<bos> this iguana who lifts the dog which zany tiger touches watches the jaguar who waits <sep> this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`
- counterfactual: `<bos> this iguana who lifts the dog which kicks tiger touches the jaguar who waits <sep> this the tiger kicks which dog lifts who iguana the waits who jaguar touches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 20 of the original, the M2 reading position, after the noun `tiger`. The counterfactual's own M2 reading position is 18. Not patched: position 19 of the original (`zany`), which has no aligned position in the counterfactual. The two positions differ in index for: <sep>, head-final word 0, head-final word 1, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 16, from position 15 of the counterfactual | head-final word 0 `this`: position 17, from position 16 of the counterfactual | head-final word 1 `the`: position 18, from position 17 of the counterfactual | M2 reading position `tiger`: position 20, from position 18 of the counterfactual |
|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.73 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 20): Layer 2 0.73 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 20 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 16) | head-final word 0 (position 17) | head-final word 1 (position 18) | M2 reading position (position 20) |
|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C3-trained, det, verb_into_adj (verb sentence copied into adjective sentence)](headfinal_C3-trained_det_verb_into_adj_offset0.png)

### C3-trained, det, adj_into_verb (adjective sentence copied into verb sentence)

64 of 64 pairs translated. Original: verb sentence; counterfactual: adjective sentence. Pair 0:

- original: `<bos> this iguana who lifts the dog which kicks tiger touches the jaguar who waits <sep> this the tiger kicks which dog lifts who iguana the waits who jaguar touches`
- counterfactual: `<bos> this iguana who lifts the dog which zany tiger touches watches the jaguar who waits <sep> this the zany tiger touches which dog lifts who iguana the waits who jaguar watches`

M2 (`logit(kicks) − logit(touches)` in pair 0, normalized; 0 = original, 1 = counterfactual) is read at position 18 of the original, the M2 reading position, after the noun `tiger`. The counterfactual's own M2 reading position is 20. Not patched from: position 19 of the counterfactual (`zany`), which has no aligned position in the original. The two positions differ in index for: <sep>, head-final word 0, head-final word 1, M2 reading position. There the copied vector carries the counterfactual's position, so the Embedding cell is not 0 by construction.

| Site | `<sep>`: position 15, from position 16 of the counterfactual | head-final word 0 `this`: position 16, from position 17 of the counterfactual | head-final word 1 `the`: position 17, from position 18 of the counterfactual | M2 reading position `tiger`: position 18, from position 20 of the counterfactual |
|---|---|---|---|---|
| Layer 3 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |
| Layer 2 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.80 ± 0.05 |
| Layer 1 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Layer 0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Embedding | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

- M2 carries (mean at least 0.5): M2 reading position (position 18): Layer 2 0.80 ± 0.05, Layer 3 1.00 ± 0.00 (1 by construction)
- M2 is partial (mean at least 0.2): none

Top prediction at position 18 after the patch, as shares of the kept pairs: the original's word / the counterfactual's word / another word.

| Site | `<sep>` (position 15) | head-final word 0 (position 16) | head-final word 1 (position 17) | M2 reading position (position 18) |
|---|---|---|---|---|
| Layer 3 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 2 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| Layer 1 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Layer 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| Embedding | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

![head-final residual patch, C3-trained, det, adj_into_verb (adjective sentence copied into verb sentence)](headfinal_C3-trained_det_adj_into_verb_offset0.png)

## Checks, every grid

After Layer 3 the logits at a position are a function of the stream at that position alone, so the cell of the M2 reading position is 1 and the cells of the other positions are 0. At the Embedding a position with the same token and the same index holds the same vector in both runs, so its cell is 0. All 96 reported grids pass (tolerance 0.0001).

| Grid | M2 at (M2 reading position, Layer 3), smallest and largest kept pair (1 by construction) | Largest absolute M2 at the other positions after Layer 3 (0 by construction) | Largest absolute M2 at the Embedding where the two positions have one index (0 by construction) |
|---|---|---|---|
| C1_bare_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C1_bare_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C1_bare_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C1_bare_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C1_bare_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C1_bare_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C1_det_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C1_det_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C1_det_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C1_det_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C1_det_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C1_det_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C2_bare_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C2_bare_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C2_bare_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C2_bare_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C2_bare_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C2_bare_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C2_det_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C2_det_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C2_det_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C2_det_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C2_det_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C2_det_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C3_bare_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C3_bare_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C3_bare_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C3_bare_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C3_bare_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C3_bare_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C3_det_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C3_det_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C3_det_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C3_det_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C3_det_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C3_det_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | 0.0e+00 |
| C4_bare_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C4_bare_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C4_bare_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C4_bare_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C4_bare_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C4_bare_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C4_det_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C4_det_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C4_det_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C4_det_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C4_det_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C4_det_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C5_bare_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C5_bare_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C5_bare_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C5_bare_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C5_bare_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C5_bare_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C5_det_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C5_det_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C5_det_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C5_det_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C5_det_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C5_det_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C1-trained_bare_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C1-trained_bare_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C1-trained_bare_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C1-trained_bare_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C1-trained_bare_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C1-trained_bare_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C1-trained_det_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C1-trained_det_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C1-trained_det_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C1-trained_det_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C1-trained_det_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C1-trained_det_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C2-trained_bare_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C2-trained_bare_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C2-trained_bare_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C2-trained_bare_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C2-trained_bare_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C2-trained_bare_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C2-trained_det_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C2-trained_det_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C2-trained_det_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C2-trained_det_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C2-trained_det_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C2-trained_det_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C3-trained_bare_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C3-trained_bare_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C3-trained_bare_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C3-trained_bare_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C3-trained_bare_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C3-trained_bare_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C3-trained_det_verb_into_adj_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C3-trained_det_verb_into_adj_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C3-trained_det_verb_into_adj_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C3-trained_det_adj_into_verb_offset0 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C3-trained_det_adj_into_verb_offset50 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
| C3-trained_det_adj_into_verb_offset99 | 1.000000 to 1.000000 | 0.0e+00 | no such column |
