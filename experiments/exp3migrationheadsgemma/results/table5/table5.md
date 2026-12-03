# Table 5: translation accuracy of Gemma-3-4b-it by construction

Written by `run_table5.py` from the stored translations and judge verdicts. Proportion of 50 sentences per construction ± binomial standard error (left out when zero). A construction (s, o) has s relative clauses nested at the matrix subject and o at the matrix object.

| Construction | Japanese: Same Syntax | Japanese: Correct Translation | Korean: Same Syntax | Korean: Correct Translation |
|---|---|---|---|---|
| (0, 0) | 0.98 ± 0.02 | 0.84 ± 0.05 | 0.96 ± 0.03 | 0.82 ± 0.05 |
| (0, 1) | 0.72 ± 0.06 | 0.54 ± 0.07 | 0.74 ± 0.06 | 0.40 ± 0.07 |
| (0, 2) | 0.14 ± 0.05 | 0.08 ± 0.04 | 0.18 ± 0.05 | 0.04 ± 0.03 |
| (1, 0) | 0.42 ± 0.07 | 0.26 ± 0.06 | 0.52 ± 0.07 | 0.30 ± 0.06 |
| (1, 1) | 0.38 ± 0.07 | 0.24 ± 0.06 | 0.48 ± 0.07 | 0.14 ± 0.05 |
| (1, 2) | 0.04 ± 0.03 | 0.00 | 0.14 ± 0.05 | 0.02 ± 0.02 |
| (2, 0) | 0.20 ± 0.06 | 0.10 ± 0.04 | 0.18 ± 0.05 | 0.04 ± 0.03 |
| (2, 1) | 0.12 ± 0.05 | 0.06 ± 0.03 | 0.10 ± 0.04 | 0.06 ± 0.03 |
| (2, 2) | 0.04 ± 0.03 | 0.00 | 0.00 | 0.00 |

## Judges

Two independent readings of every translation by Claude Opus (judges `a` and `b`). The judges agree on a translation when they give the same two scores. The final verdict is the adjudicated one where `judge/verdicts_adjudicated.csv` has a row, else judge `a`'s.

| Language | Translations | Judges agree | Same Syntax: a / b / final | Correct Translation: a / b / final |
|---|---|---|---|---|
| Japanese | 450 | 445 | 152 / 151 / 152 | 107 / 108 / 106 |
| Korean | 450 | 444 | 163 / 164 / 165 | 92 / 93 / 91 |

## Kinds of structure

Final verdicts. Only `same` counts as Same Syntax.

| Kind | Japanese | Korean |
|---|---|---|
| `same` | 152 | 165 |
| `scrambled` | 3 | 4 |
| `gap_changed` | 39 | 82 |
| `passive` | 35 | 15 |
| `attachment_changed` | 26 | 21 |
| `not_relative` | 114 | 71 |
| `missing_or_extra` | 61 | 73 |
| `other` | 20 | 19 |
