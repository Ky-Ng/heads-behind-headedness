# Swapping the values of two relativizers through the Anchor Token Head (Sec 5, Fig 8)

Written by `uv run python experiments/exp2anchortokenhead/run_swap.py`. For every head-initial word `q` after a swapped relativizer at position `k`, except the two relativizers, the output of layer 1 head 0 becomes `z[q] + A[q, k] (v_other - v[k])`: the word reads the other relativizer's value through its own attention. The traded target is the original translation with the words of the two clauses traded and the relativizers left in place; a complete trade is an output equal to it. `Sentences` are those the model translates correctly at all five position offsets. Controls: `same class` gives each relativizer the value of the same relativizer from another sentence, `random` adds a random direction of the swap's size. All counts: `swap.csv`.

## Complete trades under the swap

Sentences whose translation under the swap equals the traded target, by position offset.

| Frame | Construction | Split | Swapped anchor tokens | Skeleton | Sentences | Offset 0 | Offset 1 | Offset 10 | Offset 37 | Offset 80 |
|---|---|---|---|---|---|---|---|---|---|---|
| F031 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | bare | 128 of 128 | 1 | 108 | 120 | 95 | 124 |
| F031 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | det | 128 of 128 | 0 | 8 | 17 | 7 | 25 |
| F031 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | adj | 128 of 128 | 5 | 84 | 122 | 111 | 123 |
| F031 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | adv | 128 of 128 | 35 | 100 | 119 | 117 | 125 |
| F031 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | full | 128 of 128 | 14 | 11 | 28 | 31 | 7 |
| F032 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | bare | 128 of 128 | 0 | 9 | 8 | 0 | 5 |
| F032 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | det | 128 of 128 | 0 | 1 | 4 | 0 | 0 |
| F032 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | adj | 128 of 128 | 0 | 5 | 7 | 0 | 0 |
| F032 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | adv | 128 of 128 | 0 | 5 | 5 | 3 | 2 |
| F032 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | full | 128 of 128 | 1 | 0 | 0 | 0 | 0 |
| F033 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | bare | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F033 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | det | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F033 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | adj | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F033 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | adv | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F033 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | full | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F034 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | bare | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F034 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | det | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F034 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | adj | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F034 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | adv | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F034 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | full | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F039 | (2,0) | held out | matrix subject relativizer 1, matrix subject relativizer 2 | bare | 125 of 128 | 3 | 101 | 120 | 106 | 120 |
| F039 | (2,0) | held out | matrix subject relativizer 1, matrix subject relativizer 2 | det | 120 of 128 | 0 | 10 | 26 | 11 | 22 |
| F039 | (2,0) | held out | matrix subject relativizer 1, matrix subject relativizer 2 | adj | 16 of 128 | 0 | 10 | 10 | 14 | 15 |
| F039 | (2,0) | held out | matrix subject relativizer 1, matrix subject relativizer 2 | adv | 111 of 128 | 18 | 69 | 110 | 109 | 110 |
| F039 | (2,0) | held out | matrix subject relativizer 1, matrix subject relativizer 2 | full | 82 of 128 | 3 | 4 | 17 | 17 | 9 |
| F047 | (0,2) | trained | matrix object relativizer 1, matrix object relativizer 2 | bare | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F047 | (0,2) | trained | matrix object relativizer 1, matrix object relativizer 2 | det | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F047 | (0,2) | trained | matrix object relativizer 1, matrix object relativizer 2 | adj | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F047 | (0,2) | trained | matrix object relativizer 1, matrix object relativizer 2 | adv | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F047 | (0,2) | trained | matrix object relativizer 1, matrix object relativizer 2 | full | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F049 | (0,2) | trained | matrix object relativizer 1, matrix object relativizer 2 | bare | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F049 | (0,2) | trained | matrix object relativizer 1, matrix object relativizer 2 | det | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F049 | (0,2) | trained | matrix object relativizer 1, matrix object relativizer 2 | adj | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F049 | (0,2) | trained | matrix object relativizer 1, matrix object relativizer 2 | adv | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F049 | (0,2) | trained | matrix object relativizer 1, matrix object relativizer 2 | full | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F017 | (1,1) | held out | matrix subject relativizer 1, matrix object relativizer 1 | bare | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F017 | (1,1) | held out | matrix subject relativizer 1, matrix object relativizer 1 | det | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F017 | (1,1) | held out | matrix subject relativizer 1, matrix object relativizer 1 | adj | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F017 | (1,1) | held out | matrix subject relativizer 1, matrix object relativizer 1 | adv | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F017 | (1,1) | held out | matrix subject relativizer 1, matrix object relativizer 1 | full | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F125 | (2,2) | trained | matrix subject relativizer 1, matrix object relativizer 1 | bare | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F125 | (2,2) | trained | matrix subject relativizer 1, matrix object relativizer 1 | det | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F125 | (2,2) | trained | matrix subject relativizer 1, matrix object relativizer 1 | adj | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F125 | (2,2) | trained | matrix subject relativizer 1, matrix object relativizer 1 | adv | 128 of 128 | 0 | 0 | 0 | 0 | 0 |
| F125 | (2,2) | trained | matrix subject relativizer 1, matrix object relativizer 1 | full | 128 of 128 | 0 | 0 | 0 | 0 | 0 |

## Words traded under the swap, by part of speech

Head-final slots that hold the traded target's word, of the slots where the traded target differs from the original, summed over the position offsets.

| Frame | Skeleton | Nouns | Verbs | Determiners | Adjectives | Adverbs |
|---|---|---|---|---|---|---|
| F031 | bare | 1088 / 1280 | 1271 / 1280 |  |  |  |
| F031 | det | 424 / 1280 | 593 / 1280 | 33 / 750 |  |  |
| F031 | adj | 1280 / 1280 | 1280 / 1280 |  | 1085 / 1280 |  |
| F031 | adv | 1136 / 1280 | 1273 / 1280 |  |  | 1273 / 1280 |
| F031 | full | 1040 / 1280 | 1082 / 1280 | 179 / 880 | 804 / 1280 | 1082 / 1280 |
| F032 | bare | 662 / 1280 | 1160 / 1280 |  |  |  |
| F032 | det | 424 / 1280 | 814 / 1280 | 51 / 870 |  |  |
| F032 | adj | 738 / 1280 | 1280 / 1280 |  | 683 / 1280 |  |
| F032 | adv | 655 / 1280 | 1073 / 1280 |  |  | 1073 / 1280 |
| F032 | full | 621 / 1280 | 1206 / 1280 | 167 / 770 | 707 / 1280 | 1206 / 1280 |
| F033 | bare | 420 / 1280 | 0 / 1280 |  |  |  |
| F033 | det | 467 / 1280 | 0 / 1280 | 1 / 890 |  |  |
| F033 | adj | 82 / 1280 | 69 / 1280 |  | 640 / 1280 |  |
| F033 | adv | 225 / 1280 | 9 / 1280 |  |  | 0 / 1280 |
| F033 | full | 228 / 1280 | 226 / 1280 | 107 / 650 | 616 / 1280 | 12 / 1280 |
| F034 | bare | 632 / 1280 | 2 / 1280 |  |  |  |
| F034 | det | 479 / 1280 | 0 / 1280 | 2 / 940 |  |  |
| F034 | adj | 55 / 1280 | 13 / 1280 |  | 640 / 1280 |  |
| F034 | adv | 629 / 1280 | 23 / 1280 |  |  | 1 / 1280 |
| F034 | full | 46 / 1280 | 84 / 1280 | 286 / 820 | 623 / 1280 | 2 / 1280 |
| F039 | bare | 1075 / 1250 | 1247 / 1250 |  |  |  |
| F039 | det | 468 / 1200 | 658 / 1200 | 44 / 760 |  |  |
| F039 | adj | 160 / 160 | 160 / 160 |  | 134 / 160 |  |
| F039 | adv | 971 / 1110 | 1109 / 1110 |  |  | 1109 / 1110 |
| F039 | full | 617 / 820 | 628 / 820 | 93 / 520 | 446 / 820 | 628 / 820 |
| F047 | bare | 0 / 1280 | 0 / 1280 |  |  |  |
| F047 | det | 0 / 1280 | 1 / 1280 | 0 / 870 |  |  |
| F047 | adj | 30 / 1280 | 0 / 1280 |  | 0 / 1280 |  |
| F047 | adv | 0 / 1280 | 20 / 1280 |  |  | 1 / 1280 |
| F047 | full | 6 / 1280 | 0 / 1280 | 0 / 850 | 0 / 1280 | 0 / 1280 |
| F049 | bare | 0 / 1280 | 165 / 1280 |  |  |  |
| F049 | det | 0 / 1280 | 1 / 1280 | 0 / 910 |  |  |
| F049 | adj | 2 / 1280 | 24 / 1280 |  | 8 / 1280 |  |
| F049 | adv | 4 / 1280 | 15 / 1280 |  |  | 0 / 1280 |
| F049 | full | 0 / 1280 | 0 / 1280 | 0 / 810 | 0 / 1280 | 0 / 1280 |
| F017 | bare | 0 / 1280 | 64 / 1280 |  |  |  |
| F017 | det | 61 / 1280 | 30 / 1280 | 56 / 910 |  |  |
| F017 | adj | 936 / 1280 | 620 / 1280 |  | 0 / 1280 |  |
| F017 | adv | 0 / 1280 | 95 / 1280 |  |  | 99 / 1280 |
| F017 | full | 64 / 1280 | 17 / 1280 | 16 / 980 | 0 / 1280 | 12 / 1280 |
| F125 | bare | 610 / 1280 | 1050 / 1280 |  |  |  |
| F125 | det | 262 / 1280 | 782 / 1280 | 138 / 800 |  |  |
| F125 | adj | 1220 / 1280 | 1095 / 1280 |  | 633 / 1280 |  |
| F125 | adv | 633 / 1280 | 728 / 1280 |  |  | 1102 / 1280 |
| F125 | full | 864 / 1280 | 677 / 1280 | 172 / 850 | 298 / 1280 | 883 / 1280 |

## Controls

Summed over the skeletons and position offsets of a frame.

| Frame | Same class: unchanged | Same class: complete trades | Random: unchanged | Random: complete trades |
|---|---|---|---|---|
| F031 | 3200 / 3200 | 0 | 2450 / 3200 | 2 |
| F032 | 3200 / 3200 | 0 | 2567 / 3200 | 1 |
| F033 | 3200 / 3200 | 0 | 3129 / 3200 | 0 |
| F034 | 3200 / 3200 | 0 | 3145 / 3200 | 0 |
| F039 | 2270 / 2270 | 0 | 1740 / 2270 | 0 |
| F047 | 3200 / 3200 | 0 | 3199 / 3200 | 0 |
| F049 | 3200 / 3200 | 0 | 2682 / 3200 | 0 |
| F017 | 3200 / 3200 | 0 | 2485 / 3200 | 0 |
| F125 | 3200 / 3200 | 0 | 1076 / 3200 | 0 |

Totals over all frames, skeletons and position offsets:

| Condition | Cells | Sentences | Unchanged | Complete trades |
|---|---|---|---|---|
| swap | 225 | 27870 | 5800 | 2626 |
| same class | 225 | 27870 | 27870 | 0 |
| random | 225 | 27870 | 22473 | 3 |
