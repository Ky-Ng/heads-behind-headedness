# Experiment 4 on the other seeds: headline grids at offset 0

Same pairs as the seed-42 runs (the pair streams depend on the frame only), same thresholds. Pairs the seed mistranslates are left out.

## seed 43

### F010obj det_to_adj: not run, F010 det_to_adj offset 0: only 0 of 32 pairs translated correctly

## seed 43

### F010obj adj_to_det: not run, F010 adj_to_det offset 0: only 0 of 32 pairs translated correctly

## seed 43

### F007 det_to_adj (kept 32/32)

Verdict: (A): no position other than 1 and <sep> reaches 0.2

Carrying: 1/Embedding 1.00; 1/Layer 0 1.00; 1/Layer 1 1.00; 1/Layer 2 0.91; 10/Layer 3 1.00

Partial: none

| source 1 (Emb / L0 / L1 / L2 / L3) | target 5 | prediction side 10 |
|---|---|---|
| 1.00 / 1.00 / 1.00 / 0.91 / 0.00 | 0.00 / 0.00 / 0.00 / 0.15 / 0.00 | 0.00 / 0.00 / 0.01 / 0.01 / 1.00 |

### F007 adj_to_det (kept 32/32)

Verdict: (A): no position other than 1 and <sep> reaches 0.2

Carrying: 1/Embedding 1.00; 1/Layer 0 1.00; 1/Layer 1 0.97; 1/Layer 2 0.74; 10/Layer 3 1.00

Partial: none

| source 5 (Emb / L0 / L1 / L2 / L3) | target 1 | prediction side 10 |
|---|---|---|
| 0.00 / -0.00 / 0.00 / 0.01 / 0.00 | 1.00 / 1.00 / 0.97 / 0.74 / 0.00 | 0.00 / 0.00 / -0.01 / -0.01 / 1.00 |

## seed 44

### F007 det_to_adj (kept 32/32)

Verdict: (A): no position other than 1 and <sep> reaches 0.2

Carrying: 1/Embedding 1.00; 1/Layer 0 1.00; 1/Layer 1 1.00; 1/Layer 2 0.87; 10/Layer 3 1.00

Partial: 10/Layer 2 0.23

| source 1 (Emb / L0 / L1 / L2 / L3) | target 5 | prediction side 10 |
|---|---|---|
| 1.00 / 1.00 / 1.00 / 0.87 / 0.00 | 0.00 / 0.00 / 0.01 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.23 / 1.00 |

### F007 adj_to_det (kept 32/32)

Verdict: (A): no position other than 1 and <sep> reaches 0.2

Carrying: 1/Embedding 1.00; 1/Layer 0 1.00; 1/Layer 1 0.99; 1/Layer 2 0.66; 10/Layer 3 1.00

Partial: none

| source 5 (Emb / L0 / L1 / L2 / L3) | target 1 | prediction side 10 |
|---|---|---|
| 0.00 / -0.00 / -0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.99 / 0.66 / 0.00 | 0.00 / 0.00 / -0.00 / 0.09 / 1.00 |

### F010obj det_to_adj (kept 22/32)

Verdict: (A) at 0.5, but partial cells outside 4 and 10..12 at 0.2: [8]

Carrying: 4/Embedding 1.00; 4/Layer 0 0.99; 4/Layer 1 0.99; 4/Layer 2 0.84; 12/Layer 3 1.00

Partial: 8/Layer 2 0.21

| source 4 (Emb / L0 / L1 / L2 / L3) | target 8 | prediction side 10, 11, 12 |
|---|---|---|
| 1.00 / 0.99 / 0.99 / 0.84 / 0.00 | 0.00 / 0.00 / 0.01 / 0.21 / 0.00 | 0.00 / -0.00 / 0.00 / 0.00 / 0.00 | 0.00 / -0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / -0.00 / 0.11 / 1.00 |

### F010obj adj_to_det (kept 22/32)

Verdict: (A): no position other than 4 and 10..12 reaches 0.2

Carrying: 4/Embedding 1.00; 4/Layer 0 1.00; 4/Layer 1 0.99; 4/Layer 2 0.62; 12/Layer 3 1.00

Partial: none

| source 8 (Emb / L0 / L1 / L2 / L3) | target 4 | prediction side 10, 11, 12 |
|---|---|---|
| 0.00 / 0.00 / 0.01 / 0.00 / 0.00 | 1.00 / 1.00 / 0.99 / 0.62 / 0.00 | 0.00 / 0.00 / -0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.13 / 1.00 |

## seed 45

### F007 det_to_adj: not run, F007 det_to_adj offset 0: only 9 of 32 pairs translated correctly

## seed 45

### F007 adj_to_det: not run, F007 adj_to_det offset 0: only 9 of 32 pairs translated correctly

## seed 45

### F010obj det_to_adj: not run, F010 det_to_adj offset 0: only 0 of 32 pairs translated correctly

## seed 45

### F010obj adj_to_det: not run, F010 adj_to_det offset 0: only 0 of 32 pairs translated correctly

## seed 45

## seed 46

### F007 det_to_adj (kept 32/32)

Verdict: (A): no position other than 1 and <sep> reaches 0.2

Carrying: 1/Embedding 1.00; 1/Layer 0 1.00; 1/Layer 1 0.75; 10/Layer 3 1.00

Partial: 1/Layer 2 0.46

| source 1 (Emb / L0 / L1 / L2 / L3) | target 5 | prediction side 10 |
|---|---|---|
| 1.00 / 1.00 / 0.75 / 0.46 / 0.00 | 0.00 / -0.00 / -0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.05 / 0.19 / 1.00 |

### F007 adj_to_det (kept 32/32)

Verdict: (A): no position other than 1 and <sep> reaches 0.2

Carrying: 1/Embedding 1.00; 1/Layer 0 1.00; 1/Layer 1 0.90; 1/Layer 2 0.73; 10/Layer 3 1.00

Partial: 10/Layer 2 0.26

| source 5 (Emb / L0 / L1 / L2 / L3) | target 1 | prediction side 10 |
|---|---|---|
| 0.00 / 0.00 / 0.01 / 0.00 / 0.00 | 1.00 / 1.00 / 0.90 / 0.73 / 0.00 | 0.00 / 0.00 / 0.01 / 0.26 / 1.00 |

### F010obj det_to_adj (kept 32/32)

Verdict: (A): no position other than 4 and 10..12 reaches 0.2

Carrying: 4/Embedding 1.00; 4/Layer 0 0.99; 4/Layer 1 0.98; 4/Layer 2 0.57; 12/Layer 3 1.00

Partial: none

| source 4 (Emb / L0 / L1 / L2 / L3) | target 8 | prediction side 10, 11, 12 |
|---|---|---|
| 1.00 / 1.00 / 0.98 / 0.57 / 0.00 | 0.00 / 0.00 / 0.02 / 0.01 / 0.00 | 0.00 / 0.00 / -0.00 / -0.00 / 0.00 | 0.00 / -0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.14 / 1.00 |

### F010obj adj_to_det (kept 32/32)

Verdict: (A): no position other than 4 and 10..12 reaches 0.2

Carrying: 4/Embedding 1.00; 4/Layer 0 1.00; 4/Layer 1 0.96; 4/Layer 2 0.80; 12/Layer 3 1.00

Partial: none

| source 8 (Emb / L0 / L1 / L2 / L3) | target 4 | prediction side 10, 11, 12 |
|---|---|---|
| 0.00 / 0.01 / 0.02 / 0.01 / 0.00 | 1.00 / 1.00 / 0.96 / 0.80 / 0.00 | 0.00 / -0.00 / 0.00 / -0.00 / 0.00 | 0.00 / -0.00 / -0.00 / -0.00 / 0.00 | 0.00 / -0.00 / 0.00 / 0.15 / 1.00 |
