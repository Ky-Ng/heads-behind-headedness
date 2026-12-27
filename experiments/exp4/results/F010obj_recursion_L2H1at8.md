# F010obj: path patching continued into L2H1 at position 8

Added after the pre-registered rule had run. L2H1 at position 8 was a sender into K of L3H0@8 (query 12); no single edge into that receiver reached the recursion threshold, so the rule did not make this head's inputs receivers. Here they are: its Q at the position, its K and V at every position up to it, each read for the head's own query at position 8; the LogitDif is still that of the construction's scored query.

## det_to_adj, offset 0 (31/32 pairs kept; original starts at 4, counterfactual at 8; scored at position 12, head-final word 2)

### Node patches

| receiver | depth | reached from | mean LogitDif | std |
|---|---|---|---|---|
| Q of L2H1@8 | 0 | initial | 0.000 | 0.000 |
| K of L2H1@0 (query 8) | 0 | initial | 0.000 | 0.000 |
| K of L2H1@1 (query 8) | 0 | initial | 0.000 | 0.000 |
| K of L2H1@2 (query 8) | 0 | initial | 0.000 | 0.000 |
| K of L2H1@3 (query 8) | 0 | initial | 0.000 | 0.000 |
| K of L2H1@4 (query 8) | 0 | initial | 0.160 | 0.089 |
| K of L2H1@5 (query 8) | 0 | initial | -0.000 | 0.000 |
| K of L2H1@6 (query 8) | 0 | initial | -0.000 | 0.000 |
| K of L2H1@7 (query 8) | 0 | initial | 0.000 | 0.000 |
| K of L2H1@8 (query 8) | 0 | initial | 0.001 | 0.001 |
| V of L2H1@0 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@1 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@2 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@3 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@4 (query 8) | 0 | initial | 0.002 | 0.007 |
| V of L2H1@5 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@6 (query 8) | 0 | initial | -0.000 | 0.000 |
| V of L2H1@7 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@8 (query 8) | 0 | initial | -0.000 | 0.000 |

### Joint node patches

| receivers | mean LogitDif | std |
|---|---|---|
| K+V of L2H1@4 (query 8) | 0.159 | 0.089 |
| K+V of L2H1 at every position (query 8) | 0.066 | 0.044 |
| Q, K, V of L2H1 (query 8) | 0.066 | 0.044 |

### Edge patches: Q of L2H1@8 (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | -0.000 | 0.000 |
| L0H1 | -0.000 | 0.000 |
| MLP0 | -0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: K of L2H1@0 (query 8) (node 0.000; score -5.15 -> -5.15 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L0H0 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L0H1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| MLP0 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L1H0 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L1H1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| MLP1 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |

### Edge patches: K of L2H1@1 (query 8) (node 0.000; score +5.83 -> +5.83 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L0H0 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| L0H1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| MLP0 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L1H0 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L1H1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| MLP1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |

### Edge patches: K of L2H1@2 (query 8) (node 0.000; score +0.44 -> +0.44 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| L0H0 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L0H1 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| MLP0 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L1H0 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| L1H1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| MLP1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |

### Edge patches: K of L2H1@3 (query 8) (node 0.000; score +6.51 -> +6.51 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| L0H0 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| L0H1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| MLP0 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| L1H0 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| L1H1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| MLP1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |

### Edge patches: K of L2H1@4 (query 8) (node 0.160; score +20.89 -> +9.46 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | +0.012 | 0.057 | -0% |
| L0H0 | 0.000 | 0.000 | -0.017 | 0.005 | +0% |
| L0H1 | 0.000 | 0.000 | -0.001 | 0.005 | +0% |
| MLP0 | 0.055 | 0.046 | -6.901 | 0.813 | +60% |
| L1H0 | -0.000 | 0.000 | +0.046 | 0.010 | -0% |
| L1H1 | 0.000 | 0.000 | -1.882 | 0.306 | +16% |
| MLP1 | 0.001 | 0.001 | -2.480 | 0.584 | +22% |

### Edge patches: K of L2H1@5 (query 8) (node -0.000; score +8.38 -> +6.96 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | -0.000 | 0.000 | +0% |
| L0H0 | 0.000 | 0.000 | -0.019 | 0.005 | +1% |
| L0H1 | 0.000 | 0.000 | -0.009 | 0.003 | +1% |
| MLP0 | 0.000 | 0.000 | +0.028 | 0.134 | -2% |
| L1H0 | 0.000 | 0.000 | +0.013 | 0.006 | -1% |
| L1H1 | -0.000 | 0.000 | -1.413 | 0.309 | +100% |
| MLP1 | 0.000 | 0.000 | -0.039 | 0.096 | +3% |

### Edge patches: K of L2H1@6 (query 8) (node -0.000; score +1.13 -> +1.29 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | -0.000 | 0.000 | -0% |
| L0H0 | -0.000 | 0.000 | -0.017 | 0.003 | -10% |
| L0H1 | -0.000 | 0.000 | -0.007 | 0.002 | -4% |
| MLP0 | -0.000 | 0.000 | +0.526 | 0.092 | +317% |
| L1H0 | 0.000 | 0.000 | +0.156 | 0.065 | +94% |
| L1H1 | -0.000 | 0.000 | -0.665 | 0.103 | -401% |
| MLP1 | -0.000 | 0.000 | +0.189 | 0.052 | +114% |

### Edge patches: K of L2H1@7 (query 8) (node 0.000; score +7.16 -> +6.87 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | -0.000 | 0.000 | +0% |
| L0H0 | 0.000 | 0.000 | -0.019 | 0.004 | +6% |
| L0H1 | 0.000 | 0.000 | -0.003 | 0.002 | +1% |
| MLP0 | 0.000 | 0.000 | +0.098 | 0.140 | -34% |
| L1H0 | 0.000 | 0.000 | +0.089 | 0.052 | -31% |
| L1H1 | -0.000 | 0.000 | -0.724 | 0.117 | +249% |
| MLP1 | 0.000 | 0.000 | +0.258 | 0.087 | -89% |

### Edge patches: K of L2H1@8 (query 8) (node 0.001; score +14.38 -> +17.27 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | -0.000 | 0.000 | -0% |
| L0H0 | -0.000 | 0.000 | -0.020 | 0.003 | -1% |
| L0H1 | 0.000 | 0.000 | +0.005 | 0.003 | +0% |
| MLP0 | 0.000 | 0.000 | +2.084 | 0.221 | +72% |
| L1H0 | 0.000 | 0.000 | +0.050 | 0.055 | +2% |
| L1H1 | -0.000 | 0.000 | -0.274 | 0.098 | -9% |
| MLP1 | 0.000 | 0.000 | +1.015 | 0.289 | +35% |

### Edge patches: V of L2H1@0 (query 8) (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | 0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | 0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: V of L2H1@1 (query 8) (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | 0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | 0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: V of L2H1@2 (query 8) (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | 0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | 0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: V of L2H1@3 (query 8) (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | 0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | 0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: V of L2H1@4 (query 8) (node 0.002)

| sender | mean LogitDif | std |
|---|---|---|
| emb | -0.000 | 0.000 |
| L0H0 | -0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | -0.009 | 0.006 |
| L1H0 | -0.000 | 0.000 |
| L1H1 | 0.008 | 0.006 |
| MLP1 | 0.017 | 0.012 |

### Edge patches: V of L2H1@5 (query 8) (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | -0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | -0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: V of L2H1@6 (query 8) (node -0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | 0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | -0.000 | 0.000 |
| L1H0 | -0.000 | 0.000 |
| L1H1 | -0.000 | 0.000 |
| MLP1 | -0.000 | 0.000 |

### Edge patches: V of L2H1@7 (query 8) (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | -0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | 0.000 | 0.000 |
| L1H0 | -0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: V of L2H1@8 (query 8) (node -0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | -0.000 | 0.000 |
| L0H0 | -0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | -0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | -0.000 | 0.000 |

## adj_to_det, offset 0 (31/32 pairs kept; original starts at 8, counterfactual at 4; scored at position 12, head-final word 2)

### Node patches

| receiver | depth | reached from | mean LogitDif | std |
|---|---|---|---|---|
| Q of L2H1@8 | 0 | initial | 0.000 | 0.000 |
| K of L2H1@0 (query 8) | 0 | initial | 0.000 | 0.000 |
| K of L2H1@1 (query 8) | 0 | initial | 0.000 | 0.000 |
| K of L2H1@2 (query 8) | 0 | initial | 0.000 | 0.000 |
| K of L2H1@3 (query 8) | 0 | initial | 0.000 | 0.000 |
| K of L2H1@4 (query 8) | 0 | initial | 0.001 | 0.002 |
| K of L2H1@5 (query 8) | 0 | initial | 0.000 | 0.000 |
| K of L2H1@6 (query 8) | 0 | initial | 0.000 | 0.000 |
| K of L2H1@7 (query 8) | 0 | initial | 0.000 | 0.000 |
| K of L2H1@8 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@0 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@1 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@2 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@3 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@4 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@5 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@6 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@7 (query 8) | 0 | initial | 0.000 | 0.000 |
| V of L2H1@8 (query 8) | 0 | initial | -0.000 | 0.001 |

### Joint node patches

| receivers | mean LogitDif | std |
|---|---|---|
| K+V of L2H1@4 (query 8) | 0.001 | 0.001 |
| K+V of L2H1 at every position (query 8) | 0.001 | 0.001 |
| Q, K, V of L2H1 (query 8) | 0.001 | 0.001 |

### Edge patches: Q of L2H1@8 (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | -0.000 | 0.000 |
| L0H0 | 0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | 0.000 | 0.000 |
| L1H0 | -0.000 | 0.000 |
| L1H1 | -0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: K of L2H1@0 (query 8) (node 0.000; score -4.97 -> -4.97 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L0H0 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L0H1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| MLP0 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L1H0 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L1H1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| MLP1 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |

### Edge patches: K of L2H1@1 (query 8) (node 0.000; score +5.89 -> +5.89 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L0H0 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| L0H1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| MLP0 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L1H0 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L1H1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| MLP1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |

### Edge patches: K of L2H1@2 (query 8) (node 0.000; score -0.23 -> -0.23 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| L0H0 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L0H1 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| MLP0 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| L1H0 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| L1H1 | 0.000 | 0.000 | +0.000 | 0.000 | +nan% |
| MLP1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |

### Edge patches: K of L2H1@3 (query 8) (node 0.000; score +6.16 -> +6.16 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| L0H0 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| L0H1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| MLP0 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| L1H0 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| L1H1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |
| MLP1 | 0.000 | 0.000 | -0.000 | 0.000 | +nan% |

### Edge patches: K of L2H1@4 (query 8) (node 0.001; score +8.62 -> +20.08 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | +0.023 | 0.060 | +0% |
| L0H0 | 0.000 | 0.000 | +0.013 | 0.005 | +0% |
| L0H1 | 0.000 | 0.000 | +0.010 | 0.005 | +0% |
| MLP0 | 0.000 | 0.001 | +7.284 | 0.706 | +64% |
| L1H0 | 0.000 | 0.000 | -0.060 | 0.012 | -1% |
| L1H1 | 0.000 | 0.000 | +1.535 | 0.291 | +13% |
| MLP1 | -0.000 | 0.000 | +2.851 | 0.729 | +25% |

### Edge patches: K of L2H1@5 (query 8) (node 0.000; score +6.11 -> +7.38 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | -0.000 | 0.000 | -0% |
| L0H0 | -0.000 | 0.000 | +0.017 | 0.004 | +1% |
| L0H1 | 0.000 | 0.000 | +0.013 | 0.003 | +1% |
| MLP0 | 0.000 | 0.000 | +0.007 | 0.130 | +1% |
| L1H0 | 0.000 | 0.000 | -0.014 | 0.007 | -1% |
| L1H1 | 0.000 | 0.000 | +1.250 | 0.270 | +98% |
| MLP1 | 0.000 | 0.000 | -0.017 | 0.092 | -1% |

### Edge patches: K of L2H1@6 (query 8) (node 0.000; score +1.22 -> +1.01 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | -0.000 | 0.000 | +0% |
| L0H0 | 0.000 | 0.000 | +0.017 | 0.003 | -8% |
| L0H1 | 0.000 | 0.000 | +0.010 | 0.002 | -5% |
| MLP0 | 0.000 | 0.000 | -0.471 | 0.088 | +231% |
| L1H0 | 0.000 | 0.000 | -0.169 | 0.065 | +83% |
| L1H1 | 0.000 | 0.000 | +0.616 | 0.096 | -302% |
| MLP1 | 0.000 | 0.000 | -0.193 | 0.048 | +95% |

### Edge patches: K of L2H1@7 (query 8) (node 0.000; score +6.61 -> +6.85 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | -0.000 | 0.000 | -0% |
| L0H0 | 0.000 | 0.000 | +0.017 | 0.003 | +7% |
| L0H1 | 0.000 | 0.000 | +0.005 | 0.002 | +2% |
| MLP0 | 0.000 | 0.000 | -0.078 | 0.134 | -32% |
| L1H0 | 0.000 | 0.000 | -0.107 | 0.053 | -44% |
| L1H1 | 0.000 | 0.000 | +0.648 | 0.105 | +266% |
| MLP1 | 0.000 | 0.000 | -0.252 | 0.084 | -103% |

### Edge patches: K of L2H1@8 (query 8) (node 0.000; score +16.66 -> +13.82 under the node patch)

| sender | mean LogitDif | std | score change | std | share of node |
|---|---|---|---|---|---|
| emb | 0.000 | 0.000 | -0.000 | 0.000 | +0% |
| L0H0 | 0.000 | 0.000 | +0.021 | 0.003 | -1% |
| L0H1 | 0.000 | 0.000 | -0.001 | 0.002 | +0% |
| MLP0 | -0.000 | 0.000 | -1.981 | 0.204 | +70% |
| L1H0 | 0.000 | 0.000 | -0.065 | 0.062 | +2% |
| L1H1 | 0.000 | 0.000 | +0.053 | 0.084 | -2% |
| MLP1 | 0.000 | 0.000 | -0.900 | 0.266 | +32% |

### Edge patches: V of L2H1@0 (query 8) (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | 0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | 0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: V of L2H1@1 (query 8) (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | 0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | 0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: V of L2H1@2 (query 8) (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | 0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | 0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: V of L2H1@3 (query 8) (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | 0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | 0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: V of L2H1@4 (query 8) (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | -0.000 | 0.000 |
| L0H0 | 0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | 0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | -0.000 | 0.000 |

### Edge patches: V of L2H1@5 (query 8) (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | 0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | 0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: V of L2H1@6 (query 8) (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | 0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | 0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: V of L2H1@7 (query 8) (node 0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | 0.000 | 0.000 |
| L0H1 | 0.000 | 0.000 |
| MLP0 | -0.000 | 0.000 |
| L1H0 | 0.000 | 0.000 |
| L1H1 | 0.000 | 0.000 |
| MLP1 | 0.000 | 0.000 |

### Edge patches: V of L2H1@8 (query 8) (node -0.000)

| sender | mean LogitDif | std |
|---|---|---|
| emb | 0.000 | 0.000 |
| L0H0 | -0.000 | 0.000 |
| L0H1 | -0.000 | 0.000 |
| MLP0 | -0.000 | 0.001 |
| L1H0 | -0.000 | 0.000 |
| L1H1 | -0.000 | 0.001 |
| MLP1 | 0.000 | 0.000 |
