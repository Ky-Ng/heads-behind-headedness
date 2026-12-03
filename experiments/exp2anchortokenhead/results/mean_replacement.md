# One mean for every position: the Anchor Token Head's output replaced by its mean (Sec 5, necessity)

Written by `uv run python experiments/exp2anchortokenhead/run_mean_replacement.py`. In each recipient sentence the output of layer 1 head 0 at every head-initial word position is replaced by one vector: the mean of that output over all head-initial word positions of the donor sentences of all 110 frames. A sentence counts as an exact match when every head-final word is still the model's top prediction. Counts per frame: `mean_replacement.csv`.

| Split | Frames | Sentences drawn | Translated correctly without intervention (recipients) | Exact match under the replacement |
|---|---|---|---|---|
| trained | 86 | 5504 | 5504 | 2206 / 5504 (0.4008) |
| held out | 24 | 1536 | 1536 | 1441 / 1536 (0.9382) |
| all | 110 | 7040 | 7040 | 3647 / 7040 (0.5180) |

| Construction | Split | Frames | Recipients | Exact match under the replacement |
|---|---|---|---|---|
| (0,0) | trained | 1 | 64 | 64 / 64 (1.0000) |
| (0,1) | held out | 3 | 192 | 192 / 192 (1.0000) |
| (0,2) | trained | 6 | 384 | 0 / 384 (0.0000) |
| (1,0) | held out | 3 | 192 | 192 / 192 (1.0000) |
| (1,1) | held out | 9 | 576 | 551 / 576 (0.9566) |
| (1,2) | trained | 18 | 1152 | 0 / 1152 (0.0000) |
| (2,0) | held out | 6 | 384 | 314 / 384 (0.8177) |
| (2,1) | trained | 18 | 1152 | 949 / 1152 (0.8238) |
| (2,2) | trained | 36 | 2304 | 807 / 2304 (0.3503) |
| intransitive (0) | trained | 1 | 64 | 64 / 64 (1.0000) |
| intransitive (1) | held out | 3 | 192 | 192 / 192 (1.0000) |
| intransitive (2) | trained | 6 | 384 | 322 / 384 (0.8385) |
