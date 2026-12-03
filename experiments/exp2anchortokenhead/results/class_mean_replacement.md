# Six class means: the Anchor Token Head's output replaced by the mean of its anchor class (Sec 5, shared across constructions)

Written by `uv run python experiments/exp2anchortokenhead/run_class_mean_replacement.py`. In each recipient sentence the output of layer 1 head 0 at every head-initial word position is replaced by one of six vectors: the mean of that output over the head-initial word positions with the same anchor class (`<bos>`, matrix verb, matrix subject relativizer 1 or 2, matrix object relativizer 1 or 2) in the donor sentences of the 109 other frames. A sentence counts as an exact match when every head-final word is still the model's top prediction. Counts per frame: `class_mean_replacement.csv`.

| Split | Frames | Sentences drawn | Translated correctly without intervention (recipients) | Exact match under the replacement |
|---|---|---|---|---|
| trained | 86 | 5504 | 5504 | 5503 / 5504 (0.9998) |
| held out | 24 | 1536 | 1536 | 1536 / 1536 (1.0000) |
| all | 110 | 7040 | 7040 | 7039 / 7040 (0.9999) |

| Construction | Split | Frames | Recipients | Exact match under the replacement |
|---|---|---|---|---|
| (0,0) | trained | 1 | 64 | 64 / 64 (1.0000) |
| (0,1) | held out | 3 | 192 | 192 / 192 (1.0000) |
| (0,2) | trained | 6 | 384 | 384 / 384 (1.0000) |
| (1,0) | held out | 3 | 192 | 192 / 192 (1.0000) |
| (1,1) | held out | 9 | 576 | 576 / 576 (1.0000) |
| (1,2) | trained | 18 | 1152 | 1152 / 1152 (1.0000) |
| (2,0) | held out | 6 | 384 | 384 / 384 (1.0000) |
| (2,1) | trained | 18 | 1152 | 1152 / 1152 (1.0000) |
| (2,2) | trained | 36 | 2304 | 2303 / 2304 (0.9996) |
| intransitive (0) | trained | 1 | 64 | 64 / 64 (1.0000) |
| intransitive (1) | held out | 3 | 192 | 192 / 192 (1.0000) |
| intransitive (2) | trained | 6 | 384 | 384 / 384 (1.0000) |
