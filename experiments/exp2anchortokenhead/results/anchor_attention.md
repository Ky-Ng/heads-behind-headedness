# Attention of the Anchor Token Head to the anchor tokens, over the 110 frames (Sec 5, Setup)

Written by `uv run python experiments/exp2anchortokenhead/run_anchor_attention.py`. For each of the 110 frames, the attention pattern of layer 1 head 0 is read on the donor sentences of the replacement experiments (sentences 64 to 95 of the `bare` skeleton, position offset 0). A position is one head-initial word of one sentence; its anchor token and anchor class are assigned by the rule of `anchors.py`, not read from the attention. The anchor tokens that are words (matrix verb, relativizers) are positions too: their anchor token is themselves. Per frame and anchor class: `anchor_attention.csv`.

## By anchor class

| Anchor class of the word | Frames | Positions | Mean attention to its anchor token | Smallest and largest mean of a frame | Positions whose most-attended token is the anchor token | Frames: all positions | Frames: some | Frames: none |
|---|---|---|---|---|---|---|---|---|
| `<bos>` | 110 | 3520 | 0.946 | 0.944, 0.949 | 3520 / 3520 (1.0000) | 110 | 0 | 0 |
| matrix verb | 110 | 6720 | 0.979 | 0.946, 1.000 | 6720 / 6720 (1.0000) | 110 | 0 | 0 |
| matrix subject relativizer 1 | 99 | 9152 | 0.961 | 0.947, 0.974 | 9152 / 9152 (1.0000) | 99 | 0 | 0 |
| matrix subject relativizer 2 | 66 | 5632 | 0.909 | 0.827, 0.962 | 5632 / 5632 (1.0000) | 66 | 0 | 0 |
| matrix object relativizer 1 | 90 | 8320 | 0.980 | 0.956, 0.992 | 8320 / 8320 (1.0000) | 90 | 0 | 0 |
| matrix object relativizer 2 | 60 | 5120 | 0.419 | 0.061, 0.777 | 2560 / 5120 (0.5000) | 30 | 0 | 30 |
| all | 110 | 38464 | 0.887 | 0.061, 1.000 | 35904 / 38464 (0.9334) |  |  |  |

## Frames and classes with a position whose most-attended token is not the anchor token

Mean attention of the words of the class to their own anchor token and to the anchor token that gets most of it.

| Frame | Construction | Split | Frame in bare form | Anchor class of the word | Positions whose most-attended token is the anchor token | Mean attention to its anchor token | Most attention goes to | Mean attention to that token |
|---|---|---|---|---|---|---|---|---|
| F046 | (0,2) | trained | N V N [N [_ V] V _] | matrix object relativizer 2 | 0 / 64 | 0.118 | matrix object relativizer 1 | 0.870 |
| F049 | (0,2) | trained | N V N [N [_ V N] V _] | matrix object relativizer 2 | 0 / 96 | 0.087 | matrix object relativizer 1 | 0.906 |
| F050 | (0,2) | trained | N V N [N [N V _] V _] | matrix object relativizer 2 | 0 / 96 | 0.111 | matrix object relativizer 1 | 0.881 |
| F054 | (1,2) | trained | N [_ V] V N [N [_ V] V _] | matrix object relativizer 2 | 0 / 64 | 0.099 | matrix object relativizer 1 | 0.881 |
| F057 | (1,2) | trained | N [_ V] V N [N [_ V N] V _] | matrix object relativizer 2 | 0 / 96 | 0.079 | matrix object relativizer 1 | 0.908 |
| F058 | (1,2) | trained | N [_ V] V N [N [N V _] V _] | matrix object relativizer 2 | 0 / 96 | 0.095 | matrix object relativizer 1 | 0.891 |
| F080 | (1,2) | trained | N [_ V N] V N [N [_ V] V _] | matrix object relativizer 2 | 0 / 64 | 0.078 | matrix object relativizer 1 | 0.899 |
| F082 | (1,2) | trained | N [N V _] V N [N [_ V] V _] | matrix object relativizer 2 | 0 / 64 | 0.076 | matrix object relativizer 1 | 0.902 |
| F085 | (1,2) | trained | N [_ V N] V N [N [_ V N] V _] | matrix object relativizer 2 | 0 / 96 | 0.061 | matrix object relativizer 1 | 0.922 |
| F086 | (1,2) | trained | N [_ V N] V N [N [N V _] V _] | matrix object relativizer 2 | 0 / 96 | 0.075 | matrix object relativizer 1 | 0.909 |
| F089 | (1,2) | trained | N [N V _] V N [N [_ V N] V _] | matrix object relativizer 2 | 0 / 96 | 0.061 | matrix object relativizer 1 | 0.922 |
| F090 | (1,2) | trained | N [N V _] V N [N [N V _] V _] | matrix object relativizer 2 | 0 / 96 | 0.075 | matrix object relativizer 1 | 0.908 |
| F102 | (2,2) | trained | N [_ V N [_ V]] V N [N [_ V] V _] | matrix object relativizer 2 | 0 / 64 | 0.117 | matrix object relativizer 1 | 0.867 |
| F104 | (2,2) | trained | N [N [_ V] V _] V N [N [_ V] V _] | matrix object relativizer 2 | 0 / 64 | 0.118 | matrix object relativizer 1 | 0.867 |
| F107 | (2,2) | trained | N [_ V N [_ V]] V N [N [_ V N] V _] | matrix object relativizer 2 | 0 / 96 | 0.114 | matrix object relativizer 1 | 0.874 |
| F108 | (2,2) | trained | N [_ V N [_ V]] V N [N [N V _] V _] | matrix object relativizer 2 | 0 / 96 | 0.127 | matrix object relativizer 1 | 0.863 |
| F111 | (2,2) | trained | N [N [_ V] V _] V N [N [_ V N] V _] | matrix object relativizer 2 | 0 / 96 | 0.113 | matrix object relativizer 1 | 0.877 |
| F112 | (2,2) | trained | N [N [_ V] V _] V N [N [N V _] V _] | matrix object relativizer 2 | 0 / 96 | 0.127 | matrix object relativizer 1 | 0.863 |
| F118 | (2,2) | trained | N [_ V N [_ V N]] V N [N [_ V] V _] | matrix object relativizer 2 | 0 / 64 | 0.136 | matrix object relativizer 1 | 0.848 |
| F120 | (2,2) | trained | N [_ V N [N V _]] V N [N [_ V] V _] | matrix object relativizer 2 | 0 / 64 | 0.133 | matrix object relativizer 1 | 0.852 |
| F122 | (2,2) | trained | N [N [_ V N] V _] V N [N [_ V] V _] | matrix object relativizer 2 | 0 / 64 | 0.135 | matrix object relativizer 1 | 0.849 |
| F124 | (2,2) | trained | N [N [N V _] V _] V N [N [_ V] V _] | matrix object relativizer 2 | 0 / 64 | 0.129 | matrix object relativizer 1 | 0.855 |
| F127 | (2,2) | trained | N [_ V N [_ V N]] V N [N [_ V N] V _] | matrix object relativizer 2 | 0 / 96 | 0.127 | matrix object relativizer 1 | 0.861 |
| F128 | (2,2) | trained | N [_ V N [_ V N]] V N [N [N V _] V _] | matrix object relativizer 2 | 0 / 96 | 0.144 | matrix object relativizer 1 | 0.845 |
| F131 | (2,2) | trained | N [_ V N [N V _]] V N [N [_ V N] V _] | matrix object relativizer 2 | 0 / 96 | 0.125 | matrix object relativizer 1 | 0.863 |
| F132 | (2,2) | trained | N [_ V N [N V _]] V N [N [N V _] V _] | matrix object relativizer 2 | 0 / 96 | 0.136 | matrix object relativizer 1 | 0.853 |
| F135 | (2,2) | trained | N [N [_ V N] V _] V N [N [_ V N] V _] | matrix object relativizer 2 | 0 / 96 | 0.121 | matrix object relativizer 1 | 0.868 |
| F136 | (2,2) | trained | N [N [_ V N] V _] V N [N [N V _] V _] | matrix object relativizer 2 | 0 / 96 | 0.132 | matrix object relativizer 1 | 0.854 |
| F139 | (2,2) | trained | N [N [N V _] V _] V N [N [_ V N] V _] | matrix object relativizer 2 | 0 / 96 | 0.128 | matrix object relativizer 1 | 0.860 |
| F140 | (2,2) | trained | N [N [N V _] V _] V N [N [N V _] V _] | matrix object relativizer 2 | 0 / 96 | 0.136 | matrix object relativizer 1 | 0.852 |
