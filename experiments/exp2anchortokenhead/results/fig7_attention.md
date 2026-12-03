# Fig 7: attention of the Anchor Token Head (layer 1, head 0)

Written by `uv run python experiments/exp2anchortokenhead/run_fig7_attention.py`. One table per panel: the attention of each head-initial word (query, rows) to `<bos>` and the head-initial words up to itself (keys, columns), for one sentence. Layer and head are 0-indexed. A row sums to 1 up to rounding.

## fig7a_dog_this_cat: frame F002, construction (0,0), in the training mixture

Head-initial: `the dog chases this cat`. Head-final: `the dog this cat chases`. The model translates the sentence correctly.

| Query | `<bos>` | `the` | `dog` | `chases` | `this` | `cat` |
|---|---|---|---|---|---|---|
| `the` | 0.92 | 0.08 |  |  |  |  |
| `dog` | 0.94 | 0.01 | 0.05 |  |  |  |
| `chases` | 0.01 | 0.00 | 0.00 | 0.99 |  |  |
| `this` | 0.00 | 0.00 | 0.00 | 0.97 | 0.02 |  |
| `cat` | 0.00 | 0.00 | 0.00 | 0.94 | 0.01 | 0.05 |

## fig7b_cat_snake_fox: frame F031, construction intransitive (2), in the training mixture

Head-initial: `cat which drags snake who observes fox vanishes`. Head-final: `fox observes who snake drags which cat vanishes`. The model translates the sentence correctly.

| Query | `<bos>` | `cat` | `which` | `drags` | `snake` | `who` | `observes` | `fox` | `vanishes` |
|---|---|---|---|---|---|---|---|---|---|
| `cat` | 0.95 | 0.05 |  |  |  |  |  |  |  |
| `which` | 0.04 | 0.00 | 0.96 |  |  |  |  |  |  |
| `drags` | 0.02 | 0.00 | 0.96 | 0.02 |  |  |  |  |  |
| `snake` | 0.01 | 0.00 | 0.97 | 0.02 | 0.00 |  |  |  |  |
| `who` | 0.00 | 0.00 | 0.03 | 0.00 | 0.00 | 0.97 |  |  |  |
| `observes` | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.97 | 0.00 |  |  |
| `fox` | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.97 | 0.00 | 0.00 |  |
| `vanishes` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |

## fig7c_dog_birds_cat: frame F038, construction (2,0), held out from training

Head-initial: `the dog which birds who fly see chases this cat`. Head-final: `the fly who birds see which dog this cat chases`. The model translates the sentence correctly.

| Query | `<bos>` | `the` | `dog` | `which` | `birds` | `who` | `fly` | `see` | `chases` | `this` | `cat` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `the` | 0.92 | 0.08 |  |  |  |  |  |  |  |  |  |
| `dog` | 0.94 | 0.01 | 0.05 |  |  |  |  |  |  |  |  |
| `which` | 0.02 | 0.00 | 0.00 | 0.98 |  |  |  |  |  |  |  |
| `birds` | 0.00 | 0.00 | 0.00 | 0.99 | 0.00 |  |  |  |  |  |  |
| `who` | 0.00 | 0.00 | 0.00 | 0.07 | 0.00 | 0.93 |  |  |  |  |  |
| `fly` | 0.00 | 0.00 | 0.00 | 0.11 | 0.00 | 0.88 | 0.01 |  |  |  |  |
| `see` | 0.01 | 0.00 | 0.00 | 0.81 | 0.00 | 0.16 | 0.00 | 0.01 |  |  |  |
| `chases` | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.99 |  |  |
| `this` | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.01 | 0.94 | 0.04 |  |
| `cat` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.92 | 0.01 | 0.06 |
