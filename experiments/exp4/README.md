# Experiment 4: Det / Adj minimal pairs on the matrix subject (and on the matrix object)

This experiment is not in the paper. It asks where the trained toy model (GPT-2 architecture, 4 layers, 2 heads, seed 42, step 75,000) decides which head-initial word its translation starts with. In `N [_ V N] V N` the head-final side starts with the subject's determiner when there is one (`every lion who grabs the elephant ...` -> `every the elephant grabs who lion ...`) and with the relative clause's object determiner when the subject carries an adjective instead (`nice lion who grabs the elephant ...` -> `the elephant grabs who nice lion ...`). The first prediction position, `<sep>`, must therefore point at position 1 or at position 5. Where between the embedding and layer 3 is that decided, and at which positions? Two readings (`config.py`): **(A)** `<sep>` reads the category of position 1 itself and assembles the pointer, so only position 1 and `<sep>` carry the fact; **(B)** layers 0-1 write the fact into other head-initial positions (the noun, the relativizer, the relative clause's determiner) and `<sep>` reads it from there, so positions other than 1 and `<sep>` carry it too.

What it shows. On the five subject constructions (F007, F007 with an adverb in the relative clause, F006, F008, F061), in both directions of the minimal pair and at the three evaluation offsets, patching the residual stream of one sentence into the other at every site and head-initial position moves the prediction at `<sep>` only when the patch is at position 1 (embedding through layer 2) or at `<sep>` itself (layer 3; in F006 also layers 1-2). No other position reaches a mean LogitDif of 0.2 in any of those ten offset-0 grids; the largest is 0.057 (F008, position 4, layer 2). Every subject grid supports reading (A). The object construction F010obj (`N V N [_ V N]`, the swap on the matrix object, scored at the object's first head-final word) is the exception: in `det_to_adj` the target position, the relative clause's object determiner at position 8, carries the fact after layer 2 (0.555, flip 0.65, in 26 of 31 pairs at or above 0.3), so that grid is (B); `adj_to_det` is (A). On the other seeds that translate the frame the cell is 0.21 (seed 44) and 0.01 (seed 46), so the (B) reading is the paper's seed's, not every seed's. The attention table shows the determiner mover, layer 3 head 0, attending from the scored query one-hot to the source on the determiner sentence and to the target on the adjective sentence wherever the target is a determiner, with layer 3 head 1 doing the same in the subject constructions (0.70 on the source in F010obj); in F006, whose target is the relative clause's verb, the layer-2 heads and layer 3 head 1 attend to the verb and layer 3 head 0 attends to neither position. Path patching (section below) puts the fact on the address side of the mover: the key of layer 3 head 0 at the swapped position carries it alone (0.82 to 0.94 wherever the target is a determiner), the mover's query at `<sep>` does not (at most 0.02), and in F010obj the key at the target position carries it as well (0.42; 0.56 for both layer-3 heads' keys), which is the (B) cell of the grid seen from the receiving head. Continuing the path patching into layer 2 head 1 at position 8 (added after the rule had run) shows that head attending from position 8 to the object's determiner at position 4 (score 20.9 on the determiner sentence's key, 9.5 under the adjective sentence's), but its whole input accounts for 0.07 to 0.16 of the effect, so most of the position-8 route runs through MLP2 at position 8, which was not a receiver.

The two headline grids, `det_to_adj` at offset 0 (the counterfactual's residual stream written into the original's at one site and one position, mean normalized LogitDif at the scored query over the pairs, ± the population standard deviation; 0 = the original's start word, 1 = the counterfactual's):

![F007 det_to_adj offset 0](results/F007_det_to_adj_offset0.png)

![F010obj det_to_adj offset 0](results/F010obj_det_to_adj_offset0.png)

All commands are run from the repository root.

## Construction, command, output

None of these items is in the paper. `--rc-adverb` names its files `F007adv_*`.

| Construction | Command | Output under `experiments/exp4/results/` | CPU time |
|---|---|---|---|
| F007 `N [_ V N] V N`, residual grid | `uv run python experiments/exp4/run_residual_grid.py --frame F007` | `F007_{det_to_adj,adj_to_det}_offset{0,50,99}.{png,pdf}`, `F007_grid.md`, `F007_pairs.md`, `F007_logit_dif.npz` | about a minute |
| F007, attention at `<sep>` | `uv run python experiments/exp4/run_attention.py --frame F007` | `F007_attention.md` | seconds |
| F007 with an adverb on the relative clause's verb | the two commands above with `--rc-adverb` | `F007adv_*` as above | as above |
| F006 `N [_ V] V N` | the two commands with `--frame F006` | `F006_*` | as above |
| F008 `N [N V _] V N` | the two commands with `--frame F008` | `F008_*` | as above |
| F061 `N [_ V N [_ V]] V N [_ V]` | the two commands with `--frame F061` | `F061_*` | as above |
| F010obj `N V N [_ V N]`, the swap on the matrix object | the two commands with `--frame F010 --noun-path S.obj` | `F010obj_*` | as above |
| Any of the above, path patching | `uv run python experiments/exp4/run_path_patching.py --frame F007` (plus `--rc-adverb` / `--noun-path S.obj`) | `{name}_paths.md`, `{name}_edges_{direction}_offset0_L{l}H{h}_{q,k,v}.{png,pdf}`, `{name}_kscore_{direction}_offset0_L{l}H{h}.{png,pdf}` | about ten minutes per construction |
| F007 and F010obj on seeds 43-46 | `uv run python experiments/exp4/run_seed_grids.py` | `seeds_grid.md`, `seed{43,44,46}_{F007,F010obj}_{direction}_offset0.{png,pdf}` | about a minute per seed and construction, after the Hub download |
| F010obj, path patching continued into layer 2 head 1 at position 8 | `uv run python experiments/exp4/run_recursion.py --frame F010 --noun-path S.obj --into L2H1@8` | `F010obj_recursion_L2H1at8.md`, `F010obj_L2H1at8_edges_{direction}_offset0_L2H1_{q,k,v}.{png,pdf}`, `F010obj_L2H1at8_kscore_{direction}_offset0_L2H1.{png,pdf}` | a few minutes |

The times are those stated in the runners' docstrings (CPU, the loading of the model included). Every runner takes `--checkpoint DIR` (default: the paper's checkpoint as `src/residualpatching/model.py` finds it), `--out DIR` (default: `results/`), `--offsets` (default: 0, 50, 99 for the grid and the attention table, 0 for the path patching), `--pairs` (default: 32), `--rc-adverb` and `--noun-path` (`S.subj`, the default, or `S.obj`; the file name gets `adv` / `obj` appended).

## Requirements

- The environment of the repository (`uv sync`).
- The checkpoint of the paper's model. `residualpatching.model.checkpoint_dir` looks for it under `artifacts/checkpoints/gpt2-4l2h256d-s42/step075000/` at the repository root and otherwise downloads it from the Hugging Face Hub (see `src/residualpatching/README.md`, "The model"). With the local copy nothing is fetched; `HF_HUB_OFFLINE=1` makes sure of it.
- `matplotlib` for the heat maps.

## Setup

A sequence is `<bos> head-initial <sep> head-final`; `<bos>` is position 0, the head-initial words are positions 1 to n, `<sep>` is position n + 1 and predicts the first head-final word. Experiment 1 (`experiments/exp1migrationheads/`) patches pairs with disjoint lexical items. Here the pairs are minimal: `residualpatching.counterfactuals.minimal_pairs_for_frame` draws a sentence under the skeleton `det` (a determiner on every noun, no adjective or adverb), rejects it if an open-class word repeats, replaces the matrix subject's determiner by an adjective, and rejects the pair if the subject's determiner equals the word the adjective sentence's head-final side starts with (the two gold tokens at `<sep>` would coincide). Original and counterfactual then have the same words at every head-initial position except 1. Pair `i` comes from `random.Random(f"minimal:{frame_id}:{i}")` (`minimal:{frame_id}:adv:{i}` with the adverb); both directions use the same stream, so `det_to_adj` (original has the determiner) and `adj_to_det` hold the same 32 sentence pairs with the roles exchanged. With `--rc-adverb` an adverb is put on the verb of the subject's relative clause, which moves the target one position to the right.

The grid is the paper's (`residualpatching.patch.patch_grid`), extended by `offset` (the position offset of the run, `residualpatching.model.position_ids`) and by `same_layout=False`, since the originals of a frame share one layout and the counterfactuals another. For every pair, every head-initial position and every one of five sites (the embedding output and the output of each layer), the counterfactual run's residual stream is written into the original run and the logits at `<sep>` are read. LogitDif at `<sep>` is 0 when the patched run starts its translation at the original's position and 1 at the counterfactual's. A cell is the mean over the kept pairs with the population standard deviation; the flip rate, the fraction of kept pairs whose top token at `<sep>` is the counterfactual's gold token, is the secondary measure. Pairs the model mistranslates (either sentence, at the offset of the run) are dropped and counted; a grid with fewer than 16 kept pairs is not reported. Offset 0 is the main figure and gives the verdict; offsets 50 and 99 check that the routing does not depend on the absolute positions, and `*_grid.md` reports the largest cell-wise difference from offset 0.

The verdict rule (`residualgrid.verdict`): a cell carries the fact when its mean LogitDif is at least 0.5 (`CARRIES`); cells between 0.2 (`PARTIAL`) and 0.5 are listed as partial. Positions 1 and `<sep>` are the trivial set. A grid is (B) if a position outside the trivial set carries the fact; "(A) with partial cells" if one only reaches 0.2; (A) otherwise.

The attention table (`run_attention.py`) reports, for the two layer-2 heads and the two layer-3 heads at query `<sep>`, the mean attention weight on the original's start position and on the counterfactual's, the fraction of pairs whose heaviest key is each, and the most often heaviest key, on both sentences of the kept pairs. Experiment 1 found layer 3 head 0 to move most of a determiner, with layer 3 head 1 in support, and the two layer-2 heads to move content words.

The constructions (`config.CONSTRUCTIONS`, F007 first; the adverb variant is added by the runner):

| Name | Frame | Construction | Head-initial words | `<sep>` | Source | Target (the adjective sentence's first head-final word) |
|---|---|---|---|---|---|---|
| F007 | `N [_ V N] V N` | (1,0), held out | 9 | 10 | 1 | 5, the relative clause's object determiner |
| F007adv | the same with an adverb after the relative clause's verb | (1,0), held out | 10 | 11 | 1 | 6, the relative clause's object determiner |
| F006 | `N [_ V] V N` | (1,0), held out | 7 | 8 | 1 | 4, the relative clause's verb |
| F008 | `N [N V _] V N` | (1,0), held out | 9 | 10 | 1 | 4, the relative clause's subject determiner |
| F061 | `N [_ V N [_ V]] V N [_ V]` | (2,1), in the training mixture | 13 | 14 | 1 | 5, the nested relative clause's object determiner |
| F010obj | `N V N [_ V N]`, swap on the matrix object | (0,1), held out | 9 | 10, scored at 12 | 4, the object's determiner | 8, the relative clause's object determiner |

F010obj answers a second question: the same swap on the matrix object, scored where the object's translation starts. The head-final side is `Subject-DP Object-DP V`, so after `<sep>` the model emits the subject's two words and at position `<sep> + 2` must start the object with its determiner (position 4) or, when the object carries an adjective instead, with the relative clause's object determiner (position 8): `this pig sees this tiger which admires the dog` -> `this pig this the dog admires which tiger sees` against `this pig sees big tiger which admires the dog` -> `this pig the dog admires which big tiger sees`. The pair differs at position 4 only; the trivial set of the verdict is the source and the prediction side, positions 10 to 12 (`counterfactuals.minimal_pair` with `noun_path`, `CounterfactualPair.scored_word`).

The words under the columns of a heat map are pair 0's two sentences; e.g. for F007 `this wombat who chases every mole bites the rabbit` / `wild wombat who chases every mole bites the rabbit`.

## Results

In every construction all 32 pairs are kept in both directions at offsets 0, 50 and 99, and every one of the ten offset-0 grids has the verdict "(A): no position other than 1 and `<sep>` reaches 0.2". The verdict is the same at offsets 50 and 99 except for F010obj `det_to_adj` at offset 50, where the position-8 cell is 0.459 and the rule gives "(A) with partial cells" (the `*_grid.md` files print the verdict for offset 0 only; at offsets 50 and 99 the largest cell outside positions 1 and `<sep>` is 0.071, F007 `det_to_adj` position 5 / Layer 2 at offset 99). In every construction the two attention tables are mirror images (the `adj_to_det` original is the `det_to_adj` counterfactual), so the attention is reported once per construction, at offset 0: "determiner sentence" is the `det_to_adj` original, "adjective sentence" its counterfactual. Means are over the 32 pairs, ± the population standard deviation; "flip" is the flip rate.

### F007 (`N [_ V N] V N`, target 5)

Kept: 32/32 in both directions at every offset. Verdict: (A) in `det_to_adj` and in `adj_to_det`.

![F007 det_to_adj offset 0](results/F007_det_to_adj_offset0.png)

![F007 adj_to_det offset 0](results/F007_adj_to_det_offset0.png)

The same grid at offsets 50 and 99 (`det_to_adj`):

![F007 det_to_adj offset 50](results/F007_det_to_adj_offset50.png)

![F007 det_to_adj offset 99](results/F007_det_to_adj_offset99.png)

Position 1 and `<sep>` (position 10) by layer at offset 0:

| Site | `det_to_adj` position 1 | `det_to_adj` `<sep>` | `adj_to_det` position 1 | `adj_to_det` `<sep>` |
|---|---|---|---|---|
| Embedding | 1.000 | 0.000 | 1.000 | 0.000 |
| Layer 0 | 0.999 | -0.000 ± 0.002 | 0.958 | 0.001 ± 0.003 |
| Layer 1 | 0.998 | 0.116 ± 0.103 | 0.770 | -0.001 ± 0.005 |
| Layer 2 | 0.995 | 0.128 ± 0.101 | 0.618 | -0.001 ± 0.005 |
| Layer 3 | 0.000 | 1.000 | 0.000 | 1.000 |

Carrying cells (mean >= 0.5), `det_to_adj`: position 1 at Embedding 1.000 ± 0.000 (flip 1.00), Layer 0 0.999 ± 0.004 (1.00), Layer 1 0.998 ± 0.006 (1.00), Layer 2 0.995 ± 0.009 (1.00); `<sep>` at Layer 3 1.000 ± 0.000 (1.00). `adj_to_det`: position 1 at Embedding 1.000 ± 0.000 (1.00), Layer 0 0.958 ± 0.052 (1.00), Layer 1 0.770 ± 0.160 (0.88), Layer 2 0.618 ± 0.238 (0.69); `<sep>` at Layer 3 1.000 ± 0.000 (1.00). Partial cells: none in either direction.

Largest cell-wise difference from offset 0: `det_to_adj` 0.041 at offset 50, 0.056 at offset 99; `adj_to_det` 0.030 and 0.099. Outside the trivial set the largest offset-0 cell is position 5 at Layer 2 in `det_to_adj`, 0.038 ± 0.087 (Layer 0 0.036 ± 0.047, Layer 1 0.010 ± 0.016); in `adj_to_det` position 5 stays at 0.002 to 0.005. At offset 99 that cell is 0.071 ± 0.151 with flip 0.06 (2 of 32 pairs), the only non-trivial cell with a flip in the run; at offset 50 it is 0.012 ± 0.026. Position 1 in `adj_to_det` decays along layers (0.958, 0.770, 0.618) while in `det_to_adj` it stays at 0.995 through Layer 2; the `<sep>` cells at Layers 1-2 are nonzero only in `det_to_adj` (0.116, 0.128; 0.150/0.169 at offset 50, 0.172/0.173 at offset 99), with flip 0.00.

Attention at `<sep>`, offset 0 (weight on position 1 / on position 5):

| Head | Determiner sentence | Adjective sentence |
|---|---|---|
| L3H0 | 1.00 / 0.00 | 0.00 / 1.00 |
| L3H1 | 0.98 / 0.02 | 0.01 / 0.99 |
| L2H0 | 0.00 / 0.00, heaviest 3 in 100% of pairs | 0.27 / 0.00, heaviest 6 in 75% |
| L2H1 | 0.35 / 0.64 | 0.05 / 0.61 |

The heaviest key of L3H0 and L3H1 is position 1 on the determiner sentence and position 5 on the adjective sentence in 100% of pairs, at all three offsets. Position 1 of the originals holds the/every/this 13/11/8 times, position 5 8/12/12 times; the two determiners differ in every pair.

### F007adv (`N [_ V N] V N` with an adverb after the relative clause's verb, target 6)

Kept: 32/32 in both directions at every offset. Verdict: (A) in both directions. The adverb is position 5 and the target is position 6; `<sep>` is position 11.

![F007adv det_to_adj offset 0](results/F007adv_det_to_adj_offset0.png)

![F007adv adj_to_det offset 0](results/F007adv_adj_to_det_offset0.png)

| Site | `det_to_adj` position 1 | `det_to_adj` `<sep>` | `adj_to_det` position 1 | `adj_to_det` `<sep>` |
|---|---|---|---|---|
| Embedding | 1.000 | 0.000 | 1.000 | 0.000 |
| Layer 0 | 0.998 | -0.000 ± 0.002 | 0.960 | 0.000 ± 0.002 |
| Layer 1 | 0.998 | 0.123 ± 0.097 | 0.767 | -0.001 ± 0.004 |
| Layer 2 | 0.995 | 0.150 ± 0.099 | 0.613 | -0.001 ± 0.004 |
| Layer 3 | 0.000 | 1.000 | 0.000 | 1.000 |

Carrying cells, `det_to_adj`: position 1 at Embedding 1.000 ± 0.000 (flip 1.00), Layer 0 0.998 ± 0.004 (1.00), Layer 1 0.998 ± 0.005 (1.00), Layer 2 0.995 ± 0.008 (1.00); `<sep>` at Layer 3 1.000 ± 0.000 (1.00). `adj_to_det`: position 1 at Embedding 1.000 ± 0.000 (1.00), Layer 0 0.960 ± 0.049 (1.00), Layer 1 0.767 ± 0.184 (0.81), Layer 2 0.613 ± 0.275 (0.75); `<sep>` at Layer 3 1.000 ± 0.000 (1.00). Partial cells: none.

Largest difference from offset 0: `det_to_adj` 0.027 (offset 50), 0.014 (offset 99); `adj_to_det` 0.173 (offset 50) and 0.086 (offset 99), both at position 1 / Layer 2, which is 0.787 ± 0.146 (flip 0.94) at offset 50 and 0.699 ± 0.252 (flip 0.75) at offset 99 against 0.613 at offset 0 (Layer 1: 0.832 at 50, 0.811 at 99 against 0.767). Outside the trivial set only position 6 exceeds 0.002 at any offset: in `det_to_adj` Layer 0 0.032 ± 0.041 (flip 0.00), Layer 2 0.030 ± 0.087 (flip 0.03, one pair at 0.496, every other pair at most 0.108), Layer 1 0.007 ± 0.012; in `adj_to_det` at most 0.004. The adverb at position 5 carries nothing.

Attention at `<sep>`, offset 0 (weight on position 1 / on position 6):

| Head | Determiner sentence | Adjective sentence |
|---|---|---|
| L3H0 | 1.00 / 0.00 | 0.00 / 1.00 |
| L3H1 | 0.98 / 0.02 | 0.01 / 0.99 |
| L2H0 | 0.00 / 0.00, heaviest 3 in 100% | 0.16 / 0.00, heaviest 7 in 97% |
| L2H1 | 0.42 / 0.57, heaviest 1 in 44%, 6 in 56% | 0.04 / 0.56, heaviest 6 in 66% |

L2H0's weight on position 1 of the adjective sentence is 0.16, 0.06 and 0.32 at offsets 0, 50 and 99; at offset 50 L2H1 on the adjective sentence has 0.30 on position 6 with position 7 most often heaviest (72%).

### F006 (`N [_ V] V N`, target 4, the relative clause's verb)

Kept: 32/32 in both directions at every offset. Verdict: (A) in both directions. `<sep>` is position 8; the positions of the adjective sentence are 1 adjective, 2 noun, 3 relativizer, 4 verb of the relative clause, 5 matrix verb, 6 the matrix object's determiner, 7 noun (e.g. `young goat who oversleeps kicks every wombat`).

![F006 det_to_adj offset 0](results/F006_det_to_adj_offset0.png)

![F006 adj_to_det offset 0](results/F006_adj_to_det_offset0.png)

| Site | `det_to_adj` position 1 | `det_to_adj` `<sep>` | `adj_to_det` position 1 | `adj_to_det` `<sep>` |
|---|---|---|---|---|
| Embedding | 1.000 | 0.000 | 1.000 | 0.000 |
| Layer 0 | 1.025 | -0.006 | 0.997 | 0.005 |
| Layer 1 | 0.681 | 0.847 | 0.127 | 0.333 |
| Layer 2 | 0.563 | 0.869 | 0.132 | 0.363 |
| Layer 3 | 0.000 | 1.000 | 0.000 | 1.000 |

Carrying cells, `det_to_adj`: position 1 at Embedding 1.000 ± 0.000 (flip 1.00), Layer 0 1.025 ± 0.008 (1.00), Layer 1 0.681 ± 0.104 (0.84), Layer 2 0.563 ± 0.086 (0.22); `<sep>` at Layer 1 0.847 ± 0.098 (1.00), Layer 2 0.869 ± 0.079 (1.00), Layer 3 1.000 ± 0.000 (1.00). `adj_to_det`: position 1 at Embedding 1.000 ± 0.000 (1.00) and Layer 0 0.997 ± 0.002 (1.00); `<sep>` at Layer 3 1.000 ± 0.000 (1.00). Partial cells: none in `det_to_adj`; in `adj_to_det` `<sep>` at Layer 1 0.333 ± 0.099 (flip 0.03) and Layer 2 0.363 ± 0.073 (flip 0.03), both in the trivial set.

Largest difference from offset 0: `det_to_adj` 0.064 (offset 50, position 1 / Layer 2: 0.499 against 0.563) and 0.037 (offset 99, position 1 / Layer 1: 0.644 against 0.681); `adj_to_det` 0.056 (offset 50, `<sep>` / Layer 2: 0.419 against 0.363) and 0.029 (offset 99, 0.392). Position 1 / Layer 2 in `det_to_adj` is at the carrying threshold: 0.563 with flip 0.22 at offset 0, 0.499 (flip 0.06) at offset 50, 0.528 (flip 0.12) at offset 99; 69% of pairs exceed 0.5 at that cell. Outside the trivial set the largest cells are position 6 / Layer 0 (0.010 ± 0.003 in `det_to_adj`, -0.017 ± 0.004 in `adj_to_det`) and position 4 (0.002 at Layer 0 in `det_to_adj`; -0.010 ± 0.008 at Layers 0 and 1 and -0.005 at Layer 2 in `adj_to_det`). Neither the target, position 4, nor position 6 carries the fact. F006 differs from the other constructions in `<sep>` carrying the fact from Layer 1 on in `det_to_adj`, and in the asymmetry being larger: in `adj_to_det` position 1 holds 0.127 and 0.132 after Layers 1 and 2 and `<sep>` 0.333 and 0.363, which sum to 0.460 and 0.495, while in `det_to_adj` the sums are 1.528 and 1.432.

Attention at `<sep>`, offset 0 (weight on position 1 / on position 4):

| Head | Determiner sentence | Adjective sentence |
|---|---|---|
| L3H0 | 1.00 / 0.00 | 0.01 / 0.00, heaviest position 0 (`<bos>`) in 81% |
| L3H1 | 0.99 / 0.00 | 0.01 / 0.99 |
| L2H0 | 0.00 / 0.99 | 0.00 / 1.00 |
| L2H1 | 0.76 / 0.04, heaviest 1 in 72% | 0.10 / 0.89 |

On the adjective sentence L3H0's most often heaviest key is `<sep>` itself (position 8) at offsets 50 and 99 (78% and 75%). L2H1 on the determiner sentence has 0.87 and 0.93 on position 1 at offsets 50 and 99, heaviest in 100% of pairs. The attention file reports weights on positions 1 and 4 and the most often heaviest key only, so L3H0's weight on position 6 is not in it.

### F008 (`N [N V _] V N`, target 4, the relative clause's subject determiner)

Kept: 32/32 in both directions at every offset. Verdict: (A) in both directions. `<sep>` is position 10; in the adjective sentence position 4 is the relative clause's subject determiner, 5 its noun, 6 its verb (e.g. `weary newt who every xerus joins watches the rabbit`).

![F008 det_to_adj offset 0](results/F008_det_to_adj_offset0.png)

![F008 adj_to_det offset 0](results/F008_adj_to_det_offset0.png)

| Site | `det_to_adj` position 1 | `det_to_adj` `<sep>` | `adj_to_det` position 1 | `adj_to_det` `<sep>` |
|---|---|---|---|---|
| Embedding | 1.000 | 0.000 | 1.000 | 0.000 |
| Layer 0 | 0.999 | 0.000 | 0.947 | -0.000 |
| Layer 1 | 1.000 | 0.074 | 0.877 | -0.001 |
| Layer 2 | 0.995 | 0.089 | 0.715 | -0.001 |
| Layer 3 | 0.000 | 1.000 | 0.000 | 1.000 |

Carrying cells, `det_to_adj`: position 1 at Embedding 1.000 ± 0.000 (flip 1.00), Layer 0 0.999 ± 0.004 (1.00), Layer 1 1.000 ± 0.005 (1.00), Layer 2 0.995 ± 0.010 (1.00); `<sep>` at Layer 3 1.000 ± 0.000 (1.00). `adj_to_det`: position 1 at Embedding 1.000 ± 0.000 (1.00), Layer 0 0.947 ± 0.061 (1.00), Layer 1 0.877 ± 0.100 (1.00), Layer 2 0.715 ± 0.245 (0.75); `<sep>` at Layer 3 1.000 ± 0.000 (1.00). Partial cells: none.

Largest difference from offset 0: `det_to_adj` 0.050 (offset 50) and 0.027 (offset 99), both at `<sep>` / Layer 2 (0.089 -> 0.139 and 0.116); `adj_to_det` 0.042 (offset 50) and 0.107 (offset 99), both at position 1 / Layer 2 (0.715 -> 0.757 and 0.607 ± 0.275, flip 0.75). Outside the trivial set the only cells at or above 0.05 at offset 0 are at position 4 in `det_to_adj`, the target, which is the same token in both sentences of a pair: Layer 2 0.057 ± 0.130 (flip 0.06, 2 of 32 pairs) and Layer 0 0.050 ± 0.062 (flip 0.00); Layer 1 there is 0.008 ± 0.013. In `adj_to_det` nothing outside the trivial set exceeds 0.003; every other non-trivial cell is within ±0.001 of zero in both directions.

Attention at `<sep>`, offset 0 (weight on position 1 / on position 4):

| Head | Determiner sentence | Adjective sentence |
|---|---|---|
| L3H0 | 1.00 / 0.00 | 0.00 / 1.00 |
| L3H1 | 0.98 / 0.01 | 0.01 / 0.99 |
| L2H0 | 0.00 / 0.00, heaviest 3 in 100% | 0.22 / 0.00, heaviest 3 in 84% |
| L2H1 | 0.41 / 0.58, heaviest 4 in 62% | 0.05 / 0.63, heaviest 4 in 75% |

The heaviest key of L3H0 and L3H1 is the source on the determiner sentence and the target on the adjective sentence in 100% of pairs at every offset. At offset 50 the most often heaviest key of L2H0 and L2H1 on the adjective sentence is position 5, the relative clause's subject noun (81% and 53%); at offset 99 L2H1 on the determiner sentence has position 1 and position 4 heaviest in 50% each.

### F061 (`N [_ V N [_ V]] V N [_ V]`, target 5)

Kept: 32/32 in both directions at every offset. Verdict: (A) in both directions. `<sep>` is position 14; all 32 pairs have the shape Det N Rel V Det N Rel V V Det N Rel V (e.g. `the xerus who kicks every cat which kneels follows the dog which hides`), so position 7 is the nested relativizer, 8 the nested relative clause's verb and 9 the matrix verb.

![F061 det_to_adj offset 0](results/F061_det_to_adj_offset0.png)

![F061 adj_to_det offset 0](results/F061_adj_to_det_offset0.png)

| Site | `det_to_adj` position 1 | `det_to_adj` `<sep>` | `adj_to_det` position 1 | `adj_to_det` `<sep>` |
|---|---|---|---|---|
| Embedding | 1.000 | 0.000 | 1.000 | 0.000 |
| Layer 0 | 0.999 | 0.000 | 0.989 | 0.002 |
| Layer 1 | 0.999 | 0.033 | 0.905 | -0.002 |
| Layer 2 | 0.996 | 0.039 | 0.883 | -0.002 |
| Layer 3 | 0.000 | 1.000 | 0.000 | 1.000 |

Carrying cells, `det_to_adj`: position 1 at Embedding 1.000 ± 0.000 (flip 1.00), Layer 0 0.999 ± 0.006 (1.00), Layer 1 0.999 ± 0.005 (1.00), Layer 2 0.996 ± 0.007 (1.00); `<sep>` at Layer 3 1.000 ± 0.000 (1.00). `adj_to_det`: position 1 at Embedding 1.000 ± 0.000 (1.00), Layer 0 0.989 ± 0.015 (1.00), Layer 1 0.905 ± 0.108 (1.00), Layer 2 0.883 ± 0.166 (0.94, 30 of 32 pairs); `<sep>` at Layer 3 1.000 ± 0.000 (1.00). Partial cells: none.

Largest difference from offset 0: `det_to_adj` 0.035 (offset 50, `<sep>` / Layer 1) and 0.014 (offset 99, position 5 / Layer 2); `adj_to_det` 0.038 (offset 50) and 0.064 (offset 99), both at position 1 / Layer 2, which at offset 99 is 0.819 ± 0.242 (flip 0.88; Layer 1 0.884 ± 0.119, flip 0.97). The `<sep>` cells at Layers 1-2 in `det_to_adj` are 0.069/0.072 at offset 50 and 0.043/0.050 at offset 99, and -0.002 in `adj_to_det` at every offset. Outside the trivial set the largest offset-0 cell is position 5 / Layer 2 in `det_to_adj`, 0.008 ± 0.018 (Layer 0 0.007 ± 0.009, Layer 1 0.002 ± 0.003); in `adj_to_det` position 5 is 0.002 to 0.004; every other cell is within 0.001 of zero. At offset 99 the `det_to_adj` position 5 / Layer 2 cell is 0.022 ± 0.059, four pairs above 0.05 (0.281, 0.170, 0.122, 0.055) and the rest at most 0.017.

Attention at `<sep>`, offset 0 (weight on position 1 / on position 5):

| Head | Determiner sentence | Adjective sentence |
|---|---|---|
| L3H0 | 1.00 / 0.00 | 0.00 / 1.00 |
| L3H1 | 1.00 / 0.00 | 0.00 / 1.00 |
| L2H0 | 0.00 / 0.00, heaviest 7 in 100% | 0.00 / 0.00, heaviest 8 in 100% |
| L2H1 | 0.01 / 0.04, heaviest 7 in 100% | 0.00 / 0.00, heaviest 7 in 62% |

Both layer-3 heads have position 1 as the heaviest key on the determiner sentence and position 5 on the adjective sentence in 100% of pairs at all offsets. L2H1's weight on position 5 of the determiner sentence is 0.04, 0.11 and 0.14 at offsets 0, 50 and 99; its most often heaviest key on the adjective sentence is 7 in 62% of pairs at offsets 0 and 99 and 100% at offset 50.

### F010obj (`N V N [_ V N]`, swap on the matrix object, scored at position 12, target 8)

Kept: 31/32 at offset 0 (pair 1, `every vulture nudges the cat who watches this urchin`, is mistranslated by one of its two sentences), 32/32 at offsets 50 and 99. Verdict: **(B)** in `det_to_adj` (position 8 carries the fact at 0.5), (A) in `adj_to_det`. `<sep>` is position 10, the query 12.

![F010obj det_to_adj offset 0](results/F010obj_det_to_adj_offset0.png)

![F010obj adj_to_det offset 0](results/F010obj_adj_to_det_offset0.png)

The position-8 cell at offsets 50 and 99 (`det_to_adj`):

![F010obj det_to_adj offset 50](results/F010obj_det_to_adj_offset50.png)

![F010obj det_to_adj offset 99](results/F010obj_det_to_adj_offset99.png)

| Site | `det_to_adj` position 4 | `det_to_adj` position 8 | `det_to_adj` positions 10 / 11 / 12 | `adj_to_det` position 4 | `adj_to_det` position 8 | `adj_to_det` positions 10 / 11 / 12 |
|---|---|---|---|---|---|---|
| Embedding | 1.000 | 0.000 | 0.000 / 0.000 / 0.000 | 1.000 | 0.000 | 0.000 / 0.000 / 0.000 |
| Layer 0 | 0.996 | 0.039 | 0.009 / 0.002 / 0.005 | 0.919 | 0.004 | -0.000 / 0.000 / -0.001 |
| Layer 1 | 0.996 | 0.058 | 0.000 / 0.000 / 0.016 | 0.852 | 0.002 | -0.000 / -0.000 / 0.000 |
| Layer 2 | 0.994 | 0.555 | 0.000 / 0.000 / 0.019 | 0.431 | 0.004 | 0.000 / 0.000 / 0.001 |
| Layer 3 | 0.000 | 0.000 | 0.000 / 0.000 / 1.000 | 0.000 | 0.000 | 0.000 / 0.000 / 1.000 |

Carrying cells, `det_to_adj`: position 4 at Embedding 1.000 ± 0.000 (flip 1.00), Layer 0 0.996 ± 0.009 (1.00), Layer 1 0.996 ± 0.011 (1.00), Layer 2 0.994 ± 0.012 (1.00); position 8 at Layer 2 0.555 ± 0.244 (0.65); position 12 at Layer 3 1.000 ± 0.000 (1.00). `adj_to_det`: position 4 at Embedding 1.000 ± 0.000 (1.00), Layer 0 0.919 ± 0.049 (1.00), Layer 1 0.852 ± 0.080 (1.00); position 12 at Layer 3 1.000 ± 0.000 (1.00); partial: position 4 at Layer 2 0.431. No other cell reaches 0.06 in either direction. The position 8 / Layer 2 cell is 0.459 at offset 50 and 0.536 at offset 99 (largest differences from offset 0: `det_to_adj` 0.096 and 0.020, `adj_to_det` 0.107 and 0.030, the latter at position 4 / Layer 2: 0.538 and 0.461). Per pair that cell is spread, not driven by outliers: sorted over the 31 kept pairs it runs 0.09, 0.09, 0.12, 0.12, 0.14, then 0.32 to 0.90, with 26 pairs at or above 0.3 and 20 at or above 0.5.

Attention at the query (position 12), offset 0 (weight on position 4 / on position 8):

| Head | Determiner sentence | Adjective sentence |
|---|---|---|
| L3H0 | 0.98 / 0.02, heaviest 4 in 100% | 0.00 / 1.00, heaviest 8 in 100% |
| L3H1 | 0.70 / 0.30, heaviest 4 in 65% | 0.00 / 1.00, heaviest 8 in 100% |
| L2H0 | 0.00 / 0.01, heaviest 9 in 100% | 0.02 / 0.01, heaviest 9 in 100% |
| L2H1 | 0.09 / 0.06, heaviest 7 in 87% | 0.07 / 0.07, heaviest 7 in 68% |

The mover again switches one-hot between the two determiners. L3H1 is less decided on the determiner sentence here than in the subject constructions (0.70 on position 4, 0.75 at offset 50). The subject's determiner at position 1 is never the heaviest key of a layer-3 head at the query: the mover has already moved past the subject.

## Reading

**(A) against (B).** All ten subject offset-0 grids, and the twenty at offsets 50 and 99, are (A): the fact that decides whether the translation starts at position 1 or at the target is carried at position 1 from the embedding through layer 2 and at `<sep>` at layer 3, and nowhere else at or above 0.2. The largest cell outside positions 1 and `<sep>` at offset 0 is 0.057 (F008, position 4, layer 2); per construction the largest is F007 0.038, F007adv 0.032, F006 0.017 (in absolute value), F008 0.057, F061 0.008, and in each case it sits at the target position, which is the same token in both sentences of a pair, or at the matrix object's determiner in F006. The noun, the relativizer and the relative clause's determiner carry nothing, in every construction, in both directions and at every offset. Reading (B) has no support. Two regularities hold across constructions: writing the adjective sentence's position 1 into the determiner sentence (`det_to_adj`) keeps LogitDif near 1 through layer 2, whereas writing the determiner sentence's position 1 into the adjective sentence (`adj_to_det`) decays along layers (layer 2: 0.618 in F007, 0.613 in F007adv, 0.715 in F008, 0.883 in F061, 0.132 in F006); and `<sep>` at layers 1-2 holds a small positive residue only in `det_to_adj` (0.03 to 0.15 in F007, F007adv, F008 and F061). F006 is the exception in degree: `<sep>` carries the fact from layer 1 on in `det_to_adj` (0.847, 0.869) and is partial in `adj_to_det` (0.333, 0.363), while position 1 in `adj_to_det` drops to 0.13 after layer 1, so there neither position 1 nor `<sep>` alone suffices in that direction. In F006 the target is a verb, which Experiment 1 found to migrate at layer 2, not at layer 3 like a determiner; this experiment does not test whether that is the cause.

**The "attend to the earliest determiner" heuristic.** In F007, F007adv, F008 and F061 the target of the adjective sentence is the earliest determiner in it (positions 5, 6, 4 and 5; positions 1 to target - 1 are an adjective, a noun, a relativizer and, in F007adv, a verb and an adverb), and the source of the determiner sentence is its earliest determiner, position 1. The mover, layer 3 head 0, attends from `<sep>` to position 1 on the determiner sentence and to the target on the adjective sentence with weight 0.99 to 1.00 and as heaviest key in 100% of pairs at all three offsets, and layer 3 head 1 does the same (0.97 to 1.00). A rule "attend to the earliest determiner" and a structural pointer (to the first head-final word's source) predict the same position and the same grid in all 128 pairs of these four constructions, so they cannot separate the two. F006 can: in its adjective sentences the earliest determiner is position 6, the matrix object's determiner, and the target is position 4, the relative clause's verb. The model moves position 4: the heads that carry the target attend to it (L2H0 1.00, L2H1 0.89, L3H1 0.99 on the adjective sentence at offset 0), the determiner mover L3H0 has `<bos>` as its most often heaviest key (81% of pairs at offset 0) and `<sep>` itself at offsets 50 and 99 (78%, 75%), with 0.01 on position 1 and 0.00 on position 4, and position 6 carries nothing in the grid (0.010 and -0.017 at layer 0, 0.000 above). The heuristic predicts position 6 and is refuted by F006. One caveat: the attention file gives L3H0's weight on positions 1 and 4 and its most often heaviest key only, so its weight on position 6 in the remaining 19 to 25% of pairs is not reported; the refutation rests on the target and on the attention of the layer-2 heads and of L3H1, together with the grid.

**The object construction.** F010obj is the one (B) grid: when the swap is on the matrix object and the model has to start the object's translation after the subject's, the relative clause's object determiner at position 8 carries, after layer 2, the fact that there is no determiner at position 4 (0.555 in `det_to_adj`, 26 of 31 pairs at or above 0.3; 0.459 at offset 50 and 0.536 at offset 99, with 23 of 32 pairs at or above 0.3 at each). The subject constructions never showed this at their target (at most 0.057). The difference is what the pointer has to skip: at `<sep>` the earliest determiner of the sentence is the right answer, whereas at `<sep> + 2` the subject's determiner at position 1 has already been used, and position 8 has to be told, through an attention head at position 8 (layer 2 head 1 in the path patching), whether a determiner precedes it inside its own DP. That is distributed structure of the kind the hypothesis asked for, in one direction and one construction, and it is written in layer 2, not in layers 0-1. The reverse direction, writing the determiner sentence's position 8 into the adjective sentence, does nothing (0.004), as in every other grid the reverse is weaker.

## Other seeds

`run_seed_grids.py` repeats the F007 and F010obj grids at offset 0 on seeds 43 to 46 of the paper's sweep (step 75,000, from the Hub), same pairs and thresholds; `results/seeds_grid.md` holds the tables. Two of the four seeds do not generalise to the held-out frames: seed 43 translates no F010obj pair correctly, seed 45 translates 9 of 32 F007 pairs and no F010obj pair, so neither grid is run there (the runners abort below 16 kept pairs). Where the grids run, the subject result replicates and the object result does not:

| Seed | F007 `det_to_adj`: position 1 Emb / L0 / L1 / L2; `<sep>` L2 | F007 `adj_to_det`: position 1; `<sep>` L2 | F010obj kept | F010obj `det_to_adj`: position 4 Emb / L0 / L1 / L2; position 8 L2 | F010obj `adj_to_det`: position 4; position 8 L2 |
|---|---|---|---|---|---|
| 42 | 1.00 / 1.00 / 1.00 / 1.00; 0.13 | 1.00 / 0.96 / 0.77 / 0.62; -0.00 | 31/32 | 1.00 / 1.00 / 1.00 / 0.99; **0.56** | 1.00 / 0.92 / 0.85 / 0.43; 0.00 |
| 43 | 1.00 / 1.00 / 1.00 / 0.91; 0.01 | 1.00 / 1.00 / 0.97 / 0.74; -0.01 | 0/32 | not run | not run |
| 44 | 1.00 / 1.00 / 1.00 / 0.87; 0.23 | 1.00 / 1.00 / 0.99 / 0.66; 0.09 | 22/32 | 1.00 / 0.99 / 0.99 / 0.84; 0.21 | 1.00 / 1.00 / 0.99 / 0.62; 0.00 |
| 45 | not run (9/32 kept) | not run | 0/32 | not run | not run |
| 46 | 1.00 / 1.00 / 0.75 / 0.46; 0.19 | 1.00 / 1.00 / 0.90 / 0.73; 0.26 | 32/32 | 1.00 / 1.00 / 0.98 / 0.57; 0.01 | 1.00 / 1.00 / 0.96 / 0.80; 0.01 |

The `det_to_adj` grids of the seeds that run (seed 42's are above):

![seed 43 F007 det_to_adj](results/seed43_F007_det_to_adj_offset0.png)

![seed 44 F007 det_to_adj](results/seed44_F007_det_to_adj_offset0.png)

![seed 46 F007 det_to_adj](results/seed46_F007_det_to_adj_offset0.png)

![seed 44 F010obj det_to_adj](results/seed44_F010obj_det_to_adj_offset0.png)

![seed 46 F010obj det_to_adj](results/seed46_F010obj_det_to_adj_offset0.png)

Every F007 grid that runs is (A): position 1 and `<sep>` only, with the target at most 0.15 (seed 43, layer 2). The residue at `<sep>` after layer 2 is larger in seeds 44 and 46 (0.23, 0.26, partial cells inside the trivial set) than in seed 42, and seed 46 keeps less of the fact at position 1 by layer 2 (0.46). The F010obj position-8 cell, 0.56 in seed 42, is 0.21 in seed 44 (partial) and 0.01 in seed 46 (none), so the (B) reading of the object construction holds for the paper's seed and is not a property of every model that learns the task; the swapped position (position 4) carries the fact in all three (layer 2: 0.99, 0.84, 0.57), though path patching was run on seed 42 only.

## Path patching

The rule, fixed before the grids were run (`pathpatching.py`): receivers are the Q, K and V inputs of one head at one position, senders are the components below it at the same position (the embedding, every lower head, every lower MLP), and every patch is restricted to the scored query: a Q patch replaces that query's vector, a K patch at position *i* replaces the attention score (query, *i*) only, a V patch at *i* replaces *i*'s share of the head's output at the query only. The initial receivers are Q at the query and K, V at head-initial positions 1 to target + 1 (and, for F010obj, the head-final positions before the query) of the two layer-2 heads and the two layer-3 heads (layer 3 head 1 was added after the attention table showed it tracking the same positions), and, added after F006, the input of each layer's MLP at the query. Each receiver is node-patched (the counterfactual's input vector, same restriction); each initial receiver is edge-patched from its senders; senders with mean LogitDif at or above 0.2 become receivers in turn, down to the embedding. For K receivers the report adds, per sender, the change of the attention score the edge accounts for (`q · (k_edge - k_original) / sqrt(d_head)`, a linear share that the saturated softmax hides from LogitDif) and heat maps of those shares (`*_kscore_*`). Joint node patches replace several receivers in one run. Offset 0, 32 pairs, both directions; `*_paths.md` holds every table.

Single and joint node patches, mean LogitDif over the kept pairs. "Swapped position" is where the two sentences differ (the source in `det_to_adj`, the target in `adj_to_det`); "the other start" is the other sentence's start position:

| Construction | direction | kept | K L3H0 at the swapped position | V L3H0 there | K L3H1 there | K L3H0 at the other start | Q L3H0 at the query | MLP1 at the query | K of both L3 heads at the swapped position | K+V of both there | K+V of both at both starts | Q, K, V of both L3 heads |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F007 | det_to_adj | 32/32 | 0.88 | 0.27 | 0.12 | 0.03 | 0.02 | 0.13 | 0.99 | 0.99 | 1.00 | 1.00 |
| F007 | adj_to_det | 32/32 | 0.08 | 0.00 | 0.00 | 0.00 | -0.00 | -0.00 | 0.05 | nan | 0.87 | 1.00 |
| F007adv | det_to_adj | 32/32 | 0.88 | 0.31 | 0.13 | 0.02 | 0.02 | 0.12 | 0.99 | 0.99 | 1.00 | 1.00 |
| F007adv | adj_to_det | 32/32 | 0.08 | 0.00 | 0.00 | 0.00 | -0.00 | -0.00 | 0.05 | nan | 0.85 | 0.99 |
| F006 | det_to_adj | 32/32 | 0.23 | 0.41 | -0.00 | -0.00 | 0.12 | 0.59 | 0.35 | 0.56 | 0.55 | 0.49 |
| F006 | adj_to_det | 32/32 | -0.01 | 0.00 | 0.00 | -0.00 | 0.01 | -0.05 | -0.01 | nan | 0.13 | 0.72 |
| F008 | det_to_adj | 32/32 | 0.88 | 0.31 | 0.12 | 0.05 | 0.01 | 0.07 | 0.99 | 0.99 | 1.00 | 1.00 |
| F008 | adj_to_det | 32/32 | 0.09 | 0.00 | 0.00 | 0.00 | -0.00 | -0.00 | 0.06 | nan | 0.91 | 1.00 |
| F061 | det_to_adj | 32/32 | 0.82 | 0.34 | 0.11 | 0.01 | 0.00 | 0.03 | 0.99 | 1.00 | 1.00 | 1.00 |
| F061 | adj_to_det | 32/32 | 0.17 | 0.00 | 0.01 | 0.00 | -0.00 | -0.00 | 0.17 | nan | 0.96 | 0.99 |
| F010obj | det_to_adj | 31/32 | 0.94 | 0.43 | 0.16 | 0.42 | 0.01 | 0.01 | 0.99 | 0.99 | 1.00 | 1.00 |
| F010obj | adj_to_det | 31/32 | 0.05 | 0.00 | 0.00 | 0.00 | -0.00 | -0.00 | 0.04 | nan | 0.98 | 1.00 |

Edge patches into the key of layer 3 head 0 at the swapped position in `det_to_adj`: the score of that key for the query in the original run and under the node patch, then each sender's share of the change (a share is the sender's edge alone; the LogitDif of an edge is given where it reaches 0.05):

| Construction (det_to_adj) | score of L3H0 at the swapped position, original -> under the node patch | emb | L0H0 | L0H1 | MLP0 | L1H0 | L1H1 | MLP1 | L2H0 | L2H1 | MLP2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F007 | +20.82 -> +8.14 under the node patch | +0% | -0% | +1% | +24% | +0% | +8% | +17% | +1% | +0% | +36% |
| F007adv | +20.66 -> +7.97 under the node patch | +0% | -0% | +1% | +25% | +0% | +8% | +17% | +1% | +0% | +34% |
| F006 | +20.60 -> +8.54 under the node patch | +0% | -0% | +1% | +28% | +0% | +11% | +11% | -1% | -1% | +37% |
| F008 | +21.22 -> +8.13 under the node patch | +0% | -0% | +1% | +25% | +0% | +8% | +17% | +1% | -0% | +35% |
| F061 | +20.65 -> +7.94 under the node patch | +0% | -0% | +1% | +24% | -0% | +5% | +22% | +2% | -0% | +33% |
| F010obj | +16.16 -> +3.39 under the node patch | -0% | -0% | -0% | +44% (LogitDif 0.80) | -0% | +7% | +2% | +2% | +2% | +22% (LogitDif 0.15) |

Edge patches into the key of layer 3 head 0 (`det_to_adj`, offset 0; senders on the vertical axis, receiver positions on the horizontal; the LogitDif of each single edge, then each edge's share of the attention-score change, the sign made positive when it pushes the score the way the node patch does):

![F007 edges into K of L3H0](results/F007_edges_det_to_adj_offset0_L3H0_k.png)

![F007 score shares into K of L3H0](results/F007_kscore_det_to_adj_offset0_L3H0.png)

![F010obj edges into K of L3H0](results/F010obj_edges_det_to_adj_offset0_L3H0_k.png)

![F010obj score shares into K of L3H0](results/F010obj_kscore_det_to_adj_offset0_L3H0.png)

**Where the fact enters.** Wherever the target is a determiner (F007, F007adv, F008, F061, F010obj), the single receiver that carries the fact is the key of the determiner mover at the swapped position (0.82 to 0.94), with the mover's value there second (0.27 to 0.43) and layer 3 head 1's key third (0.11 to 0.16); the two layer-3 keys together give 0.99. The mover's query at `<sep>` carries at most 0.02, both layer-2 heads' inputs at most 0.05, and the MLPs at the query at most 0.13 (MLP1 in F007), apart from MLP3 at the query, which sits below the mover and inherits its effect (0.96 to 0.99, with the edge from layer 3 head 0 at 0.88 to 0.93). So the decision is made on the address side: the determiner sentence's position 1 (or 4) writes a key that the pointer matches, the adjective sentence's does not, and the pointer then falls to the next determiner. In the reverse direction no single input carries (at most 0.17): with the softmax saturated on the original's target, the determiner has to be written into the keys and values of both layer-3 heads at both start positions before the mover moves (0.85 to 0.98); "everything" (Q, K, V of both heads) gives 0.99 to 1.00, so the layer-3 attention inputs account for the whole effect.

**How the key is built.** In the subject constructions no single edge into that key carries the fact in LogitDif (every sender at most 0.04): the score change is spread over the MLPs at position 1 (MLP2 33 to 37%, MLP0 24 to 28%, MLP1 11 to 22%) with layer 1 head 1 at 5 to 11%, all at position 1, nothing from the embedding directly and nothing from positions other than 1, since senders only feed the same position. The recursion therefore does not enter the key's senders there (the depth-1 receivers the files list are reached through the MLP3 -> layer 3 head 0 edge and are all 0.00). In F010obj the key at position 4 gets 44% of its change from MLP0 at position 4, and that single edge carries 0.80 in LogitDif; MLP0's own input at position 4 node-patches at 0.996, the one depth-1 receiver reached from the key (its senders are the embedding and the layer-0 heads at position 4; that is where the recursion ends).

**F010obj's second route.** The key of layer 3 head 0 at the target position 8 carries 0.42 on its own (both layer-3 keys at 8: 0.56): in the adjective sentence position 8's key says "attend to me" more than in the determiner sentence (score 12.1 against 15.9 under the patch). Its change is shared by MLP2 at 8 (38%), layer 2 head 1 at 8 (25%), MLP0 (24%) and MLP1 (14%); layer 2 head 1 is an attention head, the only kind of component that can bring the category of position 4 to position 8, so this is the cross-position write that the grid's (B) cell reflects. No single edge into that key reaches 0.02 in LogitDif, so the rule's recursion did not enter layer 2 head 1 at position 8; its inputs were made receivers afterwards (next section).

**F006.** The verb-target construction is the one where the layer-3 attention inputs do not account for the effect (Q, K, V of both heads jointly 0.49 in `det_to_adj`, the best single input being the mover's value at position 1, 0.41). The missing route is MLP1 at `<sep>` (0.59), fed by layer 1 head 0 at `<sep>` (edge 0.19, the only edge into it above 0.02): `<sep>` reads position 1 in layer 1 and its MLP turns that into the choice between the determiner and the verb, which is the (A) chain on the query side and why the grid has `<sep>` carrying from layer 1 on (0.847, 0.869). In `adj_to_det` nothing single carries, and even all layer-3 inputs give 0.72.

## Path patching continued into layer 2 head 1 at position 8 (F010obj)

Added after the pre-registered rule had run, at the user's request (`run_recursion.py`; `results/F010obj_recursion_L2H1at8.md`). The receivers are the inputs of layer 2 head 1 read for its own query at position 8: Q at 8, K and V at positions 0 to 8; the LogitDif is still that of the scored query, position 12. Each is node-patched and edge-patched from the components below it at the same position; three joint patches replace K and V at the swapped position together, K and V at every position, and the head's whole input. Offset 0, 31/32 pairs.

| direction | K of L2H1@4 (query 8) | V of L2H1@4 | Q of L2H1@8 | K, V at any other position | K+V at 4 | K+V at every position | Q, K, V (the whole input) |
|---|---|---|---|---|---|---|---|
| det_to_adj | 0.160 ± 0.089 | 0.002 | 0.000 | at most 0.001 | 0.159 | 0.066 ± 0.044 | 0.066 ± 0.044 |
| adj_to_det | 0.001 | 0.000 | 0.000 | 0.000 | 0.001 | 0.001 | 0.001 |

Edges into the key at position 4 (`det_to_adj`): the attention score of layer 2 head 1 at 8 on key 4 is +20.89 in the determiner sentence and +9.46 under the adjective sentence's key, so the head attends from position 8 to the object's start when that start is a determiner and much less when it is an adjective. The change is shared by MLP0 at 4 (60%, LogitDif 0.055), MLP1 at 4 (22%) and layer 1 head 1 at 4 (16%); no edge reaches 0.2, so the recursion stops there (every other key's score moves by less than 1.5 and carries nothing).

![F010obj score shares into K of L2H1 at query 8](results/F010obj_L2H1at8_kscore_det_to_adj_offset0_L2H1.png)

![F010obj edges into K of L2H1 at query 8](results/F010obj_L2H1at8_edges_det_to_adj_offset0_L2H1_k.png)

**Reading.** Layer 2 head 1 at position 8 does read the category of position 4, through the key that MLP0 writes there, which is the same key-writing MLP that the determiner mover reads (44% of the mover's key change at position 4). But its whole input, patched, moves the scored prediction by 0.07 (0.16 for the key at 4 alone; the two differ because the counterfactual's keys and values at the other positions pull the other way), against 0.42 for the mover's key at position 8 and 0.555 for the whole residual stream at position 8 after layer 2. So the head carries a part of the position-8 route and not most of it. What remains at position 8 after layer 2 is MLP2 at 8 (38% of the mover's key change there), which reads the outputs of both layer-2 heads at 8 and was not a receiver, and layer 2 head 0 at 8 (3% directly, but a possible input to MLP2). MLP2 at 8 and the inputs of layer 2 head 0 at 8 are the next receivers if this route is to be traced further; they were not run, as the rule does not reach them.

## Files

| File | What it holds |
|---|---|
| `config.py` | The question and the two readings, pairs per frame (32), offsets (0, 50, 99), the main offset, the directions, the five constructions, `CARRIES` 0.5, `PARTIAL` 0.2, `MIN_KEPT` 16, the heat-map title, paths. Data only. |
| `residualgrid.py` | The grid of one frame, direction and offset (`grid_run`), the flip rate, the heat map (`draw`), carrying and partial cells (`cells_above`), the verdict, offset differences, the Markdown report and the stored LogitDif. |
| `attention.py` | The attention table: weights at `<sep>` of the layer-2 and layer-3 heads on the two positions, heaviest keys. |
| `pathpatching.py` | The path patching: initial receivers, joint sets, `explore` (node patches, edge patches, the score decomposition, the recursion), the Markdown report and the edge and score heat maps. |
| `run_path_patching.py` | Writes `*_paths.md` and the edge / score heat maps of one construction at offset 0. |
| `run_seed_grids.py` | The headline grids (F007, F010obj) on seeds 43-46 at offset 0, from the Hub checkpoints; writes `seeds_grid.md` and one heat map per seed, construction and direction. |
| `run_recursion.py` | Continues the path patching into one head at one position (`--into L2H1@8`): its Q, K, V inputs as receivers, node and edge patches, score decomposition, joint patches; writes `*_recursion_*.md` and the edge / score heat maps. |
| `results/visualization/` | A static HTML page over the results (`index.html`); serve the `results/` folder with `python -m http.server` and open `/visualization/`. |
| `run_residual_grid.py` | Writes the six heat maps, `*_grid.md`, `*_pairs.md`, `*_logit_dif.npz` of one frame. |
| `run_attention.py` | Writes `*_attention.md` of one frame. |
| `results/` | The outputs of the runners for F007, F007adv, F006, F008, F061 and F010obj: per construction six heat maps as PNG and PDF, `*_grid.md` (kept pairs, verdict, carrying and partial cells, offset differences, every cell with mean ± std and flip rate for every direction and offset), `*_attention.md`, `*_pairs.md` (the 32 sentence pairs), `*_logit_dif.npz` (LogitDif of every pair, site, position and prediction position of every run, and the kept masks; the logits themselves are not stored, so flip rates are not recomputable from it), `*_paths.md` with the 12 edge heat maps and 4 score heat maps per direction, `seeds_grid.md` with the seed heat maps, and `F010obj_recursion_L2H1at8.md` with its heat maps. |

The code of the minimal pairs is `src/residualpatching/counterfactuals.py` (`minimal_pair`, `minimal_pairs_for_frame`, `word_source`, `dp_first_word`, `DIRECTIONS`, `NOUN_PATHS`); the patching is `src/residualpatching/patch.py` (`patch_grid` with `offset` and `same_layout`, `pair_fields(same_layout=False)`) and `src/residualpatching/pathpatch.py` (receivers, senders, `run_with_receiver_inputs`, `node_patches`, `edge_patches`); the rest is this folder. The docstring examples of this folder run with

```bash
uv run pytest experiments/exp4
```
