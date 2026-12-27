# Experiment 1: Discovering Migration Heads

This folder reproduces Sec 4 of the paper, "Exp. 1: Discovering Migration Heads", on the trained toy model (GPT-2 architecture, 4 layers, 2 heads, seed 42, step 75,000): the residual-stream patching of Sec 4.1 (Fig 4a-d and the statements about the depth budget and about backup positions) and the single-head patching of Sec 4.2 (Table 2, Fig 6).

What it shows. When the model is about to write a head-final word, patching the counterfactual run's residual stream into the original run changes the prediction at exactly two places: at the word's head-initial source position in the lower layers, and at the head-final prediction position in the upper layers. Between them the word migrates, and each part of speech has its own layer for it: relativizers arrive at layer 2, determiners only at layer 3, content words mostly at layer 2 and completely at layer 3 (Fig 4). Patching single attention heads at the prediction position names the heads: layer 2 head 1 moves relativizers alone, layer 3 head 0 moves most of a determiner, and the two heads of layer 2 together move most of a content word (Table 2, Fig 6).

All commands are run from the repository root.

## Paper item, command, output

| Paper item | Command | Output under `experiments/exp1migrationheads/results/` | CPU time |
|---|---|---|---|
| Fig 4a determiner, 4b relativizer, 4c verb, 4d noun | `uv run python experiments/exp1migrationheads/run_fig4_residual_patching.py` | `fig4a_determiner.{pdf,png}`, `fig4b_relativizer.{pdf,png}`, `fig4c_verb.{pdf,png}`, `fig4d_noun.{pdf,png}`, `fig4_values.md`, `fig4_logit_dif.npz` | 15 s |
| Sec 4.1 text: depth budget of every part of speech (adjectives and adverbs included), LogitDif = 0 too early and after the depth budget, no backup positions | `uv run python experiments/exp1migrationheads/run_depth_budget.py` | `depth_budget.md`, `depth_budget_positions.csv` | 3 min |
| Table 2 and the numbers of Sec 4.2, "Results" | `uv run python experiments/exp1migrationheads/run_table2_head_patching.py` | `table2_head_patching.tex`, `table2_head_patching.md`, `table2_positions.csv` | 3 min |
| Fig 6 | `uv run python experiments/exp1migrationheads/run_fig6_head_patching.py` | `fig6_head_patching.{pdf,png}`, `fig6_values.csv` | 15 s |
| Fig 3, Fig 5 | none: schematics, no code | The sentence pair of Fig 3 is `config.FIG4_EXAMPLES["F002"]` | |
| Not in the paper: Fig 4 on the other seeds and along training | `uv run python experiments/exp1migrationheads/run_seed_robustness.py` | `artifacts/seed_robustness/` (not tracked): `grids/`, `cells/`, `quoted_cells.csv`, `summary.md`, `quoted_by_step.{png,pdf}` | 10 s per checkpoint |

The times are wall-clock times on two CPU threads (`OMP_NUM_THREADS=2`) of a shared node, the start of Python and the loading of the model (about 10 seconds) included. No GPU is used. Every runner takes `--checkpoint DIR` (default: the paper's checkpoint as `src/residualpatching/model.py` finds it) and `--out DIR` (default: `results/`).

## Requirements

- The environment of the repository (`uv sync`).
- The checkpoint of the paper's model. `residualpatching.model.checkpoint_dir` looks for it under `artifacts/checkpoints/gpt2-4l2h256d-s42/step075000/` at the repository root and otherwise downloads it from the Hugging Face Hub (see `src/residualpatching/README.md`, "The model"). With the local copy nothing is fetched; `HF_HUB_OFFLINE=1` makes sure of it.
- `matplotlib` 3.11.2 draws the four panels of Fig 4 pixel for pixel as in the paper (the tests pin this); another version may place text differently.

## Sec 4.1: Migration Heads and depth budget (residual stream)

### Setup

A sequence is `<bos> head-initial <sep> head-final`; `<bos>` is position 0 and position `p` predicts the token at `p + 1`. A prediction position is a position whose next token is a head-final word; its source position is the head-initial position of that word.

For a frame, 32 original / counterfactual pairs with disjoint lexical items are sampled (`residualpatching.counterfactuals.pairs_for_frame`; pair `i` comes from `random.Random(f"patching:{frame_id}:{i}")`). All pairs of a frame have the same slots and the same length. For every pair, every position and every one of five sites (the embedding output and the output of each of the four layers, i.e. the residual stream after a layer's attention and MLP), the counterfactual run's residual stream at that site and position is written into the original run, and the logits at every prediction position are kept (`residualpatching.patch.patch_grid`). LogitDif (Sec 3.3) of a patched run is computed per pair (`residualpatching.metrics.logit_dif`): 0 means the patched run behaves like the original, 1 like the counterfactual. A cell of Fig 4 is the mean over the 32 pairs, with the population standard deviation over the pairs under it when that is at least 0.005.

Fig 4 uses two frames with a determiner on every noun and no adjective or adverb (skeleton `det`):

| Panel | Frame | Construction | Prediction position | Predicts | Source position | Layer quoted in the caption |
|---|---|---|---|---|---|---|
| 4a | F002, `N V N` | (0,0), in the training mixture | 8 | the object's determiner (token 9) | 4 | 3 |
| 4b | F006, `N [_ V] V N` | (1,0), held out | 10 | the relativizer (token 11) | 3 | 2 |
| 4c | F002 | (0,0) | 10 | the matrix verb (token 11) | 3 | 2 |
| 4d | F002 | (0,0) | 9 | the object noun (token 10) | 5 | 2 |

The words under the columns of a panel and in its title are a hand-written example of the frame (`config.FIG4_EXAMPLES`; for F002 the pair of Fig 3, `the dog chases this cat` / `every bird hugs those owls`). The cells are means over the 32 sampled pairs, which have other words.

The statements of Sec 4.1 that go beyond these four panels (adjectives and adverbs, all parts of speech, no backup positions) are backed by the same patching run on twelve frames with every optional slot filled: `run_depth_budget.py` patches 32 pairs of each frame of `config.FRAMES` under the skeleton `full` (determiner and adjective on every noun, adverb on every verb, each noun plural with probability 0.5) and reduces each of the 171 prediction positions to one row (`depth_budget.py`). The twelve frames are the shortest frame of each of the nine transitive constructions and of each of the three intransitive degrees: F002 (0,0), F009 (0,1), F045 (0,2), F006 (1,0), F012 (1,1), F053 (1,2), F037 (2,0), F061 (2,1), F101 (2,2), F001, F003, F029. Seven are in the training mixture; F009, F006, F012, F037 and F003 are held out. The model translates all 64 sentences of every frame correctly; the two residual-stream runners stop if it does not.

### Results

The cells the captions of Fig 4 quote (`results/fig4_values.md`; mean ± standard deviation over the 32 pairs):

| Panel | Paper | Patched at the prediction position, quoted layer | Patched at the source position, same layer |
|---|---|---|---|
| 4a determiner | LogitDif = 1.0 at layer 3 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| 4b relativizer | 0.99 at layer 2 | 0.9941 ± 0.0036 | 0.0000 ± 0.0000 |
| 4c verb | 0.83 ± 0.03 at layer 2 | 0.8251 ± 0.0337 | 0.1676 ± 0.0306 |
| 4d noun | 0.78 ± 0.03 at layer 2 | 0.7809 ± 0.0346 | 0.2251 ± 0.0404 |

The four PNG files are byte-identical to the figure files used in the paper.

The depth budget over the twelve frames (`results/depth_budget.md`). LogitDif when the prediction position is patched, mean over the prediction positions of a part of speech with the smallest and the largest position in brackets:

| Part of speech | Positions | Embedding, layer 0, layer 1 (largest absolute value) | Layer 2 | Layer 3 | Migrates at (positions) |
|---|---|---|---|---|---|
| Relativizer | 21 | 0.001 | 0.999 [0.995, 1.003] | 1.000 | layer 2: 21 |
| Determiner | 28 | 0.048 | -0.002 [-0.015, 0.001] | 1.000 | layer 3: 28 |
| Noun | 28 | 0.008 | 0.806 [0.701, 0.859] | 1.000 | layer 2: 28 |
| Adjective | 28 | 0.003 | 0.805 [0.716, 0.879] | 1.000 | layer 2: 28 |
| Verb | 33 | 0.003 | 0.792 [0.727, 0.909] | 1.000 | layer 2: 33 |
| Adverb | 33 | 0.003 | 0.662 [0.428, 0.866] | 1.000 | layer 2: 30, layer 3: 3 |

- **Depth budget.** Relativizers migrate completely at layer 2, determiners only at layer 3, nouns, adjectives and verbs to about 0.8 at layer 2 and completely by layer 3. Adverbs reach 0.66 at layer 2 on average, with positions between 0.43 and 0.87.
- **Too early.** Patching the prediction position at the embedding or at layers 0 and 1 leaves LogitDif at 0.00 for every part of speech; the largest value of any of the 171 positions is 0.05 (one determiner at layer 0).
- **After the depth budget.** Patching the source position gives 1.00 up to layer 1 (0.98 to 1.02 over the positions) and 0.000 at layer 3 for every position, and 0.000 from layer 2 for relativizers. At layer 2 the source position still holds what has not arrived: 0.19 for nouns and adjectives, 0.22 for verbs, 0.35 for adverbs, 1.00 for determiners.
- **No backup positions.** For none of the 171 prediction positions does a patch at a third position, at any site, make half of the pairs predict the counterfactual's token. The largest absolute mean LogitDif at any position other than the prediction position and the source position is 0.027. A patch aimed at one word also leaves the other head-final words alone: in eleven frames no patched run moves another prediction position off the original's token, and in F101 fewer than 1 in 100,000 do.

The per-position rows equal the summary the research code wrote for this run (same predicted word, source, migration site, release site and stored-copy verdict in all 171 rows).

### Seed robustness (not in the paper)

`run_seed_robustness.py` repeats the patching of Fig 4 on other checkpoints: by default the five seeds of the paper's
sweep from the Hugging Face Hub (`residualpatching.model.hub_checkpoint`; seed 42 at step 75,000 is the paper's model),
each at every checkpoint saved along training (steps 5,000 to 75,000 in steps of 5,000, `config.ROBUSTNESS_STEPS`);
`--runs artifacts/training` adds seeds trained with `src/training/run_seeds.py`. For each checkpoint it keeps the cells
the captions quote, the prediction position and the source position at the quoted layer, and stores the full LogitDif
grids of F002 and F006. A weaker seed mistranslates some sentences; where Fig 4 stops (`fig4.patch_frame`), this
analysis drops the pairs whose original or counterfactual is mistranslated from the statistics
(`residualpatching.metrics.sentence_correct`, as the head patching of Sec 4.2 does) and records the number kept with
every cell. The summary (`summary.md`) gives the cells per seed at the last step, their mean and standard deviation
over seeds at every step, and the kept pairs; `quoted_by_step.png` plots the quoted cell of every seed along training.
On the paper's checkpoint all 32 pairs are kept and the cells are those of `results/fig4_values.md`
(`tests/experiments/exp1migrationheads/test_seed_robustness.py`). Output goes under `artifacts/` and is not tracked;
a checkpoint analysed once is not patched again.

## Sec 4.2: Migration Heads as ensembles (single heads)

### Setup

A head is patched at `blocks.L.attn.hook_z`, its attention-weighted sum of value vectors before the output projection, and only at the prediction position: the counterfactual run's `z` at that position replaces the original run's, the head-initial positions keep the original's activations, and the logits at that position are kept (`residualpatching.heads.patch_heads`). Three head sets are patched per layer: head 0, head 1, and both heads in one forward pass. LogitDif is computed as in Sec 4.1.

Table 2 pools the prediction positions of the twelve frames of `config.FRAMES` under the skeleton `full`, 32 pairs per frame, by the part of speech they predict: 21 relativizer, 28 determiner, 28 noun, 28 adjective, 33 verb and 33 adverb positions. A cell is the mean over those positions of each position's mean LogitDif over its 32 pairs.

Fig 6 shows one frame, F007 (`N [_ V N] V N`, construction (1,0), held out) under the skeleton `det`: per prediction position the mean LogitDif over the 32 pairs for each head set, layer 3 in the upper panel and layer 2 in the lower. The words under the x axis are a hand-written example (`config.FIG6_ORIGINAL`, `config.FIG6_COUNTERFACTUAL`).

The head indices are those of the seed-42 model.

### Results

Table 2 as written by `run_table2_head_patching.py` (`results/table2_head_patching.md`, LaTeX in `results/table2_head_patching.tex`). All 36 cells and the eight bold cells equal the table printed in the paper.

| Part of speech | Layer 2 Head 0 | Layer 2 Head 1 | Layer 2 Both | Layer 3 Head 0 | Layer 3 Head 1 | Layer 3 Both |
|---|---|---|---|---|---|---|
| Relativizer | 0.00 | **1.00** | **1.00** | 0.00 | 0.00 | 0.00 |
| Determiner | 0.00 | 0.00 | 0.00 | **0.89 ± 0.04** | 0.11 ± 0.03 | **1.00** |
| Noun | 0.23 ± 0.02 | 0.40 ± 0.03 | **0.81 ± 0.04** | -0.02 ± 0.02 | 0.19 ± 0.04 | 0.15 ± 0.02 |
| Adjective | 0.24 ± 0.02 | 0.40 ± 0.03 | **0.80 ± 0.04** | -0.02 ± 0.03 | 0.19 ± 0.05 | 0.13 ± 0.05 |
| Verb | 0.23 ± 0.02 | 0.39 ± 0.03 | **0.79 ± 0.05** | -0.04 ± 0.03 | 0.21 ± 0.06 | 0.12 ± 0.04 |
| Adverb | 0.14 ± 0.12 | 0.45 ± 0.10 | **0.66 ± 0.14** | -0.04 ± 0.02 | 0.35 ± 0.15 | 0.25 ± 0.11 |

The sentences of Sec 4.2 that quote it: relativizers are moved by layer 2 head 1 (1.0006 before rounding); determiners mostly by layer 3 head 0 (0.89 ± 0.04) with support from layer 3 head 1 (0.11 ± 0.03); layer 3 head 0 is slightly negative on content words (-0.02 to -0.04).

Fig 6 (`results/fig6_head_patching.png`, values in `results/fig6_values.csv`): at the three determiners layer 3 head 0 gives 0.86 to 0.90 and both layer-3 heads 1.00 to 1.01, and layer 2 stays within 0.01 of zero; at the relativizer layer 2 head 1 gives 1.00, and layer 2 head 0 and the layer-3 heads give 0.00; at the five content words both layer-2 heads give 0.71 to 0.86 and layer 3 head 1 gives 0.15 to 0.28. The 108 plotted numbers equal those of the research run within 1e-6; the picture differs from the figure file used in the paper in 32 of 1.3 million pixels, each by one colour level of 255 (that file was drawn from a run in another environment; the research code, run on this CPU, gives the logits of this code bit for bit).

## Files

| File | What it holds |
|---|---|
| `config.py` | Every constant: pairs per frame, the twelve frames, the skeletons, the examples and panels of Fig 4, rows, columns and bold rule of Table 2, frame, examples and drawing constants of Fig 6, paths. Data only. |
| `fig4.py` | Fig 4: the example sentences and titles, patching a frame after checking that the model translates its pairs (`patch_frame`), the cells of a panel (`panel_cells`), drawing with `src/residualpatching/heatmap.py` (`draw_panel`), the values page and the stored LogitDif. |
| `depth_budget.py` | The depth-budget summary of Sec 4.1: one row per prediction position of a residual-stream grid (`position_rows`), the run over the twelve frames (`patch_frames`), the Markdown summary by part of speech and the CSV of the rows. |
| `table2.py` | Table 2: single-head patching of the twelve frames reduced to per-position rows (`patch_frames`), pooling by part of speech (`pool`), the cell format and bold rule, the LaTeX and Markdown tables, the CSV of the per-position values. |
| `fig6.py` | Fig 6: single-head patching of F007 reduced to per-position rows (`patch_frame`), the drawing (`draw_figure`), the CSV of the plotted values. |
| `run_fig4_residual_patching.py` | Writes Fig 4a-d, `fig4_values.md`, `fig4_logit_dif.npz`. |
| `run_depth_budget.py` | Writes `depth_budget.md`, `depth_budget_positions.csv`. |
| `run_table2_head_patching.py` | Writes `table2_head_patching.tex`, `table2_head_patching.md`, `table2_positions.csv`. |
| `run_fig6_head_patching.py` | Writes Fig 6 and `fig6_values.csv`. |
| `seed_robustness.py` | Fig 4 on other seeds and along training: checkpoints from the Hub or from training runs, patching that drops mistranslated pairs (`patch_frame_tolerant`), the quoted cells (`quoted_cell`), per-checkpoint storage (`analyse_checkpoint`), the summary page and the figure. |
| `run_seed_robustness.py` | Writes `artifacts/seed_robustness/` (not tracked): the grids and cells per checkpoint, `quoted_cells.csv`, `summary.md`, `quoted_by_step.{png,pdf}`. |
| `results/` | The outputs of the four runners, tracked (next section). |

The patching, the sampling of pairs, LogitDif and the heat map are in `src/residualpatching/` (`patch.py`, `heads.py`, `counterfactuals.py`, `metrics.py`, `heatmap.py`); the frames and the lexicon are in `src/grammar/`.

Tests are under `tests/experiments/exp1migrationheads/`:

```bash
uv run pytest experiments/exp1migrationheads tests/experiments/exp1migrationheads -m "not slow"   # about 1 minute
uv run pytest experiments/exp1migrationheads tests/experiments/exp1migrationheads                 # patches the twelve frames twice, about 5 minutes
```

Tests marked `checkpoint` recompute the paper's numbers with the trained model and are skipped when it is not on disk. Naming `experiments/exp1migrationheads` on the command line collects the docstring examples of this folder.

## What is stored

Everything under `results/` was written by the four runners of this folder on a CPU; nothing is copied from the research repository. No file carries a time stamp: on the machine they were written on, a rerun writes the same bytes.

| File | Content | Size |
|---|---|---|
| `fig4a_determiner`, `fig4b_relativizer`, `fig4c_verb`, `fig4d_noun` (`.pdf`, `.png`) | The four panels of Fig 4. | 0.5 MB |
| `fig4_values.md` | The cells the captions quote at four decimals, and every cell of every panel at three. | 5 KB |
| `fig4_logit_dif.npz` | LogitDif of every pair, site, position and prediction position of F002 (`[32, 5, 12, 5]`) and F006 (`[32, 5, 16, 7]`), NaN where the position is after the prediction position. Enough to recompute Fig 4 with another statistic over the pairs. | 61 KB |
| `depth_budget.md` | By part of speech: migration and release layer, LogitDif per layer at the prediction position and at the source position, stored copies. | 4 KB |
| `depth_budget_positions.csv` | The same quantities for each of the 171 prediction positions. | 31 KB |
| `table2_head_patching.tex`, `table2_head_patching.md` | Table 2 in the paper's presentation; the Markdown file adds unrounded values, position counts and label counts. | 4 KB |
| `table2_positions.csv` | Per frame, layer (2, 3) and prediction position: mean and standard deviation over the pairs of LogitDif, and the flip rate, for each head set (342 rows). | 44 KB |
| `fig6_head_patching` (`.pdf`, `.png`), `fig6_values.csv` | Fig 6 and its 108 plotted numbers. | 0.2 MB |

The patched logits themselves are not stored: the residual-stream grids of the twelve frames are about 1 GB and are recomputed in three minutes.