# Heads Behind Headedness

Code of the paper "Heads Behind Headedness: Characterizing Causal Mechanisms in Translation From Head-Initial to Head-Final Languages". The paper studies how a language model translates a head-initial sentence into a head-final one, a task whose output is a syntactically determined reordering of its input. This repository contains the toy synchronous grammar that maps head-initial English to head-final "Zapanese", the training and evaluation of a GPT-2 with 4 layers and 2 heads on it, the activation-patching experiments that find Migration Heads (Sec 4) and an Anchor Token Head (Sec 5) in that model, and the same residual-stream analysis on Gemma-3-4b-it translating English to Japanese and Korean (Sec 6). The folders follow the sections of the paper. Each has a README with its files, its commands and its results.

Note: this is a cleaned up version of the code used to do the experiments using Claude Code. The actual implementations (including hand-written code) exist in the project's experimental repository which contain other efforts including Distributed Alignment Search (DAS) and Path Patching

## Paper to code

| Paper | Folder | What is there |
|---|---|---|
| Sec 3.1 Grammar (Tables 1, 3, 4) | [`src/grammar/`](src/grammar/README.md) | The synchronous rules (`rules.py`), the lexicon (`lexicon.py`), drawing words (`lexicalise.py`), the two word orders (`linearise.py`), the vocabulary and the sequence `<bos> head-initial <sep> head-final` (`vocab.py`). |
| Sec 3.2 Training: training mixture | [`src/grammar/`](src/grammar/README.md) | The constructions (s, o) and the training mixtures (`constructions.py`), the frames (`frames.py`, `frame_ids.py`), the training stream and the frozen evaluation sets (`datasets.py`, `run_generate.py`). |
| Sec 3.2 Training: model, hyperparameters, results | [`src/training/`](src/training/README.md) | Architecture, objective, optimiser and schedule, training loop (`run_train.py`), exact-match evaluation (`run_evaluate.py`), the tables of the sweep over mixtures and seeds (`run_results.py`). |
| Sec 3.3 Causal interventions | [`src/residualpatching/`](src/residualpatching/README.md) | Loading the trained model (`model.py`), original / counterfactual pairs (`counterfactuals.py`), activation patching of the residual stream (`patch.py`) and of single heads (`heads.py`), LogitDif (`metrics.py`), the heat map of Figs 4, 9, 10, 11 (`heatmap.py`), patching of a Hugging Face decoder through hooks (`hf_patch.py`). |
| Sec 4 Exp. 1: Discovering Migration Heads | [`experiments/exp1migrationheads/`](experiments/exp1migrationheads/README.md) | Sec 4.1: Fig 4 and the depth budget. Sec 4.2: Table 2 and Fig 6. |
| Sec 5 Exp. 2: Anchor Token Heads | [`experiments/exp2anchortokenhead/`](experiments/exp2anchortokenhead/README.md), [`src/attentionvis/`](src/attentionvis/README.md) | Fig 7, the anchor tokens (`anchors.py`), the attention to them over all frames, the three interventions on the head's output. The drawing of Fig 7 is `src/attentionvis/`; reading and overwriting a head's output is `src/residualpatching/headoutput.py`. |
| Sec 6 Exp. 3: Migration Heads in Large Language Models | [`experiments/exp3migrationheadsgemma/`](experiments/exp3migrationheadsgemma/README.md) | Residual-stream patching of Gemma-3-4b-it (Fig 9), the translations and their judging (Table 5). |
| App. A Additional toy grammar details | [`src/grammar/`](src/grammar/README.md) | Where a relative clause and its relativizer go in each word order is `rules.TABLE_4`, executed by `linearise.py`; the README prints Tables 1, 3 and 4. |
| App. B Supplemental Gemma-3-4b-it results | [`experiments/exp3migrationheadsgemma/`](experiments/exp3migrationheadsgemma/README.md) | B.1: the prompt (`config.USER_PROMPT`, `prompting.encode`). B.2: Table 5. B.3: Figs 10 and 11. |

Three follow-up experiments are **not in the paper**. Experiments 4 and 5 use the same toy model; experiment 6 trains new ones:

| Follow-up | Folder | What is there |
|---|---|---|
| Exp. 4: Det / Adj minimal pairs (not in the paper) | [`experiments/exp4/`](experiments/exp4/README.md) | Where the model decides which head-initial word its translation starts with, tested by swapping a determiner for an adjective: residual-stream grids, attention and path patching. |
| Exp. 5: which clause does a verb close? (not in the paper) | [`experiments/exp5/`](experiments/exp5/README.md) | Where the model decides which clause a verb closes, tested on seeds 42 to 46 by swapping an adjective for a transitive verb earlier in the sentence: residual-stream grids, attention, path patching, and a trace of what writes the verb's key. Short version with pictures: [`SUMMARY.md`](experiments/exp5/SUMMARY.md). |
| Exp. 6: seeds and separate vocabularies (not in the paper) | [`experiments/exp6/`](experiments/exp6/README.md) | Whether the mechanisms recur across 15 seeds when source and target share no word tokens. Training code and Slurm submission are ready; no results yet. |

An experiment folder holds a `config.py` with every constant of the experiment, one `run_<what>.py` per paper item, a `results/` folder with what the runners wrote, and a README. Logic shared by experiments is in `src/`.

## Setup

```bash
uv sync                                     # the environment, into .venv
uv sync --extra wandb --extra japanese      # the same with the two optional extras
```

- **Python.** 3.11 or later (`pyproject.toml`); `.python-version` selects 3.11. `torch` 2.14.1, `transformers` 5.20.2, `tokenizers` 0.23.3 and `transformer-lens` 4.3.0 are pinned to the versions the paper's numbers were produced with. `uv.lock` holds `matplotlib` 3.11.2, the version the figures were drawn with; another version may place text differently.
- **Extras.** `wandb`: logging of training runs to Weights & Biases (`run_train.py --wandb`). `japanese`: MeCab through `fugashi` and `unidic-lite`, used only by `run_glosses.py`.
- **The trained model.** The model the experiments analyse is seed 42 after 75,000 steps. `checkpoint_dir` in `src/residualpatching/model.py` looks for it in this order: (1) the folder given as `--checkpoint DIR`, an option of every command that loads the toy model; (2) `artifacts/checkpoints/gpt2-4l2h256d-s42/step075000/` under the repository root, when it holds a `config.json` (`artifacts/` is not tracked by git); (3) the folder `gpt2-4l2h256d-s42/checkpoints/step075000` of the Hugging Face Hub repository `kylelovesllms/translation-syntax-rc_ladder_who_00_22_21_12_02-75000` (`model.HUB_REPO`, `model.HUB_SUBFOLDER`), downloaded into the Hugging Face cache. A model trained with `run_train.py` is used through (1).
- **`HF_HUB_OFFLINE=1`.** With the checkpoint in the local folder no command on the toy model fetches anything; setting the variable makes sure of it.
- **Gemma.** The two GPU steps of Sec 6 load `google/gemma-3-4b-it` at the revision pinned in `config.MODEL_REVISION` of the experiment. It is a gated model: accept its licence on the Hugging Face Hub and log in once with the cache folder the job will use (`experiments/exp3migrationheadsgemma/README.md`, "Requirements"). They need one GPU with about 20 GB of memory. Apart from these two steps and from retraining the toy model, everything runs on a CPU.

## Reproducing the paper

All commands are run from the repository root. In the column "Output", a folder is followed by the files written into it. In the column "Needs", a CPU time is the wall-clock time of one run on two threads (`OMP_NUM_THREADS=2`) of a shared node, the start of Python and the loading of the model included; the READMEs of the folders give these times rounded up or as ranges. Figures 1, 2, 3, 5 and 8 are schematics drawn by hand; no code produces them.

| Paper item | Command | Output | Needs |
|---|---|---|---|
| Table 1, Table 4: the grammar | none: data | `src/grammar/rules.py` (`TABLE_1`, `TABLE_4`) | |
| Table 3: the lexicon | none: data | `src/grammar/lexicon.py` | |
| Sec 3.2: constructions, frames, the evaluation sets and a sample of the training stream | `uv run python src/grammar/run_generate.py` | `artifacts/dataset/00_02_12_21_22/`: `frames.csv`, `filled/*.csv` (not tracked) | CPU, 2 s |
| Sec 3.2: the model (hyperparameters, 75k steps) | `uv run python src/training/run_train.py` | `artifacts/training/00_02_12_21_22/gpt2-4l2h256d-s42/`: `checkpoints/step075000/`, `metrics.csv`, `run_config.json` (not tracked) | GPU, about 83 min |
| Sec 3.2: "near-ceiling generalization" to (0,1), (1,0), (1,1), (2,0), evaluated at the offsets 0, 50, 99; "Structure Generalization" to deeper nesting | `uv run python src/training/run_evaluate.py` | `src/training/results/evaluation/`: `exact_match.md`, `exact_match_by_frame.csv` | CPU, 6 to 7 min |
| Sec 3.2 "Training Results": the sweep over training mixtures, 5 seeds each, and the best seed | `uv run python src/training/run_results.py` | `src/training/results/sweep/`: `sweep.md`, `per_run.csv`, both made from the stored `final_step_metrics.csv` | CPU, 8 s |
| Fig 4a, 4b, 4c, 4d | `uv run python experiments/exp1migrationheads/run_fig4_residual_patching.py` | `experiments/exp1migrationheads/results/`: `fig4a_determiner.{pdf,png}`, `fig4b_relativizer.{pdf,png}`, `fig4c_verb.{pdf,png}`, `fig4d_noun.{pdf,png}`, `fig4_values.md`, `fig4_logit_dif.npz` | CPU, 15 s |
| Sec 4.1 text: the depth budget of every part of speech (adjectives and adverbs included), LogitDif = 0 too early and after the depth budget, no backup positions | `uv run python experiments/exp1migrationheads/run_depth_budget.py` | `experiments/exp1migrationheads/results/`: `depth_budget.md`, `depth_budget_positions.csv` | CPU, 3 min |
| Table 2 and the numbers of Sec 4.2 | `uv run python experiments/exp1migrationheads/run_table2_head_patching.py` | `experiments/exp1migrationheads/results/`: `table2_head_patching.tex`, `table2_head_patching.md`, `table2_positions.csv` | CPU, 3 min |
| Fig 6 | `uv run python experiments/exp1migrationheads/run_fig6_head_patching.py` | `experiments/exp1migrationheads/results/`: `fig6_head_patching.{pdf,png}`, `fig6_values.csv` | CPU, 15 s |
| Fig 7a, 7b, 7c | `uv run python experiments/exp2anchortokenhead/run_fig7_attention.py` | `experiments/exp2anchortokenhead/results/`: `fig7a_dog_this_cat.{pdf,png}`, `fig7b_cat_snake_fox.{pdf,png}`, `fig7c_dog_birds_cat.{pdf,png}`, `fig7_attention.md` | CPU, 10 s |
| Sec 5 Setup: "Each token attends to its corresponding anchor token", measured over the 110 frames | `uv run python experiments/exp2anchortokenhead/run_anchor_attention.py` | `experiments/exp2anchortokenhead/results/`: `anchor_attention.md`, `anchor_attention.csv` | CPU, 20 s |
| Sec 5: the donor sentences of the two replacement interventions. Has to run before the next two rows | `uv run python experiments/exp2anchortokenhead/run_donor_bank.py` | `experiments/exp2anchortokenhead/artifacts/`: `donor_bank.npz` (not tracked) | CPU, 20 s |
| Sec 5 Results, intervention 1: the mean of all anchor tokens' value vectors | `uv run python experiments/exp2anchortokenhead/run_mean_replacement.py` | `experiments/exp2anchortokenhead/results/`: `mean_replacement.md`, `mean_replacement.csv` | CPU, 2 min |
| Sec 5 Results, intervention 2: the mean of each anchor token, held-out frames | `uv run python experiments/exp2anchortokenhead/run_class_mean_replacement.py` | `experiments/exp2anchortokenhead/results/`: `class_mean_replacement.md`, `class_mean_replacement.csv` | CPU, 2 min |
| Sec 5 Results, intervention 3: swapping the value vectors of two relative clauses ("2 of 110 frames", partial swaps) | `uv run python experiments/exp2anchortokenhead/run_swap.py` | `experiments/exp2anchortokenhead/results/`: `swap.md`, `swap.csv` | CPU, 35 min |
| Fig 8: its example sentence under the swap | same command | `experiments/exp2anchortokenhead/results/`: `fig8_example.md` | |
| Figs 9, 10, 11: the patching results | `uv run python experiments/exp3migrationheadsgemma/run_patching.py --force` (replaces the stored results) | `experiments/exp3migrationheadsgemma/results/patching/`: `{japanese,korean}/patching_{matrix_verb,subject_noun,object_noun}.npz` | GPU, about 20 min |
| Fig 9a, 9b, Fig 10a, 10b, Fig 11a, 11b | `uv run python experiments/exp3migrationheadsgemma/run_figures.py` | `experiments/exp3migrationheadsgemma/results/figures/`: `fig9a_japanese_matrix_verb.{pdf,png}`, `fig9b_korean_matrix_verb.{pdf,png}`, `fig10a_japanese_matrix_subject.{pdf,png}`, `fig10b_korean_matrix_subject.{pdf,png}`, `fig11a_japanese_matrix_object.{pdf,png}`, `fig11b_korean_matrix_object.{pdf,png}` | CPU, seconds |
| Sec 6 "layer 17 ... layer 23", App. B.3 "layer 22 to layer 25" | same command | `experiments/exp3migrationheadsgemma/results/figures/`: `migration_by_layer.md` | |
| Table 5: Gemma's translations | `uv run python experiments/exp3migrationheadsgemma/run_translate.py --force` (replaces the stored translations) | `experiments/exp3migrationheadsgemma/results/table5/`: `translations_{japanese,korean}.csv` | GPU, about 25 min |
| Table 5: the batches given to the LLM judges | `uv run python experiments/exp3migrationheadsgemma/run_judge_batches.py` | `experiments/exp3migrationheadsgemma/results/table5/judge/`: `batch_00.csv` to `batch_11.csv` | CPU, seconds |
| Table 5: the verdicts of the judges | none: stored data, written by LLM judges | `experiments/exp3migrationheadsgemma/results/table5/judge/`: `verdicts_{a,b}_batch_*.csv`, `verdicts_adjudicated.csv` | |
| Table 5 | `uv run python experiments/exp3migrationheadsgemma/run_table5.py` | `experiments/exp3migrationheadsgemma/results/table5/`: `table5.tex`, `table5.md` | CPU, seconds |
| App. B.1: the prompt templates | none: constants | `experiments/exp3migrationheadsgemma/config.py` (`USER_PROMPT`), `experiments/exp3migrationheadsgemma/prompting.py` (`encode`) | |
| Sec 6: "glosses parsed from the morphological analyzer" | `uv run python experiments/exp3migrationheadsgemma/run_glosses.py` (extra `japanese`) | printed, not stored | CPU, seconds |

- Every command of `src/`, Exp. 1 and Exp. 2 takes `--out DIR` (default: as in the table), and those that load the toy model take `--checkpoint DIR`. The CPU commands of Exp. 3 take neither: they work on the stored results and rewrite the tracked figures, batches and tables with the same bytes.
- The 83 minutes of `run_train.py` are the time of the research run of the paper's model on one GPU. `run_train.py --steps 20 --device cpu --workers 0 --out artifacts/smoke` is a CPU check of the same run (7 to 8 minutes: 20 steps and one evaluation). `src/training/run_seeds.py --seeds 47-56` trains more seeds of the recipe one after another, resuming interrupted runs; `experiments/exp1migrationheads/run_seed_robustness.py` repeats the patching of Fig 4 on them and on the Hub's seeds 42 to 46 along training (`experiments/exp1migrationheads/README.md`, "Seed robustness").
- `run_patching.py` and `run_translate.py` skip every output that exists, and the repository ships all of them: without `--force` they do nothing. `--smoke 2` is the trial run to make first; it writes under `experiments/exp3migrationheadsgemma/artifacts/smoke/` and leaves `results/` alone. The GPU times are those the README of the experiment states.
- `run_table5.py` stops when the stored verdicts do not belong to the translations on disk, which is the case after `run_translate.py --force` changed a translation (`experiments/exp3migrationheadsgemma/README.md`, "Judging").

## What is stored and what is recomputed

Everything about the toy model is computed by the code of this repository on a CPU, from the checkpoint; the one exception is the file with the final metrics of the 50 training runs. The Gemma experiment is drawn and tabulated on a CPU from stored outputs of the paper's runs.

Tracked results that the code of this repository computes on a CPU:

| Folder | Content | Written by |
|---|---|---|
| `src/training/results/evaluation/` | Exact match of the paper's checkpoint on the evaluation sets. | `run_evaluate.py`, from the checkpoint |
| `src/training/results/sweep/sweep.md`, `per_run.csv` | The tables of the sweep. | `run_results.py`, from the stored `final_step_metrics.csv` (below) |
| `experiments/exp1migrationheads/results/` | Fig 4, the depth budget, Table 2, Fig 6. | its four runners, from the checkpoint |
| `experiments/exp2anchortokenhead/results/` | Fig 7, the attention to the anchor tokens, the three interventions, the example of Fig 8. | its runners, from the checkpoint |
| `experiments/exp3migrationheadsgemma/results/figures/` | Figs 9, 10, 11 and the LogitDif per layer. | `run_figures.py`, from the stored patching results (below) |
| `experiments/exp3migrationheadsgemma/results/table5/table5.tex`, `table5.md`, `judge/batch_*.csv` | Table 5 and the judge batches. | `run_table5.py`, `run_judge_batches.py`, from the stored translations and verdicts (below) |

Stored outputs of the paper's runs, which need a GPU or cannot be regenerated by code:

| Folder | Content | To regenerate |
|---|---|---|
| `src/training/results/sweep/final_step_metrics.csv` | The last evaluation (step 75,000) of the 50 training runs of the sweep: five mixtures, two architectures, seeds 42 to 46. | 50 runs of `run_train.py` (about 70 GPU hours), then `run_results.py --runs DIR --out DIR` |
| `experiments/exp3migrationheadsgemma/results/patching/` | The patching results of Gemma-3-4b-it that Figs 9, 10, 11 are drawn from (six `.npz` files). | `run_patching.py --force` (GPU) |
| `experiments/exp3migrationheadsgemma/results/table5/translations_{japanese,korean}.csv` | The 900 translations by Gemma-3-4b-it that the judges read. | `run_translate.py --force` (GPU) |
| `experiments/exp3migrationheadsgemma/results/table5/judge/verdicts_*.csv`, `judge_instructions.md` | The verdicts of the two LLM judges, the adjudicated rows, and the instructions the judges were given. | not by code; the steps are in the README of the experiment, "Judging" |

The trained checkpoint is not in the repository (see "Setup"). `artifacts/` folders (the checkpoint, generated datasets, training runs, the donor bank of Sec 5, trial runs of the Gemma scripts) are not tracked. The READMEs of the folders give the details: what is stored, and how the results of this code compare with those of the research code that produced the paper's numbers.

## Tests

```bash
uv run pytest                        # everything: tests and the docstring examples of src/ and experiments/, about 15 minutes
uv run pytest -m "not slow"          # without the slow tests, about 3 minutes
uv run pytest -m slow                # only the slow tests
uv run pytest -m checkpoint          # only the tests that need the trained checkpoint
uv run pytest -m "not checkpoint"    # only the tests that do not
```

`tests/` mirrors `src/` and `experiments/`. The times are wall-clock times on two threads of a shared CPU node, with the checkpoint on disk (1,277 tests and docstring examples, 31 of them slow). Tests marked `checkpoint` need the trained model, most of them to recompute numbers of the paper, and are skipped when it is not on disk. Tests marked `slow` recompute whole results (among them the evaluation of the checkpoint, the depth budget, Table 2, the two replacement interventions of Sec 5 and the six Gemma figures) and compare them with the tracked files. All tests run on a CPU; the Gemma experiment is tested with a small stand-in for the model.

## Running on a cluster

`slurm/run_gpu.sbatch` is the one GPU launcher: `sbatch slurm/run_gpu.sbatch <script.py> [arguments]`, submitted from the repository root after `uv sync`. It asks for one GPU, 8 CPUs, 40 GB and 4 hours and runs `uv run --no-sync python <script.py> [arguments]`; the log goes to `slurm/logs/`. Its account, partition, module names and scratch paths are those of the authors' cluster and have to be changed elsewhere (`slurm/README.md`).

```bash
# Sec 3.2: retrain the paper's model, or another run of the sweep
sbatch slurm/run_gpu.sbatch src/training/run_train.py
sbatch slurm/run_gpu.sbatch src/training/run_train.py --mixture 00_22 --architecture gpt2-4l4h256d --seed 43
sbatch slurm/run_gpu.sbatch src/training/run_train.py --seed 47 --resume      # continue an interrupted run

# Sec 6, trial run: writes under experiments/exp3migrationheadsgemma/artifacts/smoke/, leaves results/ alone
sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_patching.py --smoke 2
sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_translate.py --smoke 2

# Sec 6, full rerun: replaces the stored patching results and translations
sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_patching.py --force
sbatch slurm/run_gpu.sbatch experiments/exp3migrationheadsgemma/run_translate.py --force
```

## Repository layout

```
src/grammar/                           Sec 3.1, App. A and the data of Sec 3.2: grammar, lexicon, constructions, frames, datasets
src/training/                          Sec 3.2: model, objective, optimiser, training loop, evaluation, the sweep; results/
src/residualpatching/                  Sec 3.3: model loading, counterfactual pairs, activation patching, LogitDif, the heat map
src/attentionvis/                      attention patterns of a head and the drawing of Fig 7
experiments/exp1migrationheads/        Sec 4: Fig 4, the depth budget, Table 2, Fig 6; results/
experiments/exp2anchortokenhead/       Sec 5: Fig 7, the anchor tokens, the three interventions; results/
experiments/exp3migrationheadsgemma/   Sec 6 and App. B: Figs 9, 10, 11, Table 5, the prompts; results/, fonts/
experiments/exp4/                      follow-up, not in the paper: Det / Adj minimal pairs; results/
experiments/exp5/                      follow-up, not in the paper: which clause a verb closes; SUMMARY.md, design/, page/, results/
experiments/exp6/                      follow-up, not in the paper: seeds and separate vocabularies; HANDOFF.md
tests/                                 mirrors src/ and experiments/
slurm/                                 run_gpu.sbatch, the GPU launcher, and logs/
artifacts/                             not tracked: checkpoints/, dataset/, training/
structure-visualizer/                  a browsable map of the code
pyproject.toml, uv.lock                the environment (uv) and the pytest configuration
```

`structure-visualizer/codebase-structure.html` shows the structure of the code in a browser. It is regenerated with `python3 structure-visualizer/generate_structure.py`.
