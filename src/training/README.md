# training: the models of Sec 3.2

This package trains and evaluates the toy models of the paper. It implements Sec 3.2, "Model
Hyperparameters and Training Details" and "Training Results": a small GPT-2 with untied embeddings is
trained on an online stream of `<bos> head-initial <sep> head-final` sequences drawn from a training
mixture of constructions, and is evaluated by exact match on frozen sentences of held-out constructions.
The grammar, the mixtures, the stream and the evaluation sets come from the `grammar` package; this
package adds the model, the objective, the optimiser, the training loop, the evaluation and the tables
of the sweep. The model the experiments analyse is one run of it: the paper's mixture
{(0,0), (0,2), (1,2), (2,1), (2,2)}, 4 layers and 2 heads, seed 42, the checkpoint after the last of
75,000 steps.

The training loop is rewritten from the research code that trained the paper's models. On a CPU, 20 steps
of the paper's run give byte-identical weights and metrics in both (see "Equality with the research
code"). The 75,000-step runs need a GPU and were not repeated for this release: the experiments use the
paper's checkpoint (see `src/residualpatching/model.py` for where it is looked for), and the final metrics of the 50 runs of the sweep are stored in `results/sweep/`.

## Files

| File | What it holds |
|---|---|
| `config.py` | Data only. Every constant of Sec 3.2 outside the grammar: architecture, AdamW, schedule, batch size, steps, evaluation and checkpoint cadence, seeds. |
| `batches.py` | The data. The batch of step `t` is 256 examples of the training stream drawn from `random.Random(f"0:{t}")`, encoded and padded to 90 tokens, each with its position offset. |
| `objective.py` | The loss. Shifted position ids, the padding mask, per-token cross-entropy, and its mean over the head-initial and head-final words (`<sep>` and padding excluded). |
| `model.py` | The architecture (`Architecture`, `ARCHITECTURES`), the Hugging Face configuration, seeded construction of a model, the tokenizer and the checkpoint folder. |
| `optim.py` | AdamW and the learning-rate schedule (warm-up, plateau, linear decay). |
| `evaluation.py` | Teacher-forced exact match on the frozen evaluation sets at the offsets 0, 50, 99; result rows per frame, their pooling over frames and their means; the text of `exact_match.md`; CSV reading and writing. |
| `train.py` | The training loop of one run (`train`, `training_step`), the run folder and `run_config.json`, the resumable state (`save_resume_state`, `load_resume_state`), optional Weights & Biases logging. |
| `sweep.py` | The sweep: a run's last evaluation as rows, scores per run and split, the three tables, the text of `sweep.md` and the rows of `per_run.csv`. |
| `run_train.py` | Command line: train one run (mixture, architecture, seed); `--resume` continues an interrupted one. |
| `run_seeds.py` | Command line: train several seeds one after another, skipping finished runs and resuming interrupted ones. |
| `run_evaluate.py` | Command line: evaluate a checkpoint; writes `results/evaluation/`. |
| `run_results.py` | Command line: the tables of the sweep from the stored metrics (or, with `--runs`, from training runs); writes `results/sweep/sweep.md` and `per_run.csv`. |
| `results/evaluation/exact_match.md` | Exact match of the paper's checkpoint per evaluation set and offset, computed here. |
| `results/evaluation/exact_match_by_frame.csv` | The same per frame (2,778 rows). |
| `results/sweep/final_step_metrics.csv` | Stored data: the last evaluation of the 50 runs of the paper's sweep (see "Stored results of the sweep"). |
| `results/sweep/sweep.md`, `per_run.csv` | The tables made from it by `run_results.py`. |

## Commands

```bash
uv run python src/training/run_train.py                    # train the paper's model (GPU, about 83 minutes)
uv run python src/training/run_train.py --mixture 00_22 --architecture gpt2-4l4h256d --seed 43    # another run of the sweep
uv run python src/training/run_train.py --steps 20 --device cpu --workers 0 --out artifacts/smoke  # CPU check, 7 to 8 minutes
uv run python src/training/run_train.py --seed 47 --resume                                  # continue an interrupted run of seed 47
caffeinate -i uv run python src/training/run_seeds.py --seeds 47-56 --device mps            # ten more seeds, one after another, on Apple silicon
uv run python src/training/run_evaluate.py                 # evaluate the paper's checkpoint (CPU, 5 to 10 minutes)
uv run python src/training/run_results.py                  # the tables of the sweep from the stored metrics (CPU, seconds)
uv run python src/training/run_results.py --runs artifacts/training --out artifacts/training_sweep    # the same tables for runs you trained
uv run pytest tests/training src/training                  # tests and doctests (about 2 minutes; 40 seconds with -m "not slow")
```

On the cluster a full training run is a GPU job, submitted from the repository root. `slurm/run_gpu.sbatch`
takes the script and its arguments and runs them with `uv run --no-sync python`; the log of the job goes to
`slurm/logs/`:

```bash
sbatch slurm/run_gpu.sbatch src/training/run_train.py
sbatch slurm/run_gpu.sbatch src/training/run_train.py --mixture 00_22 --architecture gpt2-4l4h256d --seed 43
```

The 83 minutes are the time of the research run of the paper's model (4,969 seconds on one GPU); no GPU run was
made with this package.

`run_train.py` options: `--mixture` (one of `00_22`, `00_11_22`, `00_02_12_22`, `00_02_12_21_22`,
`00_02_12_20_21_22`; default the paper's), `--architecture` (`gpt2-4l2h256d`, default, or
`gpt2-4l4h256d`), `--seed` (default 42), `--steps` (default 75000), `--out` (default
`artifacts/training`), `--device` (`cuda`, `cpu` or `mps`; default `cuda` when available, else `cpu`),
`--workers` (loader processes, default 4; the batches do not depend on it), `--wandb`, `--resume`. A run writes

```
artifacts/training/<mixture name>/<architecture>-s<seed>/run_config.json
artifacts/training/<mixture name>/<architecture>-s<seed>/metrics.csv
artifacts/training/<mixture name>/<architecture>-s<seed>/checkpoints/step<NNNNNN>/
artifacts/training/<mixture name>/<architecture>-s<seed>/resume.pt         (while the run is unfinished)
```

`artifacts/` is not tracked by git. A full run keeps 15 checkpoints of 13 MB each (every 5,000 steps;
the last is `step075000`) and a `metrics.csv` of 5 MB (30 evaluations). `--steps N` stops the same run
after `N` steps: its batches and learning rates are those of the first `N` steps of the full run, and
step `N` is evaluated and saved. On a CPU with 2 threads one step takes 4 to 5 seconds and one evaluation 5
to 10 minutes, depending on what else runs on the node.

**Resuming.** Every 500 steps (`config.RESUME_EVERY`) and at every checkpoint the run writes `resume.pt`:
the weights, the optimiser state, the schedule, the step and the elapsed time. `--resume` continues from it:
the steps after the saved one are trained, the evaluations after it in `metrics.csv` are replaced, and the
file is removed when the run finishes. The batches need no saving, since the batch of a step is a function
of the step number, and the model has no dropout. On a CPU a run interrupted after step 3 and resumed gives
the weights of the uninterrupted run to 1e-6 (`tests/training/test_train.py`); the research trainer saved the
same state every 500 steps. Without `--resume` a run starts over and removes a stale `resume.pt`.

**Several seeds.** `run_seeds.py --seeds 47-56` trains the seeds one at a time (numbers and ranges), each with
`--resume`, and skips a run whose last checkpoint and last evaluation exist, so the command can be repeated after
an interruption and does what is left. Its other options are those of `run_train.py`. Seeds 42 to 46 are the
paper's sweep, whose runs are on the Hub (`residualpatching.model.HUB_REPO`, every checkpoint of every run).

**Apple silicon.** `--device mps` runs on the GPU of a Mac. On an M2 (8 cores, 16 GB) one step takes about 1.2 s
and one evaluation about 220 s, so a full run takes about 27 hours; memory-bound elementwise work, not the
matmuls, sets the pace. The CPU of the same machine takes 1.8 s per step. The loss on MPS is computed with a
masked sum instead of boolean indexing (`objective.masked_mean`), which on that device synchronises; the two
differ in the last bits of a float32 sum. On a CPU or a CUDA device nothing changes.

Weights & Biases logging is off unless `--wandb` is given, and the package is only imported then
(`uv sync --extra wandb`). It logs, at every evaluation, the mean training loss since the previous one
(total, head-initial words, head-final words), the learning rate, and the exact match of every
evaluation set, to the project `heads-behind-headedness-<mixture name>`.

The experiments read the paper's checkpoint from `artifacts/checkpoints/gpt2-4l2h256d-s42/step075000/`
(`residualpatching.model.checkpoint_dir`). To analyse a model you trained yourself, pass its folder,
e.g. `--checkpoint artifacts/training/00_02_12_21_22/gpt2-4l2h256d-s42/checkpoints/step075000`. Training
on a GPU is not bit-reproducible across hardware and library versions, and seeds of the same recipe
differ widely in how well they generalize (see the tables below), so a retrained seed 42 is not
guaranteed to be the paper's model.

## Data (`batches.py`; Sec 3.2 "Training Mixture")

There is no fixed training set. The batch of optimiser step `t` (counted from 1) is 256 examples of
the training stream of the mixture, `grammar.datasets.sample_training(256, random.Random(f"0:{t}"),
mixture)`: a stream bucket by weight, a frame of that bucket, fresh words, and a position offset
uniform on 0..123. The seed of the stream is the data seed 0 and the step, so every run of a mixture,
whatever its seed, architecture or number of loader processes, sees the same batches in the same order.
A 75,000-step run draws 19.2 million sentences.

A sequence is `<bos> head-initial <sep> head-final`, one token per word, with the 271 token ids of
`grammar.vocab.VOCAB`; batches are right-padded with `<pad>` (id 0) to 90 tokens, the longest sequence
of any frame. The longest training sequence has 66 tokens.

## Objective (`objective.py`)

The model is given all tokens of a sequence but the last and predicts every next token. Position `p`
of a sequence with offset `k` gets the position id `p + k`; padding is masked from attention. The
loss of a batch is the mean cross-entropy over all positions whose target is a head-initial or a
head-final word, pooled over the batch with equal weight per token. The position that predicts `<sep>`
and the positions that predict padding are excluded; `<bos>` is never a target.

## Architecture (`model.py`, `config.py`)

A Hugging Face `GPT2LMHeadModel` with learned absolute position embeddings:

| | Paper's model | Other architecture of the sweep |
|---|---|---|
| Name | `gpt2-4l2h256d` | `gpt2-4l4h256d` |
| Layers, heads | 4, 2 | 4, 4 |
| Hidden size, MLP size | 256, 1024 | 256, 1024 |
| Dropout | 0 | 0 |
| Embedding and unembedding | untied | untied |
| Vocabulary, positions | 271, 189 | 271, 189 |
| Parameters | 3,346,688 | 3,346,688 |

Everything else is the default of `GPT2Config` (activation `gelu_new`, layer-norm epsilon 1e-5,
initialiser range 0.02). `build_model(architecture, seed)` seeds torch with the run seed and constructs
the model; the seed sets the initial weights and nothing else. The two architectures have the same
parameter shapes, so the same seed gives both the same initial weights.

A checkpoint folder holds `config.json`, `generation_config.json`, `model.safetensors`,
`tokenizer.json` and `tokenizer_config.json`, the files of the paper's checkpoint. The tokenizer is a
word-level tokenizer over the vocabulary that adds no `<bos>` or `<sep>`; no code of this repository
uses it (sequences are built with `grammar.vocab`). Its `tokenizer.json` names an unknown-word token
`<unk>` that is not in its vocabulary: the `tokenizers` library fills in that name when none is given,
and the paper's checkpoint has the same entry. A word outside the vocabulary therefore raises an error.

## Optimisation (`optim.py`, `train.py`, `config.py`)

| | Value | In the paper |
|---|---|---|
| Optimiser | AdamW, one parameter group over all parameters | AdamW |
| Learning rate, betas | 1e-3, (0.9, 0.95) | the same |
| Epsilon, weight decay | 1e-8, 0 | not stated |
| Gradient clipping | global norm 1.0, every step | not stated |
| Batch size, steps | 256, 75,000 | the same |
| Schedule | linear warm-up over steps 0..999, 1e-3 up to step 50,000, linear decay to 0 at step 75,000 | "a 1k step linear warmup followed by a linear decay to zero after 50k steps" |

`optim.learning_rate(step)` is the rate after `step` updates: `1e-3 * (step + 1) / 1000` during the
warm-up, `1e-3` until step 50,000, then `1e-3 * (75000 - step) / 25000`. The first update uses 1e-6
and the last 4e-8. One step is: loss, back-propagation, clipping, AdamW update, scheduler step
(`train.training_step`).

## Evaluation (`evaluation.py`, `run_evaluate.py`)

Every 2,500 steps and after the last step, the model is scored on the frozen evaluation sets of its
mixture (`grammar.datasets.evaluation_sets`): `dev` (sentences of the training frames) and the
`_select` and `_report` halves of every held-out construction and of the three depth-3 splits. Each
sentence is run at the position offsets 0, 50 and 99. A sentence counts as correct at an offset when,
given the head-initial sentence, `<sep>` and the gold head-final prefix, the most likely next token is
the gold token at every head-final position (teacher forcing). The exact match of an evaluation set is
the mean over its sentences and the three offsets. `metrics.csv` holds, per evaluation, one row per
evaluation set, frame and offset: `step, subset, frame_id, offset, n, exact_match, token_accuracy`.

The two halves of a held-out split are the first and the second half of the sentences of each of its frames.
The research repository's result tables gave, next to the last step, the `_report` half at the step where the
`_select` half was highest. This release reports the last step only, as the paper does ("final-checkpoint"):
both halves are still scored and stored at every evaluation, every table here uses the `_report` half, and no
code uses the `_select` half.

`run_evaluate.py` does one such evaluation for a checkpoint. For the paper's checkpoint
(`results/evaluation/exact_match.md`; the `_report` halves):

| Evaluation set | Holds | Sentences | Offset 0 | Offset 50 | Offset 99 | Mean |
|---|---|---|---|---|---|---|
| `dev` | training frames | 2064 | 100.00 | 100.00 | 100.00 | 100.00 |
| `subj1_obj1_report` | (1,1) | 1008 | 99.90 | 100.00 | 100.00 | 99.97 |
| `subj0_obj1_report` | (0,1) | 1002 | 92.42 | 97.50 | 97.31 | 95.74 |
| `subj1_obj0_report` | (1,0) | 1002 | 99.90 | 100.00 | 100.00 | 99.97 |
| `subj2_obj0_report` | (2,0) | 1002 | 96.51 | 96.41 | 93.51 | 95.48 |
| `intransitive_subj1_report` | intransitive (1) | 1002 | 100.00 | 100.00 | 100.00 | 100.00 |
| `rc_rc_rc_matrix_subject_report` | depth 3, subject | 1320 | 0.00 | 0.00 | 0.00 | 0.00 |
| `rc_rc_rc_matrix_object_report` | depth 3, object | 1200 | 0.17 | 0.42 | 0.08 | 0.22 |
| `rc_rc_rc_matrix_both_report` | depth 3, both | 1440 | 0.00 | 0.00 | 0.00 | 0.00 |

## Seeds and the sweep (`sweep.py`, `run_results.py`; Sec 3.2 "Training Results")

The sweep is 50 runs: five training mixtures (`grammar.constructions.SWEEP_MIXTURES`), the two
architectures, and the seeds 42 to 46, all with the recipe above. The tables below are
`results/sweep/sweep.md`: exact match in percent after the last step, `_report` halves, mean over the
three offsets.

Mean over the five seeds, per training mixture and architecture:

| Training mixture | Architecture | Seeds | training frames | (0,0) | (0,1) | (0,2) | (1,0) | (1,1) | (1,2) | (2,0) | (2,1) | (2,2) | intransitive (1) | depth 3, subject | depth 3, object | depth 3, both |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| {(0,0), (2,2)} | gpt2-4l2h256d | 5 | 100.0 | trained | 0.1 | 0.0 | 0.7 | 0.0 | 0.0 | 37.4 | 0.0 | trained | 11.3 | 0.0 | 0.0 | 0.0 |
| {(0,0), (2,2)} | gpt2-4l4h256d | 5 | 100.0 | trained | 1.7 | 0.0 | 0.1 | 0.0 | 0.0 | 25.7 | 0.6 | trained | 13.2 | 0.0 | 0.0 | 0.0 |
| {(0,0), (1,1), (2,2)} | gpt2-4l2h256d | 5 | 100.0 | trained | 22.7 | 0.0 | 86.0 | trained | 0.6 | 27.6 | 5.7 | trained | 98.7 | 0.0 | 0.0 | 0.0 |
| {(0,0), (1,1), (2,2)} | gpt2-4l4h256d | 5 | 100.0 | trained | 12.6 | 0.0 | 76.8 | trained | 0.0 | 15.0 | 0.9 | trained | 100.0 | 0.0 | 0.0 | 0.0 |
| {(0,0), (0,2), (1,2), (2,2)} | gpt2-4l2h256d | 5 | 100.0 | trained | 10.2 | trained | 90.2 | 1.8 | trained | 47.7 | 2.2 | trained | 98.3 | 0.0 | 0.0 | 0.0 |
| {(0,0), (0,2), (1,2), (2,2)} | gpt2-4l4h256d | 5 | 100.0 | trained | 5.2 | trained | 78.3 | 0.2 | trained | 42.4 | 0.2 | trained | 99.4 | 0.0 | 0.0 | 0.0 |
| {(0,0), (0,2), (1,2), (2,1), (2,2)} | gpt2-4l2h256d | 5 | 100.0 | trained | 71.3 | trained | 89.2 | 88.2 | trained | 81.6 | trained | trained | 90.8 | 0.0 | 0.1 | 0.0 |
| {(0,0), (0,2), (1,2), (2,1), (2,2)} | gpt2-4l4h256d | 5 | 100.0 | trained | 85.3 | trained | 96.6 | 100.0 | trained | 86.8 | trained | trained | 97.0 | 0.0 | 0.0 | 0.0 |
| {(0,0), (0,2), (1,2), (2,0), (2,1), (2,2)} | gpt2-4l2h256d | 5 | 100.0 | trained | 83.7 | trained | 100.0 | 95.3 | trained | trained | trained | trained | 99.8 | 0.0 | 0.0 | 0.0 |
| {(0,0), (0,2), (1,2), (2,0), (2,1), (2,2)} | gpt2-4l4h256d | 5 | 100.0 | trained | 76.7 | trained | 99.6 | 100.0 | trained | trained | trained | trained | 96.6 | 0.0 | 0.0 | 0.0 |

Every run of the paper's mixture. Held-out mean and minimum are over (0,1), (1,0), (1,1) and (2,0):

| Architecture | Seed | training frames | (1,1) | (0,1) | (1,0) | (2,0) | intransitive (1) | depth 3, subject | depth 3, object | depth 3, both | Held-out mean | Held-out minimum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt2-4l2h256d | 42 | 100.00 | 99.97 | 95.74 | 99.97 | 95.48 | 100.00 | 0.00 | 0.22 | 0.00 | 97.79 | 95.48 |
| gpt2-4l2h256d | 43 | 100.00 | 99.80 | 53.06 | 86.13 | 67.50 | 92.58 | 0.00 | 0.08 | 0.00 | 76.62 | 53.06 |
| gpt2-4l2h256d | 44 | 100.00 | 99.93 | 85.50 | 99.30 | 99.60 | 100.00 | 0.00 | 0.00 | 0.00 | 96.08 | 85.50 |
| gpt2-4l2h256d | 45 | 100.00 | 41.10 | 29.51 | 63.87 | 93.55 | 61.84 | 0.00 | 0.00 | 0.00 | 57.01 | 29.51 |
| gpt2-4l2h256d | 46 | 100.00 | 100.00 | 92.78 | 96.64 | 51.76 | 99.60 | 0.00 | 0.00 | 0.00 | 85.30 | 51.76 |
| gpt2-4l4h256d | 42 | 100.00 | 100.00 | 60.78 | 99.97 | 99.83 | 100.00 | 0.00 | 0.00 | 0.00 | 90.14 | 60.78 |
| gpt2-4l4h256d | 43 | 100.00 | 100.00 | 86.33 | 97.17 | 72.92 | 99.93 | 0.00 | 0.00 | 0.00 | 89.11 | 72.92 |
| gpt2-4l4h256d | 44 | 100.00 | 100.00 | 100.00 | 94.34 | 86.29 | 100.00 | 0.00 | 0.00 | 0.00 | 95.16 | 86.29 |
| gpt2-4l4h256d | 45 | 100.00 | 100.00 | 100.00 | 100.00 | 81.64 | 98.60 | 0.00 | 0.00 | 0.00 | 95.41 | 81.64 |
| gpt2-4l4h256d | 46 | 100.00 | 100.00 | 79.17 | 91.55 | 93.11 | 86.66 | 0.00 | 0.00 | 0.00 | 90.96 | 79.17 |

Mean over the transitive constructions a mixture holds out, per seed, and the seed where it is highest:

| Training mixture | Architecture | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Best seed |
|---|---|---|---|---|---|---|---|
| {(0,0), (2,2)} | gpt2-4l2h256d | 9.44 | 0.94 | 6.64 | 4.22 | 6.02 | 42 |
| {(0,0), (2,2)} | gpt2-4l4h256d | 6.93 | 7.94 | 2.20 | 1.99 | 1.03 | 43 |
| {(0,0), (1,1), (2,2)} | gpt2-4l2h256d | 18.32 | 29.37 | 22.19 | 22.60 | 26.37 | 43 |
| {(0,0), (1,1), (2,2)} | gpt2-4l4h256d | 20.67 | 24.54 | 7.58 | 15.69 | 19.33 | 43 |
| {(0,0), (0,2), (1,2), (2,2)} | gpt2-4l2h256d | 37.10 | 42.13 | 27.66 | 20.80 | 24.49 | 43 |
| {(0,0), (0,2), (1,2), (2,2)} | gpt2-4l4h256d | 36.44 | 22.00 | 30.56 | 24.02 | 13.23 | 42 |
| {(0,0), (0,2), (1,2), (2,1), (2,2)} | gpt2-4l2h256d | 97.79 | 76.62 | 96.08 | 57.01 | 85.30 | 42 |
| {(0,0), (0,2), (1,2), (2,1), (2,2)} | gpt2-4l4h256d | 90.14 | 89.11 | 95.16 | 95.41 | 90.96 | 45 |
| {(0,0), (0,2), (1,2), (2,0), (2,1), (2,2)} | gpt2-4l2h256d | 97.60 | 99.88 | 98.62 | 73.20 | 95.70 | 43 |
| {(0,0), (0,2), (1,2), (2,0), (2,1), (2,2)} | gpt2-4l4h256d | 95.09 | 75.40 | 98.64 | 99.57 | 91.83 | 45 |

For the paper's mixture and architecture, seed 42 has the highest mean over the four held-out
constructions (97.79, then seed 44 with 96.08) and the highest minimum (95.48).

## Stored results of the sweep

`results/sweep/final_step_metrics.csv` is stored data: retraining the 50 runs takes about 70 GPU hours
(50 times the 83 minutes of the paper's run). It holds, for every run of the paper's sweep, the last
evaluation (step 75,000) pooled over frames: `mixture, architecture, seed, step, subset, offset, n,
exact_match, token_accuracy`, 2,850 rows. The runs were trained with the research code on 2026-11-08 and
2026-11-09. The file was made from the `metrics.csv` of each of those runs by this package's own code: the
research repository keeps one training experiment per training mixture, each with its ten runs; the 50 files
were linked into the layout `<mixture name>/<architecture>-s<seed>/metrics.csv` and read with
`uv run python src/training/run_results.py --runs <that folder> --out src/training/results/sweep`
(`sweep.collect_runs`, `sweep.final_step_rows`). Nothing else was copied from the research repository. The
research repository's own aggregation script gives the same 500 numbers (50 runs, 8 to 12 splits each) to
within 2.3e-16.

After retraining runs with `run_train.py`, `run_results.py --runs artifacts/training --out DIR` writes the
same three files for them into `DIR`; runs that did not reach step 75,000 are left out, and nothing is written
when there is none. `--out` has to be given with `--runs`, so that the stored results of the paper's runs are
replaced only by naming their folder. Without `--runs` the stored file is read where it is and the two tables
go to `--out`.

`results/evaluation/` is not stored data: both files were computed in this repository, on a CPU, by
`run_evaluate.py` from the paper's checkpoint.

## Equality with the research code

The checks below compare this package with the research code that trained the paper's models, run from
its own environment (same torch 2.14.1, transformers 5.20.2) on the same CPU node with 2 threads.
`tests/training/` pins the resulting reference values and reads nothing outside this repository.

| What | Result | Test that pins it |
|---|---|---|
| Initial weights of (4 layers 2 heads, seed 42), (4 layers 4 heads, seed 42), (2 heads, seed 43), (4 heads, seed 46) | all 53 tensors bit-equal | `test_model.py::test_initial_weights_equal_the_research_code` |
| `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json` of a checkpoint; size of `model.safetensors` | byte-identical to the paper's checkpoint; 13,391,944 bytes | `test_model.py::test_checkpoint_files_equal_the_research_checkpoint` |
| The first 20 training batches: token ids, offsets, model inputs, position ids, attention mask, loss targets | equal | `test_batches.py::test_batches_equal_the_research_code` |
| Learning rate after 0, 1, 500, 999, 1000, 1001, 49999, 50000, 50001, 62500, 74999, 75000 steps, as a function and through the scheduler | equal | `test_optim.py` |
| 20 optimiser steps of the paper's run on a CPU: the 20 losses, the weights afterwards | bit-equal | `test_train.py::test_first_losses_equal_the_research_code` (5 steps, tolerance 1e-5 for other hardware) |
| `run_train.py --steps 20 --device cpu` against the research trainer's entry function, 20 steps: `model.safetensors`, the other checkpoint files, `metrics.csv` (one evaluation, 2,778 rows) | byte-identical | (too slow for a test: 7 to 8 minutes each) |
| `run_evaluate.py` on the paper's checkpoint (CPU) against the rows the research run wrote at step 75,000 (GPU) | byte-identical, 2,778 rows, all columns | `test_evaluation.py::test_tracked_rows_equal_the_last_evaluation_of_the_research_run` |
| Sweep tables against the research repository's result tables | equal at the printed precision | `test_sweep.py` |

What this package does not carry over from the research trainer, none of which changes the weights or
the metrics: saving of a resumable state every 500 steps and on a preemption signal (a resumed run
continued from the same weights, optimiser state and step, and regenerated its batches from the step
number); a per-sentence result file per evaluation and an index of the evaluation sentences; logging of
parameter norms, of the loss per stream bucket and of the loss at the `<sep>` position; a marker file
for finished runs. Weights & Biases was always initialised there; here it is optional. The research
code also seeded Python's and numpy's generators with the run seed, which nothing in a run reads.

Not verified: a full 75,000-step run on a GPU with this package. No GPU job was run for this release.
