# Experiment 6 on the CARC Slurm cluster: how to train the models

The training code is written and tested. This page takes a fresh copy of the repository to 30 trained models. The design and its reasons are in [README.md](README.md). Everything runs from the repository root on a login node; the training itself happens in jobs.

**For an agent doing this:** do not change the recipe (vocabulary, mixture, seeds, batch size, steps, learning rates, evaluation steps, numerical precision). If a bug needs a fix, keep it small, rerun the tests and report it. The GitHub repository is public: ask the researcher before pushing. Never delete `artifacts/exp6/runs`.

## What runs

| Stage | Jobs |
|---|---|
| `pilot` | batch cache; disjoint vocabulary, seeds 42-46; then each continued from step 50,000 at a constant learning rate |
| `main` | disjoint vocabulary, seeds 47-56; shared vocabulary, seeds 47-56 |

Each run is one job with one GPU, so seeds train at the same time as far as the queue allows. The paper's run took 83 minutes on one GPU; these runs evaluate 38 times instead of 30. The jobs ask for 4 hours.

## Steps

**1. Get the code.** All of it is on the branch `dev/exp6`, which contains `dev/exp5`:

```bash
git clone --branch dev/exp6 https://github.com/Ky-Ng/heads-behind-headedness.git
```

If the branch is not on GitHub, copy the checkout from the laptop instead: `git ls-files | rsync -a --files-from=- ./ <cluster>:<folder>/heads-behind-headedness/`.

The folder needs about 20 GB for the results (batches 2.6, runs about 17), so project storage is a better place than home. `run_submit.py --out <folder>` writes the results elsewhere.

**2. Set up**, on the login node:

```bash
mkdir -p slurm/logs
uv sync
uv run --no-sync pytest tests/experiments/exp6 experiments/exp6          # about a minute
```

Account, partition and modules are set in `slurm/run_gpu.sbatch`; check that they are still valid now that the cluster is back.

**3. Submit the pilot.**

```bash
uv run --no-sync python experiments/exp6/run_submit.py --stage pilot --dry-run
uv run --no-sync python experiments/exp6/run_submit.py --stage pilot
squeue --me
```

Logs are in `slurm/logs/<job name>-<job id>.out`, with one line per evaluation. `dev` is the accuracy on trained constructions; it should be above 0.9 by step 7,500 or so. Large differences between seeds on held-out constructions, and swings between evaluations, are expected: they are what the experiment studies.

**4. Check the pilot.**

```bash
uv run --no-sync python experiments/exp6/run_gate.py --gate
```

It prints the final accuracy of every run and **GO** if every pilot seed has at least 98% on trained constructions and at least one has a held-out mean of at least 90%; otherwise **STOP**. The researcher looks at the table before the main stage is submitted.

**5. Submit the main stage.**

```bash
uv run --no-sync python experiments/exp6/run_submit.py --stage main
```

**6. Copy the results back**, from the laptop:

```bash
rsync -a --exclude batches --exclude resume.pt <cluster>:<folder>/heads-behind-headedness/artifacts/exp6/ artifacts/exp6/
```

## If a job fails or runs out of time

Run the same `run_submit.py` command again. It skips finished and queued runs, and an interrupted run continues from its last evaluation, so at most 2,500 steps are repeated. If a run fails twice, read its log. A non-finite loss should be reported, not fixed by changing the learning rate.

## Files

| File | What it does |
|---|---|
| `config.py` | Seeds, evaluation steps, gate thresholds |
| `vocabulary.py` | The disjoint vocabulary; converts the paper's token ids to it |
| `batchcache.py`, `run_cache.py` | The training batches, generated once and read by every run |
| `onerun.py`, `run_train.py` | One run |
| `run_submit.py` | Submits a stage to Slurm |
| `run_gate.py` | Accuracy table and the pilot gate |

Output, under `artifacts/exp6/` (not tracked by git): `runs/<vocabulary>/<run>/` with `metrics.csv`, `losses.csv`, `run_config.json`, `checkpoints/step<NNNNNN>/`, and `state_step050000.pt` for the runs with decay.
