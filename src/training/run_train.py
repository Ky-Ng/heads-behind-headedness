"""Train one model of paper Sec 3.2: a training mixture, an architecture and a seed. GPU: about 83 minutes for the 75,000 steps (the time of the research run).

    uv run python src/training/run_train.py                                   # the paper's model: five-construction mixture, 4 layers 2 heads, seed 42
    uv run python src/training/run_train.py --mixture 00_22 --architecture gpt2-4l4h256d --seed 43     # another run of the sweep
    uv run python src/training/run_train.py --steps 20 --device cpu --workers 0 --out artifacts/smoke      # CPU check: 4 to 5 s per step, 5 to 10 min per evaluation

On the cluster a full run is a GPU job, submitted from the repository root (``slurm/run_gpu.sbatch`` takes the
script and its arguments and runs them with ``uv run --no-sync python``; its log goes to ``slurm/logs/``):

    sbatch slurm/run_gpu.sbatch src/training/run_train.py

The sweep behind "Training Results" is the 50 runs of five mixtures (``--mixture``), two architectures
(``--architecture``) and five seeds (``--seed`` 42 to 46). Output of a run (``artifacts/`` is not tracked by git)::

    artifacts/training/<mixture name>/<architecture>-s<seed>/run_config.json
    artifacts/training/<mixture name>/<architecture>-s<seed>/metrics.csv
    artifacts/training/<mixture name>/<architecture>-s<seed>/checkpoints/step<NNNNNN>/

``--steps N`` stops the same run after N steps (its batches and learning rates are those of the first N steps of
the full run) and evaluates and saves there. ``--resume`` continues an interrupted run from the ``resume.pt`` of
its folder (saved every 500 steps and at every checkpoint) instead of starting over. ``--device`` is ``cuda``
when available, else ``cpu``; ``mps`` (Apple silicon) works and takes about 1.2 s per step. ``--wandb`` logs to
Weights & Biases (``uv sync --extra wandb``); without it the package is not imported. Training on a GPU is not
bit-reproducible across hardware and library versions; the experiments load the paper's checkpoint as described
in README.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from grammar.constructions import PAPER_MIXTURE, SWEEP_MIXTURES, mixture_name
from training.config import PAPER_SEED, TOTAL_STEPS
from training.model import ARCHITECTURES, PAPER_ARCHITECTURE
from training.train import DEFAULT_OUT, train


def main(argv: list[str] | None = None) -> None:
    """Train the run the command line names and print its folder.

    Parameters
    ----------
    argv : list[str] or None
        Command-line arguments; ``None`` reads ``sys.argv``.

    Returns
    -------
    None

    Examples
    --------
    >>> main(["--architecture", "gpt2-2l2h256d"])        # not an architecture of the sweep: argparse exits
    Traceback (most recent call last):
    SystemExit: 2
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mixture", default=mixture_name(PAPER_MIXTURE), choices=list(SWEEP_MIXTURES),
                        help="training mixture (default: the paper's, 00_02_12_21_22)")
    parser.add_argument("--architecture", default=PAPER_ARCHITECTURE.name, choices=list(ARCHITECTURES),
                        help="model architecture (default: the paper's, gpt2-4l2h256d)")
    parser.add_argument("--seed", type=int, default=PAPER_SEED, help="run seed: the initial weights (default: 42)")
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS, help="stop after this many steps (default: 75000)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder (default: artifacts/training)")
    parser.add_argument("--device", default=None, help="cuda, cpu or mps (default: cuda when available, else cpu)")
    parser.add_argument("--workers", type=int, default=4, help="loader processes generating batches (default: 4)")
    parser.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    parser.add_argument("--resume", action="store_true", help="continue from the resume.pt of the run folder when there is one")
    args = parser.parse_args(argv)
    print(train(SWEEP_MIXTURES[args.mixture], ARCHITECTURES[args.architecture], args.seed, args.out, args.steps,
                args.device, args.workers, args.wandb, args.resume))


if __name__ == "__main__":
    main()
