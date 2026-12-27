"""Train one run. ``run_submit.py`` submits this script as one Slurm job per run.

    uv run python experiments/exp6/run_train.py --vocabulary disjoint --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.exp6.config import DECAY, DEFAULT_OUT, SCHEDULES, VOCABULARY_NAMES
from experiments.exp6.onerun import train
from training.config import TOTAL_STEPS


def main() -> None:
    """Train the run that the command line names."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vocabulary", required=True, choices=VOCABULARY_NAMES)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--schedule", default=DECAY, choices=SCHEDULES)
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache", type=Path, default=None, help="batch cache (default: <out>/batches)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)            # several runs share the CPUs
    print(train(args.vocabulary, args.seed, args.schedule, args.out, args.cache or args.out / "batches", args.device, args.steps))


if __name__ == "__main__":
    main()
