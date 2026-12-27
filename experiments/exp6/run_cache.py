"""Generate the training batches that every run reads (2.6 GB, CPU only).

    uv run python experiments/exp6/run_cache.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.exp6.batchcache import build
from experiments.exp6.config import DEFAULT_OUT
from training.config import TOTAL_STEPS


def main() -> None:
    """Build the cache if it is not complete."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--workers", type=int, default=None, help="processes (default: all CPUs)")
    args = parser.parse_args()
    print(build(args.out / "batches", args.steps, args.workers))


if __name__ == "__main__":
    main()
