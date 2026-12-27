"""Train several seeds of one recipe one after another, skipping finished runs and resuming interrupted ones.

    uv run python src/training/run_seeds.py --seeds 47-56 --device mps          # ten more seeds of the paper's recipe
    caffeinate -i uv run python src/training/run_seeds.py --seeds 47-56 --device mps   # on a laptop: no sleep while it runs

Each seed is one run of ``train.train`` (the same mixture, architecture and steps as ``run_train.py``), written to
``<out>/<mixture name>/<architecture>-s<seed>/``. A run whose last checkpoint and last evaluation exist is skipped;
a run with a ``resume.pt`` continues from it (``train.load_resume_state``). The command can therefore be run again
after an interruption and does only what is left. The seeds run one at a time: on one device two runs would share it.

``--seeds`` takes numbers and ranges: ``47-56``, ``47 48 50``, ``47-49 52``. The other options are those of
``run_train.py``. The seeds 42 to 46 are the paper's sweep (``config.SEEDS``); the runs of the paper's mixture with
those seeds are on the Hugging Face Hub (``residualpatching.model.HUB_REPO``) and need not be retrained.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from grammar.constructions import PAPER_MIXTURE, SWEEP_MIXTURES, mixture_name
from training.config import TOTAL_STEPS
from training.evaluation import read_rows
from training.model import ARCHITECTURES, PAPER_ARCHITECTURE, Architecture
from training.train import DEFAULT_OUT, RESUME_FILE, run_name, train


def parse_seeds(words: Sequence[str]) -> list[int]:
    """Seeds from command-line words: numbers and inclusive ranges, in order, without repeats.

    Parameters
    ----------
    words : Sequence[str]
        Each a number (``"47"``) or a range (``"47-56"``).

    Returns
    -------
    list[int]

    Raises
    ------
    ValueError
        For a word that is neither, or a range that runs backwards.

    Examples
    --------
    >>> parse_seeds(["47-49", "52", "48"])
    [47, 48, 49, 52]
    >>> parse_seeds(["50-47"])
    Traceback (most recent call last):
    ValueError: empty range 50-47
    """
    seeds: list[int] = []
    for word in words:
        if "-" in word:
            low, high = (int(part) for part in word.split("-", 1))
            if high < low:
                raise ValueError(f"empty range {word}")
            seeds.extend(range(low, high + 1))
        else:
            seeds.append(int(word))
    return list(dict.fromkeys(seeds))


def is_finished(run_dir: Path, steps: int = TOTAL_STEPS) -> bool:
    """Whether a run folder holds the checkpoint and the evaluation of its last step and no resumable state.

    Parameters
    ----------
    run_dir : Path
        ``<out>/<mixture name>/<architecture>-s<seed>``.
    steps : int
        Last step of the run.

    Returns
    -------
    bool

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     is_finished(Path(tmp), 5)
    False
    """
    checkpoint = run_dir / "checkpoints" / f"step{steps:06d}" / "model.safetensors"
    metrics = run_dir / "metrics.csv"
    if not checkpoint.is_file() or not metrics.is_file() or (run_dir / RESUME_FILE).exists():
        return False
    return any(int(row["step"]) == steps for row in read_rows(metrics))


def train_seeds(
    seeds: Sequence[int], mixture: frozenset = PAPER_MIXTURE, architecture: Architecture = PAPER_ARCHITECTURE,
    out_dir: Path = DEFAULT_OUT, steps: int = TOTAL_STEPS, device: str | None = None, workers: int = 4,
) -> list[Path]:
    """Train the seeds in order; skip a finished run, resume an interrupted one.

    Parameters
    ----------
    seeds : Sequence[int]
    mixture : frozenset[Construction]
    architecture : Architecture
    out_dir : Path
    steps : int
    device : str or None
    workers : int
        As in ``train.train``.

    Returns
    -------
    list[Path]
        The run folders, finished or skipped, in the order of ``seeds``.

    Examples
    --------
    >>> train_seeds([])
    []
    """
    folders = []
    for seed in seeds:
        run_dir = out_dir / mixture_name(mixture) / run_name(architecture, seed)
        if is_finished(run_dir, steps):
            print(f"seed {seed}: finished, skipped ({run_dir})", flush=True)
        else:
            started = time.time()
            print(f"seed {seed}: training ({run_dir})", flush=True)
            train(mixture, architecture, seed, out_dir, steps, device, workers, False, resume=True)
            print(f"seed {seed}: done in {time.time() - started:.0f} s", flush=True)
        folders.append(run_dir)
    return folders


def main(argv: list[str] | None = None) -> None:
    """Train the seeds the command line names, one after another, and print their folders.

    Parameters
    ----------
    argv : list[str] or None
        Command-line arguments; ``None`` reads ``sys.argv``.

    Returns
    -------
    None

    Examples
    --------
    >>> main(["--seeds", "47-x"])        # not a seed: argparse exits
    Traceback (most recent call last):
    SystemExit: 2
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", nargs="+", required=True, metavar="SEED", help="seeds: numbers and ranges, e.g. 47-56")
    parser.add_argument("--mixture", default=mixture_name(PAPER_MIXTURE), choices=list(SWEEP_MIXTURES),
                        help="training mixture (default: the paper's, 00_02_12_21_22)")
    parser.add_argument("--architecture", default=PAPER_ARCHITECTURE.name, choices=list(ARCHITECTURES),
                        help="model architecture (default: the paper's, gpt2-4l2h256d)")
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS, help="steps of every run (default: 75000)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder (default: artifacts/training)")
    parser.add_argument("--device", default=None, help="cuda, cpu or mps (default: cuda when available, else cpu)")
    parser.add_argument("--workers", type=int, default=4, help="loader processes generating batches (default: 4)")
    args = parser.parse_args(argv)
    try:
        seeds = parse_seeds(args.seeds)
    except ValueError as error:
        parser.error(str(error))
    for folder in train_seeds(seeds, SWEEP_MIXTURES[args.mixture], ARCHITECTURES[args.architecture], args.out, args.steps,
                              args.device, args.workers):
        print(folder)


if __name__ == "__main__":
    main()
