"""Write the dataset of paper Sec 3.2 as CSV files: the frame table, the frozen evaluation sets and a sample of the training stream.

    uv run python src/grammar/run_generate.py                   # the paper's training mixture
    uv run python src/grammar/run_generate.py --mixture all     # the five mixtures of the sweep (Sec 3.2 "Training Results")

Output, one folder per training mixture (``artifacts/`` is not tracked by git)::

    artifacts/dataset/<mixture name>/frames.csv                   one row per frame (506)
    artifacts/dataset/<mixture name>/filled/dev.csv               frozen sentences of the training frames
    artifacts/dataset/<mixture name>/filled/<split>_select.csv    frozen sentences of every held-out construction
    artifacts/dataset/<mixture name>/filled/<split>_report.csv        and depth-3 split, in two halves
    artifacts/dataset/<mixture name>/filled/train_sample.csv      25,600 examples of the training stream

The mixture name is ``constructions.mixture_name``: ``00_02_12_21_22`` for the paper's mixture
{(0,0), (0,2), (1,2), (2,1), (2,2)}. The files of ``filled/`` equal, byte for byte, the files the
research code generated for the same mixture; ``frames.csv`` equals the research code's file on
the columns it keeps (README.md, "Equality with the research code"). Generation is deterministic
and needs only the standard library; nothing is downloaded or uploaded.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from grammar.constructions import PAPER_MIXTURE, SWEEP_MIXTURES, mixture_name
from grammar.datasets import write_dataset

DEFAULT_OUT: Path = Path(__file__).resolve().parents[2] / "artifacts" / "dataset"
"""Folder that receives one sub-folder per mixture: ``<repository>/artifacts/dataset``."""


def n_rows(path: Path) -> int:
    """Number of data rows of a CSV file written by ``datasets.write_dataset`` (no cell contains a line break).

    Parameters
    ----------
    path : Path

    Returns
    -------
    int

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     _ = (Path(tmp) / "x.csv").write_text("a,b\\r\\n1,2\\r\\n3,4\\r\\n")
    ...     n_rows(Path(tmp) / "x.csv")
    2
    """
    with path.open(newline="") as handle:
        return sum(1 for _ in handle) - 1


def main(argv: list[str] | None = None) -> None:
    """Write the dataset of one mixture, or of all five, and print the number of rows of every file.

    Parameters
    ----------
    argv : list[str] or None
        Command-line arguments; ``None`` reads ``sys.argv``.

    Returns
    -------
    None

    Examples
    --------
    >>> main(["--mixture", "(1,1)"])        # not the name of a mixture of the sweep: argparse exits
    Traceback (most recent call last):
    SystemExit: 2
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mixture", default=mixture_name(PAPER_MIXTURE), choices=[*SWEEP_MIXTURES, "all"],
                        help="training mixture (default: the paper's), or 'all'")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder (default: artifacts/dataset)")
    args = parser.parse_args(argv)
    for name in SWEEP_MIXTURES if args.mixture == "all" else [args.mixture]:
        paths = write_dataset(args.out / name, SWEEP_MIXTURES[name])
        print(args.out / name)
        for key, path in paths.items():
            print(f"  {n_rows(path):>6} rows  {path.relative_to(args.out / name)}")


if __name__ == "__main__":
    main()
