"""The tables behind paper Sec 3.2 "Training Results": final-step exact match of the 50 runs of the sweep. CPU, a few seconds.

    uv run python src/training/run_results.py                                          # from the stored final-step metrics
    uv run python src/training/run_results.py --runs artifacts/training --out DIR     # from your own training runs

Reads ``src/training/results/sweep/final_step_metrics.csv``: for every run (five training mixtures x two
architectures x seeds 42 to 46) the exact match of every evaluation set at every offset after the last
training step. The stored file holds the runs of the paper, trained with the research code (README.md, "Stored
results of the sweep"). Writes to ``--out`` (default: next to the stored file)

    sweep.md       three tables: mean over seeds per mixture and architecture ("sweeping across variations of
                   training data", "(2,2) to (3,2)"); the runs of the paper's mixture seed by seed ("near-ceiling
                   generalization"); the mean over the held-out constructions per seed and the best seed
                   ("the single seed with the best performing final-checkpoint")
    per_run.csv    one row per run: the exact match of every evaluation split and the held-out mean

With ``--runs DIR`` the metrics are taken from the ``metrics.csv`` of every run under ``DIR`` that reached step
75,000 (``<mixture name>/<architecture>-s<seed>/metrics.csv``, as ``run_train.py`` writes them) instead of the
stored file, and are written to ``--out`` as ``final_step_metrics.csv`` next to the two tables. ``--out`` has to
be given then: the default folder holds the stored results of the paper's runs. Nothing is written when no run
under ``DIR`` is finished.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from training.config import TOTAL_STEPS
from training.evaluation import read_rows, write_rows
from training.sweep import PER_RUN_COLUMNS, SWEEP_COLUMNS, collect_runs, per_run_rows, run_scores, sweep_report

DEFAULT_OUT: Path = Path(__file__).resolve().parent / "results" / "sweep"
"""Folder of the tracked final-step metrics of the paper's sweep and of the tables made from them."""


def main(argv: list[str] | None = None) -> None:
    """Write ``sweep.md`` and ``per_run.csv`` and print the tables.

    Parameters
    ----------
    argv : list[str] or None
        Command-line arguments; ``None`` reads ``sys.argv``.

    Returns
    -------
    None

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:          # the stored metrics, tables written to a scratch folder
    ...     main(["--out", tmp])  # doctest: +ELLIPSIS
    # Sweep of Sec 3.2: exact match after the last training step
    <BLANKLINE>
    50 runs, last step 75000. ...
    Seed with the highest held-out mean for the paper's mixture and architecture (gpt2-4l2h256d): 42.
    <BLANKLINE>
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=None,
                        help="folder of training runs to take the final-step metrics from (default: the stored file)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output folder (default: src/training/results/sweep; has to be given with --runs)")
    args = parser.parse_args(argv)
    if args.runs is not None and args.out is None:
        parser.error("--runs needs --out: the default folder holds the stored results of the paper's runs")
    out = args.out if args.out is not None else DEFAULT_OUT
    rows = collect_runs(args.runs) if args.runs is not None else read_rows(DEFAULT_OUT / "final_step_metrics.csv")
    if not rows:
        raise SystemExit(f"no run under {args.runs} reached step {TOTAL_STEPS}; nothing written")
    text = sweep_report(rows)                                # everything is computed before a file is opened
    per_run = per_run_rows(run_scores(rows))
    if args.runs is not None:
        write_rows(out / "final_step_metrics.csv", rows, SWEEP_COLUMNS)
    write_rows(out / "per_run.csv", per_run, PER_RUN_COLUMNS)
    (out / "sweep.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
