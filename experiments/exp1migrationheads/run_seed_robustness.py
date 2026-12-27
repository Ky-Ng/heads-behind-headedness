"""Seed robustness of Fig 4: patch other seeds and the checkpoints along their training. CPU, about 10 s per checkpoint.

    uv run python experiments/exp1migrationheads/run_seed_robustness.py                          # seeds 42-46 from the Hub, 15 checkpoints each
    uv run python experiments/exp1migrationheads/run_seed_robustness.py --runs artifacts/training  # the same plus the seeds trained here
    uv run python experiments/exp1migrationheads/run_seed_robustness.py --hub-seeds 42 --steps 75000   # the paper's model alone

For every checkpoint it repeats the residual-stream patching of Fig 4 (frames F002 and F006, 32 pairs each), drops the
pairs the model mistranslates, and keeps the cells the captions quote. Under ``--out`` (default
``artifacts/seed_robustness/``, not tracked) it writes

    grids/s<seed>_step<NNNNNN>.npz     LogitDif of every pair, site, position and prediction position of both frames, and which pairs were kept
    cells/s<seed>_step<NNNNNN>.json    the quoted cells of the four panels for that checkpoint
    quoted_cells.csv                   every quoted cell of every checkpoint analysed so far
    summary.md                         the cells per seed at the last step, their mean over seeds along training, the kept pairs
    quoted_by_step.{png,pdf}           the quoted cell of every seed along training, one panel per panel of Fig 4

A checkpoint whose ``cells/`` file exists is not patched again, so the command can be rerun as training runs finish.
``--hub-seeds`` names seeds of the paper's sweep to download from the Hub (default 42 to 46; ``--hub-seeds`` with
nothing after it takes none); ``--runs DIR`` adds every checkpoint of the runs under ``DIR`` (the layout of
``run_train.py``); ``--steps`` restricts the checkpoints (default every 5,000 steps to 75,000).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.exp1migrationheads.config import FIG4_PANELS, ROBUSTNESS_HUB_SEEDS, ROBUSTNESS_OUT, ROBUSTNESS_STEPS
from experiments.exp1migrationheads.seed_robustness import (
    ROW_COLUMNS, analyse_checkpoint, draw_figure, hub_checkpoints, load_cells, local_checkpoints, summary_markdown,
)
from training.evaluation import write_rows

PAPER_VALUES = {"fig4a_determiner": 1.0, "fig4b_relativizer": 0.99, "fig4c_verb": 0.83, "fig4d_noun": 0.78}
"""The values the captions of Fig 4 quote, drawn as a reference line in the figure."""


def main(argv: Sequence[str] | None = None) -> None:
    """Analyse the checkpoints the command line names and write the summary files.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main(["--hub-seeds", "--steps", "75000", "--out", "/tmp/robustness"])  # nothing to analyse  # doctest: +SKIP
    no checkpoint to analyse: give --hub-seeds or --runs
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hub-seeds", type=int, nargs="*", default=list(ROBUSTNESS_HUB_SEEDS), metavar="SEED",
                        help="seeds of the paper's sweep to take from the Hub (default: 42 43 44 45 46)")
    parser.add_argument("--runs", type=Path, default=None, metavar="DIR", help="folder of training runs to add (run_train.py layout)")
    parser.add_argument("--steps", type=int, nargs="+", default=list(ROBUSTNESS_STEPS), metavar="STEP",
                        help="checkpoints to analyse (default: every 5000 steps to 75000)")
    parser.add_argument("--out", type=Path, default=ROBUSTNESS_OUT, metavar="DIR", help="where to write (default: artifacts/seed_robustness)")
    args = parser.parse_args(argv)
    checkpoints = hub_checkpoints(args.hub_seeds, args.steps)
    if args.runs is not None:
        checkpoints += local_checkpoints(args.runs, args.steps)
    if not checkpoints:
        print("no checkpoint to analyse: give --hub-seeds or --runs")
        return
    for checkpoint in checkpoints:
        cells = analyse_checkpoint(checkpoint, args.out, FIG4_PANELS)
        print(checkpoint.name, "  ".join(f"{cell.panel.split('_')[1]}={cell.prediction_mean:z.2f}[{cell.n_kept}]" for cell in cells), flush=True)
    cells = load_cells(args.out)
    write_rows(args.out / "quoted_cells.csv", [cell.as_row() for cell in cells], ROW_COLUMNS)
    (args.out / "summary.md").write_text(summary_markdown(cells))
    print(draw_figure(cells, args.out / "quoted_by_step.png", PAPER_VALUES))
    print(args.out / "summary.md")


if __name__ == "__main__":
    main()
