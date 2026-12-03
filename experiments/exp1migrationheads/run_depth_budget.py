"""Sec 4.1, the claims without a figure: depth budget of every part of speech, no backup positions. CPU, about 3 minutes.

    uv run python experiments/exp1migrationheads/run_depth_budget.py

makes the residual-stream patching run of Fig 4 on 32 pairs of each of the twelve frames of ``config.FRAMES`` with
every optional slot filled (skeleton ``full``, so that adjectives and adverbs occur) and writes, under ``results/``,

    depth_budget.md               by part of speech: migration layer, LogitDif per layer at the prediction position
                                  and at the source position, stored copies at other positions
    depth_budget_positions.csv    the same quantities for each of the 171 prediction positions

The grids themselves (about 1 GB of logits) are not stored. ``--checkpoint DIR`` reads the model from another
folder (default: ``residualpatching.model.checkpoint_dir``); ``--out DIR`` writes somewhere else.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.exp1migrationheads.config import RESULTS
from experiments.exp1migrationheads.depth_budget import patch_frames, summary_markdown, write_positions
from residualpatching.model import load_bridge


def main(argv: Sequence[str] | None = None) -> None:
    """Patch the residual stream on the twelve frames and write the depth-budget summary.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    <repository>/experiments/exp1migrationheads/results/depth_budget.md
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None, metavar="DIR",
                        help="folder of the model (default: the paper's checkpoint, see residualpatching/model.py)")
    parser.add_argument("--out", type=Path, default=RESULTS, metavar="DIR", help="where to write (default: results/)")
    args = parser.parse_args(argv)
    rows = patch_frames(load_bridge(args.checkpoint))
    args.out.mkdir(parents=True, exist_ok=True)
    page = args.out / "depth_budget.md"
    page.write_text(summary_markdown(rows))
    print(page, write_positions(rows, args.out / "depth_budget_positions.csv"), sep="\n")


if __name__ == "__main__":
    main()
