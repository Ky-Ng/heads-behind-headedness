"""Fig 6 (Sec 4.2): the LogitDif of each Migration Head along one head-final sentence. CPU, about 20 seconds.

    uv run python experiments/exp1migrationheads/run_fig6_head_patching.py

patches head 0, head 1 and both heads of every layer of the paper's model at every prediction position of the
frame F007 (32 pairs, skeleton ``det``), plots layers 3 and 2, and writes, under ``results/``,

    fig6_head_patching.{pdf,png}    Fig 6
    fig6_values.csv                 per layer and prediction position: mean and standard deviation of LogitDif of each head set

``--checkpoint DIR`` reads the model from another folder (default: ``residualpatching.model.checkpoint_dir``);
``--out DIR`` writes somewhere else.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.exp1migrationheads.config import RESULTS
from experiments.exp1migrationheads.fig6 import draw_figure, patch_frame, write_values
from residualpatching.model import load_bridge


def main(argv: Sequence[str] | None = None) -> None:
    """Patch the heads on the frame of Fig 6, draw the figure and write its values.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    <repository>/experiments/exp1migrationheads/results/fig6_head_patching.png
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None, metavar="DIR",
                        help="folder of the model (default: the paper's checkpoint, see residualpatching/model.py)")
    parser.add_argument("--out", type=Path, default=RESULTS, metavar="DIR", help="where to write (default: results/)")
    args = parser.parse_args(argv)
    rows = patch_frame(load_bridge(args.checkpoint))
    print(draw_figure(rows, args.out / "fig6_head_patching.png"), write_values(rows, args.out / "fig6_values.csv"), sep="\n")


if __name__ == "__main__":
    main()
