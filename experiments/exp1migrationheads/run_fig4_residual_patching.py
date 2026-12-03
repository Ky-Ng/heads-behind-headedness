"""Fig 4a-d (Sec 4.1): residual-stream patching of the toy model. CPU, about 20 seconds.

    uv run python experiments/exp1migrationheads/run_fig4_residual_patching.py

patches the residual stream of the paper's model at every layer and position for the 32 pairs of the frames F002
and F006 and writes, under ``results/``,

    fig4a_determiner.{pdf,png}     Fig 4a   F002, the object's determiner
    fig4b_relativizer.{pdf,png}    Fig 4b   F006, the relativizer
    fig4c_verb.{pdf,png}           Fig 4c   F002, the matrix verb
    fig4d_noun.{pdf,png}           Fig 4d   F002, the object noun
    fig4_values.md                 the cells of the four panels at three decimals, and the cells the captions quote
    fig4_logit_dif.npz             LogitDif of every pair, site, position and prediction position of both frames

``--checkpoint DIR`` reads the model from another folder (default: ``residualpatching.model.checkpoint_dir``);
``--out DIR`` writes somewhere else.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.exp1migrationheads.config import FIG4_PANELS, RESULTS
from experiments.exp1migrationheads.fig4 import draw_panel, panel_cells, patch_frame, save_logit_dif, values_markdown
from residualpatching.model import load_bridge


def main(argv: Sequence[str] | None = None) -> None:
    """Patch the frames of Fig 4, draw its four panels and write the numbers behind them.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    <repository>/experiments/exp1migrationheads/results/fig4a_determiner.png
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None, metavar="DIR",
                        help="folder of the model (default: the paper's checkpoint, see residualpatching/model.py)")
    parser.add_argument("--out", type=Path, default=RESULTS, metavar="DIR", help="where to write (default: results/)")
    args = parser.parse_args(argv)
    bridge = load_bridge(args.checkpoint)
    results = {frame_id: patch_frame(bridge, frame_id) for frame_id in dict.fromkeys(panel.frame_id for panel in FIG4_PANELS)}
    panels = [panel_cells(panel, results[panel.frame_id]) for panel in FIG4_PANELS]
    for cells in panels:
        print(draw_panel(cells, args.out / f"{cells.panel.name}.png"))
    values = args.out / "fig4_values.md"
    values.write_text(values_markdown(panels))
    print(values, save_logit_dif(results, args.out / "fig4_logit_dif.npz"), sep="\n")


if __name__ == "__main__":
    main()
