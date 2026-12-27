"""Residual-stream grid of Experiment 4 on the minimal pairs of one frame, both directions, three offsets. CPU, about a minute.

    uv run python experiments/exp4/run_residual_grid.py --frame F007
    uv run python experiments/exp4/run_residual_grid.py --frame F007 --rc-adverb     # files named F007adv_*

writes, under ``results/``,

    F007_det_to_adj_offset0.{png,pdf}     the <sep> heat map, original has the determiner (main figure)
    F007_adj_to_det_offset0.{png,pdf}     the reverse direction
    F007_*_offset50.*, F007_*_offset99.*  the same at the other evaluation offsets
    F007_grid.md                          kept pairs, verdict, carrying and partial cells, offset differences, every cell
    F007_pairs.md                         the 32 sentence pairs
    F007_logit_dif.npz                    LogitDif of every pair, site, position and prediction position of every run

``--checkpoint DIR`` reads the model from another folder (default: ``residualpatching.model.checkpoint_dir``);
``--out DIR`` writes somewhere else; ``--offsets`` and ``--pairs`` change the defaults of ``config``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.exp4.config import DIRECTIONS_RUN, MAIN_OFFSET, N_PAIRS, OFFSETS, RESULTS, construction_name
from experiments.exp4.residualgrid import draw, grid_run, pairs_markdown, report, save_logit_dif
from residualpatching.counterfactuals import NOUN_PATHS, SUBJECT_PATH, minimal_pairs_for_frame
from residualpatching.model import load_bridge


def main(argv: Sequence[str] | None = None) -> None:
    """Run the grids of one frame and write the figures, the report and the numbers.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main(["--frame", "F007"])  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frame", default="F007", help="frame whose matrix subject carries a relative clause (default F007)")
    parser.add_argument("--checkpoint", type=Path, default=None, metavar="DIR")
    parser.add_argument("--out", type=Path, default=RESULTS, metavar="DIR")
    parser.add_argument("--offsets", type=int, nargs="+", default=list(OFFSETS))
    parser.add_argument("--pairs", type=int, default=N_PAIRS)
    parser.add_argument("--rc-adverb", action="store_true", help="the variant with an adverb on the subject's relative-clause verb")
    parser.add_argument("--noun-path", choices=NOUN_PATHS, default=SUBJECT_PATH, help="the DP the pair differs at; S.obj scores the object's first head-final word")
    args = parser.parse_args(argv)
    name = construction_name(args.frame, args.rc_adverb, args.noun_path)
    offsets = [MAIN_OFFSET] + [o for o in args.offsets if o != MAIN_OFFSET] if MAIN_OFFSET in args.offsets else list(args.offsets)
    bridge = load_bridge(args.checkpoint)
    runs = {direction: [grid_run(bridge, args.frame, direction, offset, args.pairs, args.rc_adverb, args.noun_path) for offset in offsets]
            for direction in DIRECTIONS_RUN}
    for direction_runs in runs.values():
        for run in direction_runs:
            print(draw(run, args.out / f"{name}_{run.direction}_offset{run.offset}.png"))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{name}_grid.md").write_text(report(runs))
    (args.out / f"{name}_pairs.md").write_text(pairs_markdown(minimal_pairs_for_frame(args.frame, DIRECTIONS_RUN[0], args.pairs, args.rc_adverb, args.noun_path)) + "\n")
    print(args.out / f"{name}_grid.md", save_logit_dif(runs, args.out / f"{name}_logit_dif.npz"), sep="\n")


if __name__ == "__main__":
    main()
