"""Intervention 3 of Sec 5 and the example of Fig 8: the values of two relativizers swapped through the Anchor Token Head. CPU, about 40 minutes.

    uv run python experiments/exp2anchortokenhead/run_swap.py

On nine frames, five modification skeletons and five position offsets, the words after two relativizers
receive, through layer 1 head 0, each relativizer's value in place of the other's; the translation is decoded
greedily with that write in place. Two controls run alongside (the same relativizer's value from another
sentence; a random direction of the same size). Writes

    results/swap.md             complete trades by frame, skeleton and offset; words traded by part of speech; controls
    results/swap.csv            the counts per frame, skeleton, offset and condition (675 rows)
    results/fig8_example.md     the sentence of Fig 8: translation, traded target, output under the swap at each offset
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.exp2anchortokenhead.config import RESULTS, SWAP_CONDITIONS, SWAP_FRAMES
from experiments.exp2anchortokenhead.swap import SwapOutput, swap_frame
from experiments.exp2anchortokenhead.tables import SWAP_FIELDS, SWAP_TEXT, fig8_markdown, swap_markdown, swap_rows, write_csv
from residualpatching.model import load_bridge


def main(argv: Sequence[str] | None = None) -> None:
    """Run the swap on the nine frames and write the three result files.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    F031 bare offset 0: 1 complete trades of 128
    ...
    <repository>/experiments/exp2anchortokenhead/results/swap.md
    <repository>/experiments/exp2anchortokenhead/results/swap.csv
    <repository>/experiments/exp2anchortokenhead/results/fig8_example.md
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None, metavar="DIR",
                        help="folder of the checkpoint (default: the paper's, see residualpatching.model.checkpoint_dir)")
    parser.add_argument("--out", type=Path, default=RESULTS, metavar="DIR", help="folder the results are written to (default: results/)")
    args = parser.parse_args(argv)
    bridge = load_bridge(args.checkpoint)
    outputs: list[SwapOutput] = []
    for frame_id in SWAP_FRAMES:
        for output in swap_frame(bridge, frame_id):
            outputs.append(output)
            if output.condition == SWAP_CONDITIONS[0]:
                print(f"{frame_id} {output.skeleton} offset {output.offset}: {output.score.complete_trades} complete trades "
                      f"of {output.score.n}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    page, example = args.out / "swap.md", args.out / "fig8_example.md"
    rows = swap_rows(outputs)
    page.write_text(swap_markdown(SWAP_TEXT, rows))
    example.write_text(fig8_markdown(outputs))
    print(page, write_csv(args.out / "swap.csv", SWAP_FIELDS, rows), example, sep="\n")


if __name__ == "__main__":
    main()
