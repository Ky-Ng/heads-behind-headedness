"""Attention of the Anchor Token Head to the anchor tokens over the 110 frames (Sec 5, "Setup"). CPU, about 30 seconds.

    uv run python experiments/exp2anchortokenhead/run_anchor_attention.py

Sec 5: "Each token attends to its corresponding anchor token." Fig 7 shows three sentences. This runner reads the
attention pattern of layer 1 head 0 on 32 sentences of each of the 110 frames (the donor sentences of the
replacement experiments, ``bare`` skeleton) and writes

    results/anchor_attention.md     by anchor class: mean attention to the anchor token, and at how many positions it is
                                    the most-attended token; the frames and classes where it is not
    results/anchor_attention.csv    the same per frame and anchor class, with the mean attention to each anchor token
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.exp2anchortokenhead.anchor_attention import measure_frames
from experiments.exp2anchortokenhead.config import RESULTS
from experiments.exp2anchortokenhead.tables import (
    ANCHOR_ATTENTION_FIELDS, ANCHOR_ATTENTION_TEXT, ANCHOR_ATTENTION_TITLE, anchor_attention_markdown, anchor_attention_rows, write_csv,
)
from residualpatching.model import load_bridge


def main(argv: Sequence[str] | None = None) -> None:
    """Measure the attention on all 110 frames and write the two result files.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    <repository>/experiments/exp2anchortokenhead/results/anchor_attention.md
    <repository>/experiments/exp2anchortokenhead/results/anchor_attention.csv
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None, metavar="DIR",
                        help="folder of the checkpoint (default: the paper's, see residualpatching.model.checkpoint_dir)")
    parser.add_argument("--out", type=Path, default=RESULTS, metavar="DIR", help="folder the results are written to (default: results/)")
    args = parser.parse_args(argv)
    measured = measure_frames(load_bridge(args.checkpoint))
    args.out.mkdir(parents=True, exist_ok=True)
    page = args.out / "anchor_attention.md"
    page.write_text(anchor_attention_markdown(ANCHOR_ATTENTION_TITLE, ANCHOR_ATTENTION_TEXT, measured))
    print(page, write_csv(args.out / "anchor_attention.csv", ANCHOR_ATTENTION_FIELDS, anchor_attention_rows(measured)), sep="\n")


if __name__ == "__main__":
    main()
