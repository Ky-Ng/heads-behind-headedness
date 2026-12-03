"""Table 2 (Sec 4.2): LogitDif of patching single attention heads, by part of speech. CPU, about 3 minutes.

    uv run python experiments/exp1migrationheads/run_table2_head_patching.py

patches head 0, head 1 and both heads of every layer of the paper's model at every prediction position, for 32
pairs of each of the twelve frames of ``config.FRAMES`` (skeleton ``full``), and writes, under ``results/``,

    table2_head_patching.tex    Table 2 in the presentation of the paper
    table2_head_patching.md     the same table in Markdown, then unrounded values, position counts and labels
    table2_positions.csv        per frame, layer (2, 3) and prediction position: LogitDif and flip rate of each head set

``--checkpoint DIR`` reads the model from another folder (default: ``residualpatching.model.checkpoint_dir``);
``--out DIR`` writes somewhere else.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.exp1migrationheads.config import RESULTS
from experiments.exp1migrationheads.table2 import latex_table, markdown_table, patch_frames, pool, write_positions
from residualpatching.model import load_bridge


def main(argv: Sequence[str] | None = None) -> None:
    """Patch the heads on the twelve frames, pool by part of speech and write Table 2.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    <repository>/experiments/exp1migrationheads/results/table2_head_patching.tex
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None, metavar="DIR",
                        help="folder of the model (default: the paper's checkpoint, see residualpatching/model.py)")
    parser.add_argument("--out", type=Path, default=RESULTS, metavar="DIR", help="where to write (default: results/)")
    args = parser.parse_args(argv)
    positions = patch_frames(load_bridge(args.checkpoint))
    pooled = pool(positions)
    args.out.mkdir(parents=True, exist_ok=True)
    table, page = args.out / "table2_head_patching.tex", args.out / "table2_head_patching.md"
    table.write_text(latex_table(pooled))
    page.write_text(markdown_table(pooled))
    print(table, page, write_positions(positions, args.out / "table2_positions.csv"), sep="\n")


if __name__ == "__main__":
    main()
