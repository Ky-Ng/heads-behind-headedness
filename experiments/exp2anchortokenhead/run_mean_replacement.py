"""Intervention 1 of Sec 5 ("necessity"): the Anchor Token Head's output replaced by one mean. CPU, about 2 minutes.

    uv run python experiments/exp2anchortokenhead/run_donor_bank.py          # once, writes artifacts/donor_bank.npz
    uv run python experiments/exp2anchortokenhead/run_mean_replacement.py

In 64 sentences of each of the 110 frames, the output of layer 1 head 0 at every head-initial word position is
replaced by the mean output over all head-initial word positions of the donor bank. Writes

    results/mean_replacement.md     exact match over the trained and the held-out frames, and per construction
    results/mean_replacement.csv    the counts per frame
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.exp2anchortokenhead.bank import DonorBank
from experiments.exp2anchortokenhead.config import ARTIFACTS, BANK_FILE, RESULTS
from experiments.exp2anchortokenhead.replacement import one_mean, replace_in_frames
from experiments.exp2anchortokenhead.tables import (
    ONE_MEAN_TEXT, ONE_MEAN_TITLE, REPLACEMENT_FIELDS, replacement_markdown, replacement_rows, write_csv,
)
from residualpatching.model import load_bridge


def main(argv: Sequence[str] | None = None) -> None:
    """Run the replacement on all 110 frames and write the two result files.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    <repository>/experiments/exp2anchortokenhead/results/mean_replacement.md
    <repository>/experiments/exp2anchortokenhead/results/mean_replacement.csv
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None, metavar="DIR",
                        help="folder of the checkpoint (default: the paper's, see residualpatching.model.checkpoint_dir)")
    parser.add_argument("--bank", type=Path, default=ARTIFACTS / BANK_FILE, metavar="FILE", help="the donor bank (default: artifacts/donor_bank.npz)")
    parser.add_argument("--out", type=Path, default=RESULTS, metavar="DIR", help="folder the results are written to (default: results/)")
    args = parser.parse_args(argv)
    bank = DonorBank.load(args.bank)
    counts = replace_in_frames(load_bridge(args.checkpoint), bank, one_mean)
    args.out.mkdir(parents=True, exist_ok=True)
    page = args.out / "mean_replacement.md"
    page.write_text(replacement_markdown(ONE_MEAN_TITLE, ONE_MEAN_TEXT, counts))
    print(page, write_csv(args.out / "mean_replacement.csv", REPLACEMENT_FIELDS, replacement_rows(counts)), sep="\n")


if __name__ == "__main__":
    main()
