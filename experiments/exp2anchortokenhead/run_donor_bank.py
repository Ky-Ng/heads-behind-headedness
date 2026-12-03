"""The donor bank of the two replacement experiments on the Anchor Token Head (Sec 5). CPU, about 30 seconds.

    uv run python experiments/exp2anchortokenhead/run_donor_bank.py

runs the donor sentences of all 110 frames (sentences 64 to 95 of each frame, ``bare`` skeleton) through the
paper's checkpoint and writes the output of layer 1 head 0 at every head-initial word position to

    artifacts/donor_bank.npz    38,464 rows of 128 numbers, with the frame and the anchor class of each row (20 MB)

``run_mean_replacement.py`` and ``run_class_mean_replacement.py`` take their means from this file.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.exp2anchortokenhead.bank import build_bank
from experiments.exp2anchortokenhead.config import ARTIFACTS, BANK_FILE, N_DONORS
from residualpatching.model import load_bridge


def main(argv: Sequence[str] | None = None) -> None:
    """Build the donor bank and write it.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main([])  # doctest: +SKIP
    38464 rows from 3520 of 3520 donor sentences of 110 frames
    <repository>/experiments/exp2anchortokenhead/artifacts/donor_bank.npz
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None, metavar="DIR",
                        help="folder of the checkpoint (default: the paper's, see residualpatching.model.checkpoint_dir)")
    parser.add_argument("--out", type=Path, default=ARTIFACTS, metavar="DIR", help="folder the bank is written to (default: artifacts/)")
    args = parser.parse_args(argv)
    bank = build_bank(load_bridge(args.checkpoint))
    print(f"{len(bank)} rows from {sum(bank.n_donors)} of {N_DONORS * len(bank.frame_ids)} donor sentences of {len(bank.frame_ids)} frames")
    print(bank.save(args.out / BANK_FILE))


if __name__ == "__main__":
    main()
