"""The results page of Experiment 5, from the saved files of every seed. No model, a few seconds.

    uv run python experiments/exp5/run_visualization.py

writes

    results/visualization/index.html

one self-contained file: open it from disk; it loads nothing from the network. The page offers every seed that has a
``results/seed<N>/grids.json`` (``run_closure_grids.py``). It also reads, where they exist, a seed's
``prefix_check.json`` (``run_prefix_check.py``), the per-pair arrays of its grids (the ``.npz`` files, for the parts of
speech of the other words), ``results/limit_split.json`` (``run_limit_split.py``) and the files of the three follow-up
experiments (``paths.json``, ``attention.json``, ``headfinal.json`` and their ``.npz``). Run it again after a seed or one of
these has been run: ``tests/experiments/exp5/test_visualization.py`` fails while the page on disk is out of date.

The state of the page is in the address, so a state can be linked, for example
``index.html#contrast=C3&variant=bare&direction=adj_into_verb&seed=42&offset=0&site=Layer%201&position=8&colour=m2&theme=dark``.
A link with a state opens at the explorer.

``--results DIR`` reads the seeds' folders from another folder and ``--out DIR`` writes ``DIR/index.html``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.exp5.config import RESULTS, VISUALIZATION
from experiments.exp5.visualization import seeds_on_disk, write_page


def main(argv: Sequence[str] | None = None) -> None:
    """Write the page and print its path and the seeds it offers.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     main(["--results", tmp, "--out", tmp])  # doctest: +ELLIPSIS
    /.../index.html
    seeds on the page: none
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS, metavar="DIR", help="folder of the seeds' folders (default results/)")
    parser.add_argument("--out", type=Path, default=VISUALIZATION, metavar="DIR", help="folder of the page (default results/visualization)")
    args = parser.parse_args(argv)
    print(write_page(args.results, args.out))
    print("seeds on the page:", ", ".join(str(seed) for seed in seeds_on_disk(args.results)) or "none")


if __name__ == "__main__":
    main()
