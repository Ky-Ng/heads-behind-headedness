"""Path patching of Experiment 4 for one frame: node patches, edge tables, recursion. CPU, several minutes per direction.

    uv run python experiments/exp4/run_path_patching.py --frame F007 [--rc-adverb] [--offsets 0]

writes ``results/F007_paths.md`` (node and edge tables per direction and offset) and
``results/F007_edges_<direction>_offset<o>_L<l>H<h>_<kind>.{png,pdf}`` (senders by receiver position). Default
offsets: the main offset only; pass ``--offsets 0 50 99`` for all.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.exp4.config import DIRECTIONS_RUN, MAIN_OFFSET, N_PAIRS, RESULTS, construction_name
from experiments.exp4.pathpatching import draw_edges, explore, markdown
from residualpatching.counterfactuals import NOUN_PATHS, SUBJECT_PATH
from residualpatching.model import load_bridge


def main(argv: Sequence[str] | None = None) -> None:
    """Run the path patching of one frame and write its tables and heat maps.

    Examples
    --------
    >>> main(["--frame", "F007"])  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frame", default="F007")
    parser.add_argument("--checkpoint", type=Path, default=None, metavar="DIR")
    parser.add_argument("--out", type=Path, default=RESULTS, metavar="DIR")
    parser.add_argument("--offsets", type=int, nargs="+", default=[MAIN_OFFSET])
    parser.add_argument("--pairs", type=int, default=N_PAIRS)
    parser.add_argument("--rc-adverb", action="store_true")
    parser.add_argument("--noun-path", choices=NOUN_PATHS, default=SUBJECT_PATH, help="the DP the pair differs at; S.obj scores the object's first head-final word")
    args = parser.parse_args(argv)
    name = construction_name(args.frame, args.rc_adverb, args.noun_path)
    bridge = load_bridge(args.checkpoint)
    sections = [f"# {name}: path patching, minimal pairs", ""]
    for direction in DIRECTIONS_RUN:
        for offset in args.offsets:
            ex = explore(bridge, args.frame, direction, offset, args.pairs, args.rc_adverb, noun_path=args.noun_path)
            sections += [markdown(ex), ""]
            for path in draw_edges(ex, args.out, name):
                print(path)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{name}_paths.md"
    path.write_text("\n".join(sections))
    print(path)


if __name__ == "__main__":
    main()
