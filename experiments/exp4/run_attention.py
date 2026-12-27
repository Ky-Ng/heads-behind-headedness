"""Attention sanity table of Experiment 4 for one frame: where the migration heads look at ``<sep>`` on each sentence. CPU, seconds.

    uv run python experiments/exp4/run_attention.py --frame F007 [--rc-adverb]

writes ``results/F007_attention.md`` (``F007adv_attention.md`` with ``--rc-adverb``): per direction and offset, for the
layer-2 and layer-3 heads, the mean attention weight at ``<sep>`` on the original's start position and on the
counterfactual's, and how often each is the heaviest key, on both sentences of the correctly translated pairs.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from experiments.exp4.attention import attention_run, markdown
from experiments.exp4.config import DIRECTIONS_RUN, N_PAIRS, OFFSETS, RESULTS, construction_name
from residualpatching.counterfactuals import NOUN_PATHS, SUBJECT_PATH
from residualpatching.model import load_bridge


def main(argv: Sequence[str] | None = None) -> None:
    """Write the attention table of one frame.

    Examples
    --------
    >>> main(["--frame", "F007"])  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frame", default="F007")
    parser.add_argument("--checkpoint", type=Path, default=None, metavar="DIR")
    parser.add_argument("--out", type=Path, default=RESULTS, metavar="DIR")
    parser.add_argument("--offsets", type=int, nargs="+", default=list(OFFSETS))
    parser.add_argument("--pairs", type=int, default=N_PAIRS)
    parser.add_argument("--rc-adverb", action="store_true")
    parser.add_argument("--noun-path", choices=NOUN_PATHS, default=SUBJECT_PATH, help="the DP the pair differs at; S.obj scores the object's first head-final word")
    args = parser.parse_args(argv)
    name = construction_name(args.frame, args.rc_adverb, args.noun_path)
    bridge = load_bridge(args.checkpoint)
    runs = [attention_run(bridge, args.frame, direction, offset, args.pairs, args.rc_adverb, args.noun_path)
            for direction in DIRECTIONS_RUN for offset in args.offsets]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{name}_attention.md"
    path.write_text(markdown(runs))
    print(path)


if __name__ == "__main__":
    main()
