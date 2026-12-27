"""Continue the path patching of Experiment 4 into one component the rule did not enter. CPU, a few minutes.

    uv run python experiments/exp4/run_recursion.py --frame F010 --noun-path S.obj --into L2H1@8 --via "K of L3H0@8"

makes the Q, K and V inputs of the named head at the named position (read for that position as query) the depth-0
receivers, node-patches each, edge-patches each from the components below it at the same position, decomposes the
attention scores of the K receivers, and recurses as ``explore`` does. Also runs two joint patches: K and V of the
head at the swapped position together, and every Q, K, V input of the head together (the head's whole input).
Writes ``results/<name>_recursion_<head>at<position>.md`` and the edge / score heat maps
``results/<name>_<head>at<position>_edges_<direction>_offset0_<head>_<kind>.{png,pdf}``.

This step was added after the pre-registered rule had run: in F010obj no single edge into the key of layer 3 head 0 at
the target position reached 0.2, so the rule did not enter layer 2 head 1 at position 8 although that head carries a
quarter of the key's score change. The file records that origin.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

from experiments.exp4.config import DIRECTIONS_RUN, MAIN_OFFSET, N_PAIRS, RESULTS, construction_name
from experiments.exp4.pathpatching import draw_edges, explore, markdown, next_receivers
from residualpatching.counterfactuals import NOUN_PATHS, SUBJECT_PATH, minimal_pairs_for_frame, word_source
from residualpatching.model import load_bridge
from residualpatching.pathpatch import Receiver, Sender


def parse_head(text: str) -> tuple[int, int, int]:
    """``"L2H1@8"`` -> (layer, head, position).

    Examples
    --------
    >>> parse_head("L2H1@8")
    (2, 1, 8)
    """
    match = re.fullmatch(r"L(\d+)H(\d+)@(\d+)", text)
    if match is None:
        raise argparse.ArgumentTypeError(f"expected L<layer>H<head>@<position>, got {text!r}")
    return tuple(int(g) for g in match.groups())  # type: ignore[return-value]


def main(argv: Sequence[str] | None = None) -> None:
    """Run the recursion into one head at one position and write its tables and heat maps.

    Examples
    --------
    >>> main(["--frame", "F010", "--noun-path", "S.obj", "--into", "L2H1@8"])  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frame", default="F010")
    parser.add_argument("--into", type=parse_head, default="L2H1@8", help="the head and position whose inputs become the receivers")
    parser.add_argument("--via", default="K of L3H0@8 (query 12)", help="the receiver this head was a sender of, for the record")
    parser.add_argument("--checkpoint", type=Path, default=None, metavar="DIR")
    parser.add_argument("--out", type=Path, default=RESULTS, metavar="DIR")
    parser.add_argument("--offsets", type=int, nargs="+", default=[MAIN_OFFSET])
    parser.add_argument("--pairs", type=int, default=N_PAIRS)
    parser.add_argument("--rc-adverb", action="store_true")
    parser.add_argument("--noun-path", choices=NOUN_PATHS, default=SUBJECT_PATH)
    args = parser.parse_args(argv)
    layer, head, position = args.into if isinstance(args.into, tuple) else parse_head(args.into)
    name = construction_name(args.frame, args.rc_adverb, args.noun_path)
    tag = f"L{layer}H{head}at{position}"
    bridge = load_bridge(args.checkpoint)
    sections = [f"# {name}: path patching continued into L{layer}H{head} at position {position}", "",
                f"Added after the pre-registered rule had run. L{layer}H{head} at position {position} was a sender into {args.via}; "
                "no single edge into that receiver reached the recursion threshold, so the rule did not make this head's inputs receivers. "
                "Here they are: its Q at the position, its K and V at every position up to it, each read for the head's own query at "
                f"position {position}; the LogitDif is still that of the construction's scored query.", ""]
    for direction in DIRECTIONS_RUN:
        for offset in args.offsets:
            pairs = minimal_pairs_for_frame(args.frame, direction, args.pairs, args.rc_adverb, args.noun_path)
            k = pairs[0].scored_word
            sep = len(pairs[0].original.head_initial) + 1 + k
            swapped = word_source(pairs[0].original if direction == "det_to_adj" else pairs[0].counterfactual, k)
            roots = next_receivers(Receiver(3, 0, "k", position, sep), Sender("attn", layer, head))
            joints = {f"K+V of L{layer}H{head}@{swapped} (query {position})": [Receiver(layer, head, kind, swapped, position) for kind in ("k", "v")],
                      f"K+V of L{layer}H{head} at every position (query {position})": [r for r in roots if r.kind != "q"],
                      f"Q, K, V of L{layer}H{head} (query {position})": list(roots)}
            ex = explore(bridge, args.frame, direction, offset, args.pairs, args.rc_adverb, noun_path=args.noun_path, roots=roots, joints=joints)
            sections += [markdown(ex), ""]
            for path in draw_edges(ex, args.out, f"{name}_{tag}"):
                print(path, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{name}_recursion_{tag}.md"
    path.write_text("\n".join(sections))
    print(path)


if __name__ == "__main__":
    main()
