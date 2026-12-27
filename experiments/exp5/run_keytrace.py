"""Trace what writes the key at the shared verb (``keytrace``), one or more seeds, offset 0. CPU.

    uv run python experiments/exp5/run_keytrace.py --seeds 42
    uv run python experiments/exp5/run_keytrace.py --seeds            (no model: writes the page again from the saved seeds)

reads which layers are "key" and which pairs are kept from ``results/seed<seed>/paths.json`` and its ``.npz`` files, and
writes under ``results/keytrace/``

    seed<seed>.json      per grid the key-or-value verdict of every layer and, for a "key" layer, the trace of both heads
    keytrace.md          the verdicts and the traces of every saved seed

A grid that ``paths.json`` does not report is recorded as not reported and holds no number.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from experiments.exp5.closuregrid import load_seed
from experiments.exp5.config import CONTRAST_NAMES, DIRECTIONS, RESULTS, SEEDS, VARIANTS
from experiments.exp5.keytrace import FOLLOW, KeyTrace, Step, cached_runs, layer_verdicts, paths_of, trace
from experiments.exp5.pairs import sample_pairs

OUT: Path = RESULTS / "keytrace"
"""Folder of the outputs."""


def step_record(one: Step, keep: np.ndarray) -> dict[str, Any]:
    """A step as JSON: means and standard deviations over the kept pairs."""
    return {"name": one.name, "position": one.position, "kind": one.kind, "mean": float(one.part[keep].mean()), "std": float(one.part[keep].std()),
            "share": one.share, "root_share": one.root_share, "followed": one.followed, "end": one.end,
            "steps": [step_record(step, keep) for step in one.steps]}


def trace_record(found: KeyTrace, keep: np.ndarray, nodes: Mapping[str, float], name: str) -> dict[str, Any]:
    """The trace of one head as JSON, with the M2 of its single key patch from ``paths.json``."""
    return {"head": f"L{found.layer}H{found.head}", "m2_key_alone": nodes[name], "score_original": float(found.score_original[keep].mean()),
            "score_counterfactual_key": float(found.score_counterfactual_key[keep].mean()), "change": float(found.change[keep].mean()),
            "paths": [{"path": list(names), "root_share": share, "swapped_word": end} for names, share, end in paths_of(found.steps)],
            "steps": [step_record(one, keep) for one in found.steps]}


def run_seed(seed: int) -> dict[str, Any]:
    """Every grid of a seed at offset 0."""
    bridge, grids = load_seed(seed), {}
    saved = json.loads((RESULTS / f"seed{seed}" / "paths.json").read_text())["grids"]
    for contrast in CONTRAST_NAMES:
        for variant in VARIANTS:
            pairs = sample_pairs(contrast, variant)
            at = pairs[0].layout
            for direction in DIRECTIONS:
                name = f"{contrast}_{variant}_{direction}_offset0"
                old = saved[name]
                rec = grids[name] = {"contrast": contrast, "variant": variant, "direction": direction, "kept_text": old["kept_text"],
                                     "n_kept": old["n_kept"], "reported": old["reported"], "swap": at.swap, "verb": at.verb}
                if not old["reported"]:
                    continue
                keep = np.load(RESULTS / f"seed{seed}" / old["arrays"], allow_pickle=True)["keep"].astype(bool)
                nodes = {node["name"]: node["mean"] for node in old["m2"]["nodes"]}
                verdicts = layer_verdicts(old["m2"]["joints"], bridge.cfg.n_layers)
                rec["layers"] = {str(layer): verdict for layer, verdict in verdicts.items()}
                runs, query = cached_runs(bridge, pairs, direction)
                rec["query"] = query
                rec["traces"] = [trace_record(trace(runs, layer, head, at.verb, at.swap, query, keep), keep, nodes, f"K of L{layer}H{head}@{at.verb} (query {query})")
                                 for layer, verdict in verdicts.items() if verdict["verdict"] == "key" for head in range(bridge.cfg.n_heads)]
    return {"experiment": "exp5", "what": "trace of the key at the shared verb", "seed": seed, "follow": FOLLOW, "grids": grids}


def path_text(path: Sequence[str]) -> str:
    """A path in reading order, from the source to the key.

    Examples
    --------
    >>> path_text(["MLP1@5", "L1H1@5", "V@3"])
    'V@3 → L1H1@5 → MLP1@5 → key'
    """
    return " → ".join([*reversed(path), "key"])


def page(seeds: Mapping[int, Mapping[str, Any]]) -> str:
    """The page over the saved seeds."""
    lines = ["# What writes the key at the shared verb", "",
             "Written by `run_keytrace.py`; the rule is in `keytrace.py`. Offset 0. A layer is \"key\" when the keys of its two heads at the shared "
             "verb, patched together, move M2 by 0.2 or more and the two values together do not.",
             "The change is that of the attention score from the M2 reading position to the shared verb when the head's key there is the "
             "counterfactual's. A path lists the inputs and components followed at 20% or more, from the source to the key; `V@3` is the value "
             "of the token at position 3 for the head after it. The percentage is the part of the whole change produced along that path; parts need not add up.",
             "**Bold** paths start at the swapped word.", ""]
    for seed, saved in sorted(seeds.items()):
        lines += [f"## Seed {seed}", "", "| Grid | Kept | Key layers (keys / values, M2) | Head (its key alone, M2) | Score change | Paths |", "|---|---|---|---|---|---|"]
        for name, rec in saved["grids"].items():
            short = name.removesuffix("_offset0").replace("_", " ", 2)
            if not rec["reported"]:
                lines.append(f"| {short} | {rec['kept_text']} | not reported | | | |")
                continue
            key = [f"layer {layer} ({v['key']:.2f} / {v['value']:.2f})" for layer, v in rec["layers"].items() if v["verdict"] == "key"]
            other = [f"layer {layer} {v['verdict']} ({v['key']:.2f} / {v['value']:.2f})" for layer, v in rec["layers"].items() if v["verdict"] in ("value", "both")]
            if not rec["traces"]:
                lines.append(f"| {short} | {rec['n_kept']} | {'; '.join(other) or 'none'} | | | |")
            for i, one in enumerate(rec["traces"]):
                shown = "<br>".join(f"{'**' if p['swapped_word'] else ''}{path_text(p['path'])}{'**' if p['swapped_word'] else ''} {100 * p['root_share']:.0f}%"
                                    for p in sorted(one["paths"], key=lambda p: -p["root_share"]))
                lines.append(f"| {short if not i else ''} | {rec['n_kept'] if not i else ''} | {'; '.join(key + other) if not i else ''} | {one['head']} ({one['m2_key_alone']:.2f}) "
                             f"| {one['score_original']:.1f} → {one['score_counterfactual_key']:.1f} | {shown or 'none at 20%'} |")
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Trace the requested seeds and write the page over every saved one."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS), choices=SEEDS, metavar="SEED")
    args = parser.parse_args(argv)
    import torch

    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        start = time.perf_counter()
        (OUT / f"seed{seed}.json").write_text(json.dumps(run_seed(seed), indent=1) + "\n")
        print(f"seed {seed}: {time.perf_counter() - start:.0f} s", flush=True)
    seeds = {int(path.stem.removeprefix("seed")): json.loads(path.read_text()) for path in OUT.glob("seed*.json")}
    (OUT / "keytrace.md").write_text(page(seeds))
    print(OUT / "keytrace.md")


if __name__ == "__main__":
    main()
