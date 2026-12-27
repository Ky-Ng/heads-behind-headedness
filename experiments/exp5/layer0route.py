"""Is the layer 0 route enough to change the translation? The test confirmed by the researcher on 2026-12-23.

    uv run python experiments/exp5/layer0route.py --seeds 42 43 44 45 46
    uv run python experiments/exp5/layer0route.py --seeds          (no model: the page and the figure from the saved seeds)

The key trace (``keytrace``) says that the swapped word reaches the shared verb through the layer 0 heads, which read its
value. That is evidence from an attention score. Here the edges are replaced and the translation is read: in one run
``<swapped word.v, shared verb.z>`` of both layer 0 heads takes the counterfactual's value, nothing else is replaced,
everything after it is computed again, and M2 is read at the original's M2 reading position.

Three runs per grid (:data:`SETS`):

    v    the values of both layer 0 heads: the test
    k    their keys
    kv   both. Nothing else that layer 0 reads at the shared verb differs between the two sentences (the words and
         positions up to it are the same but for the swapped word), so this must equal the residual patch at the shared
         verb after Layer 0 of ``closuregrid``. It is the check on the code, and the most the layer 0 route can do.

They are compared with the saved residual patch at the shared verb after layers 0, 1 and 2.
Writes ``results/layer0route/seed<seed>.json``, ``layer0route.md`` and ``layer0route.png``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.exp5.closuregrid import Unpatched, encode, load_seed, unpatched
from experiments.exp5.closurepaths import Patched, m2_scorer, run_patches
from experiments.exp5.config import ADJ_INTO_VERB, CONTRAST_NAMES, DIRECTIONS, MIN_KEPT, OFFSETS, RESULTS, SEEDS, VARIANTS, VERB_INTO_ADJ
from experiments.exp5.pairs import Pair, sample_pairs
from residualpatching.pathpatch import Receiver, node_input, run_cached

SETS = ("v", "k", "kv")
OUT: Path = RESULTS / "layer0route"
TOLERANCE = 1e-3
"""Largest difference allowed, per pair, between ``kv`` and the saved residual patch after Layer 0."""


def edges(kinds: str, swap: int, verb: int, n_heads: int = 2) -> list[Receiver]:
    """The layer 0 inputs from the swapped word that only the shared verb's output sees.

    Examples
    --------
    >>> [one.name for one in edges("v", 3, 5)]
    ['V of L0H0@3 (query 5)', 'V of L0H1@3 (query 5)']
    """
    return [Receiver(0, head, kind, swap, verb) for kind in kinds for head in range(n_heads)]


@torch.no_grad()
def route_patches(bridge: Any, pairs: Sequence[Pair], direction: str, before: Unpatched, offset: int = 0) -> Patched:
    """M2 of every pair after each of :data:`SETS`, one column per set."""
    at, device = pairs[0].layout, next(bridge.parameters()).device
    original = torch.as_tensor(encode([pair.original(direction) for pair in pairs]), device=device)
    counterfactual = torch.as_tensor(encode([pair.counterfactual(direction) for pair in pairs]), device=device)
    scorer = m2_scorer(pairs, direction, before)
    cache = run_cached(bridge, counterfactual[:, :at.verb + 1], offset)[1]
    sets = [[(one, node_input(cache, one)) for one in edges(kinds, at.swap, at.verb, bridge.cfg.n_heads)] for kinds in SETS]
    return run_patches(bridge, original[:, :scorer.position + 1], sets, scorer, offset)


def run_seed(seed: int) -> dict[str, Any]:
    """Every grid of a seed, with the saved residual patches beside it."""
    bridge, grids = load_seed(seed), {}
    saved = json.loads((RESULTS / f"seed{seed}" / "grids.json").read_text())["grids"]
    for contrast in CONTRAST_NAMES:
        for variant in VARIANTS:
            pairs = sample_pairs(contrast, variant)
            verb = pairs[0].layout.verb
            for offset in OFFSETS:
                before = unpatched(bridge, pairs, offset)
                for direction in DIRECTIONS:
                    name = f"{contrast}_{variant}_{direction}_offset{offset}"
                    keep = before.keep
                    assert int(keep.sum()) == saved[name]["n_kept"], name
                    rec = grids[name] = {"contrast": contrast, "variant": variant, "direction": direction, "offset": offset, "n_kept": int(keep.sum()),
                                         "kept_text": saved[name]["kept_text"], "reported": int(keep.sum()) >= MIN_KEPT}
                    if not rec["reported"]:
                        continue
                    found = route_patches(bridge, pairs, direction, before, offset)
                    roles = m2_scorer(pairs, direction, before).roles(found.top)
                    arrays = np.load(RESULTS / f"seed{seed}" / saved[name]["arrays"], allow_pickle=True)
                    residual = arrays["m2"][:, 1:4, list(arrays["positions"]).index(verb)]  # after layers 0, 1 and 2
                    rec["sets"] = {kinds: {"mean": float(found.values[keep, i].mean()), "std": float(found.values[keep, i].std()),
                                           "top": [float((roles[keep, i] == role).mean()) for role in range(3)]} for i, kinds in enumerate(SETS)}
                    rec["residual"] = [float(value) for value in residual[keep].mean(0)]
                    rec["check"] = float(np.abs(found.values[keep, SETS.index("kv")] - residual[keep, 0]).max())
                    assert rec["check"] < TOLERANCE, (name, rec["check"])
    return {"experiment": "exp5", "what": "the layer 0 route from the swapped word to the shared verb, read by M2", "seed": seed, "sets": list(SETS), "grids": grids}


def cell(rec: Mapping[str, Any] | None) -> str:
    """Values alone / values and keys / best residual patch at the shared verb."""
    if rec is None or not rec["reported"]:
        return "n/r"
    return f"{rec['sets']['v']['mean']:.2f} / {rec['sets']['kv']['mean']:.2f} / {max(rec['residual']):.2f}"


def page(seeds: Mapping[int, Mapping[str, Any]]) -> str:
    """The page over the saved seeds."""
    lines = ["# Is the layer 0 route enough?", "",
             "Written by `layer0route.py`. In one run both layer 0 heads read the counterfactual's swapped word, at the shared verb only; M2 is read right after the relative clause's noun.",
             "Each cell: the values alone / the values and the keys, which equals the residual patch at the shared verb after Layer 0 / the largest of the residual patches there after Layers 0, 1 and 2.",
             "0 = the original's value, 1 = the counterfactual's. n/r: fewer than 16 pairs translated.", ""]
    for direction in (ADJ_INTO_VERB, VERB_INTO_ADJ):
        for offset in OFFSETS:
            for variant in VARIANTS:
                lines += [f"## {direction}, {variant}, offset {offset}", "", "| Seed | " + " | ".join(CONTRAST_NAMES) + " |", "|---" * (len(CONTRAST_NAMES) + 1) + "|"]
                lines += [f"| {seed} | " + " | ".join(cell(saved["grids"].get(f"{c}_{variant}_{direction}_offset{offset}")) for c in CONTRAST_NAMES) + " |"
                          for seed, saved in sorted(seeds.items())] + [""]
    worst = max(rec["check"] for saved in seeds.values() for rec in saved["grids"].values() if rec["reported"])
    return "\n".join([*lines, f"Check: values and keys against the saved residual patch after Layer 0, largest difference of any kept pair: {worst:.1e}.", ""])


def figure(seeds: Mapping[int, Mapping[str, Any]], path: Path, direction: str = ADJ_INTO_VERB, variant: str = "bare") -> Path:
    """Per seed and contrast at offset 0: the values alone, values and keys, and the residual patch after Layers 1 and 2."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = ("values, layer 0 heads", "values and keys\n(= after Layer 0)", "after Layer 1", "after Layer 2")
    fig, axes = plt.subplots(1, len(seeds), figsize=(3.55 * len(seeds) + 1.3, 3.1), sharey=True)
    for ax, (seed, saved) in zip(np.atleast_1d(axes), sorted(seeds.items()), strict=True):
        values = np.full((len(rows), len(CONTRAST_NAMES)), np.nan)
        for j, contrast in enumerate(CONTRAST_NAMES):
            rec = saved["grids"][f"{contrast}_{variant}_{direction}_offset0"]
            if rec["reported"]:
                values[:, j] = [rec["sets"]["v"]["mean"], rec["sets"]["kv"]["mean"], *rec["residual"][1:]]
        shown = ax.imshow(np.ma.masked_invalid(values), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, "n/r" if np.isnan(value) else f"{value:.2f}".replace("0.", ".", 1), ha="center", va="center", fontsize=8,
                    color="#888888" if np.isnan(value) else "white" if value > 0.6 else "#1f1f1f")
        ax.axhline(0.5, color="#1f1f1f", lw=1)
        ax.set_xticks(range(len(CONTRAST_NAMES)), [name.replace("-trained", "\ntrained") for name in CONTRAST_NAMES], fontsize=7)
        ax.set_yticks(range(len(rows)), rows, fontsize=8.5)
        ax.tick_params(length=0)
        ax.set_title(f"Seed {seed}", fontsize=10, loc="left")
    fig.tight_layout(rect=(0, 0.08, 0.95, 1))
    bar = fig.add_axes((0.957, 0.27, 0.008, 0.58))
    fig.colorbar(shown, cax=bar).set_label("M2", fontsize=9)
    fig.text(0.01, 0.02, f"M2 after a patch at the shared verb ({direction}, {variant}, offset 0). Top row: only the layer 0 heads' reading of the swapped word is replaced. "
             "Rows below: the residual patches of experiment 1.", fontsize=8.5, color="#666666")
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    return path


def main(argv: Sequence[str] | None = None) -> None:
    """Run the requested seeds, then write the page and the figure over every saved one."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS), choices=SEEDS, metavar="SEED")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        start = time.perf_counter()
        (OUT / f"seed{seed}.json").write_text(json.dumps(run_seed(seed), indent=1) + "\n")
        print(f"seed {seed}: {time.perf_counter() - start:.0f} s", flush=True)
    seeds = {int(path.stem.removeprefix("seed")): json.loads(path.read_text()) for path in OUT.glob("seed*.json")}
    (OUT / "layer0route.md").write_text(page(seeds))
    print(OUT / "layer0route.md", figure(seeds, OUT / "layer0route.png"))


if __name__ == "__main__":
    main()
