"""The two figures of the key trace (``keytrace``), drawn from its saved records. No model.

    uv run python experiments/exp5/keytrace_figures.py

writes, beside ``results/keytrace/keytrace.md``,

    route.png         the route into the key at the shared verb in two example grids
    first_level.png   which components write the key, for every bare ``adj_into_verb`` grid with a "key" layer
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from experiments.exp5.config import RESULTS
from experiments.exp5.keytrace import FOLLOW

FOLDER = RESULTS / "keytrace"
SEEDS = (42, 43, 44, 45, 46)
EXAMPLES = ((43, "C3-trained_bare_adj_into_verb_offset0"), (44, "C1_bare_adj_into_verb_offset0"))
WORDS = {"C3-trained": ("kicks", "zany", "touches", "tiger"), "C1": ("kicks", "zany", "touches", "dog")}
"""Contrast -> pair 0's swapped word in the original and in the counterfactual, its shared verb and its noun."""
INK, MUTED, BLUE, PINK, GREY = "#1f1f1f", "#666666", "#2a78d6", "#ead1dc", "#f2f2f2"
COLUMNS = ("L0H0", "L0H1", "MLP0", "L1H0", "L1H1", "MLP1", "L2H0", "L2H1", "MLP2")
SPOT = {"L0H0": (3.0, 1.0), "L0H1": (4.6, 1.0), "MLP0": (3.8, 2.1), "L1H0": (3.0, 3.2), "L1H1": (4.6, 3.2), "MLP1": (3.8, 4.3),
        "L2H0": (3.0, 5.4), "L2H1": (4.6, 5.4), "MLP2": (3.8, 6.5)}
"""Where each component of the shared verb's column is drawn."""


def load(seed: int) -> dict[str, Any]:
    """The saved grids of one seed."""
    return json.loads((FOLDER / f"seed{seed}.json").read_text())["grids"]


def main_trace(record: dict[str, Any], layer: str) -> dict[str, Any]:
    """The trace of the head whose key alone moves M2 most, in one layer."""
    return max((t for t in record["traces"] if t["head"][1] == layer), key=lambda t: t["m2_key_alone"])


def arrows(trace: dict[str, Any], swap: int, verb: int) -> dict[tuple[str, str], dict[str, tuple[float, float]]]:
    """(sender, receiver) -> input of the receiver ("K", "V", "Q", or "" for the key and the MLPs) -> (share of the receiver's part, share of the whole key change).

    A sender followed through two inputs of one head keeps both. Where the same input occurs on several paths, the
    occurrence with the largest share of the whole change is kept. Inputs read from a position other than the swapped
    word and the shared verb are not drawn; the two examples have none.
    """
    found: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}

    def add(sender: str, receiver: str, share: float, root: float, via: str) -> None:
        inputs = found.setdefault((sender, receiver), {})
        if via not in inputs or root > inputs[via][1]:
            inputs[via] = (share, root)

    def walk(steps: list[dict[str, Any]], receiver: str) -> None:
        for s in steps:
            if not s["followed"]:
                continue
            if s["kind"] == "component":
                add(s["name"], receiver, s["share"], s["root_share"], "")
                walk(s["steps"], s["name"])
            elif s["position"] == swap:
                add("swap", receiver, s["share"], s["root_share"], s["name"][0])
            elif s["position"] == verb:
                for below in s["steps"]:
                    if below["followed"]:
                        add(below["name"], receiver, s["share"] * below["share"], below["root_share"], s["name"][0])
                        walk(below["steps"], below["name"])

    walk(trace["steps"], "key")
    return found


def draw_route(ax: Any, seed: int, name: str) -> None:
    """One example grid: the swapped word, the shared verb's column of components, and the head that uses the key."""
    record = load(seed)[name]
    layer = next(k for k, v in record["layers"].items() if v["verdict"] == "key")
    trace, (old, new, verb_word, noun) = main_trace(record, layer), WORDS[record["contrast"]]
    swap, verb, query = record["swap"], record["verb"], record["query"]
    links = arrows(trace, swap, verb)
    used = {a for pair in links for a in pair}
    ax.set(xlim=(-0.5, 7.4), ylim=(-0.6, 8.2))
    ax.axis("off")
    ax.add_patch(Rectangle((2.2, 0.3), 3.2, 7.75, color=GREY, zorder=0))
    ax.set_title(f"Seed {seed}, {record['contrast']}: key of {trace['head']}, change {trace['change']:+.1f}", fontsize=9, fontweight="bold", loc="left", color=INK)

    def box(x: float, y: float, text: str, fill: str = "white", width: float = 1.0, faded: bool = False, height: float = 0.5) -> None:
        ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fill,
                                    ec="#cccccc" if faded else INK, lw=0.8, zorder=3))
        ax.text(x, y, text, ha="center", va="center", fontsize=8.5, linespacing=1.05, color="#8a8a8a" if faded else INK, zorder=4)

    places = {k: v for k, v in SPOT.items() if int(k[1] if k[0] == "L" else k[3]) < int(layer)}
    places |= {"swap": (0.4, 1.0), "key": (3.8, 7.6)}
    for part, (x, y) in places.items():
        if part in SPOT:
            box(x, y, part, faded=part not in used)
    box(0.4, 1.0, f"{old}\n→ {new}", PINK, 1.3, height=0.8)
    box(3.8, 7.6, f"key at\n{verb_word}({verb})", "#c9daf8", 1.8, height=0.72)
    box(6.6, 7.6, f"{trace['head']} at\n{noun}({query})", "#c9daf8", 1.4, height=0.72)
    ax.add_patch(FancyArrowPatch((4.75, 7.6), (5.85, 7.6), arrowstyle="-|>", mutation_scale=12, color=INK, lw=2.2, shrinkA=0, shrinkB=0))
    ax.text(6.6, 6.95, f"M2 = {trace['m2_key_alone']:.2f}", ha="center", fontsize=8.5, color=INK)
    for x, text in ((0.4, f"swapped word\nposition {swap}"), (3.8, f"shared verb\nposition {verb}"), (6.6, f"head-final noun\nposition {query}")):
        ax.text(x, -0.25, text, ha="center", va="center", fontsize=8.5, color=MUTED)
    for (sender, receiver), inputs in links.items():
        share = max(one for one, _ in inputs.values())
        (x0, y0), (x1, y1) = places[sender], places[receiver]
        far = sender != "swap" and y1 - y0 > 1.5
        side = 1 if x1 > 3.8 or (receiver == "key" and x0 >= 3.8) else -1
        if sender == "swap":
            start, end = (x0 + 0.68, y0), (x1 - 0.53, y1)
        else:
            start, end = (x0 + (0.3 * side if far else 0), y0 + 0.27), (x1 + (0.5 * side if far else 0), y1 - (0.4 if receiver == "key" else 0.27))
        bend = (0.32 if receiver == "key" else 0.6) * side if far else (0.42 if sender == "swap" and receiver == "L0H1" else 0)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, connectionstyle=f"arc3,rad={bend}", shrinkA=0, shrinkB=0,
                                     color=BLUE, lw=0.8 + 2.4 * min(share, 1), zorder=2))
        mid = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        dx, dy = end[0] - start[0], end[1] - start[1]
        spot = (mid[0] + bend * dy / 2, mid[1] - bend * dx / 2)
        ax.text(*spot, "\n".join(f"{via + ' ' if via else ''}{100 * one:.0f}%" for via, (one, _) in sorted(inputs.items(), key=lambda item: -item[1][0])), fontsize=8, linespacing=1.0, ha="center", va="center", color=INK, zorder=5,
                bbox={"fc": "white", "ec": "none", "pad": 0.8, "alpha": 0.9})


def route_figure(path: Path) -> Path:
    """The two example grids side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.1))
    for ax, (seed, name) in zip(axes, EXAMPLES, strict=True):
        draw_route(ax, seed, name)
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.93, wspace=0.03)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def first_level_figure(path: Path) -> Path:
    """Rows: every bare ``adj_into_verb`` grid with a "key" layer. Columns: the components at the shared verb."""
    labels, rows, seeds = [], [], []
    for seed in SEEDS:
        for record in load(seed).values():
            if not record["reported"] or record["variant"] != "bare" or record["direction"] != "adj_into_verb":
                continue
            for layer, verdict in record["layers"].items():
                if verdict["verdict"] == "key":
                    trace = main_trace(record, layer)
                    shares = {s["name"]: s["share"] for s in trace["steps"]}
                    labels.append(f"seed {seed}  {record['contrast']}  {trace['head']}")
                    rows.append([shares.get(c, np.nan) for c in COLUMNS])
                    seeds.append(seed)
    values = np.array(rows)
    fig, ax = plt.subplots(figsize=(7.2, 0.235 * len(rows) + 0.35))
    ax.imshow(np.ma.masked_invalid(values), cmap="Blues", vmin=0, vmax=0.7, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        if np.isfinite(v):
            ax.text(j, i, f"{100 * v:.0f}".replace("-0", "0"), ha="center", va="center", fontsize=8.5, color="white" if v > 0.42 else INK, fontweight="bold" if v >= FOLLOW else "normal")
    for i in range(1, len(seeds)):
        if seeds[i] != seeds[i - 1]:
            ax.axhline(i - 0.5, color=INK, lw=1)
    ax.set_xticks(range(len(COLUMNS)), COLUMNS, fontsize=9)
    ax.set_yticks(range(len(labels)), labels, fontsize=8.5)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    with plt.rc_context({"font.family": ["Arial", "DejaVu Sans"]}):
        print(route_figure(FOLDER / "route.png"))
        print(first_level_figure(FOLDER / "first_level.png"))
