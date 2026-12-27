"""The pictures of ``SUMMARY.md``, drawn at the width they are printed at. No model: everything is read from ``results/``.

    uv run python experiments/exp5/summary_figures.py

An A4 page holds a picture :data:`WIDTH` inches wide. Every figure is drawn at that width with text of 7.5 to 10 points, so
that the words keep that size in an exported PDF. Writes ``results/summary/*.png``. The two figures of section 5 are drawn
at the same width by ``keytrace_figures``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from experiments.exp5.config import CONTRAST_NAMES, RESULTS, SEEDS

OUT: Path = RESULTS / "summary"
WIDTH = 7.2
DPI = 300
INK, MUTED, FAINT, BLUE, PURPLE, PINK = "#1f1f1f", "#5f5f5f", "#c9c9c9", "#2a78d6", "#6b4fd8", "#d9467f"
GREY_FILL, BLUE_FILL = "#ececec", "#cfe2f9"
STYLE = {"font.family": ["Arial", "DejaVu Sans"], "font.size": 8.5, "axes.titlesize": 9.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK}
EXAMPLE = (43, "C3-trained")
SITES = ("Embedding", "Layer 0", "Layer 1", "Layer 2", "Layer 3")


def record(file: str, seed: int, contrast: str, variant: str = "bare", direction: str = "adj_into_verb") -> dict[str, Any]:
    """One grid of offset 0 of ``results/seed<seed>/<file>.json``."""
    return json.loads((RESULTS / f"seed{seed}" / f"{file}.json").read_text())["grids"][f"{contrast}_{variant}_{direction}_offset0"]


def number(value: float) -> str:
    """Two decimals without a negative zero.

    Examples
    --------
    >>> number(-0.001), number(0.576), number(-0.18)
    ('0.00', '0.58', '-0.18')
    """
    text = f"{value:.2f}"
    return "0.00" if text == "-0.00" else text


def save(fig: Any, name: str) -> Path:
    """Write a figure at its drawn size."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=DPI, facecolor="white")
    plt.close(fig)
    return OUT / f"{name}.png"


def cells(ax: Any, values: np.ndarray, size: float = 8.5, blank: str = "n/r") -> Any:
    """A heat map on the scale 0 to 1 with its numbers."""
    shown = ax.imshow(np.ma.masked_invalid(values), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, blank if np.isnan(value) else number(value), ha="center", va="center", fontsize=size, fontweight="bold" if round(value, 2) >= 0.2 else "normal",
                color=MUTED if np.isnan(value) else "white" if value > 0.6 else INK)
    ax.set_xticks(np.arange(values.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(values.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    return shown


def token(ax: Any, x: float, y: float, text: str, fill: str, bold: bool = False, width: float = 0.94, height: float = 0.62) -> None:
    """One word of a sentence in its box."""
    ax.add_patch(Rectangle((x - width / 2, y - height / 2), width, height, fc=fill, ec="white", lw=0.5))
    ax.text(x, y, text, ha="center", va="center", fontsize=7.3 if bold else 7.6, fontweight="bold" if bold else "normal")


def residual_patch() -> Path:
    """The two prompts up to the M2 reading position, and M2 for every patched cell of the example grid."""
    rec = record("grids", *EXAMPLE)
    at, original, counterfactual = rec["layout"], rec["pair0"]["original"]["tokens"], rec["pair0"]["counterfactual"]["tokens"]
    values = np.array(rec["m2"]["mean"])
    fig, ax = plt.subplots(figsize=(WIDTH, 3.75))
    fig.subplots_adjust(0.005, 0.01, 0.995, 0.99)
    ax.set(xlim=(-2.05, 15.6), ylim=(-1.2, 9.1))
    ax.axis("off")
    ax.text(-2, 8.85, "Counterfactual run: the adjective sentence", fontweight="bold", va="center")
    ax.text(-2, 6.2, "Original run: the verb sentence, with one cell replaced", fontweight="bold", va="center")
    for tokens, last, y, fill in ((counterfactual, at["read_counterfactual"], 8.1, BLUE_FILL), (original, at["read"], 0.55, GREY_FILL)):
        for x, word in enumerate(tokens[:last + 1]):
            token(ax, x, y, word, fill, x in (at["swap"], at["verb"], last))
            ax.text(x, y - 0.52, str(x), ha="center", va="center", fontsize=7.6, color=MUTED)
    for row, site in enumerate(SITES):
        y = 1.55 + 0.82 * row + 0.1
        ax.text(-0.45, y, site, ha="right", va="center", fontsize=8.5)
        for j, position in enumerate(rec["positions"]):
            value = values[row, j]
            ax.add_patch(Rectangle((position - 0.47, y - 0.37), 0.94, 0.74, fc=plt.get_cmap("Blues")(float(np.clip(value, 0, 1))), ec="#d5d5d5", lw=0.5))
            ax.text(position, y, number(value), ha="center", va="center", fontsize=8.2, color="white" if value > 0.6 else INK, fontweight="bold" if round(value, 2) >= 0.2 else "normal")
    y = 1.65 + 0.82 * 2
    ax.add_patch(Rectangle((at["verb"] - 0.47, y - 0.37), 0.94, 0.74, fc="none", ec=INK, lw=2, zorder=5))
    ax.annotate("", (at["verb"] + 0.5, y), (at["verb"] + 0.5, 7.4), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.3, "connectionstyle": "bar,fraction=-0.13", "shrinkA": 0, "shrinkB": 0})
    ax.text(at["verb"] + 1.45, y + 1.3, "example: the residual stream\nof touches after Layer 1 is copied", fontsize=8.5, va="center", ha="left")
    ax.text(at["read"] + 0.55, 0.55, "→ kicks", fontsize=9, fontweight="bold", va="center")
    ax.text(at["read_counterfactual"] - 0.1, 7.02, "→ touches", fontsize=9, fontweight="bold", va="center", ha="center")
    for x, words in ((at["swap"], "swapped\nword"), (at["verb"], "shared\nverb"), (at["read"], "M2 is\nread here")):
        ax.text(x, -0.75, words, ha="center", va="center", fontsize=8.5, color=MUTED)
    return save(fig, "residual_patch_picture")


def residual_across() -> Path:
    """M2 and M1 of the example contrast in every seed, from the swapped word to the shared verb (everything before is 0)."""
    contrast = EXAMPLE[1]
    fig, axes = plt.subplots(2, len(SEEDS), figsize=(WIDTH, 4.1), sharey=True)
    for j, seed in enumerate(SEEDS):
        rec = record("grids", seed, contrast)
        at, columns = rec["layout"], [rec["positions"].index(p) for p in range(rec["layout"]["swap"], rec["layout"]["verb"] + 1)]
        for i, (key, name) in enumerate((("m2", "M2, the translation"), ("m1", "M1, the next head-initial word"))):
            ax = axes[i, j]
            cells(ax, np.array(rec[key]["mean"])[::-1][:, columns], 8.2)
            words = [rec["pair0"]["original"]["tokens"][p] for p in range(at["swap"], at["verb"] + 1)]
            ax.set_xticks(range(len(columns)), [f"{word}\n{p}" for word, p in zip(words, range(at["swap"], at["verb"] + 1), strict=True)], fontsize=7.5)
            ax.set_yticks(range(5), SITES[::-1])
            ax.set_title((f"{name}\n" if j == 0 else "\n") + f"Seed {seed}", loc="left", fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=0.5, h_pad=0.8)
    return save(fig, "residual_across_seeds")


def attention_arcs() -> Path:
    """Weights from the head-final noun on the two verbs in three runs, heads of layers 2 and 3."""
    rec = record("attention", *EXAMPLE)
    at, runs = rec["layout"], ("original", "verb_layer1", "counterfactual")
    m2 = rec["m2"]["runs"]["verb_layer1"]["mean"]
    titles = ("Original run\nM2 = 0", f"touches patched after Layer 1\nM2 = {number(m2)}", "Counterfactual run\nM2 = 1")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.9), gridspec_kw={"width_ratios": (14, 14, 16)})
    for ax, key, title in zip(axes, runs, titles, strict=True):
        run = rec["at_m2"][key]
        query, words = run["query"], run["tokens"]
        for row, head in enumerate((4, 5, 6, 7)):
            base = 1.35 * row
            ax.plot((-0.5, query + 0.5), (base, base), color=FAINT, lw=0.8)
            if key == "original":
                ax.text(-0.9, base + 0.1, rec["heads"][head], ha="right", va="center", fontsize=8.5)
            for target, height in ((at["swap"], 1.0), (at["verb"], 0.58)):
                weight, x = run["mean"][head][target], np.linspace(target, query, 60)
                arch = base + height * (1 - ((x - (target + query) / 2) / ((query - target) / 2)) ** 2)
                strong = round(weight, 2) >= 0.05
                ax.plot(x, arch, color=BLUE if strong else FAINT, lw=0.7 + 3.6 * weight, solid_capstyle="round", zorder=3 if strong else 2)
                if strong:
                    ax.text((target + query) / 2, base + height + (0.09 if target == at["swap"] else -0.1), number(weight), ha="center", va="bottom" if target == at["swap"] else "top", fontsize=8.5,
                            fontweight="bold", bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.85}, zorder=4)
        for x, word in enumerate(words[:query + 1]):
            strong = x in (at["swap"], at["verb"], query)
            ax.text(x, -0.22, word, rotation=90, ha="center", va="top", fontsize=8.2, fontweight="bold" if strong else "normal", color=INK if strong else MUTED)
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold")
        ax.set(xlim=(-0.8, query + 0.8), ylim=(-1.75, 5.45))
        ax.axis("off")
    fig.subplots_adjust(0.055, 0.01, 0.995, 0.9, wspace=0.05)
    return save(fig, "attention_arcs")


def headfinal_across() -> Path:
    """The patch at ``<sep>`` and at the head-final noun, C1-trained, every seed."""
    fig, axes = plt.subplots(1, len(SEEDS), figsize=(WIDTH, 2.15), sharey=True)
    for ax, seed in zip(axes, SEEDS, strict=True):
        rec = record("headfinal", seed, "C1-trained")
        cells(ax, np.array(rec["m2"]["mean"])[::-1], 9)
        ax.set_xticks(range(len(rec["columns"])), [f"{one['token']}\n{one['position']}" for one in rec["columns"]], fontsize=8.5)
        ax.set_yticks(range(5), SITES[::-1])
        ax.set_title(f"Seed {seed}", loc="left", fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=0.6)
    return save(fig, "headfinal_across_seeds")


def path_picture(seed: int, contrast: str, head: str, name: str) -> Path:
    """Every key, value and query edge into one head at the head-final noun, after Figure 3 of arXiv 2502.04577."""
    rec = record("paths", seed, contrast)
    ex, original, counterfactual = rec["m2"], rec["pair0"]["original"]["tokens"], rec["pair0"]["counterfactual"]["tokens"]
    layer, index = int(head[1]), int(head[3])
    nodes = {(n["kind"], n["position"]): n["mean"] for n in ex["nodes"] if n["depth"] == 0 and n["layer"] == layer and n["head"] == index}
    sources, query = ex["sources"], ex["scored"]
    roles = {rec["layout"]["swap"]: "swapped word", rec["layout"]["verb"]: "shared verb", query: "M2 is read here"}
    n = len(sources)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.75))
    fig.subplots_adjust(0.005, 0.01, 0.995, 0.985)
    ax.set(xlim=(0, 14.4), ylim=(-1.75, 6.6))
    ax.axis("off")
    step, out = 2.12, 12.9
    ax.text(0.1, 6.3, f"Seed {seed}, {contrast}: every input of {head} at {original[query]}({query}), replaced one at a time", fontweight="bold", va="center", fontsize=9.5)

    def pill(x: float, y: float, text: str, colour: str, width: float = 0.62) -> None:
        ax.add_patch(FancyBboxPatch((x - width / 2, y - 0.17), width, 0.34, boxstyle="round,pad=0.02,rounding_size=0.17", fc="white", ec=colour, lw=1.4, zorder=6))
        ax.text(x, y, text, ha="center", va="center", fontsize=8.5, zorder=7)

    ax.add_patch(Rectangle((step * (n - 1) + 0.12, -0.4), 14.25 - step * (n - 1) - 0.12, 6.25, fc="#eef4fc", ec="#b9c9de", lw=0.8, zorder=0))
    lane = 0
    for s, source in enumerate(sources):
        place, here = source["position"], step * s
        if s < n - 1:
            ax.add_patch(Rectangle((here + 0.12, -0.4), step - 0.24, 6.25, fc="#f4f4f4", ec="#dddddd", lw=0.8, zorder=0))
        for kind, colour, dx in (("v", PURPLE, 0.62), ("k", BLUE, 1.42)):
            value, x, y = nodes[(kind, place)], here + dx, 5.5 - 0.5 * lane
            strong = value >= 0.05
            width = 0.8 + 5 * float(np.clip(value, 0, 1))
            ax.plot((x, x, out - 0.35), (0.2, y, y), color=colour, lw=width, alpha=1 if strong else 0.35, solid_joinstyle="round", zorder=4 if strong else 2)
            ax.text(out - 1.75, y, f"{kind}{place}  {number(value)}", ha="center", va="center", fontsize=8.8 if strong else 8, fontweight="bold" if strong else "normal", color=INK if strong else MUTED,
                    bbox={"fc": "#eef4fc", "ec": "none", "pad": 1.0}, zorder=5)
            pill(x, 0, kind, colour)
            lane += 1
        ax.text(here + 1.02, -0.68, f"{original[place]}({place})", ha="center", va="center", fontsize=8.8, fontweight="bold" if place in roles else "normal")
        other = source["position_counterfactual"]
        ax.text(here + 1.02, -1.06, f"{counterfactual[other]}({other})", ha="center", va="center", fontsize=8.8, color=BLUE)
        ax.text(here + 1.02, -1.45, roles.get(place, ""), ha="center", va="center", fontsize=8.5, color=MUTED)
    ax.add_patch(FancyBboxPatch((out - 0.3, 0.85), 1.45, 4.85, boxstyle="round,pad=0.02,rounding_size=0.12", fc="white", ec=INK, lw=1, zorder=3))
    ax.text(out + 0.42, 3.3, f"{head}\noutput z\nat {original[query]}", ha="center", va="center", fontsize=9, zorder=5)
    pill(step * (n - 1) + 2.35, 0, "q", PINK)
    ax.text(step * (n - 1) + 2.75, 0, f"q  {number(nodes[('q', query)])}", ha="left", va="center", fontsize=8.5, color=MUTED)
    ax.text(14.35, -0.68, "original", ha="right", va="center", fontsize=8.8)
    ax.text(14.35, -1.06, "counterfactual", ha="right", va="center", fontsize=8.8, color=BLUE)
    return save(fig, name)


def key_against_value() -> Path:
    """Both heads of a layer at the shared verb: keys, values, both; per seed, the example contrast."""
    contrast, kinds = EXAMPLE[1], (("K", "keys"), ("V", "values"), ("K and V", "both"))
    fig, axes = plt.subplots(1, len(SEEDS), figsize=(WIDTH, 1.95), sharey=True)
    for ax, seed in zip(axes, SEEDS, strict=True):
        joints = {one["name"]: one["mean"] for one in record("paths", seed, contrast)["m2"]["joints"]}
        cells(ax, np.array([[joints[f"L{layer}: {kind} of both heads at the shared verb"] for kind, _ in kinds] for layer in (3, 2, 1, 0)]), 8.5)
        ax.set_xticks(range(3), [word for _, word in kinds], fontsize=8.5)
        ax.set_yticks(range(4), [f"Layer {layer}" for layer in (3, 2, 1, 0)])
        ax.set_title(f"Seed {seed}", loc="left", fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=0.6)
    return save(fig, "key_against_value")


def path_grid() -> Path:
    """Every single key and value patch of the example grid, all heads."""
    rec = record("paths", *EXAMPLE)
    ex, original, counterfactual = rec["m2"], rec["pair0"]["original"]["tokens"], rec["pair0"]["counterfactual"]["tokens"]
    nodes = {(n["layer"], n["head"], n["kind"], n["position"]): n["mean"] for n in ex["nodes"] if n["depth"] == 0}
    heads = [(layer, head) for layer in (3, 2, 1, 0) for head in (1, 0)]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.35), sharey=True)
    for ax, kind, title in zip(axes, "kv", ("Key: how much tiger attends to the word", "Value: what is copied from the word"), strict=True):
        cells(ax, np.array([[nodes[(layer, head, kind, one["position"])] for one in ex["sources"]] for layer, head in heads]), 8.8)
        ax.set_xticks(range(len(ex["sources"])), [f"{original[one['position']]}\n{one['position']}\n{counterfactual[one['position_counterfactual']]}" for one in ex["sources"]], fontsize=8.5)
        ax.set_yticks(range(8), [f"L{layer}H{head}" for layer, head in heads])
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
    fig.tight_layout(w_pad=1)
    return save(fig, "path_grid")


def layer0_route() -> Path:
    """The layer 0 route beside the residual patches at the shared verb, every contrast and seed."""
    columns = ("route", "L0", "L1", "L2")
    fig, axes = plt.subplots(1, len(SEEDS), figsize=(WIDTH, 3.3), sharey=True)
    for ax, seed in zip(axes, SEEDS, strict=True):
        grids = json.loads((RESULTS / "layer0route" / f"seed{seed}.json").read_text())["grids"]
        rows = [grids[f"{contrast}_bare_adj_into_verb_offset0"] for contrast in CONTRAST_NAMES]
        cells(ax, np.array([[one["sets"]["v"]["mean"], *one["residual"]] if one["reported"] else [np.nan] * 4 for one in rows]), 7.6)
        ax.axvline(0.5, color=INK, lw=1.2)
        ax.set_xticks(range(4), columns, fontsize=8.5)
        ax.set_yticks(range(len(CONTRAST_NAMES)), CONTRAST_NAMES)
        ax.set_title(f"Seed {seed}", loc="left", fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=0.4)
    return save(fig, "layer0_route")


FIGURES = (residual_patch, residual_across, attention_arcs, headfinal_across, lambda: path_picture(43, "C3-trained", "L2H0", "path_picture_seed43"),
           lambda: path_picture(44, "C1", "L3H0", "path_picture_seed44"), key_against_value, path_grid, layer0_route)


def main(figures: Sequence[Any] = FIGURES) -> list[Path]:
    """Draw every picture."""
    with plt.rc_context(STYLE):
        return [draw() for draw in figures]


if __name__ == "__main__":
    print(*main(), sep="\n")
