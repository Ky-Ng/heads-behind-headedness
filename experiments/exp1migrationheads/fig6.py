"""Fig 6: the LogitDif of each Migration Head along one head-final sentence (Sec 4.2).

Fig 6: "We track contribution of each Migration Head over the sequence dimension which illustrates the dynamics of
how the Migration Heads collaborate over the course of the translation."

One panel per layer (layer 3 above layer 2), one point per prediction position of the frame F007. A point is the
mean of LogitDif over the frame's 32 pairs when head 0, head 1 or both heads of the layer are patched at that
position; its error bar is the population standard deviation over the pairs. The background of a position is
coloured by the class of the word it predicts. The words under the x axis are a hand-written example of the frame
(``config.FIG6_ORIGINAL``, ``config.FIG6_COUNTERFACTUAL``), not the patched pairs. Import-only;
``run_fig6_head_patching.py`` is the command.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from experiments.exp1migrationheads.config import (
    FIG6_COUNTERFACTUAL, FIG6_FONT_SIZES, FIG6_FRAME, FIG6_ORIGINAL, FIG6_PANELS, FIG6_SIZE, FIG6_SKELETON, FIG6_TITLE,
    FIG6_Y_LIMITS, FIG6_Y_TICKS, HEAD_SET_TITLES, LINE_SHIFT, LINES, N_PAIRS, WORD_CLASSES,
)
from residualpatching.counterfactuals import pairs_for_frame
from residualpatching.heads import patch_heads
from residualpatching.heatmap import PNG_DPI
from residualpatching.metrics import HeadPosition, head_positions

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

Rows = Mapping[int, Sequence[HeadPosition]]
"""Layer -> one row per prediction position of the frame, in sentence order."""

VALUE_COLUMNS: tuple[str, ...] = (
    "layer", "output_index", "prediction_position", "part_of_speech", "source_position", "example_original",
    "example_counterfactual", "n_pairs",
    *(f"{statistic}_{head_set}" for head_set in HEAD_SET_TITLES for statistic in ("logit_dif", "logit_dif_std")),
)
"""Columns of ``fig6_values.csv``: one row per panel and point of the x axis."""


def patch_frame(bridge: TransformerBridge) -> dict[int, list[HeadPosition]]:
    """Single-head patching of the 32 pairs of the frame of Fig 6, reduced to one row per layer and prediction position.

    Parameters
    ----------
    bridge : TransformerBridge
        The paper's model (``residualpatching.model.load_bridge``).

    Returns
    -------
    dict[int, list[HeadPosition]]
        :data:`Rows` for the layers of ``config.FIG6_PANELS``.

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> rows = patch_frame(load_bridge())  # about 5 s on 2 CPU threads  # doctest: +SKIP
    >>> [row.part_of_speech for row in rows[3]]  # doctest: +SKIP
    ['determiner', 'determiner', 'noun', 'verb', 'relativizer', 'noun', 'determiner', 'noun', 'verb']
    """
    result = patch_heads(bridge, pairs_for_frame(FIG6_FRAME, FIG6_SKELETON, N_PAIRS))
    return {layer: head_positions(result, layer) for layer in FIG6_PANELS}


def word_class(part_of_speech: str) -> str:
    """The word class of a part of speech, a key of ``config.WORD_CLASSES``.

    Parameters
    ----------
    part_of_speech : str
        A value of ``residualpatching.sites.PARTS_OF_SPEECH``.

    Returns
    -------
    str
        ``"determiner"``, ``"relativizer"``, or ``"content"`` for nouns, verbs, adjectives and adverbs.

    Examples
    --------
    >>> word_class("determiner"), word_class("relativizer"), word_class("verb")
    ('determiner', 'relativizer', 'content')
    """
    return part_of_speech if part_of_speech in ("determiner", "relativizer") else "content"


def example_words(row: HeadPosition) -> tuple[str, str]:
    """The example words shown under one point of the x axis.

    Parameters
    ----------
    row : HeadPosition

    Returns
    -------
    tuple[str, str]
        The words of ``config.FIG6_ORIGINAL`` and ``config.FIG6_COUNTERFACTUAL`` at the head-initial source
        position of the word the row's position predicts.

    Examples
    --------
    Position 14 of F007 predicts the relativizer, whose source is head-initial position 3.

    >>> example_words(HeadPosition(14, "15_which", "relativizer", 3, "3_which", 32, {}, {}, {}, "h1"))
    ('who', 'which')
    """
    return FIG6_ORIGINAL[row.source_position - 1], FIG6_COUNTERFACTUAL[row.source_position - 1]


def draw_figure(rows: Rows, path: Path) -> Path:
    """Draw Fig 6 and save it as PNG and PDF.

    Parameters
    ----------
    rows : Rows
        Rows of every layer of ``config.FIG6_PANELS``; all layers describe the same positions.
    path : Path
        The PNG, at the resolution of the heat maps (``heatmap.PNG_DPI``); the PDF is written next to it. Missing
        parent folders are created. The PDF carries no creation date, so drawing the same rows twice gives the same
        two files.

    Returns
    -------
    Path
        ``path``.

    Examples
    --------
    >>> import tempfile
    >>> def row(position: int, part_of_speech: str, source: int, value: float) -> HeadPosition:
    ...     return HeadPosition(position, f"{position + 1}_x", part_of_speech, source, f"{source}_x", 32,
    ...                         {"h0": value / 4, "h1": value / 2, "both": value}, {"h0": 0.02, "h1": 0.03, "both": 0.04}, {}, "joint")
    >>> points = [row(10, "determiner", 1, 0.0), row(11, "relativizer", 3, 1.0), row(12, "noun", 2, 0.8)]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     out = draw_figure({3: points, 2: points}, Path(tmp) / "fig6_head_patching.png")
    ...     print(out.name, out.exists(), out.with_suffix(".pdf").exists())
    fig6_head_patching.png True True
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.transforms import offset_copy

    sizes = FIG6_FONT_SIZES
    positions = rows[FIG6_PANELS[-1]]
    x = np.arange(len(positions))
    shifts = {head_set: LINE_SHIFT * (index - 1) for index, head_set in enumerate(LINES)}
    fig, axes = plt.subplots(len(FIG6_PANELS), 1, figsize=FIG6_SIZE, sharex=True, facecolor="white", gridspec_kw={"hspace": 0.12})
    fig.subplots_adjust(top=0.80)
    handles = []
    for ax, layer in zip(axes, FIG6_PANELS):
        for xi, row in zip(x, rows[layer]):
            ax.axvspan(xi - 0.5, xi + 0.5, color=WORD_CLASSES[word_class(row.part_of_speech)][1], lw=0, zorder=0)
        for head_set, line in LINES.items():
            mean = np.array([row.logit_dif[head_set] for row in rows[layer]])
            std = np.array([row.logit_dif_std[head_set] for row in rows[layer]])
            handle = ax.errorbar(x + shifts[head_set], mean, yerr=std, color="black", lw=line.width, ms=5, capsize=0, elinewidth=1,
                                 alpha=0.95, ls=line.style, marker=line.marker, mfc=line.marker_face, mec="black")
            if ax is axes[0]:  # the lines look the same in every panel: one legend entry per head set
                handles.append(handle)
        ax.axhline(0, color="#b7b6b0", lw=0.8, zorder=1)
        ax.set_ylim(*FIG6_Y_LIMITS)
        ax.set_yticks(list(FIG6_Y_TICKS))
        ax.set_ylabel("Logit Diff", color="black", fontsize=sizes["axis_label"])
        ax.grid(axis="y", color="white", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        ax.tick_params(axis="y", labelsize=sizes["y_ticks"])
        ax.text(1.01, 0.5, f"Layer {layer}", transform=ax.transAxes, rotation=270, ha="left", va="center", color="black",
                fontsize=sizes["layer"], fontweight="normal")
    bottom = axes[-1]
    bottom.set_xlim(-0.5, len(positions) - 0.5)
    bottom.set_xticks(x)
    bottom.set_xticklabels(["\n".join((str(row.prediction_position + 1), *example_words(row))) for row in positions],
                           fontsize=sizes["x_ticks"])
    bottom.set_xlabel("Head-Final Tokens", color="black", fontsize=sizes["axis_label"])
    pad = bottom.xaxis.get_major_ticks()[0].get_pad()  # the tick labels sit this many points below the axis (tick length 0)
    bottom.text(-0.6, 0, "Index\nOriginal\nCounterf.", ha="right", va="top", fontsize=sizes["row_names"], color="black",
                fontweight="normal", transform=offset_copy(bottom.get_xaxis_transform(), fig=fig, y=-pad, units="points"))
    handles += [Patch(facecolor=colour, edgecolor="none") for _, colour in WORD_CLASSES.values()]
    labels = [line.label for line in LINES.values()] + [name for name, _ in WORD_CLASSES.values()]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.805), ncol=len(handles), frameon=False,
               fontsize=sizes["legend"], handlelength=2.0, columnspacing=1.4, handletextpad=0.5)
    fig.suptitle(FIG6_TITLE, y=0.965, fontsize=sizes["title"], color="black")
    fig.text(0.5, 0.895, f'Head-Initial string: "{" ".join(FIG6_ORIGINAL)}"', ha="center", va="center", fontsize=sizes["subtitle"],
             color="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    return path


def write_values(rows: Rows, path: Path) -> Path:
    """Write the points and error bars of Fig 6 as a CSV file.

    Parameters
    ----------
    rows : Rows
    path : Path
        Missing parent folders are created.

    Returns
    -------
    Path
        ``path``, with the columns :data:`VALUE_COLUMNS`. ``output_index`` is the number under the x axis: the
        position of the predicted token, ``prediction_position + 1``. Per head set, ``logit_dif`` is the mean over
        the pairs and ``logit_dif_std`` their population standard deviation.

    Examples
    --------
    >>> import tempfile
    >>> row = HeadPosition(14, "15_which", "relativizer", 3, "3_which", 32, {"h0": 0.001, "h1": 1.0, "both": 1.0},
    ...                    {"h0": 0.002, "h1": 0.002, "both": 0.001}, {}, "h1")
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     print(write_values({2: [row]}, Path(tmp) / "fig6_values.csv").read_text().splitlines()[1])
    2,15,14,relativizer,3,who,which,32,0.001000,0.002000,1.000000,0.002000,1.000000,0.001000
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(VALUE_COLUMNS)
        for layer, positions in rows.items():
            for row in positions:
                statistics = [f"{values[head_set]:.6f}" for head_set in HEAD_SET_TITLES for values in (row.logit_dif, row.logit_dif_std)]
                writer.writerow([layer, row.prediction_position + 1, row.prediction_position, row.part_of_speech, row.source_position,
                                 *example_words(row), row.n_pairs, *statistics])
    return path
