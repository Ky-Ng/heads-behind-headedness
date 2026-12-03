"""The two-panel attention figure of Fig 7 (Sec 5): one head's attention among the head-initial tokens of one sentence.

Left panel: the attention matrix, queries as rows and keys as columns. Right panel: the same numbers drawn like a
dependency parse. The tokens stand in a row; a line runs from each query up and over to each key it attends to
and ends in an arrow at the key; attention of a token to itself is a circle to the right of the token.

The right panel does not select one key per token. It draws a line for every attention value of at least
:data:`MIN_ATTENTION`, with a width proportional to the value, so the weak cells of the matrix appear as thin
lines.

:func:`draw_attention` draws what it is given. The caller chooses the head and the sentence
(``attentionvis.patterns.head_initial_attention``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from jaxtyping import Float

from residualpatching import heatmap

MIN_ATTENTION: float = 0.02
"""A line is drawn in the right panel for attention at or above this value. Cells below it are white, or nearly
white, in the matrix. Not stated in the paper; the value of the research code."""

MAX_LINE_WIDTH: float = 4.0
"""Line width in points at attention 1. A line's width is ``MAX_LINE_WIDTH * attention``."""

BLUE: str = "#2a78d6"
"""Colour of the lines, arrow heads and circles of the right panel."""

COLOURS: tuple[str, ...] = ("#ffffff", *heatmap.COLOURS)
"""Stops of the colour map of the matrix, from attention 0 (white) to 1 (dark blue): the palette of the patching
heat maps of Figs 4, 9, 10 and 11 with white in front."""

TEXT: str = "#0b0b0b"
"""Colour of the words and axis labels."""

SECONDARY: str = "#52514e"
"""Colour of ``<bos>`` and of the word classes under the words."""

RULE: str = "#d9d8d3"
"""Colour of the grid of the matrix and of the box around each token."""

PANEL_GAP: float = 0.12
"""Horizontal space between the two panels as a fraction of the mean panel width (matplotlib's ``wspace``)."""

PNG_DPI: int = 200
"""Resolution of the PNG; the PDF written next to it is vector graphics."""


def edges(attention: Float[np.ndarray, "query key"]) -> list[tuple[int, int, float]]:
    """The lines of the right panel: every ``(query, key, attention)`` with attention of at least :data:`MIN_ATTENTION`.

    Parameters
    ----------
    attention : Float[np.ndarray, "query key"]
        Square; row and column 0 are ``<bos>``.

    Returns
    -------
    list[tuple[int, int, float]]
        Queries are the rows from 1 on (``<bos>`` is not a query), keys the columns ``0 .. query``; ordered by
        query, then key.

    Examples
    --------
    >>> edges(np.array([[1.0, 0.0, 0.0], [0.6, 0.4, 0.0], [0.99, 0.01, 0.0]]))
    [(1, 0, 0.6), (1, 1, 0.4), (2, 0, 0.99)]
    """
    return [(query, key, float(attention[query, key])) for query in range(1, attention.shape[0])
            for key in range(query + 1) if attention[query, key] >= MIN_ATTENTION]


def levels(spans: Sequence[tuple[int, int]]) -> list[int]:
    """The height level of each line, chosen so that two lines over a shared stretch of tokens never share a level.

    Shorter lines are placed first, each on the lowest level that is free over its stretch ``key .. query``. A
    line therefore lies above every shorter line under it.

    Parameters
    ----------
    spans : Sequence[tuple[int, int]]
        ``(query, key)`` of each line, ``key <= query``.

    Returns
    -------
    list[int]
        One level per line, 1 being the lowest. A line with ``query == key`` is drawn as a circle and gets level 0.

    Examples
    --------
    >>> levels([(2, 0), (1, 0), (4, 3), (3, 3)])
    [2, 1, 1, 0]
    """
    out, placed = [0] * len(spans), []
    for index in sorted(range(len(spans)), key=lambda i: (spans[i][0] - spans[i][1], spans[i][1])):
        query, key = spans[index]
        if query == key:
            continue
        taken = {level for other_query, other_key, level in placed if key < other_query and other_key < query}
        out[index] = next(level for level in range(1, len(spans) + 2) if level not in taken)
        placed.append((query, key, out[index]))
    return out


def panel_widths(n_tokens: int) -> tuple[float, float]:
    """Widths of the two panels in inches. Both grow with the sentence, so the words keep their size.

    Parameters
    ----------
    n_tokens : int
        Tokens shown, ``<bos>`` included.

    Returns
    -------
    tuple[float, float]
        ``(1.2 + 0.175 * n_tokens, 0.72 * n_tokens)``: the matrix panel, which is also the height of the figure,
        and the panel of lines.

    Examples
    --------
    Fig 7a shows six tokens.

    >>> matrix, lines = panel_widths(6)
    >>> round(matrix, 2), round(lines, 2)
    (2.25, 4.32)
    """
    return 1.2 + 0.175 * n_tokens, 0.72 * n_tokens


def draw_attention(attention: Float[np.ndarray, "query key"], words: Sequence[str], word_classes: Sequence[str],
                   path: Path, panel_gap: float = PANEL_GAP) -> Path:
    """Draw the two-panel figure of one head on one sentence and save it as PNG and PDF.

    Parameters
    ----------
    attention : Float[np.ndarray, "query key"]
        Square. Row ``q`` is the attention of token ``q`` to the tokens ``0 .. q``; row and column 0 are
        ``<bos>``. Row 0 and the cells above the diagonal are not drawn.
    words : Sequence[str]
        The tokens, ``<bos>`` first; one per row of ``attention``.
    word_classes : Sequence[str]
        The word class printed under each token (``attentionvis.labels.word_classes``); empty for ``<bos>``,
        which is then drawn in grey.
    path : Path
        Where the PNG goes; the PDF gets the same name with the suffix ``.pdf``. The folder must exist. The PDF
        carries no creation date, so drawing the same input twice gives the same two files.
    panel_gap : float
        Space between the panels (matplotlib's ``wspace``). For a short sentence both panels are narrow and the
        label of the colour bar runs into the right panel at the default; Fig 7a was drawn with 0.24.

    Returns
    -------
    Path
        ``path``.

    Examples
    --------
    >>> import tempfile
    >>> attention = np.array([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.05, 0.0, 0.95]])
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     out = draw_attention(attention, ("<bos>", "dogs", "nap"), ("", "noun", "verb"), Path(tmp) / "attention.png")
    ...     print(out.name, out.exists(), out.with_suffix(".pdf").exists())
    attention.png True True
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Circle, FancyBboxPatch, Polygon

    n = attention.shape[0]
    assert attention.shape == (n, n) and len(words) == n == len(word_classes), (attention.shape, len(words), len(word_classes))
    cmap = LinearSegmentedColormap.from_list("blue", COLOURS)
    matrix_width, lines_width = panel_widths(n)
    fig, (ax_matrix, ax_lines) = plt.subplots(1, 2, figsize=(matrix_width + lines_width, matrix_width), facecolor="white",
                                              gridspec_kw={"width_ratios": [matrix_width, lines_width], "wspace": panel_gap})

    # left: rows are queries, columns are keys; the cells above the diagonal (later keys) are masked
    shown = np.ma.masked_where(np.triu(np.ones_like(attention, bool), 1), attention)[1:]
    image = ax_matrix.imshow(shown, cmap=cmap, vmin=0, vmax=1, aspect="equal", extent=(-0.5, n - 0.5, n - 0.5, 0.5))
    ax_matrix.set_xticks(range(n), words, rotation=90, fontsize=8)
    ax_matrix.set_yticks(range(1, n), words[1:], fontsize=8)
    ax_matrix.xaxis.tick_top()
    ax_matrix.set_xticks(np.arange(-0.5, n), minor=True)
    ax_matrix.set_yticks(np.arange(0.5, n), minor=True)
    ax_matrix.grid(which="minor", color=RULE, lw=0.5)
    ax_matrix.tick_params(which="both", length=0)
    ax_matrix.set_ylabel("Query", color=TEXT)
    ax_matrix.set_xlabel("Key", color=TEXT)
    for edge in ax_matrix.spines.values():
        edge.set_color(RULE)
    bar = fig.colorbar(image, ax=ax_matrix, fraction=0.046, pad=0.03)
    bar.set_label("Attention", color=TEXT, fontsize=9)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)

    # right: the tokens in a row of boxes, the attention lines above them; one token is one unit wide
    box_height, level_height = 0.62, 0.3
    for i, (word, word_class) in enumerate(zip(words, word_classes)):
        ax_lines.add_patch(FancyBboxPatch((i - 0.44, 0.0), 0.88, box_height, boxstyle="round,pad=0,rounding_size=0.06",
                                          fc="white", ec=RULE, lw=1))
        ax_lines.text(i, 0.4 if word_class else 0.31, word, ha="center", va="center", fontsize=8.5,
                      color=TEXT if word_class else SECONDARY)
        ax_lines.text(i, 0.15, word_class, ha="center", va="center", fontsize=7, color=SECONDARY)
    highest = box_height
    drawn = edges(attention)
    level = levels([(query, key) for query, key, _ in drawn])
    for (query, key, value), line_level in sorted(zip(drawn, level), key=lambda item: item[0][2]):  # strongest on top
        width = MAX_LINE_WIDTH * value
        if query == key:  # to the right of the lines that leave the token
            ax_lines.add_patch(Circle((query + 0.21, box_height + 0.15), 0.15, fc="none", ec=BLUE, lw=width))
            continue
        y = box_height + 0.3 + level_height * line_level
        highest = max(highest, y)
        # the line arrives left of the key's centre, where no line leaves; the arrow head widens with the attention
        x_key, tip = key - 0.12, 0.03 + 0.05 * value
        ax_lines.plot([query, query, x_key, x_key], [box_height, y, y, box_height + tip], color=BLUE, lw=width,
                      solid_joinstyle="miter", solid_capstyle="butt")
        ax_lines.add_patch(Polygon([(x_key, box_height), (x_key - tip, box_height + 2 * tip), (x_key + tip, box_height + 2 * tip)],
                                   closed=True, fc=BLUE, ec="none"))
    ax_lines.set_xlim(-0.6, n - 0.4)
    ax_lines.set_ylim(-0.05, highest + 0.15)
    ax_lines.set_aspect("equal")
    ax_lines.set_xticks([])
    ax_lines.set_yticks([])
    for edge in ax_lines.spines.values():
        edge.set_visible(False)
    ax_lines.set_xlabel("Head-Initial Tokens", color=TEXT, fontsize=11, labelpad=8)

    fig.savefig(path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    return path
