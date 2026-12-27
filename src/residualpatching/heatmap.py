"""The heat map of every residual-stream patching figure of the paper: Fig 4 (toy model) and Figs 9, 10, 11 (Gemma).

One function, :func:`draw_heatmap`, draws LogitDif (Sec 3.3) as a grid of patch layers (rows, bottom to top) by patch
positions (columns). A column is one token position of the prompt; under it stand its index, the original token and
the counterfactual token. The last column that carries values is the prediction position: the position whose
next-token logits are scored. Positions after it cannot influence it (causal attention), so they are drawn as a grey
band with their tokens but without values.

The caller passes exactly what is shown: values for the patched columns, labels for every column. No column is
dropped inside the function.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from jaxtyping import Float

COLOURS: tuple[str, ...] = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281", "#0d366b")
"""Stops of the sequential colour map, from LogitDif 0 (light blue) to 1 (dark blue); the palette of Figs 4, 9, 10, 11."""

GREY: str = "#f0efec"
"""Colour of the band over the columns after the prediction position."""

SPREAD_SHOWN_FROM: float = 0.005
"""A cell's spread is printed under its mean when it is at least this, i.e. when it is not 0.00 at two decimals."""

WHITE_TEXT_ABOVE: float = 0.55
"""Cell text is white on cells whose mean exceeds this (the dark half of the colour map), black otherwise."""

COLOUR_BAR_LABEL: str = "LogDif"
"""Label of the colour bar as printed in the paper's figures (the text of the paper writes LogitDif)."""

PNG_DPI: int = 200
"""Resolution of the PNG; the PDF written next to it is vector graphics."""


def figure_size(n_sites: int, n_columns: int) -> tuple[float, float]:
    """Width and height of the figure in inches: a fixed cell size plus room for the labels.

    Parameters
    ----------
    n_sites : int
        Rows of the heat map.
    n_columns : int
        Drawn columns, the grey ones included.

    Returns
    -------
    tuple[float, float]
        ``(0.62 * n_columns + 1.6, 0.42 * n_sites + 1.2)``.

    Examples
    --------
    Fig 9 has 35 rows (embedding and 34 layers) and 10 columns.

    >>> width, height = figure_size(35, 10)
    >>> round(width, 2), round(height, 2)
    (7.8, 15.9)
    """
    return 0.62 * n_columns + 1.6, 0.42 * n_sites + 1.2


def cell_text(value: float) -> str:
    """A cell's mean at two decimals, never ``-0.00``.

    Parameters
    ----------
    value : float

    Returns
    -------
    str

    Examples
    --------
    >>> cell_text(0.8251), cell_text(-0.004), cell_text(-0.02)
    ('0.83', '0.00', '-0.02')
    """
    return f"{abs(value) if abs(value) < 0.005 else value:.2f}"


def draw_heatmap(values: Float[np.ndarray, "site patched"], spread: Float[np.ndarray, "site patched"],
                 original: Sequence[str], counterfactual: Sequence[str], path: Path, row_labels: Sequence[str],
                 title: str | None = None, column_indices: Sequence[int] | None = None) -> Path:
    """Draw one residual-stream patching heat map and save it as PNG and PDF.

    Parameters
    ----------
    values : Float[np.ndarray, "site patched"]
        Mean LogitDif over the pairs. Rows are patch sites from the bottom of the figure to the top. Columns are the
        patched positions in prompt order, the last one being the prediction position. Every value is finite
        (asserted).
    spread : Float[np.ndarray, "site patched"]
        Spread of LogitDif over the pairs, in the shape of ``values``, finite. It is printed as ``±0.03`` under the
        mean of every cell where it is at least :data:`SPREAD_SHOWN_FROM`. Both callers of the paper pass the
        population standard deviation over the pairs (``np.nanstd`` / ``ndarray.std``, ``ddof=0``), not a standard
        error.
    original, counterfactual : Sequence[str]
        Tokens of the original and of the counterfactual prompt, one per drawn column: first the ``patched`` columns
        of ``values``, then the positions after the prediction position. The two have the same length, at least
        ``patched``. The extra columns are the grey band.
    path : Path
        Where the PNG goes; the PDF gets the same name with the suffix ``.pdf``. The folder must exist. The PDF
        carries no creation date, so drawing the same input twice gives the same two files.
    row_labels : Sequence[str]
        One label per row of ``values``, bottom to top (``residualpatching.hf_patch.site_names``).
    title : str, optional
        Printed above the heat map.
    column_indices : sequence of int, optional
        The number printed over each column. Default: 1, 2, ... (the head-initial positions when ``<bos>`` is left out).

    Returns
    -------
    Path
        ``path``.

    Notes
    -----
    What the two callers of the paper pass.

    Toy model, Fig 4. The sequence is ``<bos> ENGLISH <sep> ZAPANESE`` and position ``p`` predicts token ``p + 1``.
    With ``grid`` and ``std`` of shape ``[site, position]`` over every position of the sequence (``<bos>`` at 0, NaN
    after the prediction position), ``sequence_original`` / ``sequence_counterfactual`` the token sequences with
    ``<bos>``, and ``p`` the prediction position, the call is::

        draw_heatmap(grid[:, 1:p + 1], std[:, 1:p + 1], sequence_original[1:], sequence_counterfactual[1:],
                     path, row_labels, title)

    So ``<bos>`` is left out, the value columns are positions ``1 .. p``, and the labels run to the end of the
    sequence, which makes positions ``p + 1 ..`` the grey band. The column index printed under a column is then the
    position in the sequence.

    Gemma, Figs 9-11. The value columns are the English words, the prefilled answer tokens and the prediction
    position; the labels have one more entry, the token being predicted, which is the single grey column.

    Examples
    --------
    Two patch sites, three patched positions, and two later positions that are greyed.

    >>> import tempfile
    >>> values = np.array([[1.0, 0.0, 0.0], [0.17, 0.0, 0.83]])
    >>> spread = np.array([[0.0, 0.0, 0.0], [0.03, 0.0, 0.03]])
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     out = draw_heatmap(values, spread, ("the", "dog", "<sep>", "the", "dog"), ("this", "cat", "<sep>", "this", "cat"),
    ...                        Path(tmp) / "heatmap.png", ("Embedding", "Layer 0"), title="Example")
    ...     print(out.name, out.exists(), out.with_suffix(".pdf").exists())
    heatmap.png True True
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    n_sites, n_patched = values.shape
    n_columns = len(original)
    assert spread.shape == values.shape, (spread.shape, values.shape)
    assert len(counterfactual) == n_columns >= n_patched, (len(counterfactual), n_columns, n_patched)
    assert len(row_labels) == n_sites, (len(row_labels), n_sites)
    assert np.isfinite(values).all() and np.isfinite(spread).all(), "values and spread must be finite"
    cmap = LinearSegmentedColormap.from_list("seq", list(COLOURS))
    fig, ax = plt.subplots(figsize=figure_size(n_sites, n_columns), facecolor="white")
    # The image runs under the grey band with LogitDif 0 there. The band hides it, but the paper's PDF files hold the
    # image at this width, and a PDF drawn here has the same page content only when the image has it too.
    image = np.zeros((n_sites, n_columns))
    image[:, :n_patched] = values
    ax.imshow(image, cmap=cmap, vmin=0, vmax=1, aspect="auto", origin="lower")
    for site in range(n_sites):
        for column in range(n_patched):
            mean, sd = values[site, column], spread[site, column]
            colour, with_spread = "white" if mean > WHITE_TEXT_ABOVE else "black", sd >= SPREAD_SHOWN_FROM
            # origin="lower": +y is up, so the mean moves up to make room for the spread under it
            ax.text(column, site + 0.12 * with_spread, cell_text(mean), ha="center", va="center", fontsize=7, color=colour)
            if with_spread:
                ax.text(column, site - 0.2, f"±{sd:.2f}", ha="center", va="center", fontsize=6, color=colour)
    ax.axvspan(n_patched - 0.5, n_columns - 0.5, color=GREY, zorder=2)
    ax.set_xlim(-0.5, n_columns - 0.5)
    ax.set_xticks([-0.5, *range(n_columns)])  # the tick on the left edge names the two token lines
    ax.set_xticklabels([" \nOriginal\nCounterfactual"]
                       + [f"{index}\n{o}\n{c}" for index, (o, c) in zip(column_indices if column_indices is not None else range(1, n_columns + 1), zip(original, counterfactual))],
                       fontsize=7)
    ax.get_xticklabels()[0].set_ha("right")
    ax.set_yticks(range(n_sites))
    ax.set_yticklabels(row_labels, fontsize=8)
    if title is not None:
        ax.set_title(title, fontsize=10, color="black")
    ax.set_xlabel("Patch Position", color="black")
    ax.set_ylabel("Patch Layer", color="black")
    ax.tick_params(length=0)
    for edge in ax.spines.values():
        edge.set_visible(False)
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), ax=ax, fraction=0.025, pad=0.01)
    bar.set_label(COLOUR_BAR_LABEL, color="black")
    bar.outline.set_visible(False)
    fig.savefig(path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    return path
