"""Table 2: LogitDif of patching single attention heads, by part of speech (Sec 4.2).

Sec 4.2: "we patch each head individually and both heads simultaneously." Table 2: "Each table entry is the
LogitDif of patching each attention head individually or together (bold indicates LogitDif > 0.5)."

The table pools the prediction positions of the twelve frames of ``config.FRAMES`` (skeleton ``full``, 32 pairs
each) by the part of speech they predict. A cell is computed in two steps: per prediction position the mean of
LogitDif over the 32 pairs, then per part of speech the mean of those per-position means. The ``±`` is the
population standard deviation of the per-position means over the positions (``ddof=0``); it is neither a standard
error nor a spread over pairs. Numbers are printed by the rules of the heat maps (``residualpatching.heatmap``): two
decimals, never ``-0.00``, the spread only when it is not 0.00. Import-only; ``run_table2_head_patching.py`` is the
command.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from experiments.exp1migrationheads.config import (
    BOLD_ABOVE, FRAMES, FULL_SKELETON, HEAD_SET_TITLES, MIGRATION_LAYERS, N_PAIRS, TABLE2_ROWS,
)
from residualpatching import heatmap
from residualpatching.counterfactuals import pairs_for_frame
from residualpatching.heads import patch_heads
from residualpatching.metrics import LABELS, HeadPosition, PartOfSpeechRow, by_part_of_speech, head_positions

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

Positions = Mapping[int, Sequence[tuple[str, HeadPosition]]]
"""Layer -> the prediction positions of every frame at that layer, each with its frame id, in pooling order."""

Pooled = Mapping[int, Mapping[str, PartOfSpeechRow]]
"""Layer -> part of speech -> the pooled row (one half of a row of Table 2)."""

POSITION_COLUMNS: tuple[str, ...] = (
    "frame_id", "layer", "prediction_position", "predicts", "part_of_speech", "source_position", "source_token", "n_pairs",
    *(f"{statistic}_{head_set}" for head_set in HEAD_SET_TITLES for statistic in ("logit_dif", "logit_dif_std", "iia")), "label",
)
"""Columns of ``table2_positions.csv``: one row per frame, layer and prediction position."""


def patch_frames(bridge: TransformerBridge, frames: Sequence[str] = FRAMES) -> dict[int, list[tuple[str, HeadPosition]]]:
    """Single-head patching of the 32 pairs of every frame, reduced to one row per layer and prediction position.

    Parameters
    ----------
    bridge : TransformerBridge
        The paper's model (``residualpatching.model.load_bridge``).
    frames : Sequence[str]
        Frame ids, in pooling order.

    Returns
    -------
    dict[int, list[tuple[str, HeadPosition]]]
        :data:`Positions` for the layers of ``config.MIGRATION_LAYERS``.

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> positions = patch_frames(load_bridge(), ("F002",))  # about 5 s on 2 CPU threads  # doctest: +SKIP
    >>> [(frame_id, row.predicts, row.part_of_speech) for frame_id, row in positions[3]][:2]  # doctest: +SKIP
    [('F002', '10_these', 'determiner'), ('F002', '11_vain', 'adjective')]
    """
    positions: dict[int, list[tuple[str, HeadPosition]]] = {layer: [] for layer in MIGRATION_LAYERS}
    for frame_id in frames:
        result = patch_heads(bridge, pairs_for_frame(frame_id, FULL_SKELETON, N_PAIRS))
        for layer in MIGRATION_LAYERS:
            positions[layer] += [(frame_id, row) for row in head_positions(result, layer)]
    return positions


def pool(positions: Positions) -> dict[int, dict[str, PartOfSpeechRow]]:
    """Pool the prediction positions of each layer by part of speech.

    Parameters
    ----------
    positions : Positions

    Returns
    -------
    dict[int, dict[str, PartOfSpeechRow]]
        :data:`Pooled`.

    Raises
    ------
    RuntimeError
        When a prediction position is left out of the pooling because the model translates fewer than
        ``residualpatching.metrics.MIN_PAIRS`` of its pairs correctly. For the paper's model none is.

    Examples
    --------
    >>> def position(part_of_speech: str, both: float) -> HeadPosition:
    ...     return HeadPosition(8, "9_x", part_of_speech, 2, "2_x", 32, {"h0": 0.0, "h1": 0.0, "both": both}, {}, {}, "none")
    >>> pooled = pool({2: [("F002", position("noun", 0.8)), ("F009", position("noun", 0.9)), ("F009", position("verb", 0.7))]})
    >>> pooled[2]["noun"].n_positions, round(pooled[2]["noun"].logit_dif["both"], 2), round(pooled[2]["noun"].logit_dif_std["both"], 2)
    (2, 0.85, 0.05)
    """
    pooled = {layer: by_part_of_speech([row for _, row in rows]) for layer, rows in positions.items()}
    dropped = {(layer, row.part_of_speech): row.n_dropped for layer, rows in pooled.items() for row in rows.values() if row.n_dropped}
    if dropped:
        raise RuntimeError(f"prediction positions left out of the pooling (layer, part of speech) -> count: {dropped}")
    return pooled


def cell_text(mean: float, std: float) -> str:
    """A cell of Table 2 as plain text: the mean at two decimals, with the spread when it is not 0.00.

    Parameters
    ----------
    mean : float
        Mean LogitDif over the pooled positions.
    std : float
        Standard deviation over the pooled positions.

    Returns
    -------
    str
        The mean as ``heatmap.cell_text`` prints it (never ``-0.00``), followed by ``± std`` when the spread is at
        least ``heatmap.SPREAD_SHOWN_FROM``.

    Examples
    --------
    >>> cell_text(0.8897, 0.0397), cell_text(1.0015, 0.0036), cell_text(-0.0006, 0.0015), cell_text(-0.0175, 0.0199)
    ('0.89 ± 0.04', '1.00', '0.00', '-0.02 ± 0.02')
    """
    text = heatmap.cell_text(mean)
    return f"{text} ± {std:.2f}" if std >= heatmap.SPREAD_SHOWN_FROM else text


def is_bold(mean: float) -> bool:
    """Whether a cell of Table 2 is set in bold: its mean LogitDif exceeds ``config.BOLD_ABOVE``.

    Parameters
    ----------
    mean : float

    Returns
    -------
    bool

    Examples
    --------
    >>> is_bold(0.6626), is_bold(0.4486), is_bold(0.5)
    (True, False, False)
    """
    return mean > BOLD_ABOVE


def latex_cell(mean: float, std: float) -> str:
    """A cell of Table 2 in LaTeX math mode.

    Parameters
    ----------
    mean, std : float
        As in :func:`cell_text`.

    Returns
    -------
    str

    Examples
    --------
    >>> print(latex_cell(0.8897, 0.0397), latex_cell(0.1083, 0.0348), latex_cell(1.0006, 0.0012), latex_cell(-0.0175, 0.0199))
    $\\mathbf{0.89 \\pm 0.04}$ $0.11 \\pm 0.03$ $\\mathbf{1.00}$ $-0.02 \\pm 0.02$
    """
    body = cell_text(mean, std).replace("±", "\\pm")
    return f"$\\mathbf{{{body}}}$" if is_bold(mean) else f"${body}$"


def table_cells(pooled: Pooled) -> dict[str, list[tuple[float, float]]]:
    """The cells of Table 2 in reading order.

    Parameters
    ----------
    pooled : Pooled

    Returns
    -------
    dict[str, list[tuple[float, float]]]
        Part of speech, in the row order of ``config.TABLE2_ROWS`` -> ``(mean, standard deviation)`` for each layer
        of ``config.MIGRATION_LAYERS`` and, within a layer, each head set of ``config.HEAD_SET_TITLES``.

    Examples
    --------
    >>> row = PartOfSpeechRow("noun", 2, 0, {"h0": 0.2, "h1": 0.4, "both": 0.8}, {"h0": 0.02, "h1": 0.03, "both": 0.04}, {})
    >>> table_cells({layer: {part: row for part in TABLE2_ROWS} for layer in MIGRATION_LAYERS})["noun"]
    [(0.2, 0.02), (0.4, 0.03), (0.8, 0.04), (0.2, 0.02), (0.4, 0.03), (0.8, 0.04)]
    """
    return {part_of_speech: [(pooled[layer][part_of_speech].logit_dif[head_set], pooled[layer][part_of_speech].logit_dif_std[head_set])
                             for layer in MIGRATION_LAYERS for head_set in HEAD_SET_TITLES]
            for part_of_speech in TABLE2_ROWS}


def latex_table(pooled: Pooled) -> str:
    """Table 2 as a LaTeX ``tabular`` (needs ``booktabs``), in the presentation of the paper.

    Parameters
    ----------
    pooled : Pooled

    Returns
    -------
    str
        Rows in the order of ``config.TABLE2_ROWS``; ``±`` only where the spread is not 0.00; bold where the mean
        exceeds ``config.BOLD_ABOVE``.

    Examples
    --------
    >>> row = PartOfSpeechRow("x", 21, 0, {"h0": 0.0014, "h1": 1.0006, "both": 0.9992}, {"h0": 0.0011, "h1": 0.0012, "both": 0.0019}, {})
    >>> print(latex_table({layer: {part: row for part in TABLE2_ROWS} for layer in MIGRATION_LAYERS}).splitlines()[10])
        Relativizer & $0.00$ & $\\mathbf{1.00}$ & $\\mathbf{1.00}$ & $0.00$ & $\\mathbf{1.00}$ & $\\mathbf{1.00}$ \\\\
    """
    n_head_sets = len(HEAD_SET_TITLES)
    spans = [f"\\multicolumn{{{n_head_sets}}}{{c}}{{Layer {layer}}}" for layer in MIGRATION_LAYERS]
    rules = [f"\\cmidrule(lr){{{2 + i * n_head_sets}-{1 + (i + 1) * n_head_sets}}}" for i in range(len(MIGRATION_LAYERS))]
    lines = [
        "% Table 2. Generated by experiments/exp1migrationheads/run_table2_head_patching.py",
        f"% Model: the checkpoint the runner loaded (default: the paper's). {len(FRAMES)} frames, skeleton {FULL_SKELETON}, "
        f"{N_PAIRS} pairs per frame.",
        "% Cell: mean of LogitDif over the prediction positions of a part of speech (each position a mean over its pairs),",
        f"% \\pm the population standard deviation over those positions when it is not 0.00. Bold: mean > {BOLD_ABOVE}.",
        "\\begin{tabular}{l" + "c" * (n_head_sets * len(MIGRATION_LAYERS)) + "}",
        "    \\toprule",
        "    & " + " & ".join(spans) + " \\\\",
        "    " + "".join(rules),
        "    Part of speech & " + " & ".join(list(HEAD_SET_TITLES.values()) * len(MIGRATION_LAYERS)) + " \\\\",
        "    \\midrule",
    ]
    for part_of_speech, cells in table_cells(pooled).items():
        lines.append(f"    {TABLE2_ROWS[part_of_speech]} & " + " & ".join(latex_cell(mean, std) for mean, std in cells) + " \\\\")
    return "\n".join([*lines, "    \\bottomrule", "\\end{tabular}", ""])


def markdown_table(pooled: Pooled) -> str:
    """Table 2 in Markdown, followed by what the paper's table leaves out: unrounded values, position counts, labels.

    Parameters
    ----------
    pooled : Pooled

    Returns
    -------
    str
        First the table in the presentation of the paper (bold as ``**...**``). Then one row per part of speech and
        layer with the number of pooled prediction positions, the mean ± standard deviation at four decimals, and
        how many positions carry each label of ``residualpatching.metrics.head_label``.

    Examples
    --------
    >>> row = PartOfSpeechRow("x", 28, 0, {"h0": 0.8897, "h1": 0.1083, "both": 1.0015}, {"h0": 0.0397, "h1": 0.0348, "both": 0.0036},
    ...                       {"h0": 28, "h1": 0, "either": 0, "joint": 0, "none": 0})
    >>> page = markdown_table({layer: {part: row for part in TABLE2_ROWS} for layer in MIGRATION_LAYERS}).splitlines()
    >>> print(page[7])
    | Determiner | **0.89 ± 0.04** | 0.11 ± 0.03 | **1.00** | **0.89 ± 0.04** | 0.11 ± 0.03 | **1.00** |
    >>> print(page[22])
    | Determiner | 3 | 28 | 0.8897 ± 0.0397 | 0.1083 ± 0.0348 | 1.0015 ± 0.0036 | 28 | 0 | 0 | 0 | 0 |
    """
    headers = [f"Layer {layer} {title}" for layer in MIGRATION_LAYERS for title in HEAD_SET_TITLES.values()]
    lines = [
        "# Table 2: Migration Heads by part of speech", "",
        "Written by `run_table2_head_patching.py` for the checkpoint it loaded (default: the paper's): the "
        f"{len(FRAMES)} frames {', '.join(FRAMES)}; skeleton `{FULL_SKELETON}`; {N_PAIRS} pairs per frame. "
        "A cell is the mean of LogitDif over the "
        "prediction positions of a part of speech, each position being a mean over its pairs. The ± is the population standard "
        "deviation (`ddof=0`) over those positions, printed when it is not 0.00; it is not a standard error. "
        f"Bold: mean LogitDif > {BOLD_ABOVE}.", "",
        "| Part of speech | " + " | ".join(headers) + " |",
        "|---|" + "---|" * len(headers),
    ]
    for part_of_speech, cells in table_cells(pooled).items():
        texts = (f"**{cell_text(mean, std)}**" if is_bold(mean) else cell_text(mean, std) for mean, std in cells)
        lines.append(f"| {TABLE2_ROWS[part_of_speech]} | " + " | ".join(texts) + " |")
    lines += [
        "", "## Unrounded values, pooled positions and labels", "",
        "Positions: prediction positions pooled. Labels: how many of them the flip rate of the prediction "
        "(`residualpatching.metrics.head_label`) reads as moved by head 0 alone, by head 1 alone, by either head alone, only by "
        "both together (joint), or by neither.", "",
        "| Part of speech | Layer | Positions | " + " | ".join(HEAD_SET_TITLES.values()) + " | " + " | ".join(LABELS) + " |",
        "|---|---|---|" + "---|" * (len(HEAD_SET_TITLES) + len(LABELS)),
    ]
    for part_of_speech, title in TABLE2_ROWS.items():
        for layer in MIGRATION_LAYERS:
            row = pooled[layer][part_of_speech]
            values = (f"{row.logit_dif[head_set]:z.4f} ± {row.logit_dif_std[head_set]:.4f}" for head_set in HEAD_SET_TITLES)
            counts = (str(row.labels[label]) for label in LABELS)
            lines.append(f"| {title} | {layer} | {row.n_positions} | " + " | ".join(values) + " | " + " | ".join(counts) + " |")
    return "\n".join(lines) + "\n"


def write_positions(positions: Positions, path: Path) -> Path:
    """Write the per-position values that Table 2 pools as a CSV file.

    Parameters
    ----------
    positions : Positions
    path : Path
        Missing parent folders are created.

    Returns
    -------
    Path
        ``path``, with the columns :data:`POSITION_COLUMNS`: per head set the mean and the population standard
        deviation of LogitDif over the pairs and the fraction of pairs whose prediction flips (``iia``).

    Examples
    --------
    >>> import tempfile
    >>> row = HeadPosition(9, "10_these", "determiner", 1, "1_these", 32, {"h0": 0.9, "h1": 0.1, "both": 1.0},
    ...                    {"h0": 0.05, "h1": 0.04, "both": 0.0}, {"h0": 1.0, "h1": 0.0, "both": 1.0}, "h0")
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     print(write_positions({3: [("F002", row)]}, Path(tmp) / "table2_positions.csv").read_text().splitlines()[1])
    F002,3,9,10_these,determiner,1,1_these,32,0.900000,0.050000,1.000000,0.100000,0.040000,0.000000,1.000000,0.000000,1.000000,h0
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(POSITION_COLUMNS)
        for layer, rows in positions.items():
            for frame_id, row in rows:
                statistics = [f"{values[head_set]:.6f}" for head_set in HEAD_SET_TITLES
                              for values in (row.logit_dif, row.logit_dif_std, row.iia)]
                writer.writerow([frame_id, layer, row.prediction_position, row.predicts, row.part_of_speech, row.source_position,
                                 row.source_token, row.n_pairs, *statistics, row.label])
    return path
