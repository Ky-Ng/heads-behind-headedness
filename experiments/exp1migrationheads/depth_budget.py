"""The depth budget of each part of speech, and the absence of backup positions (Sec 4.1, text without a figure).

Sec 4.1: "Each part of speech has its own 'depth budget'. Specifically, determiners migrate only at layer 3 [...],
relativizers migrate completely at layer 2 [...], and content words such as nouns, verbs, adjectives, and adverbs
migrate mostly by layer 2 and completely by layer 3. [...] Patching the head-initial residual stream after the
depth-budget [...] results in LogitDif = 0 [...]. Meanwhile, patching the head-final residual stream too early
[...] for all parts of speech also results in LogitDif = 0 [...]. Interestingly, the residual stream patching also
reveals that there are no downstream positions with copies of the source token ('backup positions')".

Fig 4 shows this for four prediction positions of two frames without adjectives or adverbs. This module makes
the same residual-stream patching run on the twelve frames of ``config.FRAMES`` with every optional slot filled
(skeleton ``full``, 32 pairs each) and reduces it to one row per prediction position: where the word arrives,
where it has left its source, LogitDif at the prediction position and at the source position per layer, and
whether any third position carries the word. Import-only; ``run_depth_budget.py`` is the command.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from experiments.exp1migrationheads.config import FRAMES, FULL_SKELETON, N_PAIRS, TABLE2_ROWS
from experiments.exp1migrationheads.fig4 import patch_frame
from grammar.constructions import construction_label
from grammar.frames import frame
from residualpatching.hf_patch import site_names
from residualpatching.metrics import ResidualPosition, logit_dif, mean_std_over_pairs, residual_positions
from residualpatching.patch import ResidualPatchResult

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge


@dataclass(frozen=True)
class DepthBudgetRow:
    """What the residual-stream grid of a frame says about one of its prediction positions.

    Parameters
    ----------
    frame_id : str
    summary : ResidualPosition
        The position, the word it predicts and its part of speech, its source position, the first site at which
        patching the prediction position flips the prediction (migration site), the first site at which patching
        the source position no longer does (source release site), and whether any other position does (stored copy).
    at_prediction : Mapping[str, float]
        Site label (``Embedding``, ``Layer 0``, ...) -> mean LogitDif over the pairs when the prediction position
        itself is patched at that site: the last value column of a panel of Fig 4.
    at_source : Mapping[str, float]
        Site label -> mean LogitDif over the pairs when the source position is patched at that site: the dark
        column on the left of a panel of Fig 4.
    elsewhere : float
        Largest absolute mean LogitDif over all sites and all patched positions other than these two.

    Examples
    --------
    >>> summary = ResidualPosition(10, "11_rescues", "verb", 3, "3_rescues", "Layer 2", "Layer 2", "no", 0, 1.0)
    >>> row = DepthBudgetRow("F002", summary, {"Layer 1": 0.0, "Layer 2": 0.83}, {"Layer 1": 1.0, "Layer 2": 0.17}, 0.01)
    >>> row.summary.part_of_speech, row.at_prediction["Layer 2"]
    ('verb', 0.83)
    """

    frame_id: str
    summary: ResidualPosition
    at_prediction: Mapping[str, float]
    at_source: Mapping[str, float]
    elsewhere: float


def position_rows(result: ResidualPatchResult) -> list[DepthBudgetRow]:
    """One row per prediction position of a residual-stream grid.

    Parameters
    ----------
    result : ResidualPatchResult

    Returns
    -------
    list[DepthBudgetRow]
        In the order of ``result.prediction_positions``. LogitDif is averaged over all pairs.

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> row = position_rows(patch_frame(load_bridge(), "F002"))[4]  # the matrix verb, Fig 4c  # doctest: +SKIP
    >>> row.summary.predicts, row.summary.migration_site, row.summary.stored_copy  # doctest: +SKIP
    ('11_rescues', 'Layer 2', 'no')
    >>> {site: round(value, 2) for site, value in row.at_prediction.items()}  # doctest: +SKIP
    {'Embedding': 0.0, 'Layer 0': 0.0, 'Layer 1': 0.0, 'Layer 2': 0.83, 'Layer 3': 1.0}
    >>> {site: round(value, 2) for site, value in row.at_source.items()}  # doctest: +SKIP
    {'Embedding': 1.0, 'Layer 0': 1.0, 'Layer 1': 1.0, 'Layer 2': 0.17, 'Layer 3': 0.0}
    """
    mean, _ = mean_std_over_pairs(logit_dif(result))  # [site, position, prediction]
    labels = site_names(len(result.sites) - 1)  # the sites are the embedding, then the output of each layer
    rows = []
    for k, summary in enumerate(residual_positions(result)):
        own, source = summary.prediction_position, summary.source_position
        others = [position for position in range(own + 1) if position not in (own, source)]
        rows.append(DepthBudgetRow(
            frame_id=result.frame_id,
            summary=summary,
            at_prediction={label: float(mean[s, own, k]) for s, label in enumerate(labels)},
            at_source={label: float(mean[s, source, k]) for s, label in enumerate(labels)},
            elsewhere=float(np.abs(mean[:, others, k]).max()),
        ))
    return rows


def patch_frames(bridge: TransformerBridge, frames: Sequence[str] = FRAMES) -> list[DepthBudgetRow]:
    """Residual-stream patching of the 32 pairs of every frame under the skeleton ``full``, reduced to rows.

    Only the rows are kept: the grid of a frame holds the logits of every patched run (up to 240 MB for F101) and
    is dropped before the next frame is run.

    Parameters
    ----------
    bridge : TransformerBridge
        The paper's model (``residualpatching.model.load_bridge``).
    frames : Sequence[str]
        Frame ids.

    Returns
    -------
    list[DepthBudgetRow]
        The rows of every frame, frame by frame.

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> rows = patch_frames(load_bridge(), ("F001",))  # about 2 s on 2 CPU threads  # doctest: +SKIP
    >>> [(row.summary.predicts, row.summary.part_of_speech, row.summary.migration_site) for row in rows]  # doctest: +SKIP
    [('7_these', 'determiner', 'Layer 3'), ('8_odd', 'adjective', 'Layer 2'), ('9_pigs', 'noun', 'Layer 2'), ('10_boldly', 'adverb', 'Layer 3'), ('11_dance', 'verb', 'Layer 2')]
    """
    return [row for frame_id in frames for row in position_rows(patch_frame(bridge, frame_id, FULL_SKELETON))]


def tally(values: Sequence[str]) -> str:
    """How often each value occurs, as text.

    Parameters
    ----------
    values : Sequence[str]

    Returns
    -------
    str
        ``value: count`` pairs in alphabetical order of the values, separated by commas.

    Examples
    --------
    >>> tally(["Layer 2", "Layer 3", "Layer 2"]), tally(["no", "no"])
    ('Layer 2: 2, Layer 3: 1', 'no: 2')
    """
    return ", ".join(f"{value}: {count}" for value, count in sorted(Counter(values).items()))


def spread_text(values: Sequence[float]) -> str:
    """The mean and the range of some per-position values, as text.

    Parameters
    ----------
    values : Sequence[float]

    Returns
    -------
    str
        ``mean [min, max]`` at three decimals, never ``-0.000``.

    Examples
    --------
    >>> spread_text([0.8, 0.9, 0.7]), spread_text([-0.0001, 0.0002])
    ('0.800 [0.700, 0.900]', '0.000 [0.000, 0.000]')
    """
    return f"{float(np.mean(values)):z.3f} [{min(values):z.3f}, {max(values):z.3f}]"


def by_site_table(groups: Mapping[str, Sequence[DepthBudgetRow]], values: Callable[[DepthBudgetRow], Mapping[str, float]]) -> list[str]:
    """A Markdown table of LogitDif per part of speech (rows) and patched site (columns).

    Parameters
    ----------
    groups : Mapping[str, Sequence[DepthBudgetRow]]
        Row label -> the prediction positions pooled in that row.
    values : Callable[[DepthBudgetRow], Mapping[str, float]]
        Which LogitDif of a position to tabulate: ``at_prediction`` or ``at_source``.

    Returns
    -------
    list[str]
        The lines of the table. A cell is :func:`spread_text` over the positions of the row.

    Examples
    --------
    >>> summary = ResidualPosition(10, "11_rescues", "verb", 3, "3_rescues", "Layer 2", "Layer 2", "no", 0, 1.0)
    >>> rows = [DepthBudgetRow("F002", summary, {"Layer 2": value}, {}, 0.0) for value in (0.8, 0.9)]
    >>> print("\\n".join(by_site_table({"Verb": rows}, lambda row: row.at_prediction)))
    | Part of speech | Positions | Layer 2 |
    |---|---|---|
    | Verb | 2 | 0.850 [0.800, 0.900] |
    """
    sites = list(values(next(iter(groups.values()))[0]))
    lines = ["| Part of speech | Positions | " + " | ".join(sites) + " |", "|---|---|" + "---|" * len(sites)]
    for label, rows in groups.items():
        cells = (spread_text([values(row)[site] for row in rows]) for site in sites)
        lines.append(f"| {label} | {len(rows)} | " + " | ".join(cells) + " |")
    return lines


def summary_markdown(rows: Sequence[DepthBudgetRow]) -> str:
    """The depth-budget summary as a Markdown page: the prediction positions pooled by part of speech.

    Parameters
    ----------
    rows : Sequence[DepthBudgetRow]
        Rows of several frames (:func:`patch_frames`).

    Returns
    -------
    str
        Four tables: where each part of speech migrates and is released; LogitDif when the prediction position is
        patched, per site; LogitDif when the source position is patched, per site; other positions.

    Examples
    --------
    >>> summary = ResidualPosition(10, "11_rescues", "verb", 3, "3_rescues", "Layer 2", "Layer 2", "no", 0, 1.0)
    >>> page = summary_markdown([DepthBudgetRow("F002", summary, {"Layer 2": 0.83}, {"Layer 2": 0.17}, 0.01)])
    >>> print(page.splitlines()[10])
    | Verb | 1 | Layer 2: 1 | Layer 2: 1 |
    >>> print(page.splitlines()[-1])
    | Verb | 1 | 0 | 0.010 | 100.000% |
    """
    groups = {title: [row for row in rows if row.summary.part_of_speech == part_of_speech] for part_of_speech, title in TABLE2_ROWS.items()}
    groups = {title: group for title, group in groups.items() if group}
    frames = list(dict.fromkeys(row.frame_id for row in rows))
    lines = [
        "# Depth budget and backup positions (Sec 4.1)", "",
        "Written by `run_depth_budget.py`: residual-stream patching of the checkpoint it loaded (default: the paper's); the "
        f"{len(frames)} frames {', '.join(frames)}; skeleton `{FULL_SKELETON}`; {N_PAIRS} pairs per frame; {len(rows)} prediction "
        "positions. "
        "Every prediction position is first averaged over its pairs; a cell with brackets is the mean over the prediction "
        "positions of a part of speech with their [smallest, largest] value. The per-position rows are in "
        "`depth_budget_positions.csv`.", "",
        "## Where each part of speech migrates", "",
        "Migration site: the first site at which patching the prediction position makes at least half of the pairs predict "
        "the counterfactual's token. Source released at: the first site at which patching the source position no longer does. "
        "A site is the output of a layer. Cells count prediction positions.", "",
        "| Part of speech | Positions | Migration site | Source released at |", "|---|---|---|---|",
    ]
    for title, group in groups.items():
        lines.append(f"| {title} | {len(group)} | {tally([row.summary.migration_site for row in group])} "
                     f"| {tally([row.summary.source_release_site for row in group])} |")
    lines += ["", "## LogitDif when the head-final prediction position is patched", "",
              "Zero at the embedding and at layers 0 and 1 is \"patching the head-final residual stream too early\"; the value "
              "at layer 2 is how much of the word has arrived by layer 2.", "",
              *by_site_table(groups, lambda row: row.at_prediction)]
    lines += ["", "## LogitDif when the head-initial source position is patched", "",
              "Zero at layer 3 (for relativizers from layer 2) is \"patching the head-initial residual stream after the "
              "depth-budget\".", "",
              *by_site_table(groups, lambda row: row.at_source)]
    lines += ["", "## Other positions (backup positions)", "",
              "With a stored copy: prediction positions for which patching some third position, at any site, makes at least "
              "half of the pairs predict the counterfactual's token. Largest LogitDif elsewhere: the largest absolute mean "
              "LogitDif over all sites and all patched positions other than the prediction position and the source position. "
              "Others intact: the share of patched runs, over all pairs, sites and patched positions that can reach this "
              "prediction position, in which another prediction position keeps the original's token (a patch at that other "
              "position or at its source is not counted); the smallest share among the positions of the row.", "",
              "| Part of speech | Positions | With a stored copy | Largest LogitDif elsewhere | Others intact (smallest) |",
              "|---|---|---|---|---|"]
    for title, group in groups.items():
        copies = sum(row.summary.stored_copy != "no" for row in group)
        lines.append(f"| {title} | {len(group)} | {copies} | {max(row.elsewhere for row in group):.3f} "
                     f"| {100 * min(row.summary.others_intact for row in group):.3f}% |")
    return "\n".join(lines) + "\n"


def write_positions(rows: Sequence[DepthBudgetRow], path: Path) -> Path:
    """Write the per-position rows of the depth-budget summary as a CSV file.

    Parameters
    ----------
    rows : Sequence[DepthBudgetRow]
    path : Path
        Missing parent folders are created.

    Returns
    -------
    Path
        ``path``. Columns: the frame, its construction and whether it is in the training mixture; the fields of
        ``ResidualPosition``; ``prediction_<site>`` and ``source_<site>``, the mean LogitDif when the prediction
        position or the source position is patched at that site; ``elsewhere``.

    Examples
    --------
    >>> import tempfile
    >>> summary = ResidualPosition(10, "11_rescues", "verb", 3, "3_rescues", "Layer 2", "Layer 2", "no", 0, 1.0)
    >>> row = DepthBudgetRow("F002", summary, {"Layer 2": 0.8251}, {"Layer 2": 0.1676}, 0.0031)
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     print(write_positions([row], Path(tmp) / "depth_budget_positions.csv").read_text())
    frame_id,construction,trained,prediction_position,predicts,part_of_speech,source_position,source_token,migration_site,source_release_site,stored_copy,n_copies,others_intact,prediction_layer2,source_layer2,elsewhere
    F002,"(0,0)",yes,10,11_rescues,verb,3,3_rescues,Layer 2,Layer 2,no,0,1.000000,0.825100,0.167600,0.003100
    <BLANKLINE>
    """
    sites = list(rows[0].at_prediction)
    slugs = [site.lower().replace(" ", "") for site in sites]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["frame_id", "construction", "trained", "prediction_position", "predicts", "part_of_speech", "source_position",
                         "source_token", "migration_site", "source_release_site", "stored_copy", "n_copies", "others_intact",
                         *(f"prediction_{slug}" for slug in slugs), *(f"source_{slug}" for slug in slugs), "elsewhere"])
        for row in rows:
            summary, described = row.summary, frame(row.frame_id)
            writer.writerow([row.frame_id, construction_label(described.construction), "yes" if described.trained else "no",
                             summary.prediction_position, summary.predicts, summary.part_of_speech, summary.source_position,
                             summary.source_token, summary.migration_site, summary.source_release_site, summary.stored_copy,
                             summary.n_copies, f"{summary.others_intact:.6f}", *(f"{row.at_prediction[site]:.6f}" for site in sites),
                             *(f"{row.at_source[site]:.6f}" for site in sites), f"{row.elsewhere:.6f}"])
    return path
