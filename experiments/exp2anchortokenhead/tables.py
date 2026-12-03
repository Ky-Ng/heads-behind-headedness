"""The result files of Experiment 2 (Sec 5): the Markdown pages and CSV rows that the runners write under ``results/``.

Every number in these files is computed by the runner that writes them; nothing is typed in.

- Fig 7 (``run_fig7_attention.py``): the attention values behind the three panels (:func:`fig7_markdown`).
- Attention to the anchor tokens over the 110 frames (``anchor_attention.py``): one CSV row per frame and anchor
  class, and a Markdown page by anchor class.
- Replacement experiments (``replacement.py``): one CSV row per frame, and a Markdown page with the totals over
  the trained and the held-out frames and one row per construction.
- Swap experiment (``swap.py``): one CSV row per frame, skeleton, position offset and condition, and a Markdown
  page with the complete trades of the swap, how often each part of speech was traded, and the controls.
- :func:`fig8_markdown`: the sentence of Fig 8 with its original translation, its traded target and the
  model's output under the swap at each position offset.

The titles and opening paragraphs of the pages are constants of this module.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

import numpy as np
from jaxtyping import Float

from experiments.exp2anchortokenhead.anchor_attention import ClassAttention
from experiments.exp2anchortokenhead.config import (
    ANCHOR_CLASSES, FIG8_FRAME, FIG8_SENTENCE, HEAD, LAYER, SWAP_CONDITIONS, SWAP_FRAMES, SWAP_OFFSETS, SWAP_SKELETONS, Fig7Panel,
)
from experiments.exp2anchortokenhead.replacement import FrameCount
from experiments.exp2anchortokenhead.swap import SwapOutput
from grammar.constructions import INTRANSITIVE_CONSTRUCTIONS, TRANSITIVE_CONSTRUCTIONS, construction_label
from grammar.frames import frame
from grammar.linearise import realise
from grammar.structure import skeleton
from grammar.vocab import BOS, VOCAB

FIG7_TEXT: str = (
    "Written by `uv run python experiments/exp2anchortokenhead/run_fig7_attention.py`. One table per panel: the attention "
    "of each head-initial word (query, rows) to `<bos>` and the head-initial words up to itself (keys, columns), for one "
    "sentence. Layer and head are 0-indexed. A row sums to 1 up to rounding."
)
"""Paragraph under the heading of ``results/fig7_attention.md``."""

ANCHOR_ATTENTION_FIELDS: tuple[str, ...] = (
    "frame_id", "construction", "split", "frame", "anchor_class", "n_positions", "n_most_attended",
    "to_bos", "to_matrix_verb", "to_subject_relativizer_1", "to_subject_relativizer_2", "to_object_relativizer_1",
    "to_object_relativizer_2")
"""Columns of ``results/anchor_attention.csv``, one row per frame and anchor class of its head-initial words.
``frame`` is the frame in the notation of ``grammar.structure.skeleton``. Of the ``n_positions`` positions
(sentence x word of the class), ``n_most_attended`` have the word's own anchor token as their most-attended token.
The last six columns, in the order of ``config.ANCHOR_CLASSES``, are the mean attention to the anchor token of
each class at four decimals; empty when the frame has no such token."""

ANCHOR_ATTENTION_TITLE: str = "Attention of the Anchor Token Head to the anchor tokens, over the 110 frames (Sec 5, Setup)"
"""Heading of ``results/anchor_attention.md``."""

ANCHOR_ATTENTION_TEXT: tuple[str, ...] = (
    "Written by `uv run python experiments/exp2anchortokenhead/run_anchor_attention.py`. For each of the 110 frames, the "
    "attention pattern of layer 1 head 0 is read on the donor sentences of the replacement experiments (sentences 64 to "
    "95 of the `bare` skeleton, position offset 0). A position is one head-initial word of one sentence; its anchor "
    "token and anchor class are assigned by the rule of `anchors.py`, not read from the attention. The anchor tokens "
    "that are words (matrix verb, relativizers) are positions too: their anchor token is themselves. Per frame and "
    "anchor class: `anchor_attention.csv`.",
)
"""Paragraph under the heading of ``results/anchor_attention.md``."""

ONE_MEAN_TITLE: str = "One mean for every position: the Anchor Token Head's output replaced by its mean (Sec 5, necessity)"
"""Heading of ``results/mean_replacement.md``."""

ONE_MEAN_TEXT: tuple[str, ...] = (
    "Written by `uv run python experiments/exp2anchortokenhead/run_mean_replacement.py`. In each recipient sentence the output "
    "of layer 1 head 0 at every head-initial word position is replaced by one vector: the mean of that output over all "
    "head-initial word positions of the donor sentences of all 110 frames. A sentence counts as an exact match when "
    "every head-final word is still the model's top prediction. Counts per frame: `mean_replacement.csv`.",
)
"""Paragraph under the heading of ``results/mean_replacement.md``."""

CLASS_MEAN_TITLE: str = ("Six class means: the Anchor Token Head's output replaced by the mean of its anchor class "
                         "(Sec 5, shared across constructions)")
"""Heading of ``results/class_mean_replacement.md``."""

CLASS_MEAN_TEXT: tuple[str, ...] = (
    "Written by `uv run python experiments/exp2anchortokenhead/run_class_mean_replacement.py`. In each recipient sentence "
    "the output of layer 1 head 0 at every head-initial word position is replaced by one of six vectors: the mean of that "
    "output over the head-initial word positions with the same anchor class (`<bos>`, matrix verb, matrix subject "
    "relativizer 1 or 2, matrix object relativizer 1 or 2) in the donor sentences of the 109 other frames. A sentence "
    "counts as an exact match when every head-final word is still the model's top prediction. Counts per frame: "
    "`class_mean_replacement.csv`.",
)
"""Paragraph under the heading of ``results/class_mean_replacement.md``."""

SWAP_TEXT: tuple[str, ...] = (
    "Written by `uv run python experiments/exp2anchortokenhead/run_swap.py`. For every head-initial word `q` after a "
    "swapped relativizer at position `k`, except the two relativizers, the output of layer 1 head 0 becomes "
    "`z[q] + A[q, k] (v_other - v[k])`: the word reads the other relativizer's value through its own attention. "
    "The traded target is the original translation with the words of the two clauses traded and the relativizers "
    "left in place; a complete trade is an output equal to it. `Sentences` are those the model translates "
    "correctly at all five position offsets. Controls: `same class` gives each relativizer the value of the same "
    "relativizer from another sentence, `random` adds a random direction of the swap's size. All counts: `swap.csv`.",
)
"""Paragraph under the heading of ``results/swap.md``."""

REPLACEMENT_FIELDS: tuple[str, ...] = ("frame_id", "construction", "split", "n_drawn", "n_recipients", "n_correct")
"""Columns of the per-frame CSV of a replacement experiment. ``split`` is ``trained`` or ``held out``;
``n_recipients`` of the ``n_drawn`` sentences are translated correctly without intervention, ``n_correct`` of
those also under the replacement."""

TRADED_PARTS: tuple[str, ...] = ("noun", "verb", "determiner", "adjective", "adverb")
"""Parts of speech of the words a swap can trade, in the column order of the swap files. Relativizers are
absent: the traded target leaves them in place."""

SWAP_FIELDS: tuple[str, ...] = ("frame_id", "construction", "split", "anchor_a", "anchor_b", "skeleton", "offset", "condition",
                                "n_drawn", "n", "complete_trades", "unchanged",
                                *(f"{part}_{count}" for part in TRADED_PARTS for count in ("traded", "kept", "slots")))
"""Columns of the swap CSV. ``n`` of the ``n_drawn`` sentences are translated correctly at every offset and are
swapped. ``<part>_slots`` counts the head-final slots (sentence x position) of that part of speech whose word in
the traded target differs from the original's; ``<part>_traded`` of them hold the target's word,
``<part>_kept`` the original's."""

SPLIT_NAMES: Mapping[bool, str] = MappingProxyType({True: "trained", False: "held out"})
"""``Frame.trained`` -> the word used in the result files."""


def write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, object]]) -> Path:
    """Write rows as a CSV file with a header.

    Parameters
    ----------
    path : Path
    fields : Sequence[str]
        Column names, in order.
    rows : Sequence[Mapping[str, object]]

    Returns
    -------
    Path
        ``path``.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     write_csv(Path(tmp) / "rows.csv", ("a", "b"), [{"a": 1, "b": "x"}]).read_text()
    'a,b\\n1,x\\n'
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _rate(correct: int, n: int) -> str:
    """A count as ``correct / n`` with the rate to four decimals.

    Four decimals keep a rate of all but one sentence apart from 1: the largest group of the result files has
    7,040 sentences.

    Parameters
    ----------
    correct, n : int

    Returns
    -------
    str

    Examples
    --------
    >>> _rate(2206, 5504), _rate(5503, 5504), _rate(0, 0)
    ('2206 / 5504 (0.4008)', '5503 / 5504 (0.9998)', '0 / 0')
    """
    return f"{correct} / {n} ({correct / n:.4f})" if n else "0 / 0"


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    """The lines of a Markdown table.

    Parameters
    ----------
    header : Sequence[str]
    rows : Sequence[Sequence[object]]

    Returns
    -------
    list[str]

    Examples
    --------
    >>> _table(("a", "b"), [(1, "x")])
    ['| a | b |', '|---|---|', '| 1 | x |']
    """
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


# ---------------------------------------------------------------------------------------------------------------------
# Fig 7
# ---------------------------------------------------------------------------------------------------------------------

def attention_table(attention: Float[np.ndarray, "query key"], words: Sequence[str]) -> list[str]:
    """The attention matrix of one panel of Fig 7 as the lines of a Markdown table, at two decimals.

    Parameters
    ----------
    attention : Float[np.ndarray, "query key"]
        Square; row and column 0 are ``<bos>`` (``attentionvis.patterns.head_initial_attention``).
    words : Sequence[str]
        The tokens, ``<bos>`` first.

    Returns
    -------
    list[str]
        One row per query (the head-initial words; ``<bos>`` is no query), one column per key. Cells above the
        diagonal, the keys a query cannot see, are empty.

    Examples
    --------
    >>> print("\\n".join(attention_table(np.array([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.05, 0.0, 0.95]]), ("<bos>", "dogs", "nap"))))
    | Query | `<bos>` | `dogs` | `nap` |
    |---|---|---|---|
    | `dogs` | 0.90 | 0.10 |  |
    | `nap` | 0.05 | 0.00 | 0.95 |
    """
    rows = [(f"`{words[query]}`", *(f"{attention[query, key]:.2f}" if key <= query else "" for key in range(len(words))))
            for query in range(1, len(words))]
    return _table(("Query", *(f"`{word}`" for word in words)), rows)


def fig7_markdown(panels: Sequence[tuple[Fig7Panel, Float[np.ndarray, "query key"]]]) -> str:
    """The page of the attention values behind Fig 7: one table per panel.

    Parameters
    ----------
    panels : Sequence[tuple[Fig7Panel, Float[np.ndarray, "query key"]]]
        Each panel of ``config.FIG7_PANELS`` with the attention drawn in it: layer 1 head 0 among ``<bos>`` and the
        head-initial words of the panel's sentence, which the model translates correctly.

    Returns
    -------
    str

    Examples
    --------
    >>> from experiments.exp2anchortokenhead.config import FIG7A
    >>> attention = np.tril(np.full((6, 6), 0.25))
    >>> print(fig7_markdown([(FIG7A, attention)]))  # doctest: +ELLIPSIS
    # Fig 7: attention of the Anchor Token Head (layer 1, head 0)
    <BLANKLINE>
    Written by `uv run python experiments/exp2anchortokenhead/run_fig7_attention.py`. One table per panel: ...
    <BLANKLINE>
    ## fig7a_dog_this_cat: frame F002, construction (0,0), in the training mixture
    <BLANKLINE>
    Head-initial: `the dog chases this cat`. Head-final: `the dog this cat chases`. The model translates the sentence correctly.
    <BLANKLINE>
    | Query | `<bos>` | `the` | `dog` | `chases` | `this` | `cat` |
    |---|---|---|---|---|---|---|
    | `the` | 0.25 | 0.25 |  |  |  |  |
    ...
    | `cat` | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 |
    <BLANKLINE>
    """
    page = [f"# Fig 7: attention of the Anchor Token Head (layer {LAYER}, head {HEAD})", "", FIG7_TEXT]
    for panel, attention in panels:
        source = frame(panel.frame_id)
        pair = realise(source.clause, panel.lexicalisation)
        split = "in the training mixture" if source.trained else "held out from training"
        page += ["", f"## {panel.name}: frame {panel.frame_id}, construction {construction_label(source.construction)}, {split}", "",
                 f"Head-initial: `{' '.join(pair.head_initial)}`. Head-final: `{' '.join(pair.head_final)}`. "
                 "The model translates the sentence correctly.", "", *attention_table(attention, (BOS, *pair.head_initial))]
    return "\n".join(page) + "\n"


# ---------------------------------------------------------------------------------------------------------------------
# Attention to the anchor tokens over the 110 frames
# ---------------------------------------------------------------------------------------------------------------------

def _attention_total(group: Sequence[ClassAttention]) -> tuple[int, str, str, str]:
    """Positions, mean attention to the own anchor token and the most-attended count of a group of records.

    Parameters
    ----------
    group : Sequence[ClassAttention]

    Returns
    -------
    tuple[int, str, str, str]
        The number of positions; the mean over the positions at three decimals; the smallest and the largest
        mean of a single record; the most-attended count as :func:`_rate`.

    Examples
    --------
    >>> _attention_total([ClassAttention("F002", "<bos>", 30, 30, (0.9, 0.0, None, None, None, None)),
    ...                   ClassAttention("F006", "<bos>", 10, 5, (0.5, 0.0, None, None, None, None))])
    (40, '0.800', '0.500, 0.900', '35 / 40 (0.8750)')
    """
    n = sum(m.n_positions for m in group)
    mean = sum(m.to_anchor * m.n_positions for m in group) / n
    means = [m.to_anchor for m in group]
    return n, f"{mean:.3f}", f"{min(means):.3f}, {max(means):.3f}", _rate(sum(m.n_most_attended for m in group), n)


def _code(anchor_class: str) -> str:
    """An anchor class as written in a Markdown table: ``<bos>`` in backticks, so that it is not read as an HTML tag.

    Parameters
    ----------
    anchor_class : str

    Returns
    -------
    str

    Examples
    --------
    >>> _code("<bos>"), _code("matrix verb")
    ('`<bos>`', 'matrix verb')
    """
    return f"`{anchor_class}`" if anchor_class.startswith("<") else anchor_class


def anchor_attention_rows(measured: Sequence[ClassAttention]) -> list[dict[str, object]]:
    """The CSV rows of the attention to the anchor tokens, one per frame and anchor class.

    Parameters
    ----------
    measured : Sequence[ClassAttention]

    Returns
    -------
    list[dict[str, object]]
        Keys :data:`ANCHOR_ATTENTION_FIELDS`.

    Examples
    --------
    >>> anchor_attention_rows([ClassAttention("F002", "matrix verb", 64, 64, (0.01234, 0.95, None, None, None, None))])[0]
    {'frame_id': 'F002', 'construction': '(0,0)', 'split': 'trained', 'frame': 'N V N', 'anchor_class': 'matrix verb', 'n_positions': 64, 'n_most_attended': 64, 'to_bos': '0.0123', 'to_matrix_verb': '0.9500', 'to_subject_relativizer_1': '', 'to_subject_relativizer_2': '', 'to_object_relativizer_1': '', 'to_object_relativizer_2': ''}
    """
    rows = []
    for m in measured:
        source = frame(m.frame_id)
        row: dict[str, object] = {
            "frame_id": m.frame_id, "construction": construction_label(source.construction), "split": SPLIT_NAMES[source.trained],
            "frame": skeleton(source.clause), "anchor_class": m.anchor_class, "n_positions": m.n_positions,
            "n_most_attended": m.n_most_attended}
        row.update(zip(ANCHOR_ATTENTION_FIELDS[-len(ANCHOR_CLASSES):], ("" if value is None else f"{value:.4f}" for value in m.to_anchor_tokens)))
        rows.append(row)
    return rows


def anchor_attention_markdown(title: str, lines: Sequence[str], measured: Sequence[ClassAttention]) -> str:
    """The Markdown page of the attention to the anchor tokens: one row per anchor class, then the frames that depart from the rule.

    Parameters
    ----------
    title : str
        Heading of the page.
    lines : Sequence[str]
        Paragraph under the heading.
    measured : Sequence[ClassAttention]

    Returns
    -------
    str
        A table by anchor class (frames, positions, mean attention to the own anchor token over the positions
        and its smallest and largest value over the frames, positions whose most-attended token is the own
        anchor token, and in how many frames that holds for all, some or none of the positions), and a table
        of every frame and class with a position whose most-attended token is not the own anchor token (a table
        without rows when there is none).

    Examples
    --------
    >>> measured = [ClassAttention("F002", "<bos>", 32, 32, (0.9, 0.0, None, None, None, None)),
    ...             ClassAttention("F002", "matrix verb", 64, 64, (0.0, 0.95, None, None, None, None)),
    ...             ClassAttention("F049", "matrix object relativizer 2", 96, 0, (0.0, 0.0, None, None, 0.9, 0.1))]
    >>> print(anchor_attention_markdown("Title", ["Text."], measured))  # doctest: +NORMALIZE_WHITESPACE
    # Title
    <BLANKLINE>
    Text.
    <BLANKLINE>
    ## By anchor class
    <BLANKLINE>
    | Anchor class of the word | Frames | Positions | Mean attention to its anchor token | Smallest and largest mean of a frame | Positions whose most-attended token is the anchor token | Frames: all positions | Frames: some | Frames: none |
    |---|---|---|---|---|---|---|---|---|
    | `<bos>` | 1 | 32 | 0.900 | 0.900, 0.900 | 32 / 32 (1.0000) | 1 | 0 | 0 |
    | matrix verb | 1 | 64 | 0.950 | 0.950, 0.950 | 64 / 64 (1.0000) | 1 | 0 | 0 |
    | matrix object relativizer 2 | 1 | 96 | 0.100 | 0.100, 0.100 | 0 / 96 (0.0000) | 0 | 0 | 1 |
    | all | 2 | 192 | 0.517 | 0.100, 0.950 | 96 / 192 (0.5000) | | | |
    <BLANKLINE>
    ## Frames and classes with a position whose most-attended token is not the anchor token
    <BLANKLINE>
    Mean attention of the words of the class to their own anchor token and to the anchor token that gets most of it.
    <BLANKLINE>
    | Frame | Construction | Split | Frame in bare form | Anchor class of the word | Positions whose most-attended token is the anchor token | Mean attention to its anchor token | Most attention goes to | Mean attention to that token |
    |---|---|---|---|---|---|---|---|---|
    | F049 | (0,2) | trained | N V N [N [_ V N] V _] | matrix object relativizer 2 | 0 / 96 | 0.100 | matrix object relativizer 1 | 0.900 |
    <BLANKLINE>
    """
    by_class = []
    for anchor_class in ANCHOR_CLASSES:
        group = [m for m in measured if m.anchor_class == anchor_class]
        if group:
            by_class.append((_code(anchor_class), len(group), *_attention_total(group),
                             sum(m.n_most_attended == m.n_positions for m in group),
                             sum(0 < m.n_most_attended < m.n_positions for m in group),
                             sum(m.n_most_attended == 0 for m in group)))
    by_class.append(("all", len({m.frame_id for m in measured}), *_attention_total(measured), "", "", ""))
    departing = []
    for m in measured:
        if m.n_most_attended < m.n_positions:
            source = frame(m.frame_id)
            largest = max((c for c, value in zip(ANCHOR_CLASSES, m.to_anchor_tokens) if value is not None),
                          key=lambda c: m.to_anchor_tokens[ANCHOR_CLASSES.index(c)])
            departing.append((m.frame_id, construction_label(source.construction), SPLIT_NAMES[source.trained], skeleton(source.clause),
                              _code(m.anchor_class), f"{m.n_most_attended} / {m.n_positions}", f"{m.to_anchor:.3f}", _code(largest),
                              f"{m.to_anchor_tokens[ANCHOR_CLASSES.index(largest)]:.3f}"))
    page = [f"# {title}", "", *lines, "", "## By anchor class", ""]
    page += _table(("Anchor class of the word", "Frames", "Positions", "Mean attention to its anchor token",
                    "Smallest and largest mean of a frame", "Positions whose most-attended token is the anchor token",
                    "Frames: all positions", "Frames: some", "Frames: none"), by_class)
    page += ["", "## Frames and classes with a position whose most-attended token is not the anchor token", "",
             "Mean attention of the words of the class to their own anchor token and to the anchor token that gets most of it.", ""]
    page += _table(("Frame", "Construction", "Split", "Frame in bare form", "Anchor class of the word",
                    "Positions whose most-attended token is the anchor token", "Mean attention to its anchor token",
                    "Most attention goes to", "Mean attention to that token"), departing)
    return "\n".join(page) + "\n"


# ---------------------------------------------------------------------------------------------------------------------
# Replacement experiments
# ---------------------------------------------------------------------------------------------------------------------

def replacement_rows(counts: Sequence[FrameCount]) -> list[dict[str, object]]:
    """The per-frame CSV rows of a replacement experiment.

    Parameters
    ----------
    counts : Sequence[FrameCount]

    Returns
    -------
    list[dict[str, object]]
        Keys :data:`REPLACEMENT_FIELDS`.

    Examples
    --------
    >>> replacement_rows([FrameCount("F006", "(1,0)", False, 64, 64, 60)])
    [{'frame_id': 'F006', 'construction': '(1,0)', 'split': 'held out', 'n_drawn': 64, 'n_recipients': 64, 'n_correct': 60}]
    """
    return [{"frame_id": c.frame_id, "construction": c.construction, "split": SPLIT_NAMES[c.trained], "n_drawn": c.n_drawn,
             "n_recipients": c.n_recipients, "n_correct": c.n_correct} for c in counts]


def _total(group: Sequence[FrameCount]) -> tuple[int, int, int, str]:
    """Frames, sentences drawn, recipients and the exact-match count of a group of frames.

    Parameters
    ----------
    group : Sequence[FrameCount]

    Returns
    -------
    tuple[int, int, int, str]
        The last entry is the count over the recipients as :func:`_rate`.

    Examples
    --------
    >>> _total([FrameCount("F006", "(1,0)", False, 64, 64, 60), FrameCount("F007", "(1,0)", False, 64, 62, 31)])
    (2, 128, 126, '91 / 126 (0.7222)')
    """
    recipients = sum(c.n_recipients for c in group)
    return len(group), sum(c.n_drawn for c in group), recipients, _rate(sum(c.n_correct for c in group), recipients)


def replacement_markdown(title: str, lines: Sequence[str], counts: Sequence[FrameCount]) -> str:
    """The Markdown page of a replacement experiment: totals by split, then one row per construction.

    Parameters
    ----------
    title : str
        Heading of the page.
    lines : Sequence[str]
        Paragraph under the heading: what was replaced and the command (:data:`ONE_MEAN_TEXT`, :data:`CLASS_MEAN_TEXT`).
    counts : Sequence[FrameCount]

    Returns
    -------
    str

    Examples
    --------
    >>> page = replacement_markdown("Title", ["Text."], [FrameCount("F002", "(0,0)", True, 64, 64, 64), FrameCount("F006", "(1,0)", False, 64, 64, 60)])
    >>> print(page)  # doctest: +NORMALIZE_WHITESPACE
    # Title
    <BLANKLINE>
    Text.
    <BLANKLINE>
    | Split | Frames | Sentences drawn | Translated correctly without intervention (recipients) | Exact match under the replacement |
    |---|---|---|---|---|
    | trained | 1 | 64 | 64 | 64 / 64 (1.0000) |
    | held out | 1 | 64 | 64 | 60 / 64 (0.9375) |
    | all | 2 | 128 | 128 | 124 / 128 (0.9688) |
    <BLANKLINE>
    | Construction | Split | Frames | Recipients | Exact match under the replacement |
    |---|---|---|---|---|
    | (0,0) | trained | 1 | 64 | 64 / 64 (1.0000) |
    | (1,0) | held out | 1 | 64 | 60 / 64 (0.9375) |
    <BLANKLINE>
    """
    by_split = [(name, *_total([c for c in counts if c.trained == trained])) for trained, name in SPLIT_NAMES.items()]
    by_split.append(("all", *_total(counts)))
    by_construction = []
    for label in map(construction_label, (*TRANSITIVE_CONSTRUCTIONS, *INTRANSITIVE_CONSTRUCTIONS)):
        group = [c for c in counts if c.construction == label]
        if group:
            n_frames, _, recipients, rate = _total(group)
            by_construction.append((label, SPLIT_NAMES[group[0].trained], n_frames, recipients, rate))
    page = [f"# {title}", "", *lines, ""]
    page += _table(("Split", "Frames", "Sentences drawn", "Translated correctly without intervention (recipients)",
                    "Exact match under the replacement"), by_split)
    page += ["", *_table(("Construction", "Split", "Frames", "Recipients", "Exact match under the replacement"), by_construction), ""]
    return "\n".join(page)


# ---------------------------------------------------------------------------------------------------------------------
# Swap experiment
# ---------------------------------------------------------------------------------------------------------------------

def swap_rows(outputs: Sequence[SwapOutput]) -> list[dict[str, object]]:
    """The CSV rows of the swap experiment, one per frame, skeleton, position offset and condition.

    Parameters
    ----------
    outputs : Sequence[SwapOutput]

    Returns
    -------
    list[dict[str, object]]
        Keys :data:`SWAP_FIELDS`.

    Examples
    --------
    >>> from experiments.exp2anchortokenhead.stimuli import sample_alternating
    >>> from experiments.exp2anchortokenhead.swap import traded_target
    >>> sentences = sample_alternating("F031", 2)
    >>> target = traded_target(sentences, (3, 4), (6, 7))
    >>> row = swap_rows([SwapOutput("F031", "bare", 1, "swap", 128, sentences, target, target)])[0]
    >>> [row[key] for key in ("construction", "split", "anchor_a", "n", "complete_trades", "noun_traded", "noun_slots", "adverb_slots")]
    ['intransitive (2)', 'trained', 'matrix subject relativizer 1', 2, 2, 4, 4, 0]
    """
    rows = []
    for output in outputs:
        scored, source = output.score, frame(output.frame_id)
        anchor_a, anchor_b = SWAP_FRAMES[output.frame_id]
        row: dict[str, object] = {
            "frame_id": output.frame_id, "construction": construction_label(source.construction),
            "split": SPLIT_NAMES[source.trained], "anchor_a": anchor_a, "anchor_b": anchor_b, "skeleton": output.skeleton,
            "offset": output.offset, "condition": output.condition, "n_drawn": output.n_drawn, "n": scored.n,
            "complete_trades": scored.complete_trades, "unchanged": scored.unchanged}
        for part in TRADED_PARTS:
            moved = scored.moved.get(part)
            for count in ("traded", "kept", "slots"):
                row[f"{part}_{count}"] = getattr(moved, count) if moved else 0
        rows.append(row)
    return rows


def swap_markdown(lines: Sequence[str], rows: Sequence[Mapping[str, object]]) -> str:
    """The Markdown page of the swap experiment.

    Parameters
    ----------
    lines : Sequence[str]
        Paragraph under the heading (:data:`SWAP_TEXT`).
    rows : Sequence[Mapping[str, object]]
        From :func:`swap_rows`, for every frame of ``config.SWAP_FRAMES``, every skeleton, offset and condition.

    Returns
    -------
    str
        Four tables: complete trades of the swap per frame and skeleton by offset; the share of the head-final
        slots of each part of speech that hold the traded word; the two controls per frame; the controls' totals.

    Examples
    --------
    >>> from experiments.exp2anchortokenhead.stimuli import sample_alternating
    >>> from experiments.exp2anchortokenhead.swap import traded_target
    >>> sentences = sample_alternating("F031", 2)
    >>> target = traded_target(sentences, (3, 4), (6, 7))
    >>> rows = swap_rows([SwapOutput("F031", "bare", 0, condition, 128, sentences, target, target) for condition in SWAP_CONDITIONS])
    >>> print(swap_markdown(["Text."], rows).split("\\n\\n")[4])
    | Frame | Construction | Split | Swapped anchor tokens | Skeleton | Sentences | Offset 0 |
    |---|---|---|---|---|---|---|
    | F031 | intransitive (2) | trained | matrix subject relativizer 1, matrix subject relativizer 2 | bare | 2 of 128 | 2 |
    """
    offsets = [offset for offset in SWAP_OFFSETS if any(row["offset"] == offset for row in rows)]
    cells = {(row["frame_id"], row["skeleton"], row["offset"], row["condition"]): row for row in rows}
    layouts = [(f, s) for f in SWAP_FRAMES for s in SWAP_SKELETONS if any((f, s, o, SWAP_CONDITIONS[0]) in cells for o in offsets)]
    swap, same_class, random = SWAP_CONDITIONS

    complete, parts = [], []
    for frame_id, layout in layouts:
        swapped = [cells[frame_id, layout, offset, swap] for offset in offsets]
        first = swapped[0]
        anchors = f"{first['anchor_a']}, {first['anchor_b']}"
        sentences = f"{first['n']} of {first['n_drawn']}"
        complete.append((frame_id, first["construction"], first["split"], anchors, layout, sentences,
                         *(row["complete_trades"] for row in swapped)))
        shares = []
        for part in TRADED_PARTS:
            traded = sum(row[f"{part}_traded"] for row in swapped)
            slots = sum(row[f"{part}_slots"] for row in swapped)
            shares.append(f"{traded} / {slots}" if slots else "")
        parts.append((frame_id, layout, *shares))
    controls = []
    for frame_id in dict.fromkeys(f for f, _ in layouts):
        group = [row for row in rows if row["frame_id"] == frame_id]
        cell = []
        for condition in (same_class, random):
            chosen = [row for row in group if row["condition"] == condition]
            cell += [f"{sum(row['unchanged'] for row in chosen)} / {sum(row['n'] for row in chosen)}",
                     sum(row["complete_trades"] for row in chosen)]
        controls.append((frame_id, *cell))
    totals = []
    for condition in SWAP_CONDITIONS:
        chosen = [row for row in rows if row["condition"] == condition]
        totals.append((condition, len(chosen), sum(row["n"] for row in chosen), sum(row["unchanged"] for row in chosen),
                       sum(row["complete_trades"] for row in chosen)))
    offset_columns = tuple(f"Offset {offset}" for offset in offsets)
    page = ["# Swapping the values of two relativizers through the Anchor Token Head (Sec 5, Fig 8)", "", *lines, ""]
    page += ["## Complete trades under the swap", "",
             "Sentences whose translation under the swap equals the traded target, by position offset.", ""]
    page += _table(("Frame", "Construction", "Split", "Swapped anchor tokens", "Skeleton", "Sentences", *offset_columns), complete)
    page += ["", "## Words traded under the swap, by part of speech", "",
             "Head-final slots that hold the traded target's word, of the slots where the traded target differs from the "
             "original, summed over the position offsets.", ""]
    page += _table(("Frame", "Skeleton", *(part.capitalize() + "s" for part in TRADED_PARTS)), parts)
    page += ["", "## Controls", "", "Summed over the skeletons and position offsets of a frame.", ""]
    page += _table(("Frame", "Same class: unchanged", "Same class: complete trades", "Random: unchanged", "Random: complete trades"),
                   controls)
    page += ["", "Totals over all frames, skeletons and position offsets:", ""]
    page += _table(("Condition", "Cells", "Sentences", "Unchanged", "Complete trades"), totals)
    return "\n".join(page) + "\n"


def fig8_markdown(outputs: Sequence[SwapOutput]) -> str:
    """The example of Fig 8: the sentence, its translation, its traded target and the output under the swap at each offset.

    Parameters
    ----------
    outputs : Sequence[SwapOutput]
        Must hold the ``swap`` outputs of ``config.FIG8_FRAME`` under the ``bare`` skeleton.

    Returns
    -------
    str
        A Markdown page.

    Raises
    ------
    ValueError
        When ``config.FIG8_SENTENCE`` is not among the swapped sentences.

    Examples
    --------
    >>> from experiments.exp2anchortokenhead.stimuli import sample_alternating
    >>> from experiments.exp2anchortokenhead.swap import traded_target
    >>> sentences = sample_alternating("F031", 2)
    >>> target = traded_target(sentences, (3, 4), (6, 7))
    >>> print(fig8_markdown([SwapOutput("F031", "bare", 1, "swap", 128, sentences, target, target)]))  # doctest: +NORMALIZE_WHITESPACE
    # The example of Fig 8
    <BLANKLINE>
    Frame F031, `bare` skeleton. The values of `which` (position 2) and `who` (position 5) are swapped for the words after them.
    <BLANKLINE>
    | | Sentence | Equals the traded target |
    |---|---|---|
    | Head-initial input | cat which drags snake who observes fox vanishes | |
    | Original translation | fox observes who snake drags which cat vanishes | |
    | Traded target | snake drags who fox observes which cat vanishes | |
    | Output under the swap, position offset 1 | snake drags who fox observes which cat vanishes | yes |
    <BLANKLINE>
    """
    chosen = [o for o in outputs if o.frame_id == FIG8_FRAME and o.skeleton == SWAP_SKELETONS[0] and o.condition == SWAP_CONDITIONS[0]]
    sentences = chosen[0].sentences if chosen else None
    n = len(FIG8_SENTENCE)
    index = next((i for i, row in enumerate(sentences.tokens if sentences else ()) if row[1: n + 1] == FIG8_SENTENCE), None)
    if index is None:
        raise ValueError(f"the sentence of Fig 8 is not among the swapped sentences of {FIG8_FRAME}")
    relativizers = [p for p in sentences.annotation if p.is_anchor and p.part_of_speech == "relativizer"]
    named = " and ".join(f"`{sentences.tokens[index][p.index]}` (position {p.index})" for p in relativizers)
    rows = [("Head-initial input", " ".join(FIG8_SENTENCE), ""),
            ("Original translation", " ".join(sentences.tokens[index][n + 2:]), ""),
            ("Traded target", " ".join(VOCAB.decode(chosen[0].target[index].tolist())), "")]
    for output in chosen:
        equal = bool((output.decoded[index] == output.target[index]).all())
        rows.append((f"Output under the swap, position offset {output.offset}", " ".join(VOCAB.decode(output.decoded[index].tolist())),
                     "yes" if equal else "no"))
    page = ["# The example of Fig 8", "",
            f"Frame {FIG8_FRAME}, `{SWAP_SKELETONS[0]}` skeleton. The values of {named} are swapped for the words after them.",
            "", *_table(("", "Sentence", "Equals the traded target"), rows), ""]
    return "\n".join(page)
