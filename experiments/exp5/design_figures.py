"""Design figures of Experiment 5, in the style of the paper's Fig 3, and the aligned sentence tables of the README.

    uv run python experiments/exp5/design_figures.py

writes

    design/<contrast>_verb_into_adj.png   for the eight contrasts: the patch at the shared verb after layer 1
    design/C1_adj_into_verb.png           the reverse direction of C1
    design/aligned_tables.md            the two sentences of every contrast, one column per position
    README.md                           the block between <!-- contrasts:start --> and <!-- contrasts:end -->

Nothing here runs the model: the figures are schematics of the planned patch (one residual-stream cell of the
counterfactual run written into the original run) and of the positions the measurements are read at. M2 is read in
each run where the relative clause's noun has just been written, which is one position apart in the two runs even
where the sentences have one length: panel c marks the position of the original, panel b the counterfactual's own,
and panel a names both. M1's position (the shared verb) is marked in the contrasts that report M1; in C4 and C5, which
do not, only M2's column and token are marked. The control M0 and the relativizer measurement (the first design's M2,
kept for the record) are not drawn; the aligned tables give M0's positions and the measurement line names both.
The sentences are those of ``contrasts.EXAMPLE``, without determiners.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from experiments.exp5.config import ADJ_INTO_VERB, DESIGN, DIRECTIONS, M1_CONTRASTS, M1_NOT_REPORTED, README, VERB_INTO_ADJ
from experiments.exp5.contrasts import CONTRASTS, EXAMPLE, Contrast, contrast
from experiments.exp5.pairs import Pair, build_pair
from grammar.vocab import SEP

BLUE, PINK, PURPLE, GREY = "#c9daf8", "#ead1dc", "#9900ff", "#b0b0b0"
ROWS = ("Layer 3", "Layer 2", "Layer 1", "Layer 0", "Embed")
ROW_OFFSET = (0.6, 1.6, 2.6, 3.6, 4.75)  # distance of each row's centre below its panel's top edge
CELL_W, CELL_H = 0.9, 0.55
LEFT = -2.1
"""Left edge of the panels: room for the row labels of panel a, which name the sentence."""
PATCH_LAYER = "Layer 1"
SENTENCE_NAMES = {VERB_INTO_ADJ: ("adjective sentence", "verb sentence"), ADJ_INTO_VERB: ("verb sentence", "adjective sentence")}
"""Direction -> the names of the original and of the counterfactual."""
M1_FORMULA = "log P(verb) − log P(Det, Adj, N)"
START, END = "<!-- contrasts:start -->", "<!-- contrasts:end -->"
"""The two comment markers of the README between which :func:`write_readme_block` writes."""


def example_pair(which: Contrast) -> Pair:
    """The pair of a contrast with the words of ``contrasts.EXAMPLE``, without determiners.

    Examples
    --------
    >>> example_pair(contrast("C1")).verb.strings()[0]
    'dog which hugs cat chases owl'
    """
    return build_pair(which, EXAMPLE)


def m1_text(which: Contrast) -> str:
    """The M1 callout of a figure: the formula, or why M1 is not reported for the contrast.

    Examples
    --------
    >>> m1_text(contrast("C1")), m1_text(contrast("C5"))
    ('log P(verb) − log P(Det, Adj, N)', 'not reported: the verb sentence ends at the shared verb')
    """
    if which.name in M1_CONTRASTS:
        return M1_FORMULA
    return "not reported: " + M1_NOT_REPORTED[which.name].split(",")[0]


def measured_columns(verb: int, read: int, m1_reported: bool) -> tuple[int, ...]:
    """The columns of panel c that a measurement is read at: a grey prediction line leaves each of them and the token
    after it is dashed. M1's column (the shared verb) is one of them only where M1 is reported.

    Examples
    --------
    >>> measured_columns(5, 9, True), measured_columns(9, 14, False)
    ((5, 9), (14,))
    """
    return (verb, read) if m1_reported else (read,)


def cell(ax, x: float, y: float, text: str, color: str, bold: bool = False, width: float = CELL_W, outline: str | None = None) -> None:
    ax.add_patch(Rectangle((x - width / 2, y - CELL_H / 2), width, CELL_H, facecolor=color, edgecolor=outline or "none",
                           linewidth=1.6 if outline else 0, linestyle="--" if outline else "-", zorder=2))
    ax.text(x, y - 0.02, text, ha="center", va="center", fontsize=10.5 if len(text) < 8 else 9.5, fontweight="bold" if bold else "normal", zorder=3)


def panel(ax, top: float, bottom: float, right: float, title: str) -> None:
    ax.add_patch(Rectangle((LEFT, bottom), right - LEFT, top - bottom, facecolor="white", edgecolor="black", linewidth=1.2, zorder=1))
    ax.text(LEFT, top + 0.02, f"\u00a0{title}\u00a0", color="white", fontsize=12, ha="left", va="bottom", zorder=4,  # no-break: a plain space at the end has no width
            bbox={"facecolor": "black", "edgecolor": "black", "pad": 3.5})


def bracket(ax, left: float, right: float, y: float, label: str) -> None:
    ax.plot([left, left, right, right], [y - 0.28, y, y, y - 0.28], color="black", linewidth=1.1, zorder=3)
    ax.text((left + right) / 2, y + 0.1, label, ha="center", va="bottom", fontsize=12, zorder=3)


def grid(ax, top: float, words: tuple[str, ...], color: str, recolor: dict[tuple[int, str], tuple[str, str]]) -> dict[str, float]:
    """One forward pass as rows of cells; ``recolor`` maps (position, row) to (colour, text). Returns row -> y."""
    ys = {row: top - offset for row, offset in zip(ROWS, ROW_OFFSET)}
    for row, y in ys.items():
        ax.text(0.42, y, row, ha="right", va="center", fontsize=9, zorder=3)
        for position, word in enumerate(words, start=1):
            fill, text = recolor.get((position, row), (color, word if row == "Embed" else ""))
            cell(ax, position, y, text, fill)
    for upper, lower in zip(ROWS, ROWS[1:]):
        for position in range(1, len(words) + 1):
            ax.annotate("", xy=(position, ys[upper] - CELL_H / 2), xytext=(position, ys[lower] + CELL_H / 2), zorder=3,
                        arrowprops={"arrowstyle": "-|>", "color": GREY, "linewidth": 0.8, "mutation_scale": 6, "shrinkA": 0, "shrinkB": 0})
    return ys


def prediction_elbow(ax, position: int, ys: dict[str, float], number_y: float) -> None:
    """The paper's grey line from the top of a column to the next position's token: that column predicts it."""
    top = ys["Layer 3"] + CELL_H / 2
    xs = [position + 0.25, position + 0.25, position + 0.5, position + 0.5, position + 0.8]
    ax.plot(xs, [top, top + 0.2, top + 0.2, number_y, number_y], color=GREY, linewidth=1.6, zorder=3, solid_joinstyle="miter")
    ax.annotate("", xy=(position + 0.8, ys["Embed"] - CELL_H / 2), xytext=(position + 0.8, number_y - 0.02), zorder=3,
                arrowprops={"arrowstyle": "-|>", "color": GREY, "linewidth": 1.6, "mutation_scale": 9, "shrinkA": 0, "shrinkB": 0})


def draw(original: tuple[str, ...], counterfactual: tuple[str, ...], names: tuple[str, str], swap: int, verb: int, read: int,
         read_counterfactual: int, m1: str, m2: str, path: Path, m1_reported: bool = True) -> Path:
    """Draw panels a (the pair), b (the counterfactual run) and c (the intervened run) for one patch.

    Parameters
    ----------
    original, counterfactual : tuple[str, ...]
        The run patched into and the run patched from, as ``head-initial <sep> head-final`` without ``<bos>``: index
        ``i`` is position ``i + 1``.
    names : tuple[str, str]
        Their names, e.g. ``("adjective sentence", "verb sentence")``.
    swap, verb : int
        Positions of the swapped word and of the shared verb (patched here, at ``PATCH_LAYER``; M1 is read here).
    read, read_counterfactual : int
        The M2 position of the original (marked in panels a and c) and of the counterfactual (marked in panels a and
        b): in each run the position whose input ends with the relative clause's noun. In panel a the noun has a
        solid outline in each run and the word that run has next a dashed one; in panels b and c the grey prediction
        line leaves the M2 column and the token after it is dashed.
    m1, m2 : str
        The two metrics, as text for the callouts (:func:`m1_text` for ``m1``).
    path : Path
    m1_reported : bool
        Whether the contrast reports M1. When it does not, the prediction line from the shared verb and the dashed
        token after it are left out, and the callout only says why (:func:`measured_columns`).

    Returns
    -------
    Path
        ``path``.
    """
    right = max(len(original), len(counterfactual)) + 0.6
    a_top = -0.75
    b_top = a_top - 3.5 - 1.25
    c_top = b_top - 6.7 - 1.25
    bottom = c_top - 7.15
    n = original.index(SEP)
    with matplotlib.rc_context({"font.family": ["Charter", "DejaVu Serif"]}):
        fig, ax = plt.subplots(figsize=((right - LEFT + 0.2) * 0.9, -bottom * 0.4))
        ax.set_xlim(LEFT - 0.1, right + 0.05)
        ax.set_ylim(bottom - 0.1, 0.1)
        ax.axis("off")

        # a. the pair
        panel(ax, a_top, a_top - 3.5, right, "a. (Head-Initial, Head-Final) Translation Pair")
        bracket(ax, 0.55, n + 0.45, a_top - 0.82, "Head-Initial String")
        bracket(ax, n + 1.55, len(original) + 0.45, a_top - 0.82, "Head-Final String")
        label_width = 0.45 - LEFT - 0.2
        for y, words, color, label in ((a_top - 1.55, original, BLUE, f"o ({names[0]})"), (a_top - 2.4, counterfactual, PINK, f"c ({names[1]})")):
            cell(ax, 0.45 - label_width / 2, y, label, color, width=label_width)
            for position, word in enumerate(words, start=1):
                cell(ax, position, y, word, color, bold=position == swap)
        assert original[read - 1] == counterfactual[read_counterfactual - 1], (original, read, counterfactual, read_counterfactual)
        notes = ((swap, "swapped word"), (verb, "shared verb"), ((read + read_counterfactual) / 2, f"M2: read after \u201c{original[read - 1]}\u201d"))
        for position, note in notes:
            ax.text(position, a_top - 3.08, note, ha="center", va="center", fontsize=9.5, fontstyle="italic", zorder=3)
        for y, position in ((a_top - 1.55, read), (a_top - 2.4, read_counterfactual)):  # the noun (solid) and the word the run has next (dashed)
            for column, style in ((position, "-"), (position + 1, "--")):
                ax.add_patch(Rectangle((column - CELL_W / 2, y - CELL_H / 2), CELL_W, CELL_H, facecolor="none", edgecolor="black",
                                       linewidth=1.3, linestyle=style, zorder=4))

        # b. the counterfactual run, with its own M2 position: the value 1 of the normalized measurement is read there
        panel(ax, b_top, b_top - 6.7, right, f"b. Counterfactual ({names[1]})")
        b_rows = grid(ax, b_top, counterfactual, PINK, {})
        b_number_y = b_rows["Embed"] - 0.62
        for position in range(1, len(counterfactual) + 1):
            ax.text(position, b_number_y, str(position), ha="center", va="center", fontsize=9, zorder=3)
        ax.add_patch(Rectangle((read_counterfactual + 1 - CELL_W / 2, b_rows["Embed"] - CELL_H / 2), CELL_W, CELL_H, facecolor="none",
                               edgecolor="black", linewidth=1.3, linestyle="--", zorder=4))
        prediction_elbow(ax, read_counterfactual, b_rows, b_number_y)
        fits = read_counterfactual + 0.55 + 5.0 < right  # the callout starts under the M2 column where it fits, else it ends at the panel's edge
        ax.text(read_counterfactual + 0.55 if fits else right - 0.15, b_number_y - 0.75,
                f"M2 of the counterfactual, read at its own position {read_counterfactual}", ha="left" if fits else "right", va="center",
                fontsize=10, zorder=3)

        # c. the intervened run
        panel(ax, c_top, bottom, right, f"c. Intervened ({names[0]}, one cell patched)")
        recolor = {(verb, PATCH_LAYER): (PINK, ""), (read, "Layer 2"): (PINK, "?"), (read, "Layer 3"): (PINK, "?")}
        c_rows = grid(ax, c_top, original, BLUE, recolor)
        number_y = c_rows["Embed"] - 0.62
        for position in range(1, len(original) + 1):
            ax.text(position, number_y, str(position), ha="center", va="center", fontsize=9, zorder=3)
        for position in measured_columns(verb, read, m1_reported):  # the column a measurement is read at predicts the dashed token
            ax.add_patch(Rectangle((position + 1 - CELL_W / 2, c_rows["Embed"] - CELL_H / 2), CELL_W, CELL_H, facecolor="none",
                                   edgecolor="black", linewidth=1.3, linestyle="--", zorder=4))
            prediction_elbow(ax, position, c_rows, number_y)
        callout_y = number_y - 0.95
        ax.text(verb + 1.45, callout_y, f"M1, read at position {verb}\n{m1}" if m1_reported else f"M1 {m1}", ha="right", va="center",
                fontsize=10, zorder=3, linespacing=1.1)
        ax.text(read + 0.55, callout_y, f"M2 (primary), read at position {read}\n{m2}", ha="left", va="center", fontsize=10,
                fontweight="bold", zorder=3, linespacing=1.1)

        # the patch (black) and the route it is hypothesised to act through (purple)
        patch_y = c_rows[PATCH_LAYER]
        arrow_x = verb - 0.38  # left of the column's centre, so that the arrow does not cross the shared verb's word in panel b
        ax.annotate("", xy=(arrow_x, patch_y + CELL_H / 2), xytext=(arrow_x, b_rows[PATCH_LAYER]), zorder=6,
                    arrowprops={"arrowstyle": "-|>", "color": "black", "linewidth": 2.2, "mutation_scale": 22, "shrinkA": 0, "shrinkB": 0})
        ax.plot([verb, verb, read], [patch_y + 0.05, patch_y - 0.02, patch_y - 0.02], color=PURPLE, linewidth=2.4, zorder=5, solid_joinstyle="miter")
        ax.annotate("", xy=(read, c_rows["Layer 2"] - CELL_H / 2), xytext=(read, patch_y - 0.04), zorder=5,
                    arrowprops={"arrowstyle": "-|>", "color": PURPLE, "linewidth": 2.4, "mutation_scale": 16, "shrinkA": 0, "shrinkB": 0})
        ax.text((verb + read) / 2, patch_y + 0.32, "Migration Heads ?", color=PURPLE, ha="center", va="bottom", fontsize=12.5, zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85})

        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.08, facecolor="white")
        plt.close(fig)
    return path


def figure(which: Contrast, direction: str = VERB_INTO_ADJ, folder: Path = DESIGN) -> Path:
    """The design figure of a contrast in one direction, ``<folder>/<contrast>_<direction>.png``.

    M2 is ``logit(swapped verb) − logit(shared verb)`` at the position of each run where the relative clause's noun has
    just been written: ``n + 1 + j`` in the adjective sentence and ``n + j`` in the verb sentence. Panel c marks the
    position of the original, panel b that of the counterfactual.

    Parameters
    ----------
    which : Contrast
    direction : str
    folder : Path

    Returns
    -------
    Path

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     figure(contrast("C1"), "adj_into_verb", Path(tmp)).name
    'C1_adj_into_verb.png'
    """
    assert direction in DIRECTIONS, direction
    pair = example_pair(which)
    at = pair.layout
    original, counterfactual = (tokens[1:] for tokens in pair.tokens(direction))  # without <bos>
    read, read_counterfactual = (at.m2_adjective, at.m2_verb) if direction == VERB_INTO_ADJ else (at.m2_verb, at.m2_adjective)
    return draw(original, counterfactual, SENTENCE_NAMES[direction], at.swap, at.verb, read, read_counterfactual, m1_text(which),
                f"logit({at.swapped_verb}) − logit({at.shared_verb})", folder / f"{which.name}_{direction}.png", which.name in M1_CONTRASTS)


def heading(which: Contrast) -> str:
    """The heading of a contrast's subsection.

    Examples
    --------
    >>> heading(contrast("C2"))
    '### C2: `chases` closes relative clause 1 in the adjective sentence, the matrix clause in the verb sentence; after an inner clause'
    """
    def the(clause: str) -> str:
        return f"the {clause}" if clause.startswith("matrix") else clause

    return (f"### {which.name}: `{EXAMPLE['vb']}` closes {the(which.closes_adjective)} in the adjective sentence, "
            f"{the(which.closes_verb)} in the verb sentence" + (f"; {which.note}" if which.note else ""))


def frames_line(which: Contrast) -> str:
    """The two frames of a contrast and whether each is in the training mixture.

    Examples
    --------
    >>> frames_line(contrast("C2"))
    'The adjective sentence is F030 `N [N [_ V] V _] V` with an adjective (in the training mixture); the verb sentence is F037 `N [_ V N [_ V]] V N` (held out).'
    """
    def trained(flag: bool) -> str:
        return "in the training mixture" if flag else "held out"

    return (f"The adjective sentence is {which.frame_adjective} `{which.skeleton_adjective}` with an adjective ({trained(which.trained_adjective)}); "
            f"the verb sentence is {which.frame_verb} `{which.skeleton_verb}` ({trained(which.trained_verb)}).")


def position_notes(at_adjective: int, at_verb: int, name: str) -> dict[int, str]:
    """The notes of the "Read / patch" row for a measurement that is read at one position of each sentence.

    Examples
    --------
    >>> position_notes(9, 8, "M2"), position_notes(7, 7, "M0")
    ({9: 'M2 (adjective sentence)', 8: 'M2 (verb sentence)'}, {7: 'M0'})
    """
    return {at_adjective: name} if at_adjective == at_verb else {at_adjective: f"{name} (adjective sentence)", at_verb: f"{name} (verb sentence)"}


def aligned_table(which: Contrast) -> str:
    """The pair of a contrast as a Markdown table with one column per position and a "Read / patch" row.

    The row names the swapped word, the shared verb (with M1 where it is reported) and, for each sentence, the
    position M2 and the control M0 are read at. The position of the relativizer measurement is in
    :func:`measurement_line` only.

    Examples
    --------
    >>> print(aligned_table(contrast("C1")))
    | Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
    |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
    | Adjective sentence | dog | which | **angry** | cat | **chases** | vanishes | `<sep>` | angry | cat | chases | which | dog | vanishes |
    | Verb sentence | dog | which | **hugs** | cat | **chases** | owl | `<sep>` | cat | hugs | which | dog | owl | chases |
    | Read / patch |  |  | swapped word |  | shared verb; M1 |  | M0 | M2 (verb sentence) | M2 (adjective sentence) |  |  |  |  |
    """
    pair = example_pair(which)
    at = pair.layout
    rows = {"Adjective sentence": pair.tokens(VERB_INTO_ADJ)[0][1:], "Verb sentence": pair.tokens(VERB_INTO_ADJ)[1][1:]}
    width = max(len(words) for words in rows.values())
    notes: dict[int, list[str]] = {at.swap: ["swapped word"], at.verb: ["shared verb; M1" if which.name in M1_CONTRASTS else "shared verb"]}
    for found in (position_notes(at.m2_adjective, at.m2_verb, "M2"), position_notes(at.m0_adjective, at.m0_verb, "M0")):
        for position, note in found.items():
            notes.setdefault(position, []).append(note)

    def show(word: str, position: int) -> str:
        word = f"`{word}`" if word == SEP else word
        return f"**{word}**" if position in (at.swap, at.verb) else word

    lines = ["| Position | " + " | ".join(str(p) for p in range(1, width + 1)) + " |", "|---" * (width + 1) + "|"]
    for name, words in rows.items():
        lines.append(f"| {name} | " + " | ".join(show(w, p) for p, w in enumerate(words, start=1)) + " |" + " |" * (width - len(words)))
    lines.append("| Read / patch | " + " | ".join("; ".join(notes.get(p, [])) for p in range(1, width + 1)) + " |")
    return "\n".join(lines)


def where_text(at_adjective: int, at_verb: int) -> str:
    """Where a measurement is read, in words.

    Examples
    --------
    >>> where_text(7, 7), where_text(12, 11)
    ('position 7 of both sentences', 'position 12 of the adjective sentence and position 11 of the verb sentence')
    """
    return (f"position {at_adjective} of both sentences" if at_adjective == at_verb
            else f"position {at_adjective} of the adjective sentence and position {at_verb} of the verb sentence")


def measurement_line(which: Contrast) -> str:
    """One line with the positions and tokens of the measurements of a contrast: M2, the control M0, M1 and, for the
    record, the relativizer measurement (the first design's M2).

    Examples
    --------
    >>> print(measurement_line(contrast("C4")))
    M2: `logit(hugs) − logit(chases)` where `owl` has just been written, position 12 of the adjective sentence (head-final word 2, `chases`, is predicted) and position 10 of the verb sentence (head-final word 1, `hugs`, is predicted). M0, the control: `logit(owl) − logit(angry)` where head-final word 0 is predicted, position 10 of the adjective sentence and position 9 of the verb sentence. M1 is not reported: a verb follows the shared verb in both sentences. For the record, the relativizer measurement: `logit(who) − logit(chases)` where head-final word 2 is predicted, position 12 of the adjective sentence and position 11 of the verb sentence.
    """
    at = example_pair(which).layout
    m2 = (f"M2: `logit({at.swapped_verb}) − logit({at.shared_verb})` where `{at.noun}` has just been written, position {at.m2_adjective} of the "
          f"adjective sentence (head-final word {at.j}, `{at.shared_verb}`, is predicted) and position {at.m2_verb} of the verb sentence "
          f"(head-final word {at.j - 1}, `{at.swapped_verb}`, is predicted).")
    m0 = (f"M0, the control: `logit({at.noun}) − logit({at.adjective})` where head-final word {at.j - 2} is predicted, "
          f"{where_text(at.m0_adjective, at.m0_verb)}.")
    if which.name in M1_CONTRASTS:
        m1 = f"M1: `{M1_FORMULA}` of the next word at position {at.verb} of both sentences."
    else:
        m1 = f"M1 is not reported: {M1_NOT_REPORTED[which.name]}.".replace(SEP, f"`{SEP}`")
    relativizer = (f"For the record, the relativizer measurement: `logit({at.relativizer}) − logit({at.shared_verb})` where head-final word "
                   f"{at.j} is predicted, {where_text(at.rel_adjective, at.rel_verb)}.")
    return " ".join((m2, m0, m1, relativizer))


def section(which: Contrast, with_figure: bool = False) -> str:
    """The subsection of a contrast: heading, frames, aligned table, measurement line and, for the README, the figure."""
    parts = [heading(which), frames_line(which), aligned_table(which), measurement_line(which)]
    if with_figure:
        parts.append(f"![{which.name}, {VERB_INTO_ADJ}](design/{which.name}_{VERB_INTO_ADJ}.png)")
    return "\n\n".join(parts)


def tables_text() -> str:
    """The text of ``design/aligned_tables.md``: every contrast."""
    intro = ("# Experiment 5: the eight contrasts, aligned by position\n\n"
             "Written by `design_figures.py` from the grammar, with the words of `contrasts.EXAMPLE` and no determiners. `<bos>` is "
             "position 0 and is left out; head-final word `k`, counted from 0, is predicted at position n + 1 + `k`, with n the "
             "sentence's number of head-initial words. M2 is read in each sentence where the relative clause's noun has just been "
             "written, so its two positions differ even where the sentences have one length. The relativizer measurement is the first "
             "design's M2 and is kept for the record.")
    return "\n\n".join([intro, *(section(which) for which in CONTRASTS)]) + "\n"


def readme_block() -> str:
    """The block of the README between the two markers: one subsection per contrast from C2 on (C1 is shown earlier)."""
    return "\n\n".join(section(which, with_figure=True) for which in CONTRASTS[1:])


def write_readme_block(path: Path = README) -> Path:
    """Replace what stands between the two ``contrasts`` markers of the README with :func:`readme_block`; the markers stay.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     copy = Path(tmp) / "README.md"
    ...     _ = copy.write_text(f"before\\n\\n{START}\\nold\\n{END}\\n\\nafter\\n")
    ...     text = write_readme_block(copy).read_text()
    >>> text.startswith(f"before\\n\\n{START}\\n### C2: "), text.endswith(f".png)\\n{END}\\n\\nafter\\n"), "old" in text
    (True, True, False)
    """
    text = path.read_text()
    assert text.count(START) == 1 and text.count(END) == 1 and text.index(START) < text.index(END), path
    head, rest = text.split(START)
    _, tail = rest.split(END)
    path.write_text(f"{head}{START}\n{readme_block()}\n{END}{tail}")
    return path


def main() -> None:
    """Write the nine figures, the aligned tables and the README's block."""
    for which in CONTRASTS:
        print(figure(which))
    print(figure(contrast("C1"), ADJ_INTO_VERB))
    path = DESIGN / "aligned_tables.md"
    path.write_text(tables_text())
    print(path)
    print(write_readme_block())


if __name__ == "__main__":
    main()
