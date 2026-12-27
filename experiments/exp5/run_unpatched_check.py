"""Unpatched check of the eight verb-closure contrasts on seeds 42 to 46: no intervention, only what the design needs to know.

    uv run python experiments/exp5/run_unpatched_check.py            # seeds 42-46, under a minute on 2 CPU threads
    uv run python experiments/exp5/run_unpatched_check.py --seeds 42 --out DIR

Writes ``design/unpatched_check.md`` (:func:`page_text`). Per seed, contrast and variant, on the 64 pairs of the sampler
(``pairs.py``) at position offset 0: how many pairs have both sentences translated exactly, and on those the unpatched
values of the measurements (``closuregrid.unpatched``), each in both sentences at its own reading position: M1's ``D``
at the shared verb, M2's ``LD = logit(swapped verb) - logit(shared verb)`` where the relative clause's noun has just
been written, the control M0's ``LD = logit(noun) - logit(adjective)``, and, for the record, the ``LD`` of the
relativizer measurement (the first design's M2). The README's example pair of each contrast is checked the same way.

When the page is written to ``design/`` (the default), the block of the README between ``<!-- unpatched:start -->`` and
``<!-- unpatched:end -->`` is written from the page as well (:func:`readme_block`): the two tables of kept pairs, the
grids that will be blank, which sentence is mistranslated, and the ranges of the unpatched measurements. The block is
a function of the page's text alone, so a test can tell without a model whether the README is current.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from experiments.exp5.closuregrid import Unpatched, load_seed, unpatched
from experiments.exp5.config import (
    CONTRAST_NAMES, DESIGN, M1_CONTRASTS, M1_NOT_REPORTED, MAIN_OFFSET, MIN_KEPT, N_PAIRS, README, SEEDS, VARIANTS,
)
from experiments.exp5.contrasts import EXAMPLE, contrast
from experiments.exp5.pairs import build_pair, sample_pairs

FILE: str = "unpatched_check.md"
"""Name of the page, under ``config.DESIGN``."""

START, END = "<!-- unpatched:start -->", "<!-- unpatched:end -->"
"""The two comment markers of the README between which :func:`write_readme_block` writes."""

Checks = Mapping[tuple[int, str, str], Unpatched]
"""(seed, contrast, variant) -> the unpatched check of its pairs."""

EXAMPLE_HEADING: str = "## The README's example pair of each contrast, variant `{variant}`: which of its two sentences the seed translates"
"""Heading of the page's table of the example pair, per variant."""

BOTH: str = "both"
"""Cell of the example table when the seed translates both sentences of the example pair."""

VALUE_NAMES: tuple[str, ...] = ("d_adjective", "d_verb", "ld_adjective", "ld_verb", "ld0_adjective", "ld0_verb", "ldrel_adjective", "ldrel_verb")
"""The unpatched values of the page's table, in the order of its columns: fields of ``closuregrid.Unpatched`` and of :class:`Row`."""

VALUE_HEADS: tuple[str, ...] = ("D, adjective sentence", "D, verb sentence", "M2's LD, adjective sentence", "M2's LD, verb sentence",
                                "M0's LD, adjective sentence", "M0's LD, verb sentence", "Relativizer LD, adjective sentence",
                                "Relativizer LD, verb sentence")
"""The heads of those columns."""

N_CELLS: int = 6 + len(VALUE_NAMES)
"""Cells of a row of the page's table of values: seed, contrast, variant, three counts, the values."""


def span(values: np.ndarray, keep: np.ndarray) -> str:
    """Mean (min to max) of the kept values, or a dash when no pair is kept.

    Examples
    --------
    >>> span(np.array([1.0, 2.0, 9.0]), np.array([True, True, False])), span(np.array([1.0]), np.array([False]))
    ('+1.5 (+1.0 to +2.0)', '–')
    """
    if not keep.any():
        return "–"
    kept = values[keep]
    return f"{kept.mean():+.1f} ({kept.min():+.1f} to {kept.max():+.1f})"


def value_row(seed: int, name: str, variant: str, before: Unpatched) -> str:
    """One row of the table of unpatched values.

    Examples
    --------
    >>> ok, x = np.array([True, True]), np.array([1.0, 3.0])
    >>> value_row(42, "C1", "bare", Unpatched(ok, ok, -x, x, -x, x, -x, x, x, -x))  # doctest: +NORMALIZE_WHITESPACE
    '| 42 | C1 | bare | 2 | 2 | 2 | +2.0 (+1.0 to +3.0) | -2.0 (-3.0 to -1.0) | -2.0 (-3.0 to -1.0) | +2.0 (+1.0 to +3.0) |
     -2.0 (-3.0 to -1.0) | +2.0 (+1.0 to +3.0) | -2.0 (-3.0 to -1.0) | +2.0 (+1.0 to +3.0) |'
    """
    keep = before.keep
    cells = [int(before.translated_adjective.sum()), int(before.translated_verb.sum()), int(keep.sum())]
    cells += [span(getattr(before, name), keep) for name in VALUE_NAMES]
    return f"| {seed} | {name} | {variant} | " + " | ".join(str(cell) for cell in cells) + " |"


def example_cell(before: Unpatched) -> str:
    """Which of the two sentences of the README's example pair a seed translates.

    Examples
    --------
    >>> yes, no, x = np.array([True]), np.array([False]), np.zeros(1)
    >>> example_cell(Unpatched(yes, no, *[x] * 8)), example_cell(Unpatched(yes, yes, *[x] * 8))
    ('adjective sentence only', 'both')
    """
    adjective, verb = bool(before.translated_adjective[0]), bool(before.translated_verb[0])
    return BOTH if adjective and verb else "adjective sentence only" if adjective else "verb sentence only" if verb else "neither"


def page_text(checks: Checks, examples: Checks) -> str:
    """The text of ``design/unpatched_check.md``.

    Parameters
    ----------
    checks : Checks
        (seed, contrast, variant) -> the check of the sampler's pairs, for every contrast and variant of each seed.
    examples : Checks
        The same keys -> the check of the one pair of ``contrasts.EXAMPLE``.

    Returns
    -------
    str
        Per variant a table of the kept pairs (seed by contrast); one table of the unpatched values, a row per seed,
        variant and contrast; per variant a table of which sentences of the example pair each seed translates.

    Examples
    --------
    >>> ok, x = np.ones(64, bool), np.ones(64)
    >>> checks = {(42, name, variant): Unpatched(ok, ok, -x, x, -x, x, -x, x, x, -x) for variant in VARIANTS for name in CONTRAST_NAMES}
    >>> text = page_text(checks, checks)
    >>> [line for line in text.splitlines() if line.startswith("| 42 |")][0]
    '| 42 | 64 | 64 | 64 | 64 | 64 | 64 | 64 | 64 |'
    >>> text.count("| 42 |"), text.count("\\n## ")
    (20, 5)
    """
    seeds = sorted({seed for seed, _, _ in checks})
    header = ["| Seed | " + " | ".join(CONTRAST_NAMES) + " |", "|---" * (len(CONTRAST_NAMES) + 1) + "|"]
    values = ["| Seed | Contrast | Variant | Adjective sentence translated | Verb sentence translated | Both | " + " | ".join(VALUE_HEADS) + " |",
              "|---" * N_CELLS + "|"]
    values += [value_row(seed, name, variant, checks[seed, name, variant]) for seed in seeds for variant in VARIANTS for name in CONTRAST_NAMES]
    text = ["# Experiment 5: unpatched check of the eight contrasts", "",
            f"{N_PAIRS} singular pairs per contrast and variant (the sampler's pairs, `pairs.py`), position offset {MAIN_OFFSET}, no "
            "intervention. Written by `run_unpatched_check.py`.", ""]
    for variant in VARIANTS:
        rows = [f"| {seed} | " + " | ".join(str(int(checks[seed, name, variant].keep.sum())) for name in CONTRAST_NAMES) + " |" for seed in seeds]
        text += [f"## Pairs with both sentences translated exactly, of {N_PAIRS}: variant `{variant}`", "", *header, *rows, ""]
    text += ["## Unpatched measurements on those pairs: mean (min to max)", "",
             "- D: M1's metric, `log P(any verb) - log P(any determiner, adjective or noun)` of the next word at the shared verb. M1 is "
             "reported for C1 to C3 and their trained versions only; the other rows show why.",
             "- M2's LD: `logit(swapped verb) - logit(shared verb)` at the position of each sentence where the relative clause's noun has "
             "just been written. The shared verb is due in the adjective sentence (negative), the swapped verb in the verb sentence "
             "(positive).",
             "- M0's LD, the control: `logit(noun) - logit(adjective)` at the position of each sentence that predicts head-final word "
             "`j - 2`. The adjective is due in the adjective sentence (negative), the noun in the verb sentence (positive).",
             "- Relativizer LD, the first design's M2, for the record: `logit(relativizer) - logit(shared verb)` at the position of each "
             "sentence that predicts head-final word `j`. The shared verb is due in the adjective sentence (negative), the relativizer in "
             "the verb sentence (positive).", "", *values, ""]
    for variant in VARIANTS:
        rows = [f"| {seed} | " + " | ".join(example_cell(examples[seed, name, variant]) for name in CONTRAST_NAMES) + " |" for seed in seeds]
        text += [EXAMPLE_HEADING.format(variant=variant), "", *header, *rows, ""]
    return "\n".join(text)


# ----------------------------------------------------------------------------------------------------------------------
# the README's block, from the text of the page
# ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Span:
    """A cell ``mean (min to max)`` of the page's table of values, at the page's one decimal."""

    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class Row:
    """One row of the page's table of values: a seed, a contrast and a variant.

    Parameters
    ----------
    seed : int
    contrast, variant : str
    adjective, verb, kept : int
        Pairs whose adjective sentence, whose verb sentence, and whose two sentences are translated.
    d_adjective, d_verb, ld_adjective, ld_verb, ld0_adjective, ld0_verb, ldrel_adjective, ldrel_verb : Span or None
        The unpatched values over the kept pairs (:data:`VALUE_NAMES`): M1's ``D``, M2's ``LD``, M0's ``LD`` and the
        ``LD`` of the relativizer measurement, each in the adjective sentence and in the verb sentence; None when no
        pair is kept.
    """

    seed: int
    contrast: str
    variant: str
    adjective: int
    verb: int
    kept: int
    d_adjective: Span | None
    d_verb: Span | None
    ld_adjective: Span | None
    ld_verb: Span | None
    ld0_adjective: Span | None
    ld0_verb: Span | None
    ldrel_adjective: Span | None
    ldrel_verb: Span | None

    @property
    def reported(self) -> bool:
        """Whether a grid of this seed, contrast and variant is reported at the page's offset: at least ``MIN_KEPT`` kept pairs."""
        return self.kept >= MIN_KEPT

    @property
    def name(self) -> str:
        """``bare seed 43 C2``."""
        return f"{self.variant} seed {self.seed} {self.contrast}"


def cells_of(line: str) -> list[str]:
    """The cells of a line of a Markdown table.

    Examples
    --------
    >>> cells_of("| 42 | C1 | +2.0 (+1.0 to +3.0) |")
    ['42', 'C1', '+2.0 (+1.0 to +3.0)']
    """
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def read_span(cell: str) -> Span | None:
    """A cell written by :func:`span`, read back.

    Examples
    --------
    >>> read_span("-2.0 (-3.0 to -1.5)"), read_span("–")
    (Span(mean=-2.0, low=-3.0, high=-1.5), None)
    """
    if cell == "–":
        return None
    found = re.fullmatch(r"([+-]\d+\.\d) \(([+-]\d+\.\d) to ([+-]\d+\.\d)\)", cell)
    assert found is not None, cell
    return Span(*(float(number) for number in found.groups()))


def read_rows(page: str) -> list[Row]:
    """The rows of the table of values of a page written by :func:`page_text`, in the page's order.

    Examples
    --------
    >>> read_rows("| 46 | C2 | det | 64 | 0 | 0 | – | – | – | – | – | – | – | – |")[0].name
    'det seed 46 C2'
    >>> read_rows("| 46 | C2 | det | 64 | 0 | 0 | – | – | – | – | – |")  # a row of the first design's page, with its five values, is not read
    []
    """
    rows = []
    for line in page.splitlines():
        cells = cells_of(line)
        if len(cells) == N_CELLS and cells[0].isdigit():
            rows.append(Row(int(cells[0]), cells[1], cells[2], int(cells[3]), int(cells[4]), int(cells[5]), *(read_span(cell) for cell in cells[6:])))
    return rows


def read_examples(page: str) -> dict[tuple[int, str, str], str]:
    """(seed, contrast, variant) -> the cell of the page's tables of the example pair (:func:`example_cell`)."""
    found = {}
    for variant in VARIANTS:
        heading = EXAMPLE_HEADING.format(variant=variant)
        assert page.count(heading) == 1, heading
        for line in page.split(heading)[1].split("\n## ")[0].splitlines():
            cells = cells_of(line)
            if cells[0].isdigit():
                assert len(cells) == len(CONTRAST_NAMES) + 1, line
                found.update({(int(cells[0]), name, variant): cell for name, cell in zip(CONTRAST_NAMES, cells[1:])})
    return found


def listing(items: Sequence[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``; ``none`` for nothing.

    Examples
    --------
    >>> listing(["C4", "C5", "C1-trained"]), listing(["42", "44"]), listing([])
    ('C4, C5 and C1-trained', '42 and 44', 'none')
    """
    items = list(items)
    return "none" if not items else items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def means_range(spans: Sequence[Span | None]) -> str:
    """Smallest to largest of the means of some cells, with a true minus sign; a dash when there is none.

    Examples
    --------
    >>> means_range([Span(-9.1, -9.5, -8.8), Span(-8.4, -8.5, -8.4)]), means_range([Span(0.3, 0.0, 0.5)]), means_range([])
    ('−9.1 to −8.4', '+0.3', '–')
    """
    means = sorted(cell.mean for cell in spans if cell is not None)
    if not means:
        return "–"
    low, high = (f"{value:+.1f}".replace("-", "−") for value in (means[0], means[-1]))
    return low if low == high else f"{low} to {high}"


def counts_table(rows: Sequence[Row], variant: str) -> list[str]:
    """The lines of the table of kept pairs of a variant, seed by contrast."""
    lines = ["| Seed | " + " | ".join(CONTRAST_NAMES) + " |", "|---" * (len(CONTRAST_NAMES) + 1) + "|"]
    kept = {(row.seed, row.contrast): row.kept for row in rows if row.variant == variant}
    for seed in sorted({row.seed for row in rows}):
        lines.append(f"| {seed} | " + " | ".join(str(kept[seed, name]) for name in CONTRAST_NAMES) + " |")
    return lines


def readme_block(page: str) -> str:
    """The block of the README between the two ``unpatched`` markers, from the text of ``design/unpatched_check.md``.

    Parameters
    ----------
    page : str
        From :func:`page_text`.

    Returns
    -------
    str
        The two tables of kept pairs; the grids with fewer than ``MIN_KEPT`` kept pairs (blank) and those with fewer
        than all; which sentence is mistranslated, and whether its frame is held out; which seeds and contrasts are
        translated in full; the ranges, over the reported seeds, contrasts and variants, of the mean of M1's ``D``, of
        M2's ``LD``, of M0's ``LD`` and of the ``LD`` of the relativizer measurement; and the seeds that do not
        translate the example pair. Every number is the page's.

    Raises
    ------
    AssertionError
        When the page has no row with the current columns, as a page written before M2 was redefined on 2026-12-22.

    Examples
    --------
    >>> ok, x = np.ones(64, bool), np.ones(64)
    >>> half = np.arange(64) < 10
    >>> checks = {(42, name, variant): Unpatched(ok, ok, -x, x, -x, x, -x, x, x, -x) for variant in VARIANTS for name in CONTRAST_NAMES}
    >>> checks[42, "C1", "det"] = Unpatched(ok, half, -x, x, -x, x, -x, x, x, -x)
    >>> block = readme_block(page_text(checks, checks))
    >>> [line for line in block.splitlines() if line.startswith("- **Blank")][0]
    '- **Blank grids at offset 0** (fewer than 16 kept pairs; the kept count is in parentheses): det seed 42 C1 (10).'
    >>> [line for line in block.splitlines() if line.startswith("- **Which")][0]
    '- **Which sentence is mistranslated** (translated, of 64): det seed 42 C1: verb sentence 10. Every one of these sentences is of a held-out frame.'
    >>> [line for line in block.splitlines() if line.startswith("- **M2")][0]  # doctest: +NORMALIZE_WHITESPACE
    "- **M2's `LD = logit(swapped verb) − logit(shared verb)`**, read where the relative clause's noun has just been written, every contrast: its
     mean is −1.0 in the adjective sentence and +1.0 in the verb sentence; negative in the adjective sentence and positive in the verb sentence
     for every kept pair."
    """
    rows = read_rows(page)
    assert rows, "the page has no row of values with the current columns (a page of the first design has five values per row): run the check again"
    examples = read_examples(page)
    seeds = sorted({row.seed for row in rows})
    assert [(row.seed, row.variant, row.contrast) for row in rows] == [(s, v, c) for s in seeds for v in VARIANTS for c in CONTRAST_NAMES], "page"
    out = []
    for variant in VARIANTS:
        out += [f"Pairs with both sentences translated exactly, of {N_PAIRS}, variant `{variant}`:", "", *counts_table(rows, variant), ""]

    # which grids are blank, which lose pairs, and which sentence is at fault
    blank = [f"{row.name} ({row.kept})" for row in rows if not row.reported]
    fewer = [f"{row.name} ({row.kept})" for row in rows if row.reported and row.kept < N_PAIRS]
    wrong, trained_wrong = [], []
    for row in rows:
        parts = [f"{sentence} {count}" for sentence, count in (("adjective sentence", row.adjective), ("verb sentence", row.verb)) if count < N_PAIRS]
        if parts:
            wrong.append(f"{row.name}: {', '.join(parts)}")
        which = contrast(row.contrast)
        trained_wrong += [f"{row.name}, {sentence}" for sentence, count, trained in (
            ("adjective sentence", row.adjective, which.trained_adjective), ("verb sentence", row.verb, which.trained_verb)) if count < N_PAIRS and trained]
    full_seeds = [str(seed) for seed in seeds if all(row.kept == N_PAIRS for row in rows if row.seed == seed)]
    full_contrasts = [name for name in CONTRAST_NAMES if all(row.kept == N_PAIRS for row in rows if row.contrast == name)]
    held_out = ("Every one of these sentences is of a held-out frame." if not trained_wrong
                else "Of a frame in the training mixture: " + "; ".join(trained_wrong) + ".")
    out += [f"- **Blank grids at offset {MAIN_OFFSET}** (fewer than {MIN_KEPT} kept pairs; the kept count is in parentheses): {'; '.join(blank) or 'none'}.",
            f"- **Reported with fewer than {N_PAIRS} pairs:** {'; '.join(fewer) or 'none'}.",
            f"- **Which sentence is mistranslated** (translated, of {N_PAIRS}): " + ("none." if not wrong else "; ".join(wrong) + ". " + held_out),
            f"- **Translated in full**, both variants: every contrast by {'seed' if len(full_seeds) == 1 else 'seeds'} {listing(full_seeds)}; "
            f"by every seed, {listing(full_contrasts)}."]

    # the unpatched measurements, over the rows a grid is reported for
    reported = [row for row in rows if row.reported]
    m1_rows = [row for row in reported if row.contrast in M1_CONTRASTS]
    separated = all(row.d_adjective.low > 0 > row.d_verb.high for row in m1_rows)
    out.append(f"- The ranges below are over the seeds, contrasts and variants with at least {MIN_KEPT} kept pairs; each mean is over the kept pairs "
               "of one seed, contrast and variant.")
    out.append(f"- **M1's `D` separates the two sentences** on C1 to C3 and their trained versions: its mean is {means_range([r.d_adjective for r in m1_rows])} "
               f"in the adjective sentence and {means_range([r.d_verb for r in m1_rows])} in the verb sentence. "
               + ("It is positive in the adjective sentence and negative in the verb sentence for every kept pair of every seed, so each seed "
                  "has the closure decision at the shared verb's own position by the last layer."
                  if separated else "It does **not** have opposite signs in the two sentences for every kept pair."))
    for name, why in M1_NOT_REPORTED.items():
        of_contrast = [row for row in reported if row.contrast == name]
        out.append(f"- On {name}, where M1 is not reported ({why.replace('<sep>', '`<sep>`')}), the mean of `D` is "
                   f"{means_range([r.d_adjective for r in of_contrast])} in the adjective sentence and {means_range([r.d_verb for r in of_contrast])} "
                   "in the verb sentence.")
    for head, name in (("**M2's `LD = logit(swapped verb) − logit(shared verb)`**, read where the relative clause's noun has just been written", "ld"),
                       ("**M0's `LD = logit(noun) − logit(adjective)`**, the control, read where the first head-final word on which the two "
                        "translations differ is predicted", "ld0"),
                       ("The relativizer measurement's `LD = logit(relativizer) − logit(shared verb)` (the first design's M2, for the record), "
                        "read where head-final word `j` is predicted", "ldrel")):
        of_adjective, of_verb = [getattr(row, f"{name}_adjective") for row in reported], [getattr(row, f"{name}_verb") for row in reported]
        opposite = all(adjective.high < 0 < verb.low for adjective, verb in zip(of_adjective, of_verb))
        out.append(f"- {head}, every contrast: its mean is {means_range(of_adjective)} in the adjective sentence and {means_range(of_verb)} in "
                   "the verb sentence" + ("; negative in the adjective sentence and positive in the verb sentence for every kept pair."
                                          if opposite else "; it does **not** have opposite signs in the two sentences for every kept pair."))
    missed = [f"{variant} seed {seed} {name} ({cell})" for (seed, name, variant), cell in sorted(
        examples.items(), key=lambda item: (VARIANTS.index(item[0][2]), item[0][0], CONTRAST_NAMES.index(item[0][1]))) if cell != BOTH]
    out.append("- **The example pair** of the tables above (`contrasts.EXAMPLE`) is translated in both sentences by every seed in every contrast and "
               "variant" + ("." if not missed else ", except: " + "; ".join(missed) + "."))
    return "\n".join(out)


def write_readme_block(page: Path, readme: Path = README) -> Path:
    """Replace what stands between the two ``unpatched`` markers of the README with :func:`readme_block` of a page; the
    markers stay.

    Parameters
    ----------
    page : Path
        A page written by :func:`main`.
    readme : Path

    Returns
    -------
    Path
        ``readme``.

    Examples
    --------
    >>> import tempfile
    >>> ok, x = np.ones(64, bool), np.ones(64)
    >>> checks = {(42, name, variant): Unpatched(ok, ok, -x, x, -x, x, -x, x, x, -x) for variant in VARIANTS for name in CONTRAST_NAMES}
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     copy, page = Path(tmp) / "README.md", Path(tmp) / FILE
    ...     _ = copy.write_text(f"before\\n\\n{START}\\nold\\n{END}\\n\\nafter\\n"), page.write_text(page_text(checks, checks))
    ...     text = write_readme_block(page, copy).read_text()
    >>> text.startswith(f"before\\n\\n{START}\\nPairs with both sentences"), text.endswith(f".\\n{END}\\n\\nafter\\n"), "old" in text
    (True, True, False)
    """
    text = readme.read_text()
    assert text.count(START) == 1 and text.count(END) == 1 and text.index(START) < text.index(END), readme
    head, rest = text.split(START)
    _, tail = rest.split(END)
    readme.write_text(f"{head}{START}\n{readme_block(page.read_text())}\n{END}{tail}")
    return readme


def main(argv: Sequence[str] | None = None) -> None:
    """Run the check and write the page; with the default ``--out``, also the README's block.

    Parameters
    ----------
    argv : Sequence[str], optional
        Arguments without the program name; default ``sys.argv[1:]``.

    Examples
    --------
    >>> main(["--seeds", "42"])  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--out", type=Path, default=DESIGN, metavar="DIR",
                        help="folder of the page (default design/; the README's block is written with the default only)")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    checks: dict[tuple[int, str, str], Unpatched] = {}
    examples: dict[tuple[int, str, str], Unpatched] = {}
    for seed in args.seeds:
        bridge = load_seed(seed)
        for variant in VARIANTS:
            for name in CONTRAST_NAMES:
                checks[seed, name, variant] = unpatched(bridge, sample_pairs(name, variant), MAIN_OFFSET)
                examples[seed, name, variant] = unpatched(bridge, [build_pair(contrast(name), EXAMPLE, variant)], MAIN_OFFSET)
        del bridge
        print(f"seed {seed} done", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / FILE
    path.write_text(page_text(checks, examples))
    print(path)
    if args.out.resolve() == DESIGN.resolve():
        print(write_readme_block(path))


if __name__ == "__main__":
    main()
