"""Tests of the design outputs of Experiment 5: the figures, the aligned tables, the README's block and the unpatched check."""

from __future__ import annotations

import re

import numpy as np
import pytest

from experiments.exp5 import design_figures, run_unpatched_check
from experiments.exp5.closuregrid import Unpatched
from experiments.exp5.config import CONTRAST_NAMES, DESIGN, M1_CONTRASTS, MIN_KEPT, N_PAIRS, README, SEEDS, VARIANTS
from experiments.exp5.contrasts import CONTRASTS, contrast
from experiments.exp5.pairs import sample_pairs

OLD_NAMES = re.compile(r"(?<=[a-z0-9,] )[AB]\b|\([AB] \d")
"""The sentence names of the design stage, ``A`` and ``B``, as a word of a sentence or at the start of a parenthesis."""

FIRST_DESIGN_NOTE = "was written before M2 was redefined"
"""Words of the sentence the README has above its "Unpatched check" block for as long as ``design/unpatched_check.md``
is the page of the first design (the check has not been run again for seeds 42 to 46 since M2 was redefined)."""


def of_the_first_design(page: str) -> bool:
    """Whether a page of the unpatched check was written before M2 was redefined on 2026-12-22: it has rows of values,
    with the first design's five values, and none with the current columns."""
    old = [line for line in page.splitlines() if line.startswith("| 4") and len(run_unpatched_check.cells_of(line)) == 11]
    return bool(old) and not run_unpatched_check.read_rows(page)


def test_figures_are_the_nine_of_the_design():
    expected = {f"{name}_verb_into_adj.png" for name in CONTRAST_NAMES} | {"C1_adj_into_verb.png"}
    assert {path.name for path in DESIGN.glob("*.png")} == expected  # and none with the old A / B names


def test_aligned_tables_are_current():
    text = (DESIGN / "aligned_tables.md").read_text()
    assert text == design_figures.tables_text()
    assert text.count("\n### ") == 8 and text.count("| Adjective sentence |") == 8 == text.count("| Verb sentence |") == text.count("| Read / patch |")
    assert " A " not in text and " B " not in text and "readout" not in text
    assert text.count("M2: `logit(hugs) − logit(chases)` where `") == 8 == text.count("For the record, the relativizer measurement: ")
    assert "| M2 |" not in text  # M2 has a position in each sentence, and they never coincide in the variant without determiners


def test_readme_block_is_current_and_starts_at_c2():
    readme = README.read_text()
    assert readme.count(design_figures.START) == 1 == readme.count(design_figures.END)
    block = readme.split(design_figures.START)[1].split(design_figures.END)[0]
    assert block == f"\n{design_figures.readme_block()}\n"
    assert [line.split(":")[0] for line in block.splitlines() if line.startswith("### ")] == [f"### {name}" for name in CONTRAST_NAMES[1:]]
    for name in CONTRAST_NAMES[1:]:
        assert f"![{name}, verb_into_adj](design/{name}_verb_into_adj.png)" in block and (DESIGN / f"{name}_verb_into_adj.png").is_file()
    assert "![C1, verb_into_adj](design/C1_verb_into_adj.png)" in readme.split(design_figures.START)[0]  # C1 is shown earlier


def test_the_c1_table_is_the_one_written_in_the_readme():
    readme = README.read_text()
    for line in design_figures.aligned_table(contrast("C1")).splitlines():
        assert line in readme, line


@pytest.mark.parametrize("which", CONTRASTS, ids=lambda c: c.name)
def test_measurement_line_and_table_say_where_each_measurement_is_read(which):
    line, table = design_figures.measurement_line(which), design_figures.aligned_table(which)
    pair = design_figures.example_pair(which)
    at = pair.layout
    assert line.startswith(f"M2: `logit(hugs) − logit(chases)` where `{at.noun}` has just been written, position {at.m2_adjective} of the adjective "
                           f"sentence (head-final word {at.j}, `chases`, is predicted) and position {at.m2_verb} of the verb sentence (head-final "
                           f"word {at.j - 1}, `hugs`, is predicted). M0, the control: `logit({at.noun}) − logit(angry)` where head-final word "
                           f"{at.j - 2} is predicted, ")
    assert line.endswith(f"For the record, the relativizer measurement: `logit({at.relativizer}) − logit(chases)` where head-final word {at.j} is "
                         f"predicted, {design_figures.where_text(at.rel_adjective, at.rel_verb)}.")
    assert line.index("M2: ") < line.index("M0, the control: ") < line.index("M1") < line.index("For the record, the relativizer measurement")
    rows = [[cell.strip() for cell in row.split("|")[2:-1]] for row in table.splitlines()[2:]]  # one cell per position, from position 1
    adjective, verb, notes = rows
    assert notes[at.swap - 1] == "swapped word" and (adjective[at.swap - 1], verb[at.swap - 1]) == ("**angry**", "**hugs**")
    if which.name in M1_CONTRASTS:
        assert f"M1: `log P(verb) − log P(Det, Adj, N)` of the next word at position {at.verb} of both sentences." in line
        assert notes[at.verb - 1] == "shared verb; M1"
    else:
        assert "M1 is not reported: " in line and notes[at.verb - 1] == "shared verb"
    # the column marked M2 for a sentence holds the noun in that sentence, and the next column the verb that sentence has next
    assert at.m2_adjective != at.m2_verb and "M2" not in notes  # never one column, even where the sentences have one length
    assert notes[at.m2_adjective - 1] == "M2 (adjective sentence)" and (adjective[at.m2_adjective - 1], adjective[at.m2_adjective]) == (at.noun, "chases")
    assert "M2 (verb sentence)" in notes[at.m2_verb - 1].split("; ") and (verb[at.m2_verb - 1], verb[at.m2_verb]) == (at.noun, "hugs")
    if at.m0_adjective == at.m0_verb:
        assert notes[at.m0_adjective - 1] == "M0" and f"position {at.m0_adjective} of both sentences" in line
    else:  # the adjective sentence is one word longer: its M0 position is the verb sentence's M2 position
        assert notes[at.m0_adjective - 1] == "M2 (verb sentence); M0 (adjective sentence)" and notes[at.m0_verb - 1] == "M0 (verb sentence)"
        assert f"position {at.m0_adjective} of the adjective sentence and position {at.m0_verb} of the verb sentence" in line
    assert (adjective[at.m0_adjective], verb[at.m0_verb]) == ("angry", at.noun)  # the word each M0 position predicts
    assert not [note for note in notes if "relativizer" in note]  # the relativizer measurement is in the line only


def test_the_m2_columns_of_c1_differ_by_one_where_the_sentences_have_one_length():
    table = design_figures.aligned_table(contrast("C1")).splitlines()
    assert table[-1] == "| Read / patch |  |  | swapped word |  | shared verb; M1 |  | M0 | M2 (verb sentence) | M2 (adjective sentence) |  |  |  |  |"
    assert design_figures.position_notes(9, 8, "M2") == {9: "M2 (adjective sentence)", 8: "M2 (verb sentence)"}
    assert design_figures.position_notes(7, 7, "M0") == {7: "M0"}
    line = design_figures.measurement_line(contrast("C1"))
    assert "position 9 of the adjective sentence (head-final word 2, `chases`, is predicted) and position 8 of the verb sentence" in line


@pytest.mark.parametrize("which", CONTRASTS, ids=lambda c: c.name)
def test_a_figure_marks_m2_in_each_run_and_m1_only_where_m1_is_reported(which, monkeypatch, tmp_path):
    """The grey prediction line of M2 is drawn in panel b from the counterfactual's own M2 position and in panel c from
    the original's; the one of M1 (at the shared verb, panel c) for C1 to C3 and their trained versions only."""
    at = design_figures.example_pair(which).layout
    reported = which.name in M1_CONTRASTS
    assert design_figures.measured_columns(at.verb, at.m2_adjective, reported) == ((at.verb, at.m2_adjective) if reported else (at.m2_adjective,))
    assert reported == (which.name not in ("C4", "C5"))
    lines, drawn, calls = [], design_figures.draw, []
    monkeypatch.setattr(design_figures, "prediction_elbow", lambda ax, position, ys, number_y: lines.append(position))

    def spy(*args):
        assert args[-1] is reported and args[7] == design_figures.m1_text(which)  # figure() says whether M1 is reported
        calls.append(args[3:7] + (args[8],))
        return drawn(*args)

    monkeypatch.setattr(design_figures, "draw", spy)
    assert design_figures.figure(which, folder=tmp_path).is_file()
    assert calls == [(at.swap, at.verb, at.m2_adjective, at.m2_verb, "logit(hugs) − logit(chases)")]  # the swapped verb against the shared verb
    assert lines == [at.m2_verb] + ([at.verb, at.m2_adjective] if reported else [at.m2_adjective])
    lines.clear(), calls.clear()
    assert design_figures.figure(which, "adj_into_verb", tmp_path).is_file()
    assert calls == [(at.swap, at.verb, at.m2_verb, at.m2_adjective, "logit(hugs) − logit(chases)")]
    assert lines == [at.m2_adjective] + ([at.verb, at.m2_verb] if reported else [at.m2_verb])


def test_draw_refuses_m2_positions_that_do_not_hold_the_same_noun(tmp_path):
    pair = design_figures.example_pair(contrast("C1"))
    original, counterfactual = (tokens[1:] for tokens in pair.tokens("verb_into_adj"))
    arguments = (original, counterfactual, ("adjective sentence", "verb sentence"), 3, 5)
    assert design_figures.draw(*arguments, 9, 8, "m1", "m2", tmp_path / "right.png").is_file()
    with pytest.raises(AssertionError):
        design_figures.draw(*arguments, 9, 9, "m1", "m2", tmp_path / "wrong.png")  # the first design's position of the verb sentence
    assert not (tmp_path / "wrong.png").exists()


def test_readme_says_which_sentence_is_longer_in_each_variant():
    """The README's statements about the lengths and about how far apart the two positions of M2 are, against the
    sampler: bare and det differ in C1 to C3."""
    readme = README.read_text()
    assert ("In the bare variant the two sentences of C1 to C3 have the same length, and the adjective sentence's position is one higher; in the "
            "other contrasts the adjective sentence is one word longer and its position is two higher.") in readme
    assert "so there the two positions are the same number." in readme
    assert "in C1 to C3 the verb sentence is the longer one (its matrix object takes a determiner" in readme
    assert ("In C4, C5 and the trained versions the adjective sentence is one word longer than the verb sentence, in both variants. In C1 to C3 "
            "the two sentences have the same length in the bare variant, and the verb sentence is one word longer in the det variant.") in readme
    assert "In C1 to C3 this is also the same absolute position;" not in readme  # the earlier wording, true of the bare variant only
    for name in CONTRAST_NAMES:
        for variant in VARIANTS:
            at = sample_pairs(name, variant, 1)[0].layout
            expected = 1 if name not in ("C1", "C2", "C3") else 0 if variant == "bare" else -1
            assert at.n_adjective - at.n_verb == expected == at.rel_adjective - at.rel_verb == at.m0_adjective - at.m0_verb, (name, variant)
            assert at.m2_adjective - at.m2_verb == expected + 1, (name, variant)  # the adjective sentence is one head-final word ahead at the noun


def made_up_checks() -> tuple[dict, dict]:
    """Checks of two seeds in which seed 7 translates everything and seed 8 loses pairs in four chosen ways."""
    all_right, x = np.ones(N_PAIRS, bool), np.ones(N_PAIRS)

    def check(adjective: int = N_PAIRS, verb: int = N_PAIRS, d_verb: float = -9.0, ld_verb: float = 20.0) -> Unpatched:
        # the first `adjective` adjective sentences and the last `verb` verb sentences are translated
        return Unpatched(np.arange(N_PAIRS) < adjective, np.arange(N_PAIRS) >= N_PAIRS - verb, ld_adjective=-20.0 * x, ld_verb=ld_verb * x,
                         ld0_adjective=-12.0 * x, ld0_verb=13.0 * x, ldrel_adjective=-17.0 * x, ldrel_verb=15.0 * x, d_adjective=10.0 * x,
                         d_verb=d_verb * x)

    checks = {(seed, name, variant): check() for seed in (7, 8) for variant in VARIANTS for name in CONTRAST_NAMES}
    checks[8, "C1", "bare"] = check(verb=MIN_KEPT - 1)                 # blank: 15 kept
    checks[8, "C2", "bare"] = check(adjective=40, verb=40)             # 16 kept (pairs 24 to 39): reported with fewer than 64
    checks[8, "C3", "det"] = check(verb=0)                             # nothing kept: dashes on the page
    checks[8, "C4", "det"] = check(adjective=50)                       # a sentence of a frame in the training mixture
    checks[7, "C5", "bare"] = check(d_verb=0.3)
    checks[7, "C1-trained", "det"] = check(d_verb=1.5, ld_verb=-3.0)   # the two sentences are not separated
    examples = {key: Unpatched(all_right[:1], all_right[:1], *(x[:1] for _ in range(8))) for key in checks}
    examples[8, "C3", "det"] = Unpatched(all_right[:1], ~all_right[:1], *(x[:1] for _ in range(8)))
    return checks, examples


def test_unpatched_page_is_read_back_as_it_was_written():
    checks, examples = made_up_checks()
    page = run_unpatched_check.page_text(checks, examples)
    rows = run_unpatched_check.read_rows(page)
    assert [(row.seed, row.variant, row.contrast) for row in rows] == [(seed, variant, name) for seed in (7, 8) for variant in VARIANTS for name in CONTRAST_NAMES]
    for row in rows:
        check = checks[row.seed, row.contrast, row.variant]
        assert (row.adjective, row.verb, row.kept) == (int(check.translated_adjective.sum()), int(check.translated_verb.sum()), int(check.keep.sum()))
        assert row.reported == (row.kept >= 16)
        if row.kept:
            for name in run_unpatched_check.VALUE_NAMES:
                assert getattr(row, name).mean == getattr(check, name)[0], name
            assert row.ld_verb.low == row.ld_verb.high == row.ld_verb.mean
        else:
            assert all(getattr(row, name) is None for name in run_unpatched_check.VALUE_NAMES)
    assert {row.name: row.kept for row in rows if row.kept < N_PAIRS} == {"bare seed 8 C1": 15, "bare seed 8 C2": 16, "det seed 8 C3": 0, "det seed 8 C4": 50}
    found = run_unpatched_check.read_examples(page)
    assert set(found) == set(checks) and {key: cell for key, cell in found.items() if cell != "both"} == {(8, "C3", "det"): "adjective sentence only"}
    # the columns of the table of values: M1's D, then the LD of M2, of M0 and of the relativizer measurement, each in both sentences
    head = [line for line in page.splitlines() if line.startswith("| Seed | Contrast | Variant |")]
    assert len(head) == 1 and run_unpatched_check.cells_of(head[0])[6:] == list(run_unpatched_check.VALUE_HEADS)
    assert run_unpatched_check.VALUE_NAMES == ("d_adjective", "d_verb", "ld_adjective", "ld_verb", "ld0_adjective", "ld0_verb", "ldrel_adjective",
                                               "ldrel_verb") and run_unpatched_check.N_CELLS == 14
    assert ("| 7 | C1 | bare | 64 | 64 | 64 | +10.0 (+10.0 to +10.0) | -9.0 (-9.0 to -9.0) | -20.0 (-20.0 to -20.0) | +20.0 (+20.0 to +20.0) | "
            "-12.0 (-12.0 to -12.0) | +13.0 (+13.0 to +13.0) | -17.0 (-17.0 to -17.0) | +15.0 (+15.0 to +15.0) |") in page
    assert "second number" not in page.lower() and "readout" not in page.lower() and not of_the_first_design(page)


def test_a_page_of_the_first_design_is_not_read_as_a_current_one():
    """The page written before M2 was redefined has five values per row. Its rows are not read, and the README's block
    is not built from it."""
    old = "| 42 | C1 | bare | 64 | 64 | 64 | +10.1 (+9.9 to +10.3) | -8.9 (-9.0 to -8.9) | -19.3 (-23.3 to -16.5) | +24.7 (+19.3 to +30.3) | +15.8 (+11.6 to +22.4) |"
    assert run_unpatched_check.read_rows(old) == [] and of_the_first_design(old)
    with pytest.raises(AssertionError, match="run the check again"):
        run_unpatched_check.readme_block(old)


def test_readme_block_of_a_made_up_page_says_what_the_page_says():
    block = run_unpatched_check.readme_block(run_unpatched_check.page_text(*made_up_checks()))
    lines = block.splitlines()
    bullets = [line for line in lines if line.startswith("- ")]
    assert lines[0] == "Pairs with both sentences translated exactly, of 64, variant `bare`:" and "| 8 | 15 | 16 | 64 | 64 | 64 | 64 | 64 | 64 |" in lines
    assert "Pairs with both sentences translated exactly, of 64, variant `det`:" in lines and "| 8 | 64 | 64 | 0 | 50 | 64 | 64 | 64 | 64 |" in lines
    assert lines.count("| 7 | 64 | 64 | 64 | 64 | 64 | 64 | 64 | 64 |") == 2
    assert bullets[0] == ("- **Blank grids at offset 0** (fewer than 16 kept pairs; the kept count is in parentheses): bare seed 8 C1 (15); "
                          "det seed 8 C3 (0).")
    assert bullets[1] == "- **Reported with fewer than 64 pairs:** bare seed 8 C2 (16); det seed 8 C4 (50)."
    assert bullets[2] == ("- **Which sentence is mistranslated** (translated, of 64): bare seed 8 C1: verb sentence 15; bare seed 8 C2: adjective "
                          "sentence 40, verb sentence 40; det seed 8 C3: verb sentence 0; det seed 8 C4: adjective sentence 50. Of a frame in the "
                          "training mixture: bare seed 8 C2, adjective sentence; det seed 8 C4, adjective sentence.")
    assert bullets[3] == "- **Translated in full**, both variants: every contrast by seed 7; by every seed, C5, C1-trained, C2-trained and C3-trained."
    # the ranges leave out the two blank grids; C1-trained det of seed 7 has D = +1.5 and LD = -3.0 in the verb sentence
    assert "its mean is +10.0 in the adjective sentence and −9.0 to +1.5 in the verb sentence. It does **not** have opposite signs" in bullets[5]
    assert bullets[6].startswith("- On C4, where M1 is not reported (a verb follows the shared verb in both sentences), the mean of `D` is +10.0 in")
    assert bullets[7].endswith("the mean of `D` is +10.0 in the adjective sentence and −9.0 to +0.3 in the verb sentence.") and "`<sep>`" in bullets[7]
    assert bullets[8] == ("- **M2's `LD = logit(swapped verb) − logit(shared verb)`**, read where the relative clause's noun has just been written, "
                          "every contrast: its mean is −20.0 in the adjective sentence and −3.0 to +20.0 in the verb sentence; it does **not** have "
                          "opposite signs in the two sentences for every kept pair.")
    assert bullets[9] == ("- **M0's `LD = logit(noun) − logit(adjective)`**, the control, read where the first head-final word on which the two "
                          "translations differ is predicted, every contrast: its mean is −12.0 in the adjective sentence and +13.0 in the verb "
                          "sentence; negative in the adjective sentence and positive in the verb sentence for every kept pair.")
    assert bullets[10] == ("- The relativizer measurement's `LD = logit(relativizer) − logit(shared verb)` (the first design's M2, for the record), "
                           "read where head-final word `j` is predicted, every contrast: its mean is −17.0 in the adjective sentence and +15.0 in "
                           "the verb sentence; negative in the adjective sentence and positive in the verb sentence for every kept pair.")
    assert bullets[11].endswith("by every seed in every contrast and variant, except: det seed 8 C3 (adjective sentence only).") and len(bullets) == 12
    assert "second number" not in block.lower()
    checks, examples = made_up_checks()
    clean = {key: checks[7, "C1", "bare"] for key in checks}
    block = run_unpatched_check.readme_block(run_unpatched_check.page_text(clean, {key: examples[7, "C1", "bare"] for key in checks}))
    for expected in ("pairs; the kept count is in parentheses): none.", "- **Reported with fewer than 64 pairs:** none.",
                     "- **Which sentence is mistranslated** (translated, of 64): none.", "every contrast by seeds 7 and 8; by every seed, C1, C2, C3, C4, C5,",
                     "so each seed has the closure decision at the shared verb's own position by the last layer.",
                     "negative in the adjective sentence and positive in the verb sentence for every kept pair.",
                     "is translated in both sentences by every seed in every contrast and variant."):
        assert expected in block, expected


def test_readme_unpatched_block_is_the_one_of_the_tracked_page():
    """The README's section "Unpatched check" has the numbers of ``design/unpatched_check.md``, for both variants and all
    eight contrasts, and none of the names of the design stage.

    While the tracked page is the one of the first design (the check has not been run for seeds 42 to 46 since M2 was
    redefined on 2026-12-22), the block cannot be built from it; the README must then say so above the block. Once
    ``run_unpatched_check.py`` has been run for all seeds, the block must be the page's and the sentence must be gone.
    """
    readme, page = README.read_text(), (DESIGN / run_unpatched_check.FILE).read_text()
    assert readme.count(run_unpatched_check.START) == 1 == readme.count(run_unpatched_check.END)
    block = readme.split(run_unpatched_check.START)[1].split(run_unpatched_check.END)[0]
    section = readme.split("## Unpatched check")[1].split("\n## ")[0]
    assert block in section and "variant `bare`" in section and "variant `det`" in section
    if of_the_first_design(page):
        above = section.split(run_unpatched_check.START)[0]
        assert FIRST_DESIGN_NOTE in above and "run_unpatched_check.py" in above, "the README must say that its block is of the first design"
        assert "second number" in block  # the block is still the first design's
    else:
        assert block == f"\n{run_unpatched_check.readme_block(page)}\n"
        assert FIRST_DESIGN_NOTE not in readme, "the page is current: remove the sentence above the README's block"
    # the two tables of kept pairs, cell by cell, against the page's own tables (the same in both designs)
    for variant in VARIANTS:
        of_page = page.split(f"of {N_PAIRS}: variant `{variant}`")[1].split("\n## ")[0]
        of_readme = section.split(f"of {N_PAIRS}, variant `{variant}`:")[1].split("\n\n", 2)[1]
        rows = [line for line in of_page.splitlines() if line.startswith("| 4")]
        assert rows == [line for line in of_readme.splitlines() if line.startswith("| 4")] and len(rows) == len(SEEDS)
        assert all(len(run_unpatched_check.cells_of(row)) == 1 + len(CONTRAST_NAMES) for row in rows)
    # every grid the page gives fewer than 16 kept pairs is named as blank, with its count
    blank = [line for line in section.splitlines() if line.startswith("- **Blank grids at offset 0**")][0]
    counts = [run_unpatched_check.cells_of(line)[:6] for line in page.splitlines()
              if line.startswith("| 4") and (" | bare | " in line or " | det | " in line)]
    short = [(seed, name, variant, kept) for seed, name, variant, _, _, kept in counts if int(kept) < MIN_KEPT]
    assert len(counts) == len(SEEDS) * len(VARIANTS) * len(CONTRAST_NAMES)
    assert len(short) == blank.count(" seed ") and all(f"{variant} seed {seed} {name} ({kept})" in blank for seed, name, variant, kept in short)
    assert not OLD_NAMES.search(readme) and "readout" not in readme.lower()
    assert OLD_NAMES.search("seed 43 mistranslates B in C1") and OLD_NAMES.search("(A 7 right, B 32)") and OLD_NAMES.search("separates A from B")


def test_unpatched_check_covers_every_seed_contrast_and_variant():
    text = (DESIGN / run_unpatched_check.FILE).read_text()
    rows = [line.split(" | ")[:3] for line in text.splitlines() if line.startswith("| 4") and (" | bare | " in line or " | det | " in line)]
    assert rows == [[f"| {seed}", name, variant] for seed in SEEDS for variant in VARIANTS for name in CONTRAST_NAMES]
    assert " A " not in text and " B " not in text and not OLD_NAMES.search(text)


@pytest.mark.checkpoint
def test_unpatched_check_is_current_for_seed_42(checkpoint, tmp_path):
    """Running the check again for the paper's model gives the rows of the tracked page.

    While the tracked page is the one of the first design, the values the two designs share are compared: the counts,
    M1's ``D``, the first design's ``LD`` (now the relativizer measurement's) and its second number (now M2's ``LD`` in
    the verb sentence, the same two logits at the same position).
    """
    readme = README.read_text()
    run_unpatched_check.main(["--seeds", "42", "--out", str(tmp_path)])
    assert README.read_text() == readme and [path.name for path in tmp_path.iterdir()] == [run_unpatched_check.FILE]  # another folder: the README stays
    page, tracked_page = (tmp_path / run_unpatched_check.FILE).read_text(), (DESIGN / run_unpatched_check.FILE).read_text()
    again = [line for line in page.splitlines() if line.startswith("| 42 |")]
    tracked = [line for line in tracked_page.splitlines() if line.startswith("| 42 |")]
    assert len(again) == 4 + 16 == len(tracked)  # a row in each of the four seed tables, and the sixteen rows of values
    rows = run_unpatched_check.read_rows(page)
    assert len(rows) == 16 and all(row.kept == N_PAIRS for row in rows)
    for row in rows:  # each sentence prefers its own next word, at each of the three positions
        for name in ("ld", "ld0", "ldrel"):
            assert getattr(row, f"{name}_adjective").high < 0 < getattr(row, f"{name}_verb").low, (row.name, name)
    if not of_the_first_design(tracked_page):
        assert again == tracked
        return
    values, old_values = ([line for line in lines if " | bare | " in line or " | det | " in line] for lines in (again, tracked))
    assert [line for line in again if line not in values] == [line for line in tracked if line not in old_values]  # the counts and the example pairs
    assert len(values) == 16 == len(old_values)
    for new, old in zip(values, old_values):
        new, old = run_unpatched_check.cells_of(new), run_unpatched_check.cells_of(old)
        assert len(new) == run_unpatched_check.N_CELLS and len(old) == 11
        d, m2, relativizer = new[6:8], new[8:10], new[12:14]
        assert new[:6] == old[:6] and d == old[6:8] and relativizer == old[8:10] and m2[1] == old[10], new[:3]
