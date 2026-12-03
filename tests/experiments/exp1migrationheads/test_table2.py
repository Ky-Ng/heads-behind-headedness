"""Table 2 (``table2``, ``run_table2_head_patching.py``): pooling, the paper's presentation, all 36 cells."""

from __future__ import annotations

import pytest

from experiments.exp1migrationheads import run_table2_head_patching
from experiments.exp1migrationheads.config import FRAMES, MIGRATION_LAYERS, RESULTS, TABLE2_ROWS
from experiments.exp1migrationheads.table2 import (
    POSITION_COLUMNS, cell_text, is_bold, latex_cell, latex_table, markdown_table, pool, table_cells, write_positions,
)
from residualpatching import heatmap
from residualpatching.metrics import LABELS, HeadPosition, PartOfSpeechRow

PAPER_TABLE = {
    # Table 2 as printed in the paper: row -> Layer 2 Head 0, Head 1, Both, Layer 3 Head 0, Head 1, Both
    "Relativizer": ("0.00", "1.00", "1.00", "0.00", "0.00", "0.00"),
    "Determiner": ("0.00", "0.00", "0.00", "0.89 ± 0.04", "0.11 ± 0.03", "1.00"),
    "Noun": ("0.23 ± 0.02", "0.40 ± 0.03", "0.81 ± 0.04", "-0.02 ± 0.02", "0.19 ± 0.04", "0.15 ± 0.02"),
    "Adjective": ("0.24 ± 0.02", "0.40 ± 0.03", "0.80 ± 0.04", "-0.02 ± 0.03", "0.19 ± 0.05", "0.13 ± 0.05"),
    "Verb": ("0.23 ± 0.02", "0.39 ± 0.03", "0.79 ± 0.05", "-0.04 ± 0.03", "0.21 ± 0.06", "0.12 ± 0.04"),
    "Adverb": ("0.14 ± 0.12", "0.45 ± 0.10", "0.66 ± 0.14", "-0.04 ± 0.02", "0.35 ± 0.15", "0.25 ± 0.11"),
}

PAPER_BOLD = {
    # the bold cells of the printed table: row -> column indices into the six columns above
    "Relativizer": {1, 2}, "Determiner": {3, 5}, "Noun": {2}, "Adjective": {2}, "Verb": {2}, "Adverb": {2},
}

RESEARCH = {
    # part of speech -> (pooled positions, the six (mean, std) cells at four decimals). Computed by the research code's
    # own functions (`head_rows(..., whole_sentence=True)`, `aggregate_rows(..., ("slot_class",))`) from the twelve
    # `<frame>_heads.npz` it stored for seed 42 under the full skeleton. Rounded to two decimals these are the cells of
    # its generated table paper_assets/head_patch/head_patching_s42_pos_table.tex, which also prints these position counts.
    "relativizer": (21, ((0.0014, 0.0011), (1.0006, 0.0012), (0.9992, 0.0019), (-0.0006, 0.0015), (-0.0000, 0.0008), (0.0002, 0.0021))),
    "determiner": (28, ((-0.0001, 0.0010), (-0.0008, 0.0016), (-0.0007, 0.0020), (0.8897, 0.0397), (0.1083, 0.0348), (1.0015, 0.0036))),
    "noun": (28, ((0.2307, 0.0232), (0.3958, 0.0333), (0.8068, 0.0429), (-0.0175, 0.0199), (0.1907, 0.0441), (0.1452, 0.0214))),
    "adjective": (28, ((0.2392, 0.0246), (0.3966, 0.0278), (0.8046, 0.0434), (-0.0243, 0.0288), (0.1884, 0.0452), (0.1302, 0.0469))),
    "verb": (33, ((0.2348, 0.0229), (0.3876, 0.0293), (0.7919, 0.0483), (-0.0409, 0.0294), (0.2125, 0.0557), (0.1171, 0.0380))),
    "adverb": (33, ((0.1406, 0.1215), (0.4486, 0.0970), (0.6626, 0.1441), (-0.0362, 0.0172), (0.3510, 0.1506), (0.2461, 0.1077))),
}

RESEARCH_LABELS = {
    # (part of speech, layer) -> label counts that the research script printed when it chose its bold cells; every
    # other (part of speech, layer) has all positions labelled "none"
    ("relativizer", 2): {"h1": 21}, ("determiner", 3): {"h0": 28}, ("noun", 2): {"joint": 28}, ("adjective", 2): {"joint": 28},
    ("verb", 2): {"joint": 33}, ("adverb", 2): {"h1": 12, "joint": 19, "none": 2},
}

HEAD_SETS = ("h0", "h1", "both")


def research_pooled() -> dict[int, dict[str, PartOfSpeechRow]]:
    """The pooled rows of Table 2 built by hand from ``RESEARCH`` and ``RESEARCH_LABELS``."""
    pooled: dict[int, dict[str, PartOfSpeechRow]] = {layer: {} for layer in MIGRATION_LAYERS}
    for part_of_speech, (n_positions, cells) in RESEARCH.items():
        for index, layer in enumerate(MIGRATION_LAYERS):
            block = cells[3 * index:3 * index + 3]
            counts = {label: 0 for label in LABELS} | RESEARCH_LABELS.get((part_of_speech, layer), {"none": n_positions})
            pooled[layer][part_of_speech] = PartOfSpeechRow(
                part_of_speech, n_positions, 0, {name: mean for name, (mean, _) in zip(HEAD_SETS, block)},
                {name: std for name, (_, std) in zip(HEAD_SETS, block)}, counts)
    return pooled


def position(part_of_speech: str, h0: float, h1: float, both: float, n_pairs: int = 32, label: str = "joint") -> HeadPosition:
    """A hand-made prediction position with the given mean LogitDif per head set."""
    return HeadPosition(8, "9_x", part_of_speech, 2, "2_x", n_pairs, {"h0": h0, "h1": h1, "both": both},
                        {"h0": 0.01, "h1": 0.02, "both": 0.03}, {"h0": 0.0, "h1": 0.25, "both": 1.0}, label)


def test_cell_text_prints_the_spread_only_when_it_is_not_zero():
    """The rules of the heat maps: the mean as ``heatmap.cell_text``, the spread from ``heatmap.SPREAD_SHOWN_FROM``."""
    assert heatmap.SPREAD_SHOWN_FROM == 0.005
    assert all(cell_text(mean, 0.0) == heatmap.cell_text(mean) for mean in (0.8897, -0.0006, -0.0049, -0.005, -0.0175, 1.0015))
    assert cell_text(0.8897, 0.0397) == "0.89 ± 0.04"
    assert cell_text(1.0015, 0.0036) == "1.00" and cell_text(1.0, 0.00499) == "1.00" and cell_text(1.0, 0.005) == "1.00 ± 0.01"
    assert cell_text(-0.0006, 0.0015) == "0.00" and cell_text(-0.0049, 0.02) == "0.00 ± 0.02"  # never -0.00
    assert cell_text(-0.0175, 0.0199) == "-0.02 ± 0.02"


def test_bold_is_a_mean_above_one_half():
    assert [is_bold(value) for value in (0.6626, 0.5001, 0.5, 0.4486, -0.9)] == [True, True, False, False, False]
    assert latex_cell(0.6626, 0.1441) == "$\\mathbf{0.66 \\pm 0.14}$" and latex_cell(0.4486, 0.0970) == "$0.45 \\pm 0.10$"
    assert latex_cell(1.0006, 0.0012) == "$\\mathbf{1.00}$" and latex_cell(-0.0409, 0.0294) == "$-0.04 \\pm 0.03$"


def test_pool_groups_by_part_of_speech_within_a_layer():
    positions = {2: [("F002", position("noun", 0.2, 0.4, 0.8)), ("F009", position("noun", 0.3, 0.5, 0.9)), ("F009", position("verb", 0.2, 0.4, 0.7))],
                 3: [("F002", position("noun", 0.0, 0.2, 0.1, label="none"))]}
    pooled = pool(positions)
    assert list(pooled) == [2, 3] and list(pooled[2]) == ["noun", "verb"] and list(pooled[3]) == ["noun"]
    noun = pooled[2]["noun"]
    assert (noun.n_positions, noun.n_dropped, noun.labels["joint"]) == (2, 0, 2)
    assert noun.logit_dif == pytest.approx({"h0": 0.25, "h1": 0.45, "both": 0.85})
    assert noun.logit_dif_std == pytest.approx({"h0": 0.05, "h1": 0.05, "both": 0.05})  # over the two positions, ddof 0, not over pairs
    assert pooled[3]["noun"].labels["none"] == 1


def test_pool_refuses_dropped_positions():
    """A position with fewer than 16 correctly translated pairs would silently leave the table; the run stops instead."""
    with pytest.raises(RuntimeError, match=r"\(2, 'noun'\): 1"):
        pool({2: [("F002", position("noun", 0.2, 0.4, 0.8)), ("F009", position("noun", 0.3, 0.5, 0.9, n_pairs=15))]})


def test_table_cells_are_in_reading_order():
    cells = table_cells(research_pooled())
    assert list(cells) == list(TABLE2_ROWS) == ["relativizer", "determiner", "noun", "adjective", "verb", "adverb"]
    assert cells["determiner"] == list(RESEARCH["determiner"][1])


def test_the_research_values_render_as_the_table_of_the_paper():
    """Rounding, ``±`` and bold applied to the research code's unrounded values give every cell of the printed table."""
    for (part_of_speech, title), printed in zip(TABLE2_ROWS.items(), PAPER_TABLE.values()):
        cells = RESEARCH[part_of_speech][1]
        assert tuple(cell_text(mean, std) for mean, std in cells) == printed == PAPER_TABLE[title]
        assert {index for index, (mean, _) in enumerate(cells) if is_bold(mean)} == PAPER_BOLD[title]


def test_latex_table_of_the_research_values():
    assert latex_table(research_pooled()).splitlines()[4:] == [
        "\\begin{tabular}{lcccccc}",
        "    \\toprule",
        "    & \\multicolumn{3}{c}{Layer 2} & \\multicolumn{3}{c}{Layer 3} \\\\",
        "    \\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "    Part of speech & Head 0 & Head 1 & Both & Head 0 & Head 1 & Both \\\\",
        "    \\midrule",
        "    Relativizer & $0.00$ & $\\mathbf{1.00}$ & $\\mathbf{1.00}$ & $0.00$ & $0.00$ & $0.00$ \\\\",
        "    Determiner & $0.00$ & $0.00$ & $0.00$ & $\\mathbf{0.89 \\pm 0.04}$ & $0.11 \\pm 0.03$ & $\\mathbf{1.00}$ \\\\",
        "    Noun & $0.23 \\pm 0.02$ & $0.40 \\pm 0.03$ & $\\mathbf{0.81 \\pm 0.04}$ & $-0.02 \\pm 0.02$ & $0.19 \\pm 0.04$ & $0.15 \\pm 0.02$ \\\\",
        "    Adjective & $0.24 \\pm 0.02$ & $0.40 \\pm 0.03$ & $\\mathbf{0.80 \\pm 0.04}$ & $-0.02 \\pm 0.03$ & $0.19 \\pm 0.05$ & $0.13 \\pm 0.05$ \\\\",
        "    Verb & $0.23 \\pm 0.02$ & $0.39 \\pm 0.03$ & $\\mathbf{0.79 \\pm 0.05}$ & $-0.04 \\pm 0.03$ & $0.21 \\pm 0.06$ & $0.12 \\pm 0.04$ \\\\",
        "    Adverb & $0.14 \\pm 0.12$ & $0.45 \\pm 0.10$ & $\\mathbf{0.66 \\pm 0.14}$ & $-0.04 \\pm 0.02$ & $0.35 \\pm 0.15$ & $0.25 \\pm 0.11$ \\\\",
        "    \\bottomrule",
        "\\end{tabular}",
    ]
    header = latex_table(research_pooled()).splitlines()[:4]
    assert all(line.startswith("% ") for line in header) and "run_table2_head_patching.py" in header[0]
    assert header[1] == "% Model: the checkpoint the runner loaded (default: the paper's). 12 frames, skeleton full, 32 pairs per frame."
    assert "Bold: mean > 0.5" in header[3]


def test_tracked_table_is_the_table_of_the_paper():
    """``results/table2_head_patching.tex`` holds exactly the 36 cells and the bold cells of the printed table."""
    assert (RESULTS / "table2_head_patching.tex").read_text() == latex_table(research_pooled())


def test_markdown_table_of_the_research_values():
    page = markdown_table(research_pooled())
    lines = page.splitlines()
    assert lines[0] == "# Table 2: Migration Heads by part of speech"
    assert "F002, F009, F045, F006, F012, F053, F037, F061, F101, F001, F003, F029" in lines[2] and "not a standard error" in lines[2]
    assert lines[2].startswith("Written by `run_table2_head_patching.py` for the checkpoint it loaded (default: the paper's): the 12 frames ")
    assert lines[4] == "| Part of speech | Layer 2 Head 0 | Layer 2 Head 1 | Layer 2 Both | Layer 3 Head 0 | Layer 3 Head 1 | Layer 3 Both |"
    for line, (title, printed) in zip(lines[6:12], PAPER_TABLE.items()):
        cells = [f"**{text}**" if index in PAPER_BOLD[title] else text for index, text in enumerate(printed)]
        assert line == f"| {title} | " + " | ".join(cells) + " |"
    assert "| Adverb | 2 | 33 | 0.1406 ± 0.1215 | 0.4486 ± 0.0970 | 0.6626 ± 0.1441 | 0 | 12 | 0 | 19 | 2 |" in lines
    assert "| Relativizer | 3 | 21 | -0.0006 ± 0.0015 | 0.0000 ± 0.0008 | 0.0002 ± 0.0021 | 0 | 0 | 0 | 0 | 21 |" in lines
    assert sum(line.startswith("| ") for line in lines) == 7 + 13  # header and rows of the two tables
    assert "-0.00 " not in page


def test_write_positions(tmp_path):
    rows = {2: [("F002", position("noun", 0.2, 0.4, 0.8))], 3: [("F002", position("noun", -0.02, 0.19, 0.15, label="none"))]}
    lines = write_positions(rows, tmp_path / "sub" / "table2_positions.csv").read_text().splitlines()
    assert lines[0].split(",") == list(POSITION_COLUMNS) and len(POSITION_COLUMNS) == 18
    assert lines[0].endswith("logit_dif_h0,logit_dif_std_h0,iia_h0,logit_dif_h1,logit_dif_std_h1,iia_h1,logit_dif_both,logit_dif_std_both,iia_both,label")
    assert lines[1] == "F002,2,8,9_x,noun,2,2_x,32,0.200000,0.010000,0.000000,0.400000,0.020000,0.250000,0.800000,0.030000,1.000000,joint"
    assert lines[2].startswith("F002,3,8,9_x,noun,2,2_x,32,-0.020000,") and lines[2].endswith(",none") and len(lines) == 3


def test_runner_writes_the_three_files(tmp_path, monkeypatch, capsys):
    """The runner with the patching replaced by hand-made positions for every part of speech."""
    rows = [("F002", position(part_of_speech, 0.2, 0.4, 0.8)) for part_of_speech in TABLE2_ROWS]
    monkeypatch.setattr(run_table2_head_patching, "load_bridge", lambda checkpoint: checkpoint)
    monkeypatch.setattr(run_table2_head_patching, "patch_frames", lambda bridge: {layer: rows for layer in MIGRATION_LAYERS})
    run_table2_head_patching.main(["--out", str(tmp_path / "out")])
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["table2_head_patching.md", "table2_head_patching.tex", "table2_positions.csv"]
    assert "    Noun & $0.20$ & $0.40$ & $\\mathbf{0.80}$ & $0.20$ & $0.40$ & $\\mathbf{0.80}$ \\\\" in (tmp_path / "out" / "table2_head_patching.tex").read_text()
    assert capsys.readouterr().out.splitlines()[0].endswith("table2_head_patching.tex")


def test_runner_starts_by_path(run_script):
    done = run_script("run_table2_head_patching.py", "--help")
    assert done.returncode == 0, done.stderr
    assert "uv run python experiments/exp1migrationheads/run_table2_head_patching.py" in done.stdout
    assert "--checkpoint DIR" in done.stdout and "--out DIR" in done.stdout


# ---------------------------------------------------------------------------------------------------------------------
# With the paper's checkpoint: the twelve frames are patched again (about 3 minutes)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.checkpoint
@pytest.mark.slow
def test_all_36_cells_recomputed(table2_positions):
    """Every cell of Table 2 from a new run: the research code's values, the paper's printed cells, its bold cells."""
    assert list(table2_positions) == [2, 3]
    assert [len(table2_positions[layer]) for layer in MIGRATION_LAYERS] == [171, 171]
    assert list(dict.fromkeys(frame_id for frame_id, _ in table2_positions[2])) == list(FRAMES)
    assert all(row.n_pairs == 32 for layer in MIGRATION_LAYERS for _, row in table2_positions[layer])  # every pair is translated correctly
    pooled = pool(table2_positions)
    for (part_of_speech, title), cells in zip(TABLE2_ROWS.items(), table_cells(pooled).values()):
        n_positions, reference = RESEARCH[part_of_speech]
        assert [pooled[layer][part_of_speech].n_positions for layer in MIGRATION_LAYERS] == [n_positions, n_positions]
        assert [value for cell in cells for value in cell] == pytest.approx([value for cell in reference for value in cell], abs=5e-5)
        assert tuple(cell_text(mean, std) for mean, std in cells) == PAPER_TABLE[title]
        assert {index for index, (mean, _) in enumerate(cells) if is_bold(mean)} == PAPER_BOLD[title]
        for layer in MIGRATION_LAYERS:
            expected = {label: 0 for label in LABELS} | RESEARCH_LABELS.get((part_of_speech, layer), {"none": n_positions})
            assert pooled[layer][part_of_speech].labels == expected


@pytest.mark.checkpoint
@pytest.mark.slow
def test_text_claims_of_sec_4_2(table2_positions):
    """Sec 4.2, Results: the sentences that quote Table 2."""
    pooled = pool(table2_positions)
    # "relativizers are moved by a single Migration Head, layer 2 head 1 (LogitDif = 1.0)"
    assert pooled[2]["relativizer"].logit_dif["h1"] == pytest.approx(1.0, abs=0.005)
    assert max(abs(pooled[layer]["relativizer"].logit_dif[name]) for layer, name in ((2, "h0"), (3, "h0"), (3, "h1"), (3, "both"))) < 0.005
    # "Determiners are moved mostly by layer 3 head 0 (0.89 ± 0.04) with some support from layer 3 head 1 (0.11 ± 0.03)"
    determiner = pooled[3]["determiner"]
    assert cell_text(determiner.logit_dif["h0"], determiner.logit_dif_std["h0"]) == "0.89 ± 0.04"
    assert cell_text(determiner.logit_dif["h1"], determiner.logit_dif_std["h1"]) == "0.11 ± 0.03"
    for part_of_speech in ("noun", "verb", "adjective", "adverb"):
        # "content words ... are moved by both Migration Heads at layer 2 and layer 3 head 1"
        assert pooled[2][part_of_speech].logit_dif["both"] > 0.5 > max(pooled[2][part_of_speech].logit_dif[name] for name in ("h0", "h1"))
        assert pooled[3][part_of_speech].logit_dif["h1"] > 0.15
        # "layer 3 head 0 ... has a slightly negative LogitDif contribution for content words"
        assert -0.05 < pooled[3][part_of_speech].logit_dif["h0"] < 0


@pytest.mark.checkpoint
@pytest.mark.slow
def test_stored_results_are_current(table2_positions, tmp_path, same_up_to_numbers):
    """The three tracked files are what the runner computes now."""
    pooled = pool(table2_positions)
    assert (RESULTS / "table2_head_patching.tex").read_text() == latex_table(pooled)
    assert same_up_to_numbers((RESULTS / "table2_head_patching.md").read_text(), markdown_table(pooled), 2e-4)
    recomputed = write_positions(table2_positions, tmp_path / "table2_positions.csv").read_text()
    assert same_up_to_numbers((RESULTS / "table2_positions.csv").read_text(), recomputed, 2e-5)
    assert recomputed.count("\n") == 1 + 2 * 171


@pytest.mark.checkpoint
def test_docstring_examples_that_need_the_checkpoint(run_skipped_examples):
    """The examples marked ``+SKIP`` in ``table2.py`` hold on the paper's model."""
    from experiments.exp1migrationheads import table2
    assert run_skipped_examples(table2) == (0, 3)
