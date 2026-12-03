"""Fig 6 (``fig6``, ``run_fig6_head_patching.py``): the plotted values, the labels, the picture."""

from __future__ import annotations

import csv

import matplotlib
import pytest

from experiments.exp1migrationheads import run_fig6_head_patching
from experiments.exp1migrationheads.config import FIG6_PANELS, RESULTS
from experiments.exp1migrationheads.fig6 import VALUE_COLUMNS, draw_figure, example_words, word_class, write_values
from residualpatching.metrics import HeadPosition

RESEARCH = {
    # layer -> per head-final word (output index 11 .. 19): part of speech, then mean and standard deviation over the 32
    # pairs of LogitDif for head 0, head 1, both heads. Computed by the research code's `head_rows(result, layer,
    # whole_sentence=True)` from the file its Fig 6 was drawn from (subj1_obj0_F007/F007_heads.npz, seed 42); every row
    # has n = 32 pairs.
    3: (("determiner", 0.896171, 0.097829, 0.160017, 0.119429, 0.999973, 0.001343),
        ("determiner", 0.862950, 0.032287, 0.140162, 0.052713, 1.005550, 0.010434),
        ("noun", -0.072999, 0.011572, 0.266295, 0.028549, 0.083320, 0.026562),
        ("verb", -0.004509, 0.002074, 0.206341, 0.034272, 0.195952, 0.033459),
        ("relativizer", -0.001377, 0.001122, -0.000147, 0.001260, -0.000868, 0.001951),
        ("noun", -0.000566, 0.000250, 0.174222, 0.032420, 0.173073, 0.032190),
        ("determiner", 0.883942, 0.050506, 0.109273, 0.056806, 0.998964, 0.011997),
        ("noun", -0.069087, 0.017160, 0.284104, 0.044263, 0.103095, 0.038317),
        ("verb", -0.016895, 0.008163, 0.145783, 0.030334, 0.110859, 0.031809)),
    2: (("determiner", 0.000008, 0.000559, -0.001060, 0.002244, -0.001049, 0.002429),
        ("determiner", -0.002637, 0.003893, -0.002123, 0.005225, 0.000366, 0.008281),
        ("noun", 0.281970, 0.031546, 0.461382, 0.048003, 0.861043, 0.035068),
        ("verb", 0.227360, 0.040476, 0.378666, 0.044767, 0.800333, 0.029973),
        ("relativizer", 0.000534, 0.001530, 0.999664, 0.001909, 0.999775, 0.001491),
        ("noun", 0.281635, 0.038884, 0.394715, 0.041787, 0.832973, 0.029041),
        ("determiner", -0.006319, 0.008342, -0.005479, 0.005820, -0.005003, 0.011995),
        ("noun", 0.201729, 0.030827, 0.340080, 0.047114, 0.705421, 0.058587),
        ("verb", 0.251377, 0.039962, 0.413121, 0.049134, 0.849916, 0.032411)),
}

SOURCES = (1, 5, 6, 4, 3, 2, 8, 9, 7)
"""Head-initial source position of each head-final word of F007 (``N [_ V N] V N`` with determiners)."""

X_LABELS = (("the", "this"), ("every", "the"), ("bird", "owl"), ("admires", "hugs"), ("who", "which"), ("dog", "mouse"),
            ("this", "every"), ("cat", "fox"), ("chases", "pursues"))
"""The example words under the x axis of the paper's figure, left to right: original, counterfactual."""

PAPER_PNG_SHAPE = (1099, 1178, 4)
"""Pixel size (RGBA) of the figure of the paper, paper_assets/head_patch/head_patching_s42_F007_heatmap_fonts.png of
the research repository (matplotlib 3.11.2)."""


def research_rows() -> dict[int, list[HeadPosition]]:
    """The rows of Fig 6 built by hand from ``RESEARCH``."""
    rows: dict[int, list[HeadPosition]] = {}
    for layer in FIG6_PANELS:
        rows[layer] = []
        for index, (part_of_speech, *values) in enumerate(RESEARCH[layer]):
            means, stds = dict(zip(("h0", "h1", "both"), values[0::2])), dict(zip(("h0", "h1", "both"), values[1::2]))
            rows[layer].append(HeadPosition(10 + index, f"{11 + index}_x", part_of_speech, SOURCES[index], f"{SOURCES[index]}_x", 32,
                                            means, stds, {}, "none"))
    return rows


def test_word_class():
    assert [word_class(part) for part in ("determiner", "relativizer", "noun", "verb", "adjective", "adverb")] == [
        "determiner", "relativizer", "content", "content", "content", "content"]


def test_example_words_follow_the_head_final_order():
    assert tuple(example_words(row) for row in research_rows()[3]) == X_LABELS


def test_draw_figure_on_the_research_values(tmp_path, pixel_digest):
    out = draw_figure(research_rows(), tmp_path / "nested" / "fig6_head_patching.png")
    assert out.exists() and out.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    if matplotlib.__version__ == "3.11.2":
        assert pixel_digest(out)[0] == PAPER_PNG_SHAPE


def test_drawing_twice_gives_the_same_files(tmp_path):
    """Neither file carries a time stamp, so a rerun of the runner leaves the tracked figure unchanged."""
    first = draw_figure(research_rows(), tmp_path / "first" / "fig6_head_patching.png")
    second = draw_figure(research_rows(), tmp_path / "second" / "fig6_head_patching.png")
    assert first.read_bytes() == second.read_bytes()
    assert first.with_suffix(".pdf").read_bytes() == second.with_suffix(".pdf").read_bytes()
    assert b"CreationDate" not in first.with_suffix(".pdf").read_bytes()
    assert b"CreationDate" not in (RESULTS / "fig6_head_patching.pdf").read_bytes()


def test_draw_figure_on_a_short_sentence(tmp_path):
    """Three positions, values outside the usual range, one layer's rows reused for both panels."""
    rows = [HeadPosition(4, "5_x", part, source, f"{source}_x", 32, {"h0": -0.3, "h1": 0.5, "both": 1.3},
                         {"h0": 0.0, "h1": 0.2, "both": 0.01}, {}, "none") for part, source in (("determiner", 1), ("verb", 3), ("relativizer", 2))]
    assert draw_figure({3: rows, 2: rows}, tmp_path / "short.png").stat().st_size > 10_000


def test_write_values(tmp_path):
    lines = write_values(research_rows(), tmp_path / "sub" / "fig6_values.csv").read_text().splitlines()
    assert lines[0].split(",") == list(VALUE_COLUMNS) == [
        "layer", "output_index", "prediction_position", "part_of_speech", "source_position", "example_original", "example_counterfactual",
        "n_pairs", "logit_dif_h0", "logit_dif_std_h0", "logit_dif_h1", "logit_dif_std_h1", "logit_dif_both", "logit_dif_std_both"]
    assert len(lines) == 1 + 18 and [line.split(",")[0] for line in lines[1:]] == ["3"] * 9 + ["2"] * 9  # the top panel first
    assert lines[1] == "3,11,10,determiner,1,the,this,32,0.896171,0.097829,0.160017,0.119429,0.999973,0.001343"
    assert lines[14] == "2,15,14,relativizer,3,who,which,32,0.000534,0.001530,0.999664,0.001909,0.999775,0.001491"


def test_runner_writes_figure_and_values(tmp_path, monkeypatch, capsys):
    """The runner with the patching replaced by the research values."""
    monkeypatch.setattr(run_fig6_head_patching, "load_bridge", lambda checkpoint: checkpoint)
    monkeypatch.setattr(run_fig6_head_patching, "patch_frame", lambda bridge: research_rows())
    run_fig6_head_patching.main(["--out", str(tmp_path / "out")])
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["fig6_head_patching.pdf", "fig6_head_patching.png", "fig6_values.csv"]
    assert capsys.readouterr().out.splitlines()[0].endswith("fig6_head_patching.png")


def test_runner_starts_by_path(run_script):
    done = run_script("run_fig6_head_patching.py", "--help")
    assert done.returncode == 0, done.stderr
    assert "uv run python experiments/exp1migrationheads/run_fig6_head_patching.py" in done.stdout
    assert "--checkpoint DIR" in done.stdout and "--out DIR" in done.stdout


# ---------------------------------------------------------------------------------------------------------------------
# With the paper's checkpoint
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.checkpoint
def test_values_recomputed(fig6_rows):
    """All 108 plotted numbers from a new run equal the research code's, and the error bars are over all 32 pairs."""
    assert list(fig6_rows) == [3, 2]
    for layer in FIG6_PANELS:
        assert [row.prediction_position + 1 for row in fig6_rows[layer]] == list(range(11, 20))
        assert tuple(row.source_position for row in fig6_rows[layer]) == SOURCES
        assert all(row.n_pairs == 32 for row in fig6_rows[layer])
        for row, (part_of_speech, *values) in zip(fig6_rows[layer], RESEARCH[layer]):
            assert row.part_of_speech == part_of_speech
            recomputed = [value for name in ("h0", "h1", "both") for value in (row.logit_dif[name], row.logit_dif_std[name])]
            assert recomputed == pytest.approx(values, abs=5e-6)
    assert tuple(example_words(row) for row in fig6_rows[2]) == X_LABELS


@pytest.mark.checkpoint
def test_caption_readings(fig6_rows):
    """The caption of Fig 6, sentence by sentence."""
    by_class = {layer: {} for layer in FIG6_PANELS}
    for layer in FIG6_PANELS:
        for row in fig6_rows[layer]:
            by_class[layer].setdefault(word_class(row.part_of_speech), []).append(row.logit_dif)
    # "determiners have no LogitDif contribution from layer 2 and receive most LogitDif contribution from layer 3 head 0"
    assert all(abs(value) < 0.01 for values in by_class[2]["determiner"] for value in values.values())
    assert all(values["h0"] > 0.85 > 0.2 > values["h1"] and values["both"] > 0.99 for values in by_class[3]["determiner"])
    # "relativizers are moved solely by layer 2 head 1"
    (layer_2,), (layer_3,) = by_class[2]["relativizer"], by_class[3]["relativizer"]
    assert layer_2["h1"] > 0.999 and abs(layer_2["h0"]) < 0.01 and all(abs(value) < 0.01 for value in layer_3.values())
    # "content words utilize both layer 2 Migration Heads ... with some support from layer 3 head 1"
    assert all(values["both"] > 0.69 > 0.5 > values["h1"] > values["h0"] > 0.19 for values in by_class[2]["content"])
    assert all(0.14 < values["h1"] < 0.3 and values["h0"] < 0 for values in by_class[3]["content"])


@pytest.mark.checkpoint
def test_stored_results_are_current(fig6_rows, tmp_path, same_up_to_numbers, differing_pixels):
    """``results/fig6_values.csv`` and ``results/fig6_head_patching.png`` are what the runner computes now."""
    recomputed = write_values(fig6_rows, tmp_path / "fig6_values.csv").read_text()
    assert same_up_to_numbers((RESULTS / "fig6_values.csv").read_text(), recomputed, 2e-5)
    with (RESULTS / "fig6_values.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 18
    assert (RESULTS / "fig6_head_patching.pdf").read_bytes().startswith(b"%PDF")
    if matplotlib.__version__ == "3.11.2":  # a forward pass on other hardware may move a few pixels by one colour level
        assert 0 <= differing_pixels(draw_figure(fig6_rows, tmp_path / "fig6.png"), RESULTS / "fig6_head_patching.png") <= 100


@pytest.mark.checkpoint
def test_docstring_examples_that_need_the_checkpoint(run_skipped_examples):
    """The examples marked ``+SKIP`` in ``fig6.py`` hold on the paper's model."""
    from experiments.exp1migrationheads import fig6
    assert run_skipped_examples(fig6) == (0, 3)
