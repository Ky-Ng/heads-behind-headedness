"""Fig 4 (``fig4``, ``run_fig4_residual_patching.py``): the example sentences, the cells of a panel, the numbers of the paper, the pictures."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

from experiments.exp1migrationheads import run_fig4_residual_patching
from experiments.exp1migrationheads.config import FIG4_PANELS, RESULTS
from experiments.exp1migrationheads.fig4 import (
    PanelCells, draw_panel, example_sequences, grid_markdown, panel_cells, panel_title, patch_frame, save_logit_dif, values_markdown,
)
from residualpatching.heatmap import SPREAD_SHOWN_FROM, cell_text, figure_size
from residualpatching.metrics import logit_dif

ROW_LABELS = ("Embedding", "Layer 0", "Layer 1", "Layer 2", "Layer 3")

PAPER = {
    # panel -> (mean, standard deviation over the 32 pairs) of the cell the caption quotes, at four decimals, and the same
    # cell as the paper prints it. The four-decimal values were computed by the research code from the grids it stored
    # for seed 42 (F002.npz, F006.npz; `np.nanmean` / `np.nanstd` over pairs). Paper: Fig 4a "LogitDif=1.0", Fig 4b
    # "LogitDif=0.99", Fig 4c "LogitDif=0.83 ± 0.03", Fig 4d "LogitDif=0.78 ± 0.03".
    "fig4a_determiner": (1.0000, 0.0000, "1.00", None),
    "fig4b_relativizer": (0.9941, 0.0036, "0.99", None),
    "fig4c_verb": (0.8251, 0.0337, "0.83", "±0.03"),
    "fig4d_noun": (0.7809, 0.0346, "0.78", "±0.03"),
}

SOURCE_AT_QUOTED_LAYER = {
    # panel -> (mean, standard deviation) when the source position is patched at the quoted layer; same origin
    "fig4a_determiner": (0.0, 0.0), "fig4b_relativizer": (0.0, 0.0), "fig4c_verb": (0.1676, 0.0306), "fig4d_noun": (0.2251, 0.0404),
}

PAPER_PNG = {
    # panel -> (shape, sha256) of the RGBA pixels of the figure used in the paper:
    # paper_assets/resid_patch/avg_ld_32/residual_patching_s42_<frame>_predict_<panel>_layers.png of the research
    # repository (written 2026-11-30 with matplotlib 3.11.2), panels object_det, relativizer, matrix_verb, object_noun
    "fig4a_determiner": ((704, 1614, 4), "578092d7e763e24371712f8fe4f31c5bb7ec2b1ccbd733b43b6798fb2eeb9b68"),
    "fig4b_relativizer": ((704, 1989, 4), "89bf4e163ebc23fee2452b8c0e6d81f4070779a516a98c6f271c0383f1b58e4c"),
    "fig4c_verb": ((704, 1614, 4), "7f00b2dd143ebae5d662b5fbb348cfda3da4cc24b99fc60c369ff2c7b322b0cb"),
    "fig4d_noun": ((704, 1614, 4), "f86e82794986e4ba257ed64461ec1a822cd9ac09f4eaddbc0677eaafbde2315c"),
}

needs_paper_matplotlib = pytest.mark.skipif(matplotlib.__version__ != "3.11.2", reason="the paper's figures were rendered with matplotlib 3.11.2")


def test_example_sequences():
    assert [" ".join(tokens) for tokens in example_sequences("F002")] == [
        "<bos> the dog chases this cat <sep> the dog this cat chases",
        "<bos> every bird hugs those owls <sep> every bird those owls hugs"]
    assert [" ".join(tokens) for tokens in example_sequences("F006")] == [
        "<bos> the dog which jumps chases this cat <sep> the jumps which dog this cat chases",
        "<bos> every bird who sleeps hugs those owls <sep> every sleeps who bird those owls hugs"]


def test_panel_titles_name_the_counterfactual_word_first():
    assert [panel_title(panel) for panel in FIG4_PANELS] == [
        'Residual Stream Patching: Predict Head-Final Determiner "those" vs. "this"',
        'Residual Stream Patching: Predict Head-Final Relativizer "who" vs. "which"',
        'Residual Stream Patching: Predict Head-Final Matrix Verb "hugs" vs. "chases"',
        'Residual Stream Patching: Predict Head-Final Noun "owls" vs. "cat"']


def test_panel_cells_average_over_pairs_and_keep_positions_one_to_the_prediction_position(synthetic_grid):
    """On a grid with a chosen LogitDif per pair, a panel is its mean and population standard deviation over the pairs."""
    rng = np.random.default_rng(0)
    values = rng.uniform(0.0, 1.0, size=(4, 5, 12, 5))  # [pair, site, position, prediction] of F002
    result = synthetic_grid("F002", values)
    recovered = logit_dif(result)
    reachable = ~np.isnan(recovered)
    assert np.allclose(recovered[reachable], values[reachable], atol=1e-5) and reachable.mean() > 0.5
    for panel, source in zip((FIG4_PANELS[0], FIG4_PANELS[2], FIG4_PANELS[3]), (4, 3, 5)):
        cells = panel_cells(panel, result)
        p, k = panel.prediction_position, result.prediction_positions.index(panel.prediction_position)
        assert cells.panel is panel and cells.source_position == source and cells.row_labels == ROW_LABELS
        assert cells.mean.shape == cells.std.shape == (5, p)  # positions 1 .. p; <bos> and the later positions are left out
        assert np.allclose(cells.mean, values[:, :, 1:p + 1, k].mean(0), atol=1e-5)
        assert np.allclose(cells.std, values[:, :, 1:p + 1, k].std(0), atol=1e-5)  # ddof 0
        assert not np.allclose(cells.std, values[:, :, 1:p + 1, k].std(0, ddof=1), atol=1e-3)
        assert not np.allclose(cells.std, values[:, :, 1:p + 1, k].std(0) / 2, atol=1e-3)  # not the standard error (sqrt(4) pairs)
        row = 1 + panel.quoted_layer
        assert cells.quoted() == pytest.approx((values[:, row, p, k].mean(), values[:, row, p, k].std()), abs=1e-5)


def test_patch_frame_refuses_mistranslated_pairs(monkeypatch, synthetic_grid):
    """A pair whose unpatched run does not produce the sentence stops the run."""
    from experiments.exp1migrationheads import fig4
    result = synthetic_grid("F002", np.zeros((2, 5, 12, 5)))
    monkeypatch.setattr(fig4, "patch_grid", lambda bridge, pairs: result)
    assert patch_frame(None, "F002") is result
    result.original_logits[1, 8] = 0.0  # pair 1 no longer predicts its ninth token
    with pytest.raises(RuntimeError, match="F002: the model mistranslates"):
        patch_frame(None, "F002")


def test_draw_panel_on_hand_made_cells(tmp_path):
    rng = np.random.default_rng(1)
    for panel in FIG4_PANELS:
        columns = panel.prediction_position
        cells = PanelCells(panel, 3, ROW_LABELS, rng.uniform(-0.1, 1.1, (5, columns)), rng.uniform(0, 0.1, (5, columns)))
        out = draw_panel(cells, tmp_path / "nested" / f"{panel.name}.png")
        assert out == tmp_path / "nested" / f"{panel.name}.png" and out.exists()
        assert out.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
        n_drawn = len(example_sequences(panel.frame_id)[0]) - 1  # every position but <bos>; the ones after the prediction position are grey
        assert figure_size(5, n_drawn) == (0.62 * n_drawn + 1.6, 0.42 * 5 + 1.2)


def test_grid_markdown_puts_the_top_row_of_the_figure_first():
    text = grid_markdown(np.array([[1.0, -0.0001], [0.168, 0.8251]]), np.array([[0.0, 0.0], [0.031, 0.0337]]), ("Embedding", "Layer 0"))
    assert text.splitlines() == ["| Patch layer | 1 | 2 |", "|---|---|---|", "| Layer 0 | 0.168 ± 0.031 | 0.825 ± 0.034 |",
                                 "| Embedding | 1.000 ± 0.000 | 0.000 ± 0.000 |"]


def test_values_markdown_on_hand_made_cells():
    mean, std = np.zeros((5, 10)), np.zeros((5, 10))
    mean[3, 9], std[3, 9], mean[3, 2], std[3, 2] = 0.8251, 0.0337, 0.1676, 0.0306  # Layer 2: prediction position 10, source position 3
    page = values_markdown([PanelCells(FIG4_PANELS[2], 3, ROW_LABELS, mean, std)])
    assert "| fig4c_verb | F002 | Head-Final Matrix Verb | 10 | 3 | Layer 2 | 0.8251 ± 0.0337 | 0.1676 ± 0.0306 |" in page
    assert '## fig4c_verb: Residual Stream Patching: Predict Head-Final Matrix Verb "hugs" vs. "chases"' in page
    assert "population standard deviation" in page and "not a standard error" in page and "-0.0" not in page
    assert page.count("| Layer 2 |") == 2 and page.endswith("|\n")


def test_save_logit_dif(tmp_path, synthetic_grid):
    values = np.random.default_rng(2).uniform(0.0, 1.0, size=(3, 5, 16, 7))
    result = synthetic_grid("F006", values)
    with np.load(save_logit_dif({"F006": result}, tmp_path / "deep" / "fig4_logit_dif.npz")) as stored:
        assert sorted(stored.files) == ["F006_logit_dif", "F006_prediction_positions", "F006_source_positions", "sites"]
        assert stored["F006_logit_dif"].dtype == np.float32 and stored["F006_logit_dif"].shape == (3, 5, 16, 7)
        assert np.array_equal(stored["F006_logit_dif"], logit_dif(result).astype(np.float32), equal_nan=True)
        assert stored["F006_prediction_positions"].tolist() == [8, 9, 10, 11, 12, 13, 14]
        assert stored["F006_source_positions"].tolist() == [1, 4, 3, 2, 6, 7, 5]
        assert stored["sites"].tolist() == ["blocks.0.hook_resid_pre", *(f"blocks.{layer}.hook_resid_post" for layer in range(4))]


# ---------------------------------------------------------------------------------------------------------------------
# With the paper's checkpoint
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.checkpoint
@pytest.mark.parametrize("panel", FIG4_PANELS, ids=lambda panel: panel.name)
def test_numbers_of_the_paper(fig4_results, panel):
    """The cell each caption quotes, recomputed: 4a 1.0, 4b 0.99, 4c 0.83 ± 0.03, 4d 0.78 ± 0.03 (± is a standard deviation)."""
    cells = panel_cells(panel, fig4_results[panel.frame_id])
    mean, std, printed_mean, printed_spread = PAPER[panel.name]
    assert cells.quoted() == pytest.approx((mean, std), abs=5e-5)
    assert cell_text(cells.quoted()[0]) == printed_mean
    assert (f"±{cells.quoted()[1]:.2f}" if cells.quoted()[1] >= SPREAD_SHOWN_FROM else None) == printed_spread
    row = cells.row_labels.index(f"Layer {panel.quoted_layer}")
    at_source = (cells.mean[row, cells.source_position - 1], cells.std[row, cells.source_position - 1])
    assert at_source == pytest.approx(SOURCE_AT_QUOTED_LAYER[panel.name], abs=1e-4)


@pytest.mark.checkpoint
def test_the_spread_is_a_standard_deviation_over_the_32_pairs(fig4_results):
    """Fig 4c: 0.825 with standard deviation 0.034; the standard error of that mean would be 0.006."""
    result = fig4_results["F002"]
    per_pair = logit_dif(result)[:, 3, 10, result.prediction_positions.index(10)]  # Layer 2, patched at position 10
    assert per_pair.shape == (32,)
    cells = panel_cells(FIG4_PANELS[2], result)
    assert cells.quoted() == pytest.approx((per_pair.mean(), per_pair.std(ddof=0)), abs=1e-6)
    assert per_pair.std(ddof=0) / np.sqrt(32) == pytest.approx(0.0060, abs=1e-4)


@pytest.mark.checkpoint
def test_depth_budget_readings_of_fig4(fig4_results):
    """Sec 4.1 on Fig 4: a determiner arrives only at layer 3, a relativizer at layer 2; too early and too late give 0."""
    cells = {panel.name: panel_cells(panel, fig4_results[panel.frame_id]) for panel in FIG4_PANELS}
    determiner, relativizer = cells["fig4a_determiner"], cells["fig4b_relativizer"]
    # values of the research code for the stored grids, Embedding .. Layer 3
    assert determiner.mean[:, -1] == pytest.approx([0.0001, 0.0003, 0.0003, 0.0016, 1.0000], abs=5e-5)  # patched at the prediction position
    assert determiner.mean[:, 3] == pytest.approx([0.9994, 1.0003, 1.0002, 0.9998, 0.0], abs=5e-5)  # patched at the source position 4
    assert determiner.std[3, -1] == pytest.approx(0.0098, abs=5e-5)
    assert relativizer.mean[:, 2] == pytest.approx([1.0010, 1.0012, 1.0015, 0.0, 0.0], abs=5e-4)  # source position 3
    # "(l = 2, t = 3) in fig. 4b results in LogitDif = 0", "(l = 1, t = 10) in fig. 4b ... also results in LogitDif = 0"
    assert abs(relativizer.mean[3, 2]) < 0.005 and abs(relativizer.mean[2, 9]) < 0.005
    for name in ("fig4c_verb", "fig4d_noun"):  # content words: mostly by layer 2, completely by layer 3
        assert 0.75 < cells[name].mean[3, -1] < 0.85 and cells[name].mean[4, -1] == pytest.approx(1.0, abs=1e-3)
        assert np.abs(cells[name].mean[:3, -1]).max() < 0.005  # too early
    for drawn in cells.values():  # every other cell of every panel is printed as 0.00 or 0.01
        other = np.ones_like(drawn.mean, dtype=bool)
        other[:, [drawn.source_position - 1, -1]] = False
        assert np.abs(drawn.mean[other]).max() < 0.015


@pytest.mark.checkpoint
def test_stored_values_are_current(fig4_results, same_up_to_numbers):
    """``results/fig4_values.md`` and ``results/fig4_logit_dif.npz`` are what the runner computes now."""
    panels = [panel_cells(panel, fig4_results[panel.frame_id]) for panel in FIG4_PANELS]
    assert same_up_to_numbers((RESULTS / "fig4_values.md").read_text(), values_markdown(panels), 2e-3)
    with np.load(RESULTS / "fig4_logit_dif.npz") as stored:
        assert sorted(stored.files) == sorted(["sites"] + [f"{frame_id}_{name}" for frame_id in ("F002", "F006")
                                                           for name in ("logit_dif", "prediction_positions", "source_positions")])
        for frame_id, result in fig4_results.items():
            assert stored[f"{frame_id}_logit_dif"].shape == (32, 5, result.ids_original.shape[1], len(result.prediction_positions))
            assert np.allclose(stored[f"{frame_id}_logit_dif"], logit_dif(result), atol=1e-4, equal_nan=True)
            assert tuple(stored[f"{frame_id}_prediction_positions"]) == result.prediction_positions


@needs_paper_matplotlib
@pytest.mark.parametrize("name", list(PAPER_PNG))
def test_tracked_figure_is_the_paper_figure(name, pixel_digest):
    """The PNGs under ``results/`` are what the runner wrote and equal the figures of the paper pixel for pixel."""
    assert pixel_digest(RESULTS / f"{name}.png") == PAPER_PNG[name]
    assert (RESULTS / f"{name}.pdf").read_bytes().startswith(b"%PDF")


@pytest.mark.checkpoint
@needs_paper_matplotlib
def test_runner_redraws_the_tracked_figures(tmp_path, capsys, differing_pixels):
    """The command of the README, writing elsewhere: same files, and pictures equal to the tracked ones."""
    run_fig4_residual_patching.main(["--out", str(tmp_path)])
    names = sorted(path.name for path in tmp_path.iterdir())
    assert names == sorted([f"{panel.name}.{suffix}" for panel in FIG4_PANELS for suffix in ("png", "pdf")]
                           + ["fig4_values.md", "fig4_logit_dif.npz"])
    for panel in FIG4_PANELS:  # a forward pass on other hardware may move a few pixels by one colour level
        assert 0 <= differing_pixels(tmp_path / f"{panel.name}.png", RESULTS / f"{panel.name}.png") <= 50
    assert capsys.readouterr().out.count(".png") == 4


def test_runner_starts_by_path(run_script):
    """The docstring's command: ``python experiments/exp1migrationheads/run_fig4_residual_patching.py``."""
    done = run_script("run_fig4_residual_patching.py", "--help")
    assert done.returncode == 0, done.stderr
    assert "uv run python experiments/exp1migrationheads/run_fig4_residual_patching.py" in done.stdout
    assert "--checkpoint DIR" in done.stdout and "--out DIR" in done.stdout


@pytest.mark.checkpoint
def test_docstring_examples_that_need_the_checkpoint(run_skipped_examples):
    """The examples marked ``+SKIP`` in ``fig4.py`` hold on the paper's model."""
    from experiments.exp1migrationheads import fig4
    assert run_skipped_examples(fig4) == (0, 12)
