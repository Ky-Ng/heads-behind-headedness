"""Seed robustness of Fig 4 (``seed_robustness``, ``run_seed_robustness.py``): the quoted cells, dropped pairs, the summary, the paper's checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.exp1migrationheads import run_seed_robustness, seed_robustness
from experiments.exp1migrationheads.config import FIG4_PANELS, ROBUSTNESS_HUB_SEEDS, ROBUSTNESS_OUT, ROBUSTNESS_STEPS
from experiments.exp1migrationheads.seed_robustness import (
    ROW_COLUMNS, Checkpoint, QuotedCell, analyse_checkpoint, draw_figure, format_cell, load_cells, local_checkpoints, pooled,
    quoted_cell, summary_markdown,
)
from residualpatching.metrics import logit_dif, mean_std_over_pairs
from training.evaluation import read_rows

PAPER = {"fig4a_determiner": (1.0000, 0.0000), "fig4b_relativizer": (0.9941, 0.0036), "fig4c_verb": (0.8251, 0.0337), "fig4d_noun": (0.7809, 0.0346)}
SOURCE = {"fig4a_determiner": (0.0, 0.0), "fig4b_relativizer": (0.0, 0.0), "fig4c_verb": (0.1676, 0.0306), "fig4d_noun": (0.2251, 0.0404)}


def test_constants():
    assert ROBUSTNESS_STEPS == tuple(range(5_000, 75_001, 5_000)) and len(ROBUSTNESS_STEPS) == 15
    assert ROBUSTNESS_HUB_SEEDS == (42, 43, 44, 45, 46)
    assert ROBUSTNESS_OUT.parts[-2:] == ("artifacts", "seed_robustness")
    assert ROW_COLUMNS == ("seed", "step", "panel", "frame_id", "layer", "n_kept", "prediction_mean", "prediction_std", "source_mean", "source_std")
    assert Checkpoint(43, 5_000, Path("x")).name == "s43_step005000"


def test_quoted_cell_averages_the_kept_pairs_only(synthetic_grid):
    rng = np.random.default_rng(1)
    values = rng.uniform(0.0, 1.0, size=(6, 5, 12, 5))
    result = synthetic_grid("F002", values)
    kept = np.array([True, True, False, True, False, True])
    panel = FIG4_PANELS[2]                                    # verb: position 10, source 3, layer 2
    cell = quoted_cell(panel, result, kept, 47, 5_000)
    k = result.prediction_positions.index(10)
    expected = values[kept][:, 3, 10, k]
    assert (cell.seed, cell.step, cell.panel, cell.frame_id, cell.layer, cell.n_kept) == (47, 5_000, "fig4c_verb", "F002", 2, 4)
    assert cell.prediction_mean == pytest.approx(expected.mean(), abs=1e-5) and cell.prediction_std == pytest.approx(expected.std(), abs=1e-5)
    assert cell.source_mean == pytest.approx(values[kept][:, 3, 3, k].mean(), abs=1e-5)
    nothing = quoted_cell(panel, result, np.zeros(6, bool), 47, 5_000)
    assert nothing.n_kept == 0 and np.isnan(nothing.prediction_mean) and np.isnan(nothing.source_std)
    everything = quoted_cell(panel, result, np.ones(6, bool), 47, 5_000)
    mean, _ = mean_std_over_pairs(logit_dif(result))
    assert everything.prediction_mean == pytest.approx(float(mean[3, 10, k]))


def test_local_checkpoints_follow_the_training_layout(tmp_path):
    for seed, step in ((48, 5_000), (47, 10_000), (47, 5_000)):
        folder = tmp_path / "00_02_12_21_22" / f"gpt2-4l2h256d-s{seed}" / "checkpoints" / f"step{step:06d}"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}")
    (tmp_path / "00_02_12_21_22" / "gpt2-4l2h256d-s49" / "checkpoints" / "step005000").mkdir(parents=True)   # no config.json: unfinished
    found = local_checkpoints(tmp_path, (5_000, 10_000, 15_000))
    assert [(c.seed, c.step) for c in found] == [(47, 5_000), (47, 10_000), (48, 5_000)]
    assert found[0].folder == tmp_path / "00_02_12_21_22" / "gpt2-4l2h256d-s47" / "checkpoints" / "step005000"
    assert local_checkpoints(tmp_path / "absent", (5_000,)) == []


def test_formatting():
    assert format_cell(0.8251, 0.0337) == "0.83 ± 0.03" and format_cell(0.5, 0.1, 20) == "0.50 ± 0.10 [20]"
    assert format_cell(-0.001, 0.0) == "0.00 ± 0.00" and format_cell(float("nan"), float("nan"), 0) == "–"
    assert pooled([1.0, 0.8, float("nan")]) == "0.90 ± 0.10 (2)" and pooled([]) == "–"


def cells_for(seeds, steps):
    return [QuotedCell(seed, step, panel.name, panel.frame_id, panel.quoted_layer, 32 if seed != 45 else 20,
                       0.9 - 0.01 * i, 0.02, 0.1, 0.01)
            for seed in seeds for step in steps for i, panel in enumerate(FIG4_PANELS)]


def test_summary_and_figure_and_cache(tmp_path):
    cells = cells_for((42, 45), (5_000, 75_000))
    text = summary_markdown(cells)
    lines = text.splitlines()
    assert lines[0].startswith("# Seed robustness of Fig 4")
    table = [line for line in lines if line.startswith("| fig4a_determiner | F002 | 3 |")]
    assert table[0] == "| fig4a_determiner | F002 | 3 | 0.90 ± 0.02 | 0.90 ± 0.02 [20] | 0.90 ± 0.00 (2) |"
    assert "| 5,000 | 0.90 ± 0.00 (2) | 0.89 ± 0.00 (2) | 0.88 ± 0.00 (2) | 0.87 ± 0.00 (2) |" in text
    assert "| F002 s42 | F002 s45 | F006 s42 | F006 s45 |" in text and "| 75,000 | 32 | 20 | 32 | 20 |" in text
    png = draw_figure(cells, tmp_path / "fig.png", {"fig4a_determiner": 1.0})
    assert png.exists() and png.with_suffix(".pdf").exists()
    # cached cells are read back without a model
    (tmp_path / "cells").mkdir()
    (tmp_path / "cells" / "s45_step005000.json").write_text(json.dumps([c.as_row() for c in cells if c.seed == 45 and c.step == 5_000]))
    assert analyse_checkpoint(Checkpoint(45, 5_000, tmp_path / "nowhere"), tmp_path) == [c for c in cells if c.seed == 45 and c.step == 5_000]
    assert load_cells(tmp_path) == [c for c in cells if c.seed == 45 and c.step == 5_000]


def test_runner_without_checkpoints_says_so(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(run_seed_robustness, "hub_checkpoints", lambda seeds, steps: [])
    run_seed_robustness.main(["--hub-seeds", "--out", str(tmp_path)])
    assert capsys.readouterr().out.strip() == "no checkpoint to analyse: give --hub-seeds or --runs"
    assert not (tmp_path / "summary.md").exists()


@pytest.mark.checkpoint
def test_the_papers_checkpoint_gives_the_numbers_of_fig_4(checkpoint, tmp_path):
    """Seed 42 at step 75,000 through the tolerant path: all 32 pairs kept and the quoted cells of Fig 4."""
    cells = analyse_checkpoint(Checkpoint(42, 75_000, checkpoint), tmp_path)
    assert [cell.panel for cell in cells] == [panel.name for panel in FIG4_PANELS]
    for cell in cells:
        assert cell.n_kept == 32
        assert (cell.prediction_mean, cell.prediction_std) == pytest.approx(PAPER[cell.panel], abs=5e-4), cell.panel
        assert (cell.source_mean, cell.source_std) == pytest.approx(SOURCE[cell.panel], abs=5e-4), cell.panel
    with np.load(tmp_path / "grids" / "s42_step075000.npz") as stored:
        assert stored["F002_logit_dif"].shape == (32, 5, 12, 5) and stored["F006_kept"].all()
    assert analyse_checkpoint(Checkpoint(42, 75_000, tmp_path / "nowhere"), tmp_path) == cells          # cached
    rows = [cell.as_row() for cell in load_cells(tmp_path)]
    assert [row["panel"] for row in rows] == [panel.name for panel in FIG4_PANELS]


@pytest.mark.checkpoint
def test_documented_command_on_the_papers_checkpoint(checkpoint, tmp_path, run_script, monkeypatch):
    """The runner on one checkpoint (the paper's, from the local folder through a fake Hub) writes the documented files."""
    runs = tmp_path / "runs" / "00_02_12_21_22" / "gpt2-4l2h256d-s42" / "checkpoints"
    runs.mkdir(parents=True)
    (runs / "step075000").symlink_to(checkpoint)
    done = run_script("run_seed_robustness.py", "--hub-seeds", "--runs", str(tmp_path / "runs"), "--steps", "75000", "--out", str(tmp_path / "out"))
    assert done.returncode == 0, done.stderr
    assert "s42_step075000 determiner=1.00[32]  relativizer=0.99[32]  verb=0.83[32]  noun=0.78[32]" in done.stdout
    out = tmp_path / "out"
    assert sorted(p.name for p in out.iterdir()) == ["cells", "grids", "quoted_by_step.pdf", "quoted_by_step.png", "quoted_cells.csv", "summary.md"]
    rows = read_rows(out / "quoted_cells.csv")
    assert tuple(rows[0]) == ROW_COLUMNS and [row["panel"] for row in rows] == [panel.name for panel in FIG4_PANELS]
    assert "| fig4c_verb | F002 | 2 | 0.83 ± 0.03 | 0.83 ± 0.00 (1) |" in (out / "summary.md").read_text()
