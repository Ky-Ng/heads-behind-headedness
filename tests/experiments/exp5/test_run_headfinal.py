"""Tests of the runner of the head-final residual patch of Experiment 5 (``run_headfinal``).

The first half replaces the model run by ``headfinal.blank_grid`` and checks the files, how a second run joins the
first, and that nothing of a residual grid or of the attention tables in the same folder is touched. The second half,
marked ``checkpoint``, runs two grids (16 pairs) on the paper's model.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.exp5 import run_attention, run_closure_grids, run_headfinal
from experiments.exp5.attention import blank_grid as blank_attention_grid
from experiments.exp5.closuregrid import blank_grid as blank_closure_grid
from experiments.exp5.config import ADJ_INTO_VERB, CONTRAST_NAMES, DIRECTIONS, VERB_INTO_ADJ
from experiments.exp5.gridreport import read_grids
from experiments.exp5.headfinal import PAGE_FILE, RECORDS_FILE, blank_grid, check_passes, page
from experiments.exp5.run_headfinal import main, run


@pytest.fixture
def no_model(monkeypatch) -> list[tuple]:
    """Replace the model run of the runner by a blank grid; the list collects the grids asked for."""
    asked: list[tuple] = []

    def fake(bridge, name, variant, direction, offset, n_pairs):
        asked.append((name, variant, direction, offset, n_pairs))
        return blank_grid(name, variant, direction, offset, n_pairs)

    monkeypatch.setattr(run_headfinal, "head_final_grid", fake)
    return asked


def test_run_writes_a_figure_and_arrays_per_grid_and_one_record_file_and_page(tmp_path, no_model, capsys):
    out = tmp_path / "seed43"
    records = run(None, 43, out, ["C4", "C1"], ["bare"], DIRECTIONS, [50, 0], n_pairs=4)
    assert no_model == [(name, "bare", direction, offset, 4) for name in ("C4", "C1") for direction in DIRECTIONS for offset in (50, 0)]
    names = [f"{name}_bare_{direction}_offset{offset}" for name in ("C1", "C4") for direction in DIRECTIONS for offset in (0, 50)]
    assert list(records) == names  # in the order of the README, whatever the order of the run
    assert sorted(path.name for path in out.iterdir()) == sorted([RECORDS_FILE, PAGE_FILE] + [f"headfinal_{name}.{kind}" for name in names for kind in ("png", "npz")])
    assert records == read_grids(out / RECORDS_FILE, 43) == json.loads((out / RECORDS_FILE).read_text())["grids"]
    assert all(rec["seed"] == 43 and rec["n_pairs"] == 4 and not rec["reported"] for rec in records.values())
    assert all(rec["figure"] == f"headfinal_{rec['name']}.png" and rec["arrays"] == f"headfinal_{rec['name']}.npz" for rec in records.values())
    assert (out / PAGE_FILE).read_text() == page(records.values(), 43)
    with np.load(out / f"headfinal_{names[0]}.npz") as stored:
        assert stored["m2"].shape == (4, 5, 2) and not stored["keep"].any()
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 8 and printed[0].startswith("[1/8] head-final C4_bare_verb_into_adj_offset50: 0 of 4 pairs translated (not reported); runs ")


def test_a_second_run_replaces_its_grids_and_keeps_the_others_and_another_seed_is_refused(tmp_path, no_model):
    run(None, 42, tmp_path, ["C1", "C2"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=4, verbose=False)
    records = run(None, 42, tmp_path, ["C2", "C5"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=6, verbose=False)
    assert list(records) == [f"{name}_bare_verb_into_adj_offset0" for name in ("C1", "C2", "C5")]
    assert [rec["n_pairs"] for rec in records.values()] == [4, 6, 6]
    assert (tmp_path / PAGE_FILE).read_text() == page(records.values(), 42) and "### C1, bare, verb_into_adj" in (tmp_path / PAGE_FILE).read_text()
    with pytest.raises(ValueError, match="seed 42, not of seed 44"):
        run(None, 44, tmp_path, ["C1"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=4, verbose=False)
    assert list(read_grids(tmp_path / RECORDS_FILE)) == list(records)
    assert run(None, 42, tmp_path, [], verbose=False) == records  # nothing asked for: the files are written again from the records


def test_a_run_that_stops_leaves_the_records_and_the_page_of_the_grids_it_finished(tmp_path, no_model, monkeypatch):
    def fails_on_the_third(bridge, name, variant, direction, offset, n_pairs):
        if len(no_model) == 2:
            raise KeyboardInterrupt
        no_model.append((name, variant, direction, offset, n_pairs))
        return blank_grid(name, variant, direction, offset, n_pairs)

    monkeypatch.setattr(run_headfinal, "head_final_grid", fails_on_the_third)
    with pytest.raises(KeyboardInterrupt):
        run(None, 42, tmp_path, ["C1", "C2", "C3"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=4, verbose=False)
    records = read_grids(tmp_path / RECORDS_FILE, 42)
    assert list(records) == [f"{name}_bare_verb_into_adj_offset0" for name in ("C1", "C2")] and (tmp_path / PAGE_FILE).read_text() == page(records.values(), 42)


def test_the_files_of_the_other_runners_in_the_same_folder_are_not_touched(tmp_path, no_model, monkeypatch):
    """The residual grids, the attention tables and this runner write into ``results/seed<N>``: no two share a file name."""
    monkeypatch.setattr(run_closure_grids, "closure_grid", lambda bridge, name, variant, direction, offset, n_pairs:
                        blank_closure_grid(name, variant, direction, offset, n_pairs))
    monkeypatch.setattr(run_attention, "attention_grid", lambda bridge, name, variant, direction, offset, n_pairs:
                        blank_attention_grid(name, variant, direction, offset, n_pairs))
    run_closure_grids.run(None, 42, tmp_path, ["C1"], ["bare"], DIRECTIONS, [0, 50], n_pairs=4, verbose=False)
    run_attention.run(None, 42, tmp_path, ["C1"], ["bare"], DIRECTIONS, [0, 50], n_pairs=4, verbose=False)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert len(before) == 10 + 8
    run(None, 42, tmp_path, ["C1"], ["bare"], DIRECTIONS, [0, 50], n_pairs=4, verbose=False)
    after = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert {name: after[name] for name in before} == before
    added = sorted(set(after) - set(before))
    assert len(added) == 2 + 4 + 4 and all(name.startswith("headfinal") for name in added)


def test_main_passes_its_arguments_and_defaults_to_every_grid(tmp_path, no_model, monkeypatch, capsys):
    monkeypatch.setattr(run_headfinal, "load_seed", lambda seed: f"model of seed {seed}")
    monkeypatch.setattr(run_headfinal, "draw", lambda rec, path: path)  # 96 figures would take a while
    monkeypatch.setattr(run_headfinal, "save_arrays", lambda grid, path: path)
    main(["--seed", "44", "--out", str(tmp_path / "all"), "--pairs", "2"])
    assert len(no_model) == 8 * 2 * 2 * 3 == len(read_grids(tmp_path / "all" / RECORDS_FILE, 44)) and no_model[0] == ("C1", "bare", VERB_INTO_ADJ, 0, 2)
    assert {grid[0] for grid in no_model} == set(CONTRAST_NAMES) and {grid[3] for grid in no_model} == {0, 50, 99}
    assert capsys.readouterr().out.splitlines()[-1] == str(tmp_path / "all" / PAGE_FILE)
    no_model.clear()
    main(["--seed", "42", "--contrasts", "C3-trained", "--variants", "det", "--directions", ADJ_INTO_VERB, "--offsets", "99", "--out", str(tmp_path / "one")])
    assert no_model == [("C3-trained", "det", ADJ_INTO_VERB, 99, 64)]
    for wrong in (["--seed", "41"], ["--seed", "42", "--contrasts", "C6"], ["--seed", "42", "--directions", "verb_to_adj"], []):
        with pytest.raises(SystemExit):
            main(wrong + ["--out", str(tmp_path / "never")])
    assert not (tmp_path / "never").exists()


@pytest.mark.checkpoint
def test_on_the_checkpoint_every_grid_passes_its_construction_checks(tmp_path, bridge):
    records = run(bridge, 42, tmp_path, ["C3"], ["det"], DIRECTIONS, [0], n_pairs=16, verbose=False)
    assert list(records) == ["C3_det_verb_into_adj_offset0", "C3_det_adj_into_verb_offset0"]
    for rec in records.values():
        assert rec["reported"] and rec["kept_text"] == "16 of 16 pairs translated" and check_passes(rec) is True
        assert [column["name"] for column in rec["columns"]] == ["<sep>", "head-final word 0", "head-final word 1", "M2 reading position"]
        assert rec["m2"]["mean"][4][3] == pytest.approx(1.0, abs=1e-4) and rec["m2"]["verdict"][4] == ["none", "none", "none", "carries"]
        assert rec["checks"]["embedding_same_index"] is not None and rec["checks"]["embedding_same_index"] < 1e-4  # the M2 reading position: one index
        assert (tmp_path / rec["figure"]).is_file() and (tmp_path / rec["arrays"]).is_file()
    text = (tmp_path / PAGE_FILE).read_text()
    assert text == page(records.values(), 42) and "All 2 reported grids pass" in text
