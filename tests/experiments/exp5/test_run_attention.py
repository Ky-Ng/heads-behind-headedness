"""Tests of the runner of the attention tables of Experiment 5 (``run_attention``).

The first half replaces the model run by ``attention.blank_grid`` and checks the files, how a second run joins the
first, and that nothing of a residual grid in the same folder is touched. The second half, marked ``checkpoint``,
runs two grids (16 pairs) on the paper's model next to their residual grids.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.exp5 import run_attention, run_closure_grids
from experiments.exp5.attention import PAGE_FILE, RECORDS_FILE, blank_grid, page
from experiments.exp5.closuregrid import blank_grid as blank_closure_grid
from experiments.exp5.config import ADJ_INTO_VERB, CONTRAST_NAMES, DIRECTIONS, VERB_INTO_ADJ
from experiments.exp5.gridreport import GRIDS_FILE, SUMMARY_FILE, read_grids
from experiments.exp5.run_attention import main, run


@pytest.fixture
def no_model(monkeypatch) -> list[tuple]:
    """Replace the model run of the runner by a blank grid; the list collects the grids asked for."""
    asked: list[tuple] = []

    def fake(bridge, name, variant, direction, offset, n_pairs):
        asked.append((name, variant, direction, offset, n_pairs))
        return blank_grid(name, variant, direction, offset, n_pairs)

    monkeypatch.setattr(run_attention, "attention_grid", fake)
    return asked


def test_run_writes_arrays_per_grid_a_figure_at_offset_0_and_one_record_file_and_page(tmp_path, no_model, capsys):
    out = tmp_path / "seed43"
    records = run(None, 43, out, ["C4", "C1"], ["bare"], DIRECTIONS, [50, 0], n_pairs=4)
    assert no_model == [(name, "bare", direction, offset, 4) for name in ("C4", "C1") for direction in DIRECTIONS for offset in (50, 0)]
    names = [f"{name}_bare_{direction}_offset{offset}" for name in ("C1", "C4") for direction in DIRECTIONS for offset in (0, 50)]
    assert list(records) == names  # in the order of the README, whatever the order of the run
    expected = [RECORDS_FILE, PAGE_FILE] + [f"attention_{name}.npz" for name in names] + [f"attention_{name}.png" for name in names if name.endswith("offset0")]
    assert sorted(path.name for path in out.iterdir()) == sorted(expected)
    assert records == read_grids(out / RECORDS_FILE, 43) == json.loads((out / RECORDS_FILE).read_text())["grids"]
    assert all(rec["seed"] == 43 and rec["n_pairs"] == 4 and not rec["reported"] for rec in records.values())
    assert all((rec["figure"] is None) == (rec["offset"] != 0) and rec["arrays"] == f"attention_{rec['name']}.npz" for rec in records.values())
    assert (out / PAGE_FILE).read_text() == page(records.values(), 43)
    with np.load(out / f"attention_{names[0]}.npz") as stored:
        assert stored["at_m2_original"].shape == (4, 4, 2, 10) and not stored["keep"].any()
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 8 and printed[0].startswith("[1/8] attention C4_bare_verb_into_adj_offset50: 0 of 4 pairs translated (not reported); runs ")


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

    monkeypatch.setattr(run_attention, "attention_grid", fails_on_the_third)
    with pytest.raises(KeyboardInterrupt):
        run(None, 42, tmp_path, ["C1", "C2", "C3"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=4, verbose=False)
    records = read_grids(tmp_path / RECORDS_FILE, 42)
    assert list(records) == [f"{name}_bare_verb_into_adj_offset0" for name in ("C1", "C2")] and (tmp_path / PAGE_FILE).read_text() == page(records.values(), 42)


def test_the_files_of_the_residual_grids_in_the_same_folder_are_not_touched(tmp_path, no_model, monkeypatch):
    """Both runners write into ``results/seed<N>``: no file of one has the name of a file of the other."""
    monkeypatch.setattr(run_closure_grids, "closure_grid", lambda bridge, name, variant, direction, offset, n_pairs:
                        blank_closure_grid(name, variant, direction, offset, n_pairs))
    run_closure_grids.run(None, 42, tmp_path, ["C1"], ["bare"], DIRECTIONS, [0, 50], n_pairs=4, verbose=False)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert {GRIDS_FILE, SUMMARY_FILE} < set(before) and len(before) == 10
    run(None, 42, tmp_path, ["C1"], ["bare"], DIRECTIONS, [0, 50], n_pairs=4, verbose=False)
    after = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert {name: after[name] for name in before} == before
    added = sorted(set(after) - set(before))
    assert len(added) == 2 + 4 + 2 and all(name.startswith("attention") for name in added)
    # the blank grids keep no pair, so no comparison with the residual grid is written
    assert all(rec["checks"]["m2_vs_saved_grid"] is None for rec in read_grids(tmp_path / RECORDS_FILE, 42).values())


def test_main_passes_its_arguments_and_defaults_to_every_grid(tmp_path, no_model, monkeypatch, capsys):
    monkeypatch.setattr(run_attention, "load_seed", lambda seed: f"model of seed {seed}")
    monkeypatch.setattr(run_attention, "draw", lambda rec, path: path)  # 32 figures would take a while
    monkeypatch.setattr(run_attention, "save_arrays", lambda grid, path: path)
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
def test_on_the_checkpoint_the_six_cells_are_compared_with_the_residual_grid_in_the_folder(tmp_path, bridge):
    run_closure_grids.run(bridge, 42, tmp_path, ["C1"], ["bare"], DIRECTIONS, [0], n_pairs=16, verbose=False)
    records = run(bridge, 42, tmp_path, ["C1"], ["bare"], DIRECTIONS, [0], n_pairs=16, verbose=False)
    grids = read_grids(tmp_path / GRIDS_FILE, 42)
    assert list(records) == list(grids) == ["C1_bare_verb_into_adj_offset0", "C1_bare_adj_into_verb_offset0"]
    for name, rec in records.items():
        assert rec["reported"] and rec["kept_text"] == "16 of 16 pairs translated" == grids[name]["kept_text"]
        assert rec["checks"]["m2_vs_saved_grid"] < 1e-4 and rec["checks"]["weights_sum"] < 1e-5 and rec["checks"]["groups_sum"] < 1e-5
        assert (tmp_path / rec["figure"]).is_file() and (tmp_path / rec["arrays"]).is_file()
        layer1 = grids[name]["m2"]["mean"][2][grids[name]["positions"].index(rec["layout"]["verb"])]  # the shared verb after layer 1
        assert rec["m2"]["runs"]["verb_layer1"]["mean"] == pytest.approx(layer1, abs=1e-4)
    text = (tmp_path / PAGE_FILE).read_text()
    assert text == page(records.values(), 42) and "no saved grid" not in text and "not reported" not in text.split("## Checks")[1]
