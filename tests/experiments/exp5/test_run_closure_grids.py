"""Tests of the runner of the grids of Experiment 5 (``run_closure_grids``).

The first half replaces the model run by ``closuregrid.blank_grid`` and checks the files and how a second run joins
the first. The second half, marked ``checkpoint``, runs four small grids (16 pairs) on the paper's model.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.exp5 import run_closure_grids
from experiments.exp5.closuregrid import blank_grid
from experiments.exp5.config import ADJ_INTO_VERB, CONTRAST_NAMES, DIRECTIONS, RESULTS, VERB_INTO_ADJ
from experiments.exp5.gridreport import GRIDS_FILE, SUMMARY_FILE, check_passes, read_grids, summary
from experiments.exp5.run_closure_grids import main, run, seed_folder


@pytest.fixture
def no_model(monkeypatch) -> list[tuple]:
    """Replace the model run of the runner by a blank grid; the list collects the grids asked for."""
    asked: list[tuple] = []

    def fake(bridge, name, variant, direction, offset, n_pairs):
        asked.append((name, variant, direction, offset, n_pairs))
        return blank_grid(name, variant, direction, offset, n_pairs)

    monkeypatch.setattr(run_closure_grids, "closure_grid", fake)
    return asked


def test_seed_folder_is_under_results():
    assert seed_folder(42) == RESULTS / "seed42" and seed_folder(46).name == "seed46"


def test_run_writes_a_figure_and_arrays_per_grid_and_one_record_file_and_summary(tmp_path, no_model, capsys):
    out = tmp_path / "seed43"
    records = run(None, 43, out, ["C4", "C1"], ["bare"], DIRECTIONS, [50, 0], n_pairs=4)
    assert no_model == [(name, "bare", direction, offset, 4) for name in ("C4", "C1") for direction in DIRECTIONS for offset in (50, 0)]
    names = [f"{name}_bare_{direction}_offset{offset}" for name in ("C1", "C4") for direction in DIRECTIONS for offset in (0, 50)]
    assert list(records) == names  # in the order of the README, whatever the order of the run
    assert sorted(path.name for path in out.iterdir()) == sorted([GRIDS_FILE, SUMMARY_FILE] + [f"{name}.{kind}" for name in names for kind in ("png", "npz")])
    assert records == read_grids(out / GRIDS_FILE, 43) == json.loads((out / GRIDS_FILE).read_text())["grids"]
    assert all(rec["seed"] == 43 and rec["n_pairs"] == 4 and not rec["reported"] for rec in records.values())
    assert (out / SUMMARY_FILE).read_text() == summary(records.values(), 43)
    with np.load(out / f"{names[0]}.npz") as stored:
        assert stored["m2"].shape == (4, 5, 5) and not stored["keep"].any()
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 8 and printed[0].startswith("[1/8] C4_bare_verb_into_adj_offset50: 0 of 4 pairs translated (not reported); grid ")


def test_a_second_run_replaces_its_grids_and_keeps_the_others(tmp_path, no_model):
    run(None, 42, tmp_path, ["C1", "C2"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=4, verbose=False)
    records = run(None, 42, tmp_path, ["C2", "C5"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=6, verbose=False)
    assert list(records) == [f"{name}_bare_verb_into_adj_offset0" for name in ("C1", "C2", "C5")]
    assert [rec["n_pairs"] for rec in records.values()] == [4, 6, 6]
    assert (tmp_path / SUMMARY_FILE).read_text() == summary(records.values(), 42) and "#### C1, bare, verb_into_adj" in (tmp_path / SUMMARY_FILE).read_text()
    with pytest.raises(ValueError, match="seed 42, not of seed 44"):  # another seed does not write into this folder
        run(None, 44, tmp_path, ["C1"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=4, verbose=False)
    assert list(read_grids(tmp_path / GRIDS_FILE)) == list(records)


def test_a_run_that_stops_leaves_the_records_and_the_summary_of_the_grids_it_finished(tmp_path, no_model, monkeypatch):
    """``grids.json`` and ``summary.md`` are written after every grid, not once at the end."""
    def fails_on_the_third(bridge, name, variant, direction, offset, n_pairs):
        if len(no_model) == 2:
            raise KeyboardInterrupt
        no_model.append((name, variant, direction, offset, n_pairs))
        return blank_grid(name, variant, direction, offset, n_pairs)

    monkeypatch.setattr(run_closure_grids, "closure_grid", fails_on_the_third)
    with pytest.raises(KeyboardInterrupt):
        run(None, 42, tmp_path, ["C1", "C2", "C3"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=4, verbose=False)
    done = [f"{name}_bare_verb_into_adj_offset0" for name in ("C1", "C2")]
    records = read_grids(tmp_path / GRIDS_FILE, 42)
    assert list(records) == done and (tmp_path / SUMMARY_FILE).read_text() == summary(records.values(), 42)
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted([GRIDS_FILE, SUMMARY_FILE] + [f"{name}.{kind}" for name in done for kind in ("png", "npz")])


def test_a_second_run_that_stops_keeps_the_earlier_records_and_adds_its_own(tmp_path, no_model, monkeypatch):
    """In a folder that already holds records, the file never describes fewer grids than were finished: the earlier
    run's records stay, and the grids the second run finished before it stopped have replaced theirs."""
    run(None, 42, tmp_path, ["C1", "C2", "C3"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=4, verbose=False)
    no_model.clear()

    def fails_on_the_second(bridge, name, variant, direction, offset, n_pairs):
        if no_model:
            raise RuntimeError("stopped")
        no_model.append((name, variant, direction, offset, n_pairs))
        return blank_grid(name, variant, direction, offset, n_pairs)

    monkeypatch.setattr(run_closure_grids, "closure_grid", fails_on_the_second)
    with pytest.raises(RuntimeError, match="stopped"):
        run(None, 42, tmp_path, ["C2", "C3"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=6, verbose=False)
    records = read_grids(tmp_path / GRIDS_FILE, 42)
    assert [rec["n_pairs"] for rec in records.values()] == [4, 6, 4]  # C2 is the second run's, C1 and C3 the first's
    assert (tmp_path / SUMMARY_FILE).read_text() == summary(records.values(), 42)
    with np.load(tmp_path / records["C2_bare_verb_into_adj_offset0"]["arrays"]) as stored:
        assert stored["m2"].shape[0] == 6  # the arrays next to the record are the ones it describes


def test_main_passes_its_arguments_and_defaults_to_every_grid(tmp_path, no_model, monkeypatch, capsys):
    monkeypatch.setattr(run_closure_grids, "load_seed", lambda seed: f"model of seed {seed}")
    monkeypatch.setattr(run_closure_grids, "draw", lambda rec, path: path)       # 96 figures would take a minute
    monkeypatch.setattr(run_closure_grids, "save_arrays", lambda grid, path: path)
    main(["--seed", "44", "--out", str(tmp_path / "all"), "--pairs", "2"])
    assert len(no_model) == 8 * 2 * 2 * 3 == len(read_grids(tmp_path / "all" / GRIDS_FILE, 44)) and no_model[0] == ("C1", "bare", VERB_INTO_ADJ, 0, 2)
    assert {grid[0] for grid in no_model} == set(CONTRAST_NAMES) and {grid[3] for grid in no_model} == {0, 50, 99}
    assert capsys.readouterr().out.splitlines()[-1] == str(tmp_path / "all" / SUMMARY_FILE)
    no_model.clear()
    main(["--seed", "42", "--contrasts", "C3-trained", "--variants", "det", "--directions", ADJ_INTO_VERB, "--offsets", "99", "--out", str(tmp_path / "one")])
    assert no_model == [("C3-trained", "det", ADJ_INTO_VERB, 99, 64)]
    for wrong in (["--seed", "41"], ["--seed", "42", "--contrasts", "C6"], ["--seed", "42", "--directions", "A_into_B"], []):
        with pytest.raises(SystemExit):
            main(wrong + ["--out", str(tmp_path / "never")])
    assert not (tmp_path / "never").exists()


# ---------------------------------------------------------------------------------------------------------------------
# on the paper's model
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.checkpoint
def test_small_run_on_the_paper_model(bridge, tmp_path):
    """C1, bare, both directions, offsets 0 and 50, 16 pairs: every grid is reported and passes the construction checks."""
    records = run(bridge, 42, tmp_path, ["C1"], ["bare"], DIRECTIONS, [0, 50], n_pairs=16, verbose=False)
    assert len(records) == 4 and all(rec["reported"] and rec["n_kept"] == 16 for rec in records.values())
    assert all(check_passes(rec) is True for rec in records.values())
    forward, reverse = records["C1_bare_verb_into_adj_offset0"], records["C1_bare_adj_into_verb_offset0"]
    assert forward["layout"] == {"swap": 3, "verb": 5, "j": 2, "n_original": 6, "n_counterfactual": 6, "read": 9, "read_counterfactual": 8,
                                 "read_m1": 5, "read_m0": 7, "read_m0_counterfactual": 7, "read_rel": 9, "read_rel_counterfactual": 9}
    assert (reverse["layout"]["read"], reverse["layout"]["read_counterfactual"]) == (8, 9)  # each run is read after its noun
    assert forward["m2"]["ld_original"]["mean"] < 0 < forward["m2"]["ld_counterfactual"]["mean"] and forward["raw"]["before"]["mean"] > 0
    assert forward["m2"]["ld_original"] == reverse["m2"]["ld_counterfactual"] and forward["m1"]["d_original"] == reverse["m1"]["d_counterfactual"]
    assert forward["roles"]["before"] == [1.0, 0.0, 0.0] == reverse["roles"]["before"] and "second" not in reverse
    for key in ("m0", "mrel"):  # the control and the relativizer measurement are in the records, with the same unpatched values in both directions
        assert forward[key]["ld_original"]["mean"] < 0 < forward[key]["ld_counterfactual"]["mean"] and forward[key]["ld_original"] == reverse[key][
            "ld_counterfactual"], key
    # M0, the control that the patch works: 1 at the swapped word's embedding, 0 in the shared verb's column
    assert forward["m0"]["mean"][0][2] == pytest.approx(1.0, abs=0.05) and forward["m0"]["mean"][2][4] == pytest.approx(0.0, abs=0.01)
    assert reverse["m0"]["mean"][0][2] == pytest.approx(1.0, abs=0.05) and reverse["m0"]["mean"][2][4] == pytest.approx(0.0, abs=0.01)
    # the embedding patch at the swapped word turns the next-word class at the shared verb into the counterfactual's; nothing else at the embedding does
    assert forward["m1"]["mean"][0][2] == pytest.approx(1.0, abs=1e-3) and forward["m1"]["verdict"][0] == ["none", "none", "carries", "none", "none"]
    assert forward["m1"]["mean"][4] == pytest.approx([0, 0, 0, 0, 1], abs=1e-3)  # after the last layer only the shared verb's own position
    with np.load(tmp_path / forward["arrays"]) as stored:
        assert stored["keep"].all() and np.allclose(stored["m2"].mean(0), forward["m2"]["mean"], atol=1e-5)
        assert np.allclose(stored["m1"].std(0), forward["m1"]["std"], atol=1e-5)
        assert np.allclose(stored["m0"].mean(0), forward["m0"]["mean"], atol=1e-5) and np.allclose(stored["mrel"].mean(0), forward["mrel"]["mean"], atol=1e-5)
        words = stored["vocab"][stored["top_after"]]  # the word of every pair's top prediction in every cell
        assert words.shape == (16, 5, 5) and list(words[:, 0, 0]) == [str(tokens[10]) for tokens in stored["tokens_original"]]  # unchanged before the swap
        assert np.allclose((stored["role_after"] == 1).mean(0), forward["flip_rate"], atol=1e-6)
    text = (tmp_path / SUMMARY_FILE).read_text()
    assert "4 of 4 grids are reported; all of them pass both checks (tolerance 0.001)." in text and "| C1, bare, adj_into_verb | 16/16 | 16/16 | 0." in text
    assert all((tmp_path / rec["figure"]).stat().st_size > 20_000 for rec in records.values())
