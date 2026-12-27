"""Tests of the runner of the path patching of Experiment 5 (``run_closure_paths``).

The first part replaces the model run by ``closurepaths.blank_paths`` and checks the files and how a second run joins
the first. The second runs two grids on the random model with every pair kept, so that figures are drawn. The third,
marked ``checkpoint``, runs C1 (16 pairs) on the paper's model.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from experiments.exp5 import closurepaths, run_closure_paths
from experiments.exp5.closuregrid import unpatched
from experiments.exp5.closurepaths import blank_paths, closure_paths
from experiments.exp5.config import ADJ_INTO_VERB, CONTRAST_NAMES, DIRECTIONS, RESULTS, VERB_INTO_ADJ
from experiments.exp5.gridreport import GRIDS_FILE, SUMMARY_FILE
from experiments.exp5.pathsreport import PAGE_FILE, PATHS_FILE, check_rows, page, read_paths
from experiments.exp5.run_closure_paths import PREFIX_CHECK_FILE, main, prefix_checks, run, seed_folder, write_records


@pytest.fixture
def no_model(monkeypatch) -> list[tuple]:
    """Replace the model run of the runner by a grid in which no pair is kept; the list collects the grids asked for."""
    asked: list[tuple] = []

    def fake(bridge, name, variant, direction, offset, n_pairs):
        asked.append((name, variant, direction, offset, n_pairs))
        return blank_paths(name, variant, direction, offset, n_pairs)

    monkeypatch.setattr(run_closure_paths, "closure_paths", fake)
    return asked


def test_seed_folder_is_the_folder_of_the_seeds_grids_and_the_files_cannot_collide():
    assert seed_folder(42) == RESULTS / "seed42" and seed_folder(46).name == "seed46"
    assert len({PATHS_FILE, PAGE_FILE, GRIDS_FILE, SUMMARY_FILE, PREFIX_CHECK_FILE}) == 5 and PREFIX_CHECK_FILE == "prefix_check.json"


def test_run_writes_the_arrays_of_every_grid_and_one_record_file_and_page(tmp_path, no_model, capsys):
    out = tmp_path / "seed43"
    records = run(None, 43, out, ["C4", "C1"], ["bare"], DIRECTIONS, [50, 0], n_pairs=4)
    assert no_model == [(name, "bare", direction, offset, 4) for name in ("C4", "C1") for direction in DIRECTIONS for offset in (50, 0)]
    names = [f"{name}_bare_{direction}_offset{offset}" for name in ("C1", "C4") for direction in DIRECTIONS for offset in (0, 50)]
    assert list(records) == names  # in the order of the README, whatever the order of the run
    # a grid that is not reported has its arrays (the kept mask and the tokens) and no figure
    assert sorted(path.name for path in out.iterdir()) == sorted([PATHS_FILE, PAGE_FILE] + [f"paths_{name}.npz" for name in names])
    assert records == read_paths(out / PATHS_FILE, 43) == json.loads((out / PATHS_FILE).read_text())["grids"]
    assert all(rec["seed"] == 43 and rec["n_pairs"] == 4 and not rec["reported"] and rec["m2"] is None for rec in records.values())
    assert all(rec["arrays"] == f"paths_{name}.npz" and set(rec["figures"].values()) == {None} for name, rec in records.items())
    assert (out / PAGE_FILE).read_text() == page(records.values(), 43)
    with np.load(out / f"paths_{names[0]}.npz") as stored:
        assert stored["tokens_original"].shape == (4, 14) and not stored["keep"].any() and not any(key.startswith("m2_") for key in stored)
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 8 and printed[0].startswith("[1/8] C4_bare_verb_into_adj_offset50: 0 of 4 pairs translated (not reported); patching ")
    assert printed[0].endswith(" s") and ", files " in printed[0]


def test_a_second_run_replaces_its_grids_and_keeps_the_others(tmp_path, no_model):
    run(None, 42, tmp_path, ["C1", "C2"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=4, verbose=False)
    records = run(None, 42, tmp_path, ["C2", "C5"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=6, verbose=False)
    assert list(records) == [f"{name}_bare_verb_into_adj_offset0" for name in ("C1", "C2", "C5")]
    assert [rec["n_pairs"] for rec in records.values()] == [4, 6, 6]
    assert (tmp_path / PAGE_FILE).read_text() == page(records.values(), 42)
    with pytest.raises(ValueError, match="seed 42, not of seed 44"):  # another seed does not write into this folder
        run(None, 44, tmp_path, ["C1"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=4, verbose=False)
    assert list(read_paths(tmp_path / PATHS_FILE)) == list(records)


def test_a_run_of_no_grid_writes_the_two_files_of_what_the_folder_holds(tmp_path, no_model):
    assert run(None, 42, tmp_path, [], verbose=False) == {} and not no_model
    assert sorted(path.name for path in tmp_path.iterdir()) == [PATHS_FILE, PAGE_FILE]
    run(None, 42, tmp_path, ["C1"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=4, verbose=False)
    (tmp_path / PAGE_FILE).unlink()
    records = run(None, 42, tmp_path, [], verbose=False)  # the page is written again from the records on disk
    assert list(records) == ["C1_bare_verb_into_adj_offset0"] and (tmp_path / PAGE_FILE).read_text() == page(records.values(), 42)


def test_a_run_that_stops_leaves_the_records_and_the_page_of_the_grids_it_finished(tmp_path, no_model, monkeypatch):
    """``paths.json`` and ``paths.md`` are written after every grid, not once at the end."""
    def fails_on_the_third(bridge, name, variant, direction, offset, n_pairs):
        if len(no_model) == 2:
            raise KeyboardInterrupt
        no_model.append((name, variant, direction, offset, n_pairs))
        return blank_paths(name, variant, direction, offset, n_pairs)

    monkeypatch.setattr(run_closure_paths, "closure_paths", fails_on_the_third)
    with pytest.raises(KeyboardInterrupt):
        run(None, 42, tmp_path, ["C1", "C2", "C3"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=4, verbose=False)
    done = [f"{name}_bare_verb_into_adj_offset0" for name in ("C1", "C2")]
    records = read_paths(tmp_path / PATHS_FILE, 42)
    assert list(records) == done and (tmp_path / PAGE_FILE).read_text() == page(records.values(), 42)
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted([PATHS_FILE, PAGE_FILE] + [f"paths_{name}.npz" for name in done])


def test_a_second_run_that_stops_keeps_the_earlier_records_and_adds_its_own(tmp_path, no_model, monkeypatch):
    run(None, 42, tmp_path, ["C1", "C2", "C3"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=4, verbose=False)
    no_model.clear()

    def fails_on_the_second(bridge, name, variant, direction, offset, n_pairs):
        if no_model:
            raise RuntimeError("stopped")
        no_model.append((name, variant, direction, offset, n_pairs))
        return blank_paths(name, variant, direction, offset, n_pairs)

    monkeypatch.setattr(run_closure_paths, "closure_paths", fails_on_the_second)
    with pytest.raises(RuntimeError, match="stopped"):
        run(None, 42, tmp_path, ["C2", "C3"], ["bare"], [VERB_INTO_ADJ], [0], n_pairs=6, verbose=False)
    records = read_paths(tmp_path / PATHS_FILE, 42)
    assert [rec["n_pairs"] for rec in records.values()] == [4, 6, 4]  # C2 is the second run's, C1 and C3 the first's
    assert (tmp_path / PAGE_FILE).read_text() == page(records.values(), 42)
    with np.load(tmp_path / records["C2_bare_verb_into_adj_offset0"]["arrays"]) as stored:
        assert stored["keep"].shape == (6,)  # the arrays next to the record are the ones it describes


def test_the_runner_leaves_the_files_of_the_residual_grids_alone(tmp_path, no_model):
    """The path patching is written into the folder of the seed's grids: nothing there is replaced."""
    kept = {GRIDS_FILE: '{"seed": 42}', SUMMARY_FILE: "the grids", PREFIX_CHECK_FILE: '{"seed": 42, "offset": 0, "checks": {}}',
            "C1_bare_verb_into_adj_offset0.npz": "arrays", "C1_bare_verb_into_adj_offset0.png": "figure"}
    for name, text in kept.items():
        (tmp_path / name).write_text(text)
    run(None, 42, tmp_path, ["C1"], ["bare"], DIRECTIONS, [0, 50], n_pairs=4, verbose=False)
    assert all((tmp_path / name).read_text() == text for name, text in kept.items())
    new = sorted(path.name for path in tmp_path.iterdir() if path.name not in kept)
    assert len(new) == 2 + 4 and all(name.startswith("paths") for name in new)


def test_prefix_checks_reads_the_checks_of_the_same_seed_at_offset_0(tmp_path):
    path = tmp_path / PREFIX_CHECK_FILE
    assert prefix_checks(path, 42) == {}
    checks = {"C1_bare_adj_into_verb": {"n_pairs": 64, "m2": {"mean": 1.0, "std": 0.0}}}
    path.write_text(json.dumps({"seed": 42, "offset": 0, "checks": checks}))
    assert prefix_checks(path, 42) == checks and prefix_checks(path, 43) == {}
    path.write_text(json.dumps({"seed": 42, "offset": 50, "checks": checks}))
    assert prefix_checks(path, 42) == {}


def test_write_records_writes_the_record_file_and_the_page_from_it(tmp_path):
    from experiments.exp5.pathsreport import record

    records = {rec["name"]: rec for rec in (record(blank_paths("C2", "det", direction, n_pairs=3), 45) for direction in DIRECTIONS)}
    write_records(tmp_path, 45, records)
    assert read_paths(tmp_path / PATHS_FILE, 45) == records
    assert (tmp_path / PAGE_FILE).read_text() == page(read_paths(tmp_path / PATHS_FILE, 45).values(), 45)


def test_main_passes_its_arguments_and_defaults_to_every_grid(tmp_path, no_model, monkeypatch, capsys):
    loaded: list[int] = []
    monkeypatch.setattr(run_closure_paths, "load_seed", lambda seed: loaded.append(seed))
    monkeypatch.setattr(run_closure_paths, "save_arrays", lambda paths, path: path)
    monkeypatch.setattr(run_closure_paths, "write_records", lambda out, seed, records: None)  # 96 pages would take long
    main(["--seed", "44", "--out", str(tmp_path / "all"), "--pairs", "2"])
    assert loaded == [44] and len(no_model) == 8 * 2 * 2 * 3 and no_model[0] == ("C1", "bare", VERB_INTO_ADJ, 0, 2)
    assert {grid[0] for grid in no_model} == set(CONTRAST_NAMES) and {grid[3] for grid in no_model} == {0, 50, 99}
    assert capsys.readouterr().out.splitlines()[-1] == str(tmp_path / "all" / PAGE_FILE)
    no_model.clear()
    monkeypatch.undo()
    monkeypatch.setattr(run_closure_paths, "load_seed", lambda seed: None)
    monkeypatch.setattr(run_closure_paths, "closure_paths", lambda bridge, *grid: no_model.append(grid) or blank_paths(*grid))
    main(["--seed", "42", "--contrasts", "C3-trained", "--variants", "det", "--directions", ADJ_INTO_VERB, "--offsets", "99", "--out", str(tmp_path / "one")])
    assert no_model == [("C3-trained", "det", ADJ_INTO_VERB, 99, 64)]
    assert list(read_paths(tmp_path / "one" / PATHS_FILE, 42)) == ["C3-trained_det_adj_into_verb_offset99"]
    for wrong in (["--seed", "41"], ["--seed", "42", "--contrasts", "C6"], ["--seed", "42", "--directions", "verb_to_adj"], []):
        with pytest.raises(SystemExit):
            main(wrong + ["--out", str(tmp_path / "never")])
    assert not (tmp_path / "never").exists()


def test_main_reads_the_prefix_check_of_the_seed(tmp_path, no_model, monkeypatch):
    seen: list = []
    monkeypatch.setattr(run_closure_paths, "load_seed", lambda seed: None)
    monkeypatch.setattr(run_closure_paths, "run", lambda bridge, seed, out, *selectors: seen.append((seed, out, selectors[-1])) or {})
    stored = tmp_path / "elsewhere.json"
    stored.write_text(json.dumps({"seed": 43, "offset": 0, "checks": {"C1_bare_adj_into_verb": {"n_pairs": 64}}}))
    main(["--seed", "43", "--prefix-check", str(stored)])
    main(["--seed", "44", "--prefix-check", str(stored), "--out", str(tmp_path / "x")])
    assert seen == [(43, seed_folder(43), {"C1_bare_adj_into_verb": {"n_pairs": 64}}), (44, tmp_path / "x", {})]


# ---------------------------------------------------------------------------------------------------------------------
# on the random model, every pair kept
def test_a_run_deletes_the_figures_of_its_grids_that_the_new_records_do_not_name(tmp_path, no_model):
    """An earlier run of a grid drew an edge figure; this run edge-patches nothing: the old figure must not stay
    beside a record that does not name it. The figures of other grids and of the other experiments stay."""
    name = "C1_bare_adj_into_verb_offset0"
    stale = [f"paths_{name}_m2.png", f"paths_{name}_m2_edges.png", f"paths_{name}_m1_edges.png"]
    kept = [f"{name}.png", "paths_C4_bare_adj_into_verb_offset0_m2_edges.png", f"attention_{name}.png", f"headfinal_{name}.png"]
    for file in stale + kept:
        (tmp_path / file).write_bytes(b"figure")
    records = run(None, 42, tmp_path, ["C1"], ["bare"], [ADJ_INTO_VERB], [0], n_pairs=4, verbose=False)
    assert set(records[name]["figures"].values()) == {None}
    assert not any((tmp_path / file).exists() for file in stale) and all((tmp_path / file).read_bytes() == b"figure" for file in kept)


# ---------------------------------------------------------------------------------------------------------------------

def all_kept(bridge, pairs, offset=0):
    """``closuregrid.unpatched`` with every pair counted as translated: the random model translates none."""
    before = unpatched(bridge, pairs, offset)
    return dataclasses.replace(before, translated_adjective=np.ones(len(pairs), bool), translated_verb=np.ones(len(pairs), bool))


def test_a_reported_run_writes_the_figures_and_arrays_its_records_name(tiny_bridge, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(closurepaths, "unpatched", all_kept)
    monkeypatch.setattr(run_closure_paths, "closure_paths",  # 4 pairs are fewer than MIN_KEPT; the cut-off is lowered so that edges exist
                        lambda bridge, *grid: closure_paths(bridge, *grid, min_kept=4, partial=0.001, max_depth=2))
    rates = {"original": 0.25, "counterfactual": 0.75, "other": 0.0}
    prefix = {"C1_bare_adj_into_verb": {"n_pairs": 4, "m2": {"source_swapped": {"value": {"mean": 0.75, "std": 0.25}, "rates": rates, "n_first": 8}}}}
    records = run(tiny_bridge, 42, tmp_path, ["C1", "C4"], ["bare"], [ADJ_INTO_VERB], [0, 50], n_pairs=4, prefix=prefix)
    assert len(records) == 4 and all(rec["reported"] and rec["n_kept"] == 4 for rec in records.values())
    named = {PATHS_FILE, PAGE_FILE} | {rec["arrays"] for rec in records.values()} | {
        figure for rec in records.values() for figure in rec["figures"].values() if figure is not None}
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(named)
    first, other, later = (records[f"{name}_bare_adj_into_verb_offset{offset}"] for name, offset in (("C1", 0), ("C4", 0), ("C1", 50)))
    assert first["figures"] == {key: f"paths_C1_bare_adj_into_verb_offset0_{key}.png" for key in ("m2", "m2_edges", "m1", "m1_edges")}
    assert other["figures"]["m2"] == "paths_C4_bare_adj_into_verb_offset0_m2.png" and other["figures"]["m1"] is None is other["figures"]["m1_edges"]
    assert set(later["figures"].values()) == {None} and later["m2"]["full"] is False and first["m2"]["full"] is True
    assert first["m2"]["checks"]["source_swapped"] == {"mean": 0.75, "std": 0.25, "rates": rates} and other["m2"]["checks"]["source_swapped"] is None
    assert later["m2"]["checks"]["source_swapped"] is None  # the check with the head-initial side swapped is of offset 0
    assert all((tmp_path / name).stat().st_size > 5_000 for name in first["figures"].values())
    assert (tmp_path / PAGE_FILE).read_text() == page(read_paths(tmp_path / PATHS_FILE, 42).values(), 42)
    for rec in records.values():
        with np.load(tmp_path / rec["arrays"]) as stored:
            assert stored["m2_nodes"].shape == (4, len(rec["m2"]["nodes"])) and stored["m2_joints"].shape == (4, len(rec["m2"]["joints"]))
            assert stored["m2_edges"].shape[1] == sum(len(node["edges"] or []) for node in rec["m2"]["nodes"])
            assert float(stored["m2_nodes"][:, 0].astype(np.float64).mean()) == pytest.approx(rec["m2"]["nodes"][0]["mean"], abs=1e-6)
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 4 and printed[0].startswith("[1/4] C1_bare_adj_into_verb_offset0: 4 of 4 pairs translated; P-M2 ")
    assert " node, " in printed[0] and " joint, " in printed[0] and " edge patches, P-M1 " in printed[0] and "P-M1" not in printed[2]
    assert printed[1].split("; ")[1].count(" 0 edge patches") == 2 and " 0 edge patches" not in printed[0]  # the other offsets: node and joint patches only


# ---------------------------------------------------------------------------------------------------------------------
# on the paper's model
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.checkpoint
def test_small_run_on_the_paper_model(bridge, tmp_path):
    """C1, bare, both directions, offsets 0 and 50, 16 pairs: every grid is reported and passes the construction checks."""
    records = run(bridge, 42, tmp_path, ["C1"], ["bare"], DIRECTIONS, [0, 50], n_pairs=16, verbose=False)
    assert len(records) == 4 and all(rec["reported"] and rec["n_kept"] == 16 for rec in records.values())
    table, passed = check_rows(list(records.values()))
    assert passed is True and len(table.splitlines()) == 2 + 4
    forward, reverse = records["C1_bare_verb_into_adj_offset0"], records["C1_bare_adj_into_verb_offset0"]
    assert (forward["m2"]["scored"], forward["m2"]["scored_counterfactual"]) == (9, 8) == (reverse["m2"]["scored_counterfactual"], reverse["m2"]["scored"])
    assert forward["m1"]["exploration"]["scored"] == 5 == reverse["m1"]["exploration"]["scored"]
    for rec in (forward, reverse):  # the full exploration: the MLP of the last layer at the scored position carries and was edge-patched
        for ex, read in ((rec["m2"], rec["m2"]["scored"]), (rec["m1"]["exploration"], 5)):
            last = next(node for node in ex["nodes"] if node["name"] == f"MLP3@{read}")
            assert last["mean"] > 0.9 and last["verdict"] == "carries" and last["edges"] and last["depth"] == 0
            assert ex["joints"][-1]["mean"] > 0.95 and all(node["edges"] is None for node in ex["nodes"] if node["mean"] < 0.2)
        assert all((tmp_path / name).is_file() for name in rec["figures"].values() if name) and rec["figures"]["m2"] and rec["figures"]["m1"]
    for direction in DIRECTIONS:  # the other offsets: no edge, no recursion, no figure; a K receiver has its score, not the senders' parts
        rec = records[f"C1_bare_{direction}_offset50"]
        for ex in (rec["m2"], rec["m1"]["exploration"]):
            assert ex["full"] is False and ex["recursion"] == [] and all(node["edges"] is None and node["depth"] == 0 for node in ex["nodes"])
            assert all((node["score"] is not None) == (node["kind"] == "k") and (node["score"] or {"senders": None})["senders"] is None for node in ex["nodes"])
        assert set(rec["figures"].values()) == {None} and (tmp_path / rec["arrays"]).is_file()
    assert (tmp_path / PAGE_FILE).read_text() == page(read_paths(tmp_path / PATHS_FILE, 42).values(), 42)
    assert "All reported grids pass within 0.001." in (tmp_path / PAGE_FILE).read_text()
