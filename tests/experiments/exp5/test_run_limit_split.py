"""Tests of the extra check of Experiment 5 on the limit of M2 in ``verb_into_adj`` (``run_limit_split``): M2 at the
shared verb split into the part of the swapped verb's logit and the part of the shared verb's logit.

The first part scores hand-made logits and needs no model. The last test, marked ``checkpoint``, runs the check of two
contrasts on the paper's model with 8 pairs and compares it with the grid of the same pairs.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.exp5.closuregrid import PatchedRuns, closure_grid, encode, read_positions, score, token_ids
from experiments.exp5.config import SITE_LABELS, VERB_INTO_ADJ
from experiments.exp5.gridreport import GRIDS_FILE, record, write_grids
from experiments.exp5.pairs import sample_pairs
from experiments.exp5.run_limit_split import (
    COLUMNS, DIRECTION, JSON_FILE, PAGE_FILE, SPLIT_SITES, grid_rows, json_text, page_text, patch_at_verb, range_cells, ranges,
    saved_differences, split,
)
from grammar.vocab import VOCAB
from residualpatching.sites import residual_sites

VOCAB_SIZE = len(VOCAB.tokens)
SITES = residual_sites(4)

SHIFTS = {"Layer 0": (3.0, -5.0), "Layer 1": (-2.0, -6.0), "Layer 2": (0.5, 0.25)}
"""Site -> the change of ``logit(swapped verb)`` and of ``logit(shared verb)`` that :func:`made_up_runs` puts there."""


def one_hot(ids: np.ndarray, scale: float = 10.0) -> np.ndarray:
    """Logits of a model that translates perfectly: at every position, ``scale`` on the next token of the sequence."""
    logits = np.zeros((*ids.shape, VOCAB_SIZE), np.float32)
    rows, positions = np.meshgrid(np.arange(ids.shape[0]), np.arange(ids.shape[1] - 1), indexing="ij")
    logits[rows, positions, ids[:, 1:]] = scale
    return logits


def made_up_runs(name: str = "C4", variant: str = "det", n_pairs: int = 20, wrong: tuple[int, ...] = (), per_pair: bool = False):
    """The pairs of a contrast and runs as ``patch_at_verb`` returns them: both unpatched runs translate perfectly (the
    pairs in ``wrong`` have a mistranslated verb sentence), and the patch at the shared verb moves the two logits of
    M2 by :data:`SHIFTS` at each site (with ``per_pair``, pair ``i`` by ``i + 1`` times that) and every other site and
    token by nothing. The embedding and layer 3 get shifts that the check must not read."""
    pairs = sample_pairs(name, variant, n_pairs)
    at, ids, rows = pairs[0].layout, token_ids(pairs), np.arange(n_pairs)
    original = one_hot(encode([pair.original(VERB_INTO_ADJ) for pair in pairs]))
    counterfactual = one_hot(encode([pair.counterfactual(VERB_INTO_ADJ) for pair in pairs]))
    for i in wrong:
        counterfactual[i, -2] = 0.0
    logits = np.broadcast_to(original[:, None, None, [at.m2_adjective]], (n_pairs, len(SITES), 1, 1, VOCAB_SIZE)).copy()
    factor = rows + 1.0 if per_pair else np.ones(n_pairs)
    for label, (d_swapped, d_shared) in {**SHIFTS, "Embedding": (40.0, 40.0), "Layer 3": (-40.0, 40.0)}.items():
        s = SITE_LABELS.index(label)
        logits[rows, s, 0, 0, ids.swapped] += d_swapped * factor
        logits[rows, s, 0, 0, ids.shared] += d_shared * factor
    return pairs, PatchedRuns(SITES, (at.verb,), (at.m2_adjective,), original, counterfactual, logits)


# ---------------------------------------------------------------------------------------------------------------------
# without a model
# ---------------------------------------------------------------------------------------------------------------------

def test_the_check_is_of_verb_into_adj_after_layers_0_to_2():
    assert DIRECTION == VERB_INTO_ADJ and SPLIT_SITES == ("Layer 0", "Layer 1", "Layer 2")
    assert (JSON_FILE, PAGE_FILE) == ("limit_split.json", "limit_split.md") and len(COLUMNS) == 8


def test_split_takes_each_pairs_own_two_tokens_and_the_two_parts_add_up_to_m2():
    rng = np.random.default_rng(0)
    before, after = rng.normal(size=(6, 9)), rng.normal(size=(6, 9))
    swapped, shared = np.array([0, 1, 2, 3, 4, 5]), np.array([3, 4, 5, 6, 7, 8])  # every pair has its own two tokens
    ld_original, ld_counterfactual = rng.normal(size=6) - 10, rng.normal(size=6) + 10
    keep = np.array([True, True, False, True, True, True])
    row = split(before, after, swapped, shared, ld_original, ld_counterfactual, keep)
    kept = np.flatnonzero(keep)
    d_swapped = np.array([after[i, swapped[i]] - before[i, swapped[i]] for i in kept])
    d_shared = np.array([after[i, shared[i]] - before[i, shared[i]] for i in kept])
    denominator = (ld_counterfactual - ld_original)[kept]
    m2 = (d_swapped - d_shared) / denominator  # (LD patched - LD original) / (LD counterfactual - LD original)
    assert row["n_kept"] == 5 and row["pairs_above_half"] == int((m2 > 0.5).sum())
    assert row["m2_mean"] == pytest.approx(m2.mean()) and row["m2_max_pair"] == pytest.approx(m2.max())
    assert row["d_swapped_mean"] == pytest.approx(d_swapped.mean()) and row["d_shared_mean"] == pytest.approx(d_shared.mean())
    assert (row["d_swapped_min"], row["d_swapped_max"]) == pytest.approx((d_swapped.min(), d_swapped.max()))
    assert row["part_swapped"] == pytest.approx((d_swapped / denominator).mean())
    assert row["part_shared"] == pytest.approx((-d_shared / denominator).mean())
    assert row["part_swapped"] + row["part_shared"] == pytest.approx(row["m2_mean"])


def test_split_signs_a_rising_swapped_verb_and_a_falling_shared_verb_both_raise_m2():
    before = np.zeros((1, 2))
    up = split(before, np.array([[4.0, 0.0]]), np.array([0]), np.array([1]), np.array([-8.0]), np.array([8.0]), np.array([True]))
    down = split(before, np.array([[0.0, -4.0]]), np.array([0]), np.array([1]), np.array([-8.0]), np.array([8.0]), np.array([True]))
    assert (up["part_swapped"], up["part_shared"], up["m2_mean"]) == (0.25, 0.0, 0.25)
    assert (down["part_swapped"], down["part_shared"], down["m2_mean"]) == (0.0, 0.25, 0.25)
    with pytest.raises(AssertionError):
        split(before, before, np.array([0]), np.array([1]), np.array([-8.0]), np.array([8.0]), np.array([False]))


def test_grid_rows_read_the_three_sites_at_the_m2_position_of_the_adjective_sentence():
    pairs, runs = made_up_runs()
    rows = grid_rows(pairs, runs)
    assert [row["site"] for row in rows] == list(SPLIT_SITES)
    assert all((row["contrast"], row["variant"], row["n_kept"]) == ("C4", "det", 20) for row in rows)
    for row in rows:  # the unpatched LD is -10 in the adjective sentence and +10 in the verb sentence
        d_swapped, d_shared = SHIFTS[row["site"]]
        assert (row["d_swapped_mean"], row["d_swapped_min"], row["d_swapped_max"], row["d_shared_mean"]) == pytest.approx((d_swapped,) * 3 + (d_shared,))
        assert row["part_swapped"] == pytest.approx(d_swapped / 20) and row["part_shared"] == pytest.approx(-d_shared / 20)
        assert row["m2_mean"] == pytest.approx((d_swapped - d_shared) / 20)


def test_grid_rows_are_over_the_kept_pairs_and_empty_below_the_minimum():
    pairs, runs = made_up_runs(per_pair=True, wrong=(19,))  # pair 19, with the largest shifts, is not kept
    row = grid_rows(pairs, runs)[0]
    assert row["n_kept"] == 19 and row["d_swapped_mean"] == pytest.approx(3.0 * np.arange(1, 20).mean())
    assert row["d_swapped_max"] == pytest.approx(3.0 * 19) and row["d_shared_mean"] == pytest.approx(-5.0 * np.arange(1, 20).mean())
    assert grid_rows(*made_up_runs(wrong=tuple(range(5)))) == [] and len(grid_rows(*made_up_runs(wrong=tuple(range(4))))) == 3
    assert len(grid_rows(*made_up_runs(wrong=tuple(range(5))), min_kept=15)) == 3


def test_grid_rows_refuse_runs_patched_or_read_elsewhere():
    pairs, runs = made_up_runs()
    at = pairs[0].layout
    for positions, reads in (((at.swap,), runs.read_positions), (runs.positions, (at.m2_verb,))):
        with pytest.raises(AssertionError):
            grid_rows(pairs, PatchedRuns(runs.sites, positions, reads, runs.original_logits, runs.counterfactual_logits, runs.logits))


@pytest.mark.parametrize("name, variant", [("C1", "bare"), ("C4", "det"), ("C1-trained", "det")])
def test_the_m2_of_the_split_is_the_m2_of_the_grid_at_the_shared_verb(name, variant):
    """Dense random patched logits: the mean of M2 of a row equals the grid's mean (``closuregrid.score``) in the shared
    verb's column, so the split reads the cell, the position and the two tokens that M2 does."""
    pairs = sample_pairs(name, variant, 20)
    at, reads = pairs[0].layout, read_positions(pairs, VERB_INTO_ADJ)
    rng = np.random.default_rng(1)
    original = one_hot(encode([pair.original(VERB_INTO_ADJ) for pair in pairs]))
    counterfactual = one_hot(encode([pair.counterfactual(VERB_INTO_ADJ) for pair in pairs]))
    counterfactual[3, -2] = 0.0  # one pair is not kept
    logits = rng.normal(size=(20, len(SITES), at.verb, len(reads), VOCAB_SIZE)).astype(np.float32)
    grid = score(pairs, VERB_INTO_ADJ, PatchedRuns(SITES, tuple(range(1, at.verb + 1)), reads, original, counterfactual, logits))
    assert reads[0] == at.m2_adjective == grid.read
    at_verb = PatchedRuns(SITES, (at.verb,), (at.m2_adjective,), original, counterfactual, logits[:, :, [at.verb - 1]][:, :, :, [0]])
    rows = grid_rows(pairs, at_verb)
    assert [row["n_kept"] for row in rows] == [19] * 3
    for row in rows:
        s = SITE_LABELS.index(row["site"])
        assert row["m2_mean"] == pytest.approx(grid.m2_mean[s, at.verb - 1], abs=1e-6)
        assert row["m2_max_pair"] == pytest.approx(grid.m2[grid.keep][:, s, at.verb - 1].max(), abs=1e-6)
        assert row["part_swapped"] + row["part_shared"] == pytest.approx(row["m2_mean"])


def made_up_rows() -> list[dict]:
    """Rows of two seeds, each with the three sites of one grid of :func:`made_up_runs`."""
    pairs, runs = made_up_runs()
    return [{"seed": seed, **row} for seed in (42, 43) for row in grid_rows(pairs, runs)]


def test_ranges_count_the_grids_where_the_swapped_verb_rises_and_where_the_shared_verbs_part_is_larger():
    rows = [{"d_shared_mean": -9.0, "part_shared": 0.3, "d_swapped_mean": 2.0, "part_swapped": 0.1, "m2_mean": 0.4},
            {"d_shared_mean": -1.0, "part_shared": 0.05, "d_swapped_mean": -3.0, "part_swapped": -0.1, "m2_mean": -0.05},
            {"d_shared_mean": 2.0, "part_shared": -0.2, "d_swapped_mean": 0.0, "part_swapped": 0.0, "m2_mean": -0.2}]
    found = ranges(rows)
    assert found == {"n_grids": 3, "d_shared_mean": [-9.0, 2.0], "part_shared": [-0.2, 0.3], "d_swapped_mean": [-3.0, 2.0],
                     "part_swapped": [-0.1, 0.1], "m2_mean": [-0.2, 0.4], "n_swapped_rises": 1, "n_shared_larger": 2}
    assert range_cells(found) == ["3", "-9.0 to +2.0", "-0.20 to +0.30", "-3.0 to +2.0", "-0.10 to +0.10", "1 of 3", "2 of 3", "-0.20 to 0.40"]


def test_json_has_every_row_unrounded_and_the_ranges_per_site():
    rows = made_up_rows()
    text = json_text(rows)
    stored = json.loads(text)
    assert stored["rows"] == rows and len(text.splitlines()) == len(rows) + 2  # one line per row
    assert (stored["experiment"], stored["check"], stored["direction"], stored["offset"], stored["seeds"]) == ("exp5", "limit_split", VERB_INTO_ADJ, 0, [42, 43])
    assert stored["sites"] == list(SPLIT_SITES) == list(stored["summary"])
    assert stored["summary"]["Layer 1"] == ranges([row for row in rows if row["site"] == "Layer 1"])
    assert stored["summary"]["Layer 1"]["d_swapped_mean"] == pytest.approx([-2.0, -2.0]) and stored["summary"]["Layer 1"]["n_grids"] == 2


def test_page_has_one_row_per_site_and_one_per_seed_after_layer_0(tmp_path):
    rows = made_up_rows()
    lines = page_text(rows, tmp_path).splitlines()
    tables = [k for k, line in enumerate(lines) if line.startswith("|---")]
    assert len(tables) == 2 and "grids.json" not in "\n".join(lines)  # no saved grids in the folder: no comparison line
    first = [line.split(" | ") for line in lines[tables[0] + 1:tables[0] + 4]]
    assert [cells[0] for cells in first] == ["| " + site for site in SPLIT_SITES]
    assert first[0][1:4] == ["2", "-5.0 to -5.0", "+0.25 to +0.25"] and first[1][4:6] == ["-2.0 to -2.0", "-0.10 to -0.10"]
    assert first[0][6:8] == ["2 of 2", "2 of 2"] and first[1][6:8] == ["0 of 2", "2 of 2"]
    assert lines[tables[0] - 1].split(" | ")[1:] == [*COLUMNS[:-1], COLUMNS[-1] + " |"]
    second = [line.split(" | ") for line in lines[tables[1] + 1:]]
    assert [cells[0] for cells in second] == ["| 42", "| 43"] and all(cells[1] == "1" and cells[2] == "-5.0 to -5.0" for cells in second)


def test_saved_differences_compare_with_the_cell_of_the_saved_grid(tmp_path):
    grid = closure_like_grid()
    write_grids(tmp_path / "seed42" / GRIDS_FILE, 42, [record(grid, 42)])
    at = grid.pairs[0].layout
    rows = [{"seed": 42, "contrast": "C4", "variant": "det", "site": site, "m2_mean": float(grid.m2_mean[SITE_LABELS.index(site), at.verb - 1]) + shift}
            for site, shift in zip(SPLIT_SITES, (0.0, 0.25, -0.125))]
    rows.append({"seed": 43, "contrast": "C4", "variant": "det", "site": "Layer 0", "m2_mean": 9.0})  # no grids.json of seed 43
    rows.append({"seed": 42, "contrast": "C5", "variant": "det", "site": "Layer 0", "m2_mean": 9.0})  # no such grid in the file
    n, largest = saved_differences(rows, tmp_path)
    assert n == 3 and largest == pytest.approx(0.25, abs=1e-5)
    assert "by at most 2.5e-01, over 3 of the 5 rows" in page_text(rows_with_ranges(rows), tmp_path)


def closure_like_grid():
    """A reported grid of C4 det, ``verb_into_adj``, with a different mean of M2 in every cell."""
    pairs = sample_pairs("C4", "det", 20)
    at, reads = pairs[0].layout, read_positions(pairs, VERB_INTO_ADJ)
    original = one_hot(encode([pair.original(VERB_INTO_ADJ) for pair in pairs]))
    counterfactual = one_hot(encode([pair.counterfactual(VERB_INTO_ADJ) for pair in pairs]))
    logits = np.random.default_rng(2).normal(size=(20, len(SITES), at.verb, len(reads), VOCAB_SIZE)).astype(np.float32)
    return score(pairs, VERB_INTO_ADJ, PatchedRuns(SITES, tuple(range(1, at.verb + 1)), reads, original, counterfactual, logits))


def rows_with_ranges(rows: list[dict]) -> list[dict]:
    """The rows with the keys the page's tables need, all 0."""
    return [{"d_shared_mean": 0.0, "part_shared": 0.0, "d_swapped_mean": 0.0, "part_swapped": 0.0, **row} for row in rows]


# ---------------------------------------------------------------------------------------------------------------------
# on the paper's model
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.checkpoint
@pytest.mark.parametrize("name, variant", [("C1", "bare"), ("C4", "det")])
def test_the_check_on_the_model_gives_the_m2_of_the_grid(bridge, name, variant):
    pairs = sample_pairs(name, variant, 8)
    runs = patch_at_verb(bridge, pairs)
    at = pairs[0].layout
    assert runs.positions == (at.verb,) and runs.read_positions == (at.m2_adjective,) and runs.logits.shape[:4] == (8, 5, 1, 1)
    rows = grid_rows(pairs, runs, min_kept=1)
    grid = closure_grid(bridge, name, variant, VERB_INTO_ADJ, n_pairs=8, min_kept=1)
    assert [row["n_kept"] for row in rows] == [int(grid.keep.sum())] * 3
    for row in rows:
        assert row["m2_mean"] == pytest.approx(grid.m2_mean[SITE_LABELS.index(row["site"]), at.verb - 1], abs=1e-5)
        assert row["part_swapped"] + row["part_shared"] == pytest.approx(row["m2_mean"])
