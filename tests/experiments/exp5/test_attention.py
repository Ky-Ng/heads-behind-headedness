"""Tests of the attention tables of Experiment 5 (``attention``).

The first part scores hand-made logits and weights and needs no model. The second part runs ``run_captured`` and
``attention_runs`` on a random two-layer model that needs no checkpoint, against a plain Hugging Face model with
forward hooks written here. The third part, marked ``checkpoint``, runs grids on the paper's model and compares them
with the residual grid (computed here, and the one saved under ``results/seed42``) and with Experiment 4's function.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from experiments.exp4.attention import patterns_and_correct
from experiments.exp5 import attention, closuregrid
from experiments.exp5.attention import (
    ARGMAX_M2, ARGMAX_VERB, COUNTERFACTUAL, ORIGINAL, PATCHES, RUNS, UNPATCHED_RUNS, AttentionGrid, AttentionRuns, Patch, attention_grid,
    attention_runs, blank_grid, checks_table, compact_rows, draw, gloss, grid_section, groups, kept_stats, page, pattern_names, record,
    role_rates, run_captured, save_arrays, saved_grid_difference, score, score_m2, sentence_keys, write_records,
)
from experiments.exp5.closuregrid import PatchedRuns, closure_grid, encode, patch_runs, read_positions, unpatched
from experiments.exp5.config import ADJ_INTO_VERB, CONTRAST_NAMES, DIRECTIONS, RESULTS, ROLES, SITE_LABELS, VARIANTS, VERB_INTO_ADJ
from experiments.exp5.gridreport import grid_name, read_grids
from experiments.exp5.gridreport import save_arrays as save_grid_arrays
from experiments.exp5.pairs import sample_pairs
from grammar.vocab import VOCAB
from residualpatching.model import hf_logits, position_ids
from residualpatching.patch import run_patched
from residualpatching.sites import residual_sites

VOCAB_SIZE = len(VOCAB.tokens)

N_SMALL = 8
"""Pairs per grid in the model tests."""

SMALL_GRIDS = (("C1", "bare", VERB_INTO_ADJ, 0), ("C1", "bare", ADJ_INTO_VERB, 0), ("C3", "det", ADJ_INTO_VERB, 0), ("C4", "det", VERB_INTO_ADJ, 50),
               ("C1-trained", "det", ADJ_INTO_VERB, 99))
"""(contrast, variant, direction, offset) of the grids of the model tests: equal and unequal sentence lengths, both
directions, every offset."""

SAVED_GRIDS = (("C1", "bare", VERB_INTO_ADJ), ("C1", "bare", ADJ_INTO_VERB), ("C3", "det", VERB_INTO_ADJ), ("C3", "det", ADJ_INTO_VERB))
"""The grids compared with the residual grids saved under ``results/seed42`` (offset 0, 64 pairs)."""


def one_hot(ids: np.ndarray, scale: float = 10.0) -> np.ndarray:
    """Logits of a model that translates perfectly: at every position, ``scale`` on the next token of the sequence."""
    logits = np.zeros((*ids.shape, VOCAB_SIZE), np.float32)
    rows, positions = np.meshgrid(np.arange(ids.shape[0]), np.arange(ids.shape[1] - 1), indexing="ij")
    logits[rows, positions, ids[:, 1:]] = scale
    return logits


def synthetic(name: str, variant: str, direction: str, t: float = 0.0, n_pairs: int = 20, wrong: tuple[int, ...] = (), **kwargs) -> AttentionGrid:
    """A grid whose two unpatched runs translate perfectly, whose every intervened run has at the M2 reading position
    the logits ``(1 - t) * original + t * counterfactual`` (the counterfactual at its own M2 reading position), and
    whose weights are random draws that sum to 1 over the keys. The pairs in ``wrong`` have a mistranslated counterfactual."""
    pairs = sample_pairs(name, variant, n_pairs)
    at, (first, second) = pairs[0].layout, sentence_keys(direction)
    original = one_hot(encode([pair.original(direction) for pair in pairs]))
    counterfactual = one_hot(encode([pair.counterfactual(direction) for pair in pairs]))
    mixed = (1 - t) * original[:, at.m2(first)] + t * counterfactual[:, at.m2(second)]
    for i in wrong:
        counterfactual[i, -2] = 0.0
    rng = np.random.default_rng(3)

    def weights(query: int) -> np.ndarray:
        return rng.dirichlet(np.ones(query + 1), size=(n_pairs, 4, 2))

    at_read = {ORIGINAL: weights(at.m2(first)), COUNTERFACTUAL: weights(at.m2(second)), **{patch.key: weights(at.m2(first)) for patch in PATCHES}}
    runs = AttentionRuns(PATCHES, original, counterfactual, np.broadcast_to(mixed[:, None], (n_pairs, len(PATCHES), VOCAB_SIZE)).copy(), at_read,
                         {run: weights(at.verb) for run in UNPATCHED_RUNS})
    return score(pairs, direction, runs, **kwargs)


# ---------------------------------------------------------------------------------------------------------------------
# without a model
# ---------------------------------------------------------------------------------------------------------------------

def test_the_eight_runs_are_the_two_unpatched_and_the_six_patches_in_the_order_of_the_task():
    assert RUNS == ("original", "counterfactual", "verb_layer0", "verb_layer1", "verb_layer2", "swap_layer0", "swap_layer1", "swap_layer2")
    assert [(patch.word, patch.site) for patch in PATCHES] == [(word, f"Layer {layer}") for word in ("shared verb", "swapped word") for layer in (0, 1, 2)]
    assert all(patch.site in SITE_LABELS for patch in PATCHES) and ARGMAX_M2[-1] == ARGMAX_VERB[-1] == "elsewhere"
    assert gloss(ADJ_INTO_VERB) == "adjective sentence copied into verb sentence" and gloss(VERB_INTO_ADJ) == "verb sentence copied into adjective sentence"


@pytest.mark.parametrize("name", CONTRAST_NAMES)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_groups_partition_the_positions_up_to_the_query_in_both_sentences(name, variant, direction):
    grid = blank_grid(name, variant, direction, n_pairs=2)
    at, (first, second) = grid.pairs[0].layout, sentence_keys(direction)
    assert (grid.read, grid.read_counterfactual) == (at.m2(first), at.m2(second)) and grid.query(COUNTERFACTUAL) == at.m2(second)
    for run in grid.runs:
        found, tokens, query = grid.groups(run), grid.tokens(run)[0], grid.query(run)
        assert query == (grid.read_counterfactual if run == COUNTERFACTUAL else grid.read) and grid.at_read[run].shape[-1] == query + 1
        assert sorted(position for _, positions in found for position in positions) == list(range(query + 1))  # each position once
        by_name = dict(found)
        assert by_name["<bos>"] == (0,) and tokens[0] == "<bos>" and tokens[by_name["<sep>"][0]] == "<sep>"
        assert by_name["swapped word"] == (at.swap,) and by_name["shared verb"] == (at.verb,) and by_name["query"] == (query,)
        assert tokens[at.verb] == at.shared_verb and tokens[query] == at.noun  # the query holds the relative clause's noun
        assert tokens[at.swap] == ((at.adjective if second == "adjective" else at.swapped_verb) if run == COUNTERFACTUAL else
                                   (at.adjective if first == "adjective" else at.swapped_verb))
        between = [positions for group, positions in found if group.startswith("between")]
        assert between == [(position,) for position in range(at.swap + 1, at.verb)] and between  # each on its own
        n_words = by_name["<sep>"][0] - 1
        assert by_name["head-initial after the shared verb"] == tuple(range(at.verb + 1, n_words + 1))
        assert by_name["head-final before the query"] == tuple(range(n_words + 2, query))
        assert np.allclose(grid.group_weights(run).sum(-1), 1.0)


def test_groups_refuse_a_query_that_is_not_head_final():
    with pytest.raises(AssertionError):
        groups(3, 5, 6, 7)  # <sep>


def test_kept_stats_are_those_of_the_residual_grid():
    rng = np.random.default_rng(0)
    values, keep = rng.normal(size=(9, 3, 2)), rng.random(9) < 0.6
    for reported in (True, False):
        ours, theirs = kept_stats(values, keep, reported), closuregrid._mean_std(values, keep, reported)
        assert np.array_equal(ours[0], theirs[0], equal_nan=True) and np.array_equal(ours[1], theirs[1], equal_nan=True)
    assert np.allclose(kept_stats(values, keep)[1], values[keep].std(0, ddof=0))


@pytest.mark.parametrize("name,variant", [("C1", "bare"), ("C4", "det"), ("C3-trained", "det")])
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_score_m2_is_the_arithmetic_of_the_residual_grid(name, variant, direction):
    """Random logits scored as a residual grid by ``closuregrid.score`` and, cell by cell, by ``score_m2``."""
    pairs = sample_pairs(name, variant, 6)
    at, reads, rng = pairs[0].layout, read_positions(pairs, direction), np.random.default_rng(1)
    lengths = [2 * len(sentence.head_initial) + 2 for sentence in (pairs[0].original(direction), pairs[0].counterfactual(direction))]
    original, counterfactual = (rng.normal(size=(6, length, VOCAB_SIZE)).astype(np.float32) for length in lengths)
    logits = rng.normal(size=(6, 5, at.verb, len(reads), VOCAB_SIZE)).astype(np.float32)
    for i, pair in enumerate(pairs):  # some cells predict each of the two words, so that all three roles occur
        logits[i, 0, 0, 0, VOCAB.id(pair.layout.shared_verb)] = 50.0
        logits[i, 1, 0, 0, VOCAB.id(pair.layout.swapped_verb)] = 50.0
    grid = closuregrid.score(pairs, direction, PatchedRuns(residual_sites(4), tuple(range(1, at.verb + 1)), reads, original, counterfactual, logits))
    scores = score_m2(pairs, direction, logits[:, :, :, 0], grid.ld_original, grid.ld_counterfactual)
    assert np.array_equal(scores.ld, grid.ld) and np.array_equal(scores.m2, grid.m2)
    assert np.array_equal(scores.top, grid.top_after) and np.array_equal(scores.role, grid.role_after) and set(scores.role.ravel()) == {0, 1, 2}
    keep = np.arange(6) < 4
    assert np.allclose(role_rates(scores.role, keep), np.stack([(grid.role_after[keep] == role).mean(0) for role in range(len(ROLES))]))


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("t", [0.0, 0.25, 1.0])
def test_m2_of_an_intervened_run_is_0_at_the_original_and_1_at_the_counterfactual_read_at_its_own_position(direction, t):
    grid = synthetic("C4", "det", direction, t)
    assert grid.reported and grid.n_kept == 20 and np.allclose(grid.m2, t) and grid.m2.shape == (20, 6)
    forward = direction == VERB_INTO_ADJ
    assert (grid.ld_original < 0).all() == forward and (grid.ld_counterfactual > 0).all() == forward
    assert set(grid.role.ravel()) == ({0} if t < 0.5 else {1})


def test_the_record_has_the_statistics_over_the_kept_pairs_only_with_the_runs_own_positions():
    grid = synthetic("C4", "det", ADJ_INTO_VERB, t=0.25, wrong=(0, 5))
    rec = record(grid, 43, saved_difference=1e-7)
    assert grid.n_kept == 18 and rec["kept_text"] == "18 of 20 pairs translated" and rec["reported"] and not rec["pair0"]["kept"]
    assert rec["heads"] == ["L0H0", "L0H1", "L1H0", "L1H1", "L2H0", "L2H1", "L3H0", "L3H1"] and [run["key"] for run in rec["runs"]] == list(RUNS)
    assert (rec["layout"]["read"], rec["layout"]["read_counterfactual"]) == (grid.read, grid.read_counterfactual) == (14, 16)
    for run in rec["runs"]:
        block, weights = rec["at_m2"][run["key"]], grid.at_read[run["key"]]
        query = 16 if run["key"] == COUNTERFACTUAL else 14
        assert block["query"] == run["query"] == query and len(block["tokens"]) == query + 1 and block["tokens"] == list(grid.tokens(run["key"])[0][:query + 1])
        assert run["sentence"] == (COUNTERFACTUAL if run["key"] == COUNTERFACTUAL else ORIGINAL)
        kept = weights[grid.keep].reshape(18, 8, query + 1)
        assert np.allclose(block["mean"], kept.mean(0), atol=1e-12) and np.allclose(block["std"], kept.std(0), atol=1e-12)
        assert not np.allclose(block["mean"], weights.reshape(20, 8, query + 1).mean(0), atol=1e-6)  # all pairs would be another number
        # the groups: their positions partition 0 .. query, and their means add up to 1 for every head
        assert sorted(p for positions in block["groups"]["positions"] for p in positions) == list(range(query + 1))
        assert np.allclose(np.sum(block["groups"]["mean"], 1), 1.0, atol=1e-9) and np.shape(block["groups"]["mean"]) == (8, len(block["groups"]["names"]))
        swap = block["groups"]["names"].index("swapped word")
        assert np.allclose(np.array(block["groups"]["mean"])[:, swap], np.array(block["mean"])[:, grid.swap])
        # the argmax shares
        largest = kept.argmax(-1)
        shares = np.array(block["argmax"]["share"])
        assert block["argmax"]["names"] == list(ARGMAX_M2) and np.allclose(shares.sum(1), 1.0)
        assert np.allclose(shares[:, 0], (largest == grid.swap).mean(0)) and np.allclose(shares[:, 1], (largest == grid.verb).mean(0))
        for h, most in enumerate(block["argmax"]["most_often"]):
            counts = np.bincount(largest[:, h], minlength=query + 1)
            assert counts[most["position"]] == counts.max() and most["share"] == counts.max() / 18 and most["token"] == block["tokens"][most["position"]]
    for run in UNPATCHED_RUNS:  # part (b): the query is the shared verb, the same index in both runs
        block = rec["at_shared_verb"][run]
        kept = grid.at_verb[run][grid.keep].reshape(18, 8, grid.verb + 1)
        assert block["query"] == grid.verb == 9 and "groups" not in block and block["argmax"]["names"] == list(ARGMAX_VERB)
        assert np.allclose(block["mean"], kept.mean(0), atol=1e-12) and np.allclose(block["std"], kept.std(0), atol=1e-12)
        assert np.allclose(np.array(block["argmax"]["share"])[:, 1], (kept.argmax(-1) == grid.verb).mean(0))
    assert set(rec["at_shared_verb"]) == set(UNPATCHED_RUNS)
    # M2 of the six intervened runs, and the checks
    assert set(rec["m2"]["runs"]) == {patch.key for patch in PATCHES}
    for scored in rec["m2"]["runs"].values():
        assert scored["mean"] == pytest.approx(0.25) and scored["std"] == pytest.approx(0.0, abs=1e-9) and scored["verdict"] == "partial"
        assert scored["role_rates"] == [1.0, 0.0, 0.0]
    assert rec["m2"]["ld_original"]["mean"] == pytest.approx(10.0) and rec["m2"]["ld_counterfactual"]["mean"] == pytest.approx(-10.0)
    assert rec["checks"]["weights_sum"] < 1e-9 and rec["checks"]["groups_sum"] < 1e-9 and rec["checks"]["m2_vs_saved_grid"] == 1e-7
    assert [run["patch"] for run in rec["runs"]][2:4] == [{"word": "shared verb", "position": 9, "site": "Layer 0"},
                                                         {"word": "shared verb", "position": 9, "site": "Layer 1"}]
    json.dumps(rec, allow_nan=False)


def test_argmax_shares_tell_the_swapped_word_the_shared_verb_and_elsewhere_apart():
    grid = synthetic("C1", "bare", ADJ_INTO_VERB)
    weights = np.zeros_like(grid.at_read[ORIGINAL])
    weights[:10, :, :, grid.swap], weights[10:15, :, :, grid.verb], weights[15:, :, :, 0] = 1.0, 1.0, 1.0
    rec = record(AttentionGrid(**{**grid.__dict__, "at_read": {**grid.at_read, ORIGINAL: weights}}), 42)
    assert rec["at_m2"]["original"]["argmax"]["share"] == [[0.5, 0.25, 0.25]] * 8
    assert rec["at_m2"]["original"]["argmax"]["most_often"][0] == {"position": 3, "token": "kicks", "share": 0.5}
    assert rec["at_m2"]["original"]["groups"]["mean"][0] == [0.25, 0.0, 0.5, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0]


def test_the_table_of_part_a_has_the_weight_on_the_swapped_word_before_the_weight_on_the_shared_verb():
    grid = synthetic("C1", "bare", ADJ_INTO_VERB)
    weights = np.zeros_like(grid.at_read[ORIGINAL])
    weights[..., grid.swap], weights[..., grid.verb], weights[..., 0] = 0.7, 0.1, 0.2  # unequal, and the largest on the swapped word
    other = np.zeros_like(grid.at_read["verb_layer1"])
    other[..., grid.swap], other[..., grid.verb], other[..., 1] = 0.25, 0.75, 0.0  # the largest on the shared verb
    rec = record(AttentionGrid(**{**grid.__dict__, "at_read": {**grid.at_read, ORIGINAL: weights, "verb_layer1": other}}), 42)
    table = attention.m2_table(rec).splitlines()
    head, row = [cell.strip() for cell in table[0].split("|")[1:-1]], [cell.strip() for cell in table[2].split("|")[1:-1]]
    assert row[0] == "L0H0" and row[head.index("original")] == "0.70 ± 0.00 / 0.10 ± 0.00<br>1.00 / 0.00 / 0.00"
    assert row[head.index("shared verb patched after Layer 1")] == "0.25 ± 0.00 / 0.75 ± 0.00<br>0.00 / 1.00 / 0.00"
    assert "the attention weight on the swapped word / on the shared verb" in grid_section(rec)  # the order the page states


def test_a_grid_with_fewer_than_16_kept_pairs_has_its_kept_count_and_no_numbers():
    grid = synthetic("C1", "bare", VERB_INTO_ADJ, n_pairs=20, wrong=tuple(range(5)))
    rec = record(grid, 42)
    assert grid.n_kept == 15 and not rec["reported"] and rec["kept_text"] == "15 of 20 pairs translated" and rec["n_kept"] == 15

    def numbers(value) -> list:
        if isinstance(value, dict):
            return [n for item in value.values() for n in numbers(item)]
        if isinstance(value, list):
            return [n for item in value for n in numbers(item)]
        return [value] if isinstance(value, float) else []

    for key in ("m2", "at_m2", "at_shared_verb", "checks"):
        assert numbers(rec[key]) == [], key
    assert all(scored["verdict"] == "not reported" for scored in rec["m2"]["runs"].values())
    assert grid_section(rec).splitlines()[-1] == "15 of 20 pairs translated: fewer than 16, not reported."
    assert "| C1_bare_verb_into_adj_offset0 | not reported | not reported | not reported |" in checks_table([rec])
    json.dumps(rec, allow_nan=False)
    assert synthetic("C1", "bare", VERB_INTO_ADJ, n_pairs=20, wrong=tuple(range(5)), min_kept=15).reported


def test_the_page_is_written_from_the_json_alone_and_names_metric_and_position(tmp_path):
    records = [record(synthetic("C1", "bare", direction, t=0.6), 42, saved_difference=2e-8) for direction in DIRECTIONS]
    records.append(record(synthetic("C1", "bare", ADJ_INTO_VERB, t=0.1, offset=50), 42))
    path = write_records(tmp_path / "attention.json", 42, records)
    stored = json.loads(path.read_text())
    assert stored["kind"] == "attention" and stored["seed"] == 42 and len(path.read_text().splitlines()) == 5  # one line per grid
    read = read_grids(path, 42)
    assert list(read) == ["C1_bare_verb_into_adj_offset0", "C1_bare_adj_into_verb_offset0", "C1_bare_adj_into_verb_offset50"]
    assert read == {rec["name"]: rec for rec in records}  # numbers are written as they are: nothing is rounded
    text = page(read.values(), 42)
    assert text == page(records, 42)
    assert text.count("\n### ") == 2 and "offset50" not in text.split("## Checks")[0]  # the sections are offset 0; the checks are every grid
    assert "### C1, bare, adj_into_verb (adjective sentence copied into verb sentence)" in text
    assert "The M2 reading position is 8 in the original and 9 in the counterfactual; both hold the noun `dog`." in text
    assert "| shared verb patched after Layer 1 | 5 | 0.60 ± 0.00 | carries | 0.00 / 1.00 / 0.00 |" in text
    assert "| 3 `kicks` / `zany` (swapped word) |" in text and "| 5 `touches` (shared verb, the query) |" in text
    assert "![attention, C1, bare, adj_into_verb (adjective sentence copied into verb sentence)](attention_C1_bare_adj_into_verb_offset0.png)" in text
    assert "| C1_bare_adj_into_verb_offset50 |" in text and "no saved grid of the same pairs" in text and "2.0e-08" in text
    for banned in ("readout", "sentence A", "sentence B", "verb_to_adj", "adj_to_verb"):
        assert banned not in text
    assert records[0]["figure"] == "attention_C1_bare_verb_into_adj_offset0.png" and records[2]["figure"] is None  # a figure at offset 0 only


def test_arrays_and_figure(tmp_path):
    grid = synthetic("C3", "det", ADJ_INTO_VERB, t=0.3, wrong=(1,))
    with np.load(save_arrays(grid, tmp_path / "deep" / "x.npz")) as stored:
        assert stored["runs"].tolist() == list(RUNS) and stored["patches"].tolist() == [patch.key for patch in PATCHES]
        assert stored["heads"].tolist() == list(grid.heads) and stored["roles"].tolist() == list(ROLES)
        for run in RUNS:
            assert np.allclose(stored[f"at_m2_{run}"], grid.at_read[run], atol=1e-6) and stored[f"at_m2_{run}"].dtype == np.float32
        assert stored["at_verb_original"].shape == (20, 4, 2, grid.verb + 1) and stored["at_verb_counterfactual"].shape == (20, 4, 2, grid.verb + 1)
        assert np.array_equal(stored["keep"], grid.keep) and not stored["keep"][1] and stored["m2"].shape == (20, 6)
        assert stored["top"].dtype == np.int16 and stored["role"].dtype == np.int8 and int(stored["read"]) == grid.read
        assert stored["tokens_original"].shape == (20, 2 * grid.n_original + 2) and stored["tokens_counterfactual"].shape == (20, 2 * grid.n_counterfactual + 2)
        assert str(stored["vocab"][stored["top"][0, 0]]) == grid.pairs[0].layout.swapped_verb  # the verb sentence's word, t < 0.5
    rec = record(grid, 42)
    assert [row[0] for row in compact_rows(rec)] == [f"L{layer}H{head} on the {word}" for layer in (2, 3) for head in (0, 1)
                                                    for word in ("swapped word", "shared verb")]
    for name, which in (("reported.png", rec), ("blank.png", record(blank_grid("C5", "det", VERB_INTO_ADJ), 42))):
        path = draw(which, tmp_path / "figures" / name)
        assert path.is_file() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size > 20_000


def test_saved_grid_difference_compares_the_six_cells_with_the_residual_grid_of_the_same_pairs(tmp_path):
    """A residual grid whose every cell has M2 = t, saved as ``run_closure_grids.py`` saves it."""
    pairs = sample_pairs("C4", "det", 20)
    at, reads = pairs[0].layout, read_positions(pairs, ADJ_INTO_VERB)
    original = one_hot(encode([pair.original(ADJ_INTO_VERB) for pair in pairs]))
    counterfactual = one_hot(encode([pair.counterfactual(ADJ_INTO_VERB) for pair in pairs]))
    reads_counterfactual = read_positions(pairs, VERB_INTO_ADJ)
    mixed = 0.75 * original[:, list(reads)] + 0.25 * counterfactual[:, list(reads_counterfactual)]
    logits = np.broadcast_to(mixed[:, None, None], (20, 5, at.verb, len(reads), VOCAB_SIZE)).copy()
    saved = closuregrid.score(pairs, ADJ_INTO_VERB, PatchedRuns(residual_sites(4), tuple(range(1, at.verb + 1)), reads, original, counterfactual, logits))
    path = save_grid_arrays(saved, tmp_path / "grid.npz")
    assert saved_grid_difference(synthetic("C4", "det", ADJ_INTO_VERB, t=0.25), path) == pytest.approx(0.0, abs=1e-6)
    assert saved_grid_difference(synthetic("C4", "det", ADJ_INTO_VERB, t=0.35), path) == pytest.approx(0.1, abs=1e-6)
    assert saved_grid_difference(synthetic("C4", "det", ADJ_INTO_VERB, t=0.25, wrong=(2,)), path) is None  # another kept mask
    assert saved_grid_difference(synthetic("C4", "det", ADJ_INTO_VERB, t=0.25, n_pairs=18), path) is None  # other pairs
    assert saved_grid_difference(synthetic("C4", "det", ADJ_INTO_VERB, t=0.25), tmp_path / "none.npz") is None


def test_score_rejects_weights_of_another_query():
    grid = synthetic("C1", "bare", ADJ_INTO_VERB)
    pairs = sample_pairs("C1", "bare", 20)
    lengths = (2 * grid.n_original + 2, 2 * grid.n_counterfactual + 2)
    blank = [np.zeros((20, length, VOCAB_SIZE), np.float32) for length in lengths]
    swapped = {**grid.at_read, ORIGINAL: grid.at_read[COUNTERFACTUAL]}  # ten keys where the original's query has nine
    with pytest.raises(AssertionError):
        score(pairs, ADJ_INTO_VERB, AttentionRuns(PATCHES, *blank, np.zeros((20, 6, VOCAB_SIZE), np.float32), swapped, grid.at_verb))


# ---------------------------------------------------------------------------------------------------------------------
# on a random model: no checkpoint
# ---------------------------------------------------------------------------------------------------------------------

TINY_PATCHES = (Patch("verb_layer0", "shared verb", "Layer 0"), Patch("swap_layer1", "swapped word", "Layer 1"), Patch("swap_layer0", "swapped word", "Layer 0"))
"""Intervened runs that exist in the two-layer model."""


def plain_run(model, ids: np.ndarray, offset: int, patch: tuple[int, int, torch.Tensor] | None = None, keep: tuple[int, int] | None = None):
    """Reference: the plain model's logits and attention weights (``[batch, layer, head, query, key]``), optionally
    with the output of block ``patch[0]`` at position ``patch[1]`` replaced by ``patch[2]``; with ``keep`` the output
    of that block at that position is returned as well. The weights are computed here from the queries and keys each
    block's ``c_attn`` gives: ``softmax(q k^T / sqrt(d_head))`` over the keys up to the query. Nothing of the bridge is used."""
    kept, projected = {}, {}

    def stream(output):
        return output[0] if isinstance(output, tuple) else output

    def hook(module, args, output):
        hidden = stream(output).clone()
        if keep is not None:
            kept["stream"] = hidden[:, keep[1]].clone()
        if patch is not None:
            hidden[:, patch[1]] = patch[2]
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    def project(layer: int):
        def hook_projection(module, args, output):
            projected[layer] = output.clone()
        return hook_projection

    layer = patch[0] if patch is not None else keep[0] if keep is not None else None
    handles = [block.attn.c_attn.register_forward_hook(project(k)) for k, block in enumerate(model.transformer.h)]
    if layer is not None:
        handles.append(model.transformer.h[layer].register_forward_hook(hook))
    try:
        with torch.no_grad():
            tokens = torch.tensor(ids)
            logits = model(input_ids=tokens, **position_ids(tokens, offset)).logits
    finally:
        for handle in handles:
            handle.remove()
    n_heads, weights = model.config.n_head, []
    for k in range(len(model.transformer.h)):
        batch, seq, width = projected[k].shape
        query, key, _ = projected[k].split(width // 3, dim=2)
        query, key = (part.view(batch, seq, n_heads, -1).transpose(1, 2) for part in (query, key))  # [batch, head, seq, d_head]
        scores = query @ key.transpose(-1, -2) / (query.shape[-1] ** 0.5)
        scores = scores.masked_fill(torch.triu(torch.ones(seq, seq, dtype=torch.bool), 1), float("-inf"))
        weights.append(torch.softmax(scores, -1))
    return logits.numpy(), torch.stack(weights, 1).numpy(), kept.get("stream")


@pytest.mark.parametrize("offset", [0, 50])
def test_tiny_run_captured_gives_the_plain_models_logits_and_attention_weights(tiny_bridge, tiny_hf, offset):
    pairs = sample_pairs("C4", "det", 3)
    ids = encode([pair.verb for pair in pairs])
    names = pattern_names(2)
    logits, kept = run_captured(tiny_bridge, torch.tensor(ids), names, offset)
    expected_logits, expected_weights, _ = plain_run(tiny_hf, ids, offset)
    assert np.allclose(logits.numpy(), expected_logits, atol=1e-4) and np.allclose(logits.numpy(), hf_logits(tiny_hf, torch.tensor(ids), offset).numpy(), atol=1e-4)
    ours = torch.stack([kept[name] for name in names], 1).numpy()
    assert ours.shape == expected_weights.shape == (3, 2, 2, ids.shape[1], ids.shape[1]) and np.allclose(ours, expected_weights, atol=1e-5)
    assert np.allclose(ours.sum(-1), 1.0, atol=1e-5) and np.abs(np.triu(ours, 1)).max() == 0.0  # causal: no weight on a later position
    other, _ = run_captured(tiny_bridge, torch.tensor(ids), names, 50 - offset)
    assert np.abs(other.numpy() - logits.numpy()).max() > 1e-2  # the offset reaches the model


@pytest.mark.parametrize("offset", [0, 50])
def test_tiny_patched_run_has_the_logits_of_run_patched_and_the_attention_of_the_patched_run(tiny_bridge, tiny_hf, offset):
    """The patch after layer 0 at the swapped word of sentences of unequal length: the logits are ``run_patched``'s, the
    weights of layer 0 are the original's, and the weights of layer 1 are those of a plain model with a hook written here."""
    pairs = sample_pairs("C4", "det", 3)
    original, counterfactual = encode([pair.verb for pair in pairs]), encode([pair.adjective for pair in pairs])
    assert original.shape[1] != counterfactual.shape[1]
    names, site, position = pattern_names(2), residual_sites(2)[1], pairs[0].layout.swap
    _, kept_counterfactual = run_captured(tiny_bridge, torch.tensor(counterfactual), (*names, site), offset)
    _, _, source = plain_run(tiny_hf, counterfactual, offset, keep=(0, position))
    assert np.allclose(kept_counterfactual[site][:, position].numpy(), source.numpy(), atol=1e-5)  # the kept stream is the block's output
    where = torch.full((3,), position)
    logits, kept = run_captured(tiny_bridge, torch.tensor(original), names, offset, (site, where, kept_counterfactual[site][:, position]))
    assert torch.allclose(logits, run_patched(tiny_bridge, torch.tensor(original), site, where, kept_counterfactual[site][:, position], offset), atol=1e-6)
    expected_logits, expected_weights, _ = plain_run(tiny_hf, original, offset, patch=(0, position, source))
    _, unpatched_weights, _ = plain_run(tiny_hf, original, offset)
    ours = torch.stack([kept[name] for name in names], 1).numpy()
    assert np.allclose(logits.numpy(), expected_logits, atol=1e-4) and np.allclose(ours, expected_weights, atol=1e-5)
    assert np.allclose(ours[:, 0], unpatched_weights[:, 0], atol=1e-6)  # layer 0 reads nothing the patch changed
    assert np.abs(ours[:, 1, :, position:] - unpatched_weights[:, 1, :, position:]).max() > 1e-5  # layer 1 does, from the patched position on
    assert np.allclose(ours[:, 1, :, :position], unpatched_weights[:, 1, :, :position], atol=1e-6)  # earlier queries cannot see it
    with pytest.raises(AssertionError):
        run_captured(tiny_bridge, torch.tensor(original), (site,), offset, (site, where, kept_counterfactual[site][:, position]))


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_tiny_attention_runs_take_each_query_in_its_own_run_and_each_patch_as_the_residual_grid_does(tiny_bridge, tiny_hf, direction):
    pairs = sample_pairs("C4", "det", 3)
    at, (first, second) = pairs[0].layout, sentence_keys(direction)
    original, counterfactual = encode([pair.original(direction) for pair in pairs]), encode([pair.counterfactual(direction) for pair in pairs])
    runs = attention_runs(tiny_bridge, pairs, direction, 50, TINY_PATCHES)
    assert set(runs.at_read) == {ORIGINAL, COUNTERFACTUAL, *(patch.key for patch in TINY_PATCHES)} and set(runs.at_verb) == set(UNPATCHED_RUNS)
    logits_original, weights_original, _ = plain_run(tiny_hf, original, 50)
    logits_counterfactual, weights_counterfactual, _ = plain_run(tiny_hf, counterfactual, 50)
    assert np.allclose(runs.original_logits, logits_original, atol=1e-4) and np.allclose(runs.counterfactual_logits, logits_counterfactual, atol=1e-4)
    read, read_counterfactual = at.m2(first), at.m2(second)
    assert read != read_counterfactual
    assert np.allclose(runs.at_read[ORIGINAL], weights_original[:, :, :, read, :read + 1], atol=1e-5)
    assert np.allclose(runs.at_read[COUNTERFACTUAL], weights_counterfactual[:, :, :, read_counterfactual, :read_counterfactual + 1], atol=1e-5)
    assert np.allclose(runs.at_verb[ORIGINAL], weights_original[:, :, :, at.verb, :at.verb + 1], atol=1e-5)
    assert np.allclose(runs.at_verb[COUNTERFACTUAL], weights_counterfactual[:, :, :, at.verb, :at.verb + 1], atol=1e-5)
    # every patch is the residual grid's cell of the same site and position, and its weights are the patched run's
    grid_runs = patch_runs(tiny_bridge, original, counterfactual, (at.swap, at.verb), (read,), 50)
    for k, patch in enumerate(TINY_PATCHES):
        layer, position = int(patch.site[-1]), {"shared verb": at.verb, "swapped word": at.swap}[patch.word]
        assert np.allclose(runs.patched_logits[:, k], grid_runs.logits[:, layer + 1, (at.swap, at.verb).index(position), 0], atol=1e-5), patch
        _, _, source = plain_run(tiny_hf, counterfactual, 50, keep=(layer, position))
        expected_logits, expected_weights, _ = plain_run(tiny_hf, original, 50, patch=(layer, position, source))
        assert np.allclose(runs.patched_logits[:, k], expected_logits[:, read], atol=1e-4), patch
        assert np.allclose(runs.at_read[patch.key], expected_weights[:, :, :, read, :read + 1], atol=1e-5), patch
    assert np.abs(runs.at_read["verb_layer0"][:, 1] - runs.at_read[ORIGINAL][:, 1]).max() > 1e-5  # a patch after layer 0 moves layer 1's weights
    assert np.allclose(runs.at_read["swap_layer1"], runs.at_read[ORIGINAL], atol=1e-6)  # after the last layer of this model: no head reads it


# ---------------------------------------------------------------------------------------------------------------------
# on the paper's model
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def small_grids(bridge) -> dict[tuple[str, str, str, int], AttentionGrid]:
    """The grids of :data:`SMALL_GRIDS`, 8 pairs each, reported from one kept pair on."""
    return {key: attention_grid(bridge, *key, n_pairs=N_SMALL, min_kept=1) for key in SMALL_GRIDS}


@pytest.mark.checkpoint
def test_weights_and_groups_sum_to_1_and_the_kept_pairs_are_the_residual_grids(bridge, small_grids):
    for (name, variant, direction, offset), grid in small_grids.items():
        assert grid.n_kept == N_SMALL == int(unpatched(bridge, sample_pairs(name, variant, N_SMALL), offset).keep.sum())
        rec = record(grid, 42)
        assert rec["checks"]["weights_sum"] < 1e-5 and rec["checks"]["groups_sum"] < 1e-5, (name, variant, direction, offset)
        for run in grid.runs:
            assert grid.at_read[run].shape == (N_SMALL, 4, 2, grid.query(run) + 1)
            assert np.allclose(grid.group_weights(run).sum(-1), 1.0, atol=1e-5) and np.allclose(np.sum(rec["at_m2"][run]["groups"]["mean"], 1), 1.0, atol=1e-5)
        for run in UNPATCHED_RUNS:
            assert np.allclose(grid.at_verb[run].sum(-1), 1.0, atol=1e-5)


@pytest.mark.checkpoint
def test_m2_of_the_six_intervened_runs_is_the_cell_of_the_residual_grid(bridge, small_grids):
    for key, grid in small_grids.items():
        reference = closure_grid(bridge, *key, n_pairs=N_SMALL, min_kept=1)
        assert np.array_equal(grid.keep, reference.keep) and grid.read == reference.read and grid.read_counterfactual == reference.read_counterfactual
        assert np.allclose(grid.ld_original, reference.ld_original, atol=1e-4) and np.allclose(grid.ld_counterfactual, reference.ld_counterfactual, atol=1e-4)
        for k, patch in enumerate(PATCHES):
            s, p = reference.cell(patch.site, {"shared verb": grid.verb, "swapped word": grid.swap}[patch.word])
            assert np.allclose(grid.m2[:, k], reference.m2[:, s, p], atol=1e-4), (key, patch)
            assert np.array_equal(grid.role[:, k], reference.role_after[:, s, p]) and np.array_equal(grid.top[:, k], reference.top_after[:, s, p])


@pytest.mark.checkpoint
@pytest.mark.parametrize("name,variant,direction", SAVED_GRIDS)
def test_m2_of_the_six_intervened_runs_is_the_cell_of_the_saved_grid_of_seed_42(bridge, name, variant, direction):
    """Against the files of ``run_closure_grids.py`` under ``results/seed42``: the ``.npz`` pair by pair, and the
    rounded means of ``grids.json``."""
    stem = grid_name(name, variant, direction, 0)
    folder = RESULTS / "seed42"
    if not (folder / f"{stem}.npz").is_file() or not (folder / "grids.json").is_file():
        pytest.skip(f"no saved grid {stem} under {folder}")
    grid = attention_grid(bridge, name, variant, direction)
    difference = saved_grid_difference(grid, folder / f"{stem}.npz")
    assert grid.n_kept == 64 and difference is not None and difference < 1e-4
    saved = read_grids(folder / "grids.json", 42)[stem]
    rec = record(grid, 42, difference)
    for patch in PATCHES:
        s, p = SITE_LABELS.index(patch.site), saved["positions"].index({"shared verb": grid.verb, "swapped word": grid.swap}[patch.word])
        scored = rec["m2"]["runs"][patch.key]
        assert scored["mean"] == pytest.approx(saved["m2"]["mean"][s][p], abs=1e-4) and scored["std"] == pytest.approx(saved["m2"]["std"][s][p], abs=1e-4)
        assert scored["verdict"] == saved["m2"]["verdict"][s][p]
        assert scored["role_rates"] == pytest.approx([saved["roles"]["after"][role][s][p] for role in range(3)], abs=1e-6)


@pytest.mark.checkpoint
def test_unpatched_weights_are_those_of_experiment_4s_function(bridge):
    """``experiments.exp4.attention.patterns_and_correct`` on each sentence: the same weights at both queries, and its
    correctness check is this experiment's translation check."""
    for name, variant, direction, offset in (("C1", "bare", ADJ_INTO_VERB, 0), ("C4", "det", VERB_INTO_ADJ, 50)):
        pairs = sample_pairs(name, variant, N_SMALL)
        grid = score(pairs, direction, attention_runs(bridge, pairs, direction, offset), offset, min_kept=1)
        for run, sentences, query, translated in ((ORIGINAL, [pair.original(direction) for pair in pairs], grid.read, grid.translated_original),
                                                  (COUNTERFACTUAL, [pair.counterfactual(direction) for pair in pairs], grid.read_counterfactual,
                                                   grid.translated_counterfactual)):
            patterns, correct = patterns_and_correct(bridge, torch.as_tensor(encode(sentences)), offset)
            theirs = torch.stack([patterns[layer] for layer in range(4)], 1).detach().numpy()
            assert np.allclose(grid.at_read[run], theirs[:, :, :, query, :query + 1], atol=1e-6)
            assert np.allclose(grid.at_verb[run], theirs[:, :, :, grid.verb, :grid.verb + 1], atol=1e-6)
            assert np.array_equal(correct, translated)


@pytest.mark.checkpoint
def test_seed_42_reference_numbers_of_c1(bridge):
    """Numbers of the first run of this module (2026-12-23, seed 42, C1, bare, offset 0, 64 pairs), ``adj_into_verb``:
    the original is the verb sentence."""
    grid = attention_grid(bridge, "C1", "bare", ADJ_INTO_VERB)
    rec = record(grid, 42)
    assert grid.n_kept == 64 and (grid.swap, grid.verb, grid.read, grid.read_counterfactual) == (3, 5, 8, 9)
    heads = rec["heads"]

    def weight(run: str, head: str, position: int, block: str = "at_m2") -> float:
        return rec[block][run]["mean"][heads.index(head)][position]

    # unpatched, the layer 2 heads and layer 3 head 1 look from the noun at the verb that is due: the swapped verb in the
    # verb sentence, the shared verb in the adjective sentence
    for head in ("L2H0", "L2H1", "L3H1"):
        assert weight("original", head, 3) > 0.9 and weight("original", head, 5) < 0.05
        assert weight("counterfactual", head, 5) > 0.9 and weight("counterfactual", head, 3) < 0.1
    assert [f"{rec['m2']['runs'][key]['mean']:.2f}" for key in ("verb_layer0", "verb_layer1", "verb_layer2")] == ["0.39", "0.22", "0.03"]
    assert [f"{weight(run, 'L2H0', 5):.2f}" for run in ("verb_layer0", "verb_layer1", "verb_layer2")] == ["0.56", "0.24", "0.00"]
    assert weight("verb_layer2", "L2H0", 3) == pytest.approx(weight("original", "L2H0", 3), abs=1e-6)  # layer 2 reads the stream after layer 1
    # part (b), the README's check of layer 1 head 0: from the shared verb on the relativizer in the adjective sentence, on itself in the verb sentence
    assert weight("counterfactual", "L1H0", 2, "at_shared_verb") > 0.9 and weight("original", "L1H0", 5, "at_shared_verb") > 0.9
    shares = rec["at_shared_verb"]["original"]["argmax"]
    assert shares["names"] == ["swapped word", "query", "elsewhere"] and shares["share"][heads.index("L1H0")] == [0.0, 1.0, 0.0]


@pytest.mark.checkpoint
def test_docstring_examples_that_need_the_checkpoint(bridge, monkeypatch):
    """The ``+SKIP`` examples of ``attention`` run and give what they say, with the model loaded once."""
    import doctest

    monkeypatch.setattr(closuregrid, "load_seed", lambda seed: bridge)
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    attempted = 0
    for test in doctest.DocTestFinder().find(attention, attention.__name__):
        if not any(example.options.get(doctest.SKIP) for example in test.examples):
            continue
        for example in test.examples:
            example.options.pop(doctest.SKIP, None)
        runner.run(test)
        attempted += len(test.examples)
    assert runner.failures == 0 and attempted >= 6
