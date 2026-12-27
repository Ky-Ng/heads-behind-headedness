"""Tests of the head-final residual patch of Experiment 5 (``headfinal``).

The first part checks the patched positions and scores hand-made logits; it needs no model. The second part runs the
patch itself (``headfinal.patch_runs``) on a random two-layer model that needs no checkpoint, against a plain Hugging
Face model with forward hooks written here and against ``closuregrid.patch_runs`` where the two positions coincide.
The third part, marked ``checkpoint``, runs grids on the paper's model and checks what is known by construction.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from experiments.exp5 import closuregrid, headfinal
from experiments.exp5.attention import sentence_keys
from experiments.exp5.closuregrid import encode
from experiments.exp5.config import ADJ_INTO_VERB, CONTRAST_NAMES, DIRECTIONS, ROLES, SITE_LABELS, VARIANTS, VERB_INTO_ADJ
from experiments.exp5.gridreport import read_grids
from experiments.exp5.headfinal import (
    READ_COLUMN, SEP_COLUMN, HeadFinalGrid, HeadFinalRuns, blank_grid, check_passes, checks_table, columns, draw, grid_section, head_final_grid,
    page, patch_pairs, patch_runs, record, save_arrays, score, unaligned, write_records,
)
from experiments.exp5.pairs import sample_pairs
from grammar.vocab import VOCAB
from residualpatching.model import hf_logits
from residualpatching.sites import residual_sites

VOCAB_SIZE = len(VOCAB.tokens)
SITES = residual_sites(4)

N_SMALL = 8
"""Pairs per grid in the model tests."""

SMALL_GRIDS = (("C1", "bare", VERB_INTO_ADJ, 0), ("C1", "bare", ADJ_INTO_VERB, 0), ("C1", "det", ADJ_INTO_VERB, 0), ("C3", "det", VERB_INTO_ADJ, 0),
               ("C3", "det", ADJ_INTO_VERB, 0), ("C4", "det", VERB_INTO_ADJ, 50), ("C1-trained", "det", ADJ_INTO_VERB, 99))
"""(contrast, variant, direction, offset) of the grids of the model tests: with and without head-final words before
the M2 reading position, positions of one index and of different indices, both directions, every offset."""


def one_hot(ids: np.ndarray, scale: float = 10.0) -> np.ndarray:
    """Logits of a model that translates perfectly: at every position, ``scale`` on the next token of the sequence."""
    logits = np.zeros((*ids.shape, VOCAB_SIZE), np.float32)
    rows, positions = np.meshgrid(np.arange(ids.shape[0]), np.arange(ids.shape[1] - 1), indexing="ij")
    logits[rows, positions, ids[:, 1:]] = scale
    return logits


def synthetic(name: str, variant: str, direction: str, t: float | np.ndarray = 0.0, n_pairs: int = 20, wrong: tuple[int, ...] = (),
              counterfactual_at_its_own: bool = True, **kwargs) -> HeadFinalGrid:
    """A grid whose two unpatched runs translate perfectly and whose patched runs have, at the M2 reading position, the
    logits ``(1 - t) * original + t * counterfactual`` with the counterfactual read at its own M2 reading position (or,
    with ``counterfactual_at_its_own`` False, at the original's, which is not what the patch gives). ``t`` is one
    number or ``[site, column]``. The pairs in ``wrong`` have a mistranslated counterfactual."""
    pairs = sample_pairs(name, variant, n_pairs)
    found, at, (first, second) = columns(pairs, direction), pairs[0].layout, sentence_keys(direction)
    original = one_hot(encode([pair.original(direction) for pair in pairs]))
    counterfactual = one_hot(encode([pair.counterfactual(direction) for pair in pairs]))
    weight = np.broadcast_to(np.asarray(t, dtype=float), (len(SITES), len(found)))[None, :, :, None]
    theirs = counterfactual[:, at.m2(second) if counterfactual_at_its_own else at.m2(first)]
    logits = (1 - weight) * original[:, None, None, at.m2(first)] + weight * theirs[:, None, None]
    for i in wrong:
        counterfactual[i, -2] = 0.0
    runs = HeadFinalRuns(SITES, tuple((column.position, column.position_counterfactual) for column in found), at.m2(first), original, counterfactual,
                         logits.astype(np.float32))
    return score(pairs, direction, runs, **kwargs)


# ---------------------------------------------------------------------------------------------------------------------
# without a model
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", CONTRAST_NAMES)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_columns_are_sep_the_identical_head_final_words_and_the_m2_reading_position(name, variant, direction):
    pairs = sample_pairs(name, variant, 6)
    found, at, (first, second) = columns(pairs, direction), pairs[0].layout, sentence_keys(direction)
    n_original, n_counterfactual = getattr(at, f"n_{first}"), getattr(at, f"n_{second}")
    assert [column.name for column in found] == [SEP_COLUMN, *(f"head-final word {k}" for k in range(at.j - 2)), READ_COLUMN] and len(found) == at.j
    assert (found[0].position, found[0].position_counterfactual) == (n_original + 1, n_counterfactual + 1)
    assert (found[-1].position, found[-1].position_counterfactual) == (at.m2(first), at.m2(second))
    for k, column in enumerate(found[1:-1]):  # aligned by counting from <sep>
        assert (column.position - found[0].position, column.position_counterfactual - found[0].position_counterfactual) == (k + 1, k + 1)
    for pair in pairs:
        original, counterfactual = pair.tokens(direction)
        assert [original[c.position] for c in found] == [counterfactual[c.position_counterfactual] for c in found]  # the same tokens, pair by pair
        assert original[found[0].position] == "<sep>" and original[found[-1].position] == pair.layout.noun
        # the head-final word after the last identical one is the first on which the translations differ
        assert original[found[-2].position + 1] != counterfactual[found[-2].position_counterfactual + 1]
    # the adjective's own head-final position, in the adjective sentence only, has no aligned counterpart
    adjective_position = at.n_adjective + at.j
    assert all(pair.tokens(direction)[int(first != "adjective")][adjective_position] == pair.layout.adjective for pair in pairs)
    assert unaligned(pairs, direction) == (((adjective_position,), ()) if first == "adjective" else ((), (adjective_position,)))
    patched = [column.position for column in found]
    if first == "verb":  # every position from <sep> to the M2 reading position of the verb sentence is patched
        assert patched == list(range(n_original + 1, at.m2(first) + 1))
    else:
        assert patched == [p for p in range(n_original + 1, at.m2(first) + 1) if p != adjective_position]
    grid = blank_grid(name, variant, direction, n_pairs=2)
    assert grid.columns == found and grid.m2.shape == (2, 5, at.j) and (grid.read, grid.read_counterfactual) == (at.m2(first), at.m2(second))


def test_same_index_follows_the_two_lengths():
    """C1 without determiners: one length, so ``<sep>`` has one index and the M2 reading position does not. C1 with
    determiners: the verb sentence is one longer, so it is the other way round (and the matrix subject's determiner is
    a head-final word before the M2 reading position)."""
    assert [column.same_index for column in columns(sample_pairs("C1", "bare", 2), ADJ_INTO_VERB)] == [True, False]
    assert [column.same_index for column in columns(sample_pairs("C1", "det", 2), ADJ_INTO_VERB)] == [False, False, True]
    assert [column.same_index for column in columns(sample_pairs("C4", "det", 2), VERB_INTO_ADJ)] == [False] * 4


@pytest.mark.parametrize("name,variant", [("C1", "bare"), ("C3", "det"), ("C5", "bare")])
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_m2_is_0_at_the_original_and_1_at_the_counterfactual_read_at_its_own_position(name, variant, direction):
    for t in (0.0, 0.3, 1.0):
        grid = synthetic(name, variant, direction, t)
        assert grid.reported and grid.n_kept == 20 and np.allclose(grid.m2, t) and np.allclose(grid.m2_mean, t)
        assert set(grid.m2_verdict.ravel()) == {"none" if t < 0.2 else "partial" if t < 0.5 else "carries"}
        assert set(grid.role.ravel()) == ({0} if t < 0.5 else {1})
    forward = direction == VERB_INTO_ADJ
    assert (grid.ld_original < 0).all() == forward and (grid.ld_counterfactual > 0).all() == forward
    # the counterfactual's value is read at its own M2 reading position: at the original's it predicts another word
    assert np.allclose(synthetic(name, variant, direction, 1.0, counterfactual_at_its_own=False).m2, 1.0) == (grid.read == grid.read_counterfactual)
    assert (grid.read == grid.read_counterfactual) == ((name, variant) == ("C3", "det"))


def test_every_cell_has_its_own_value_and_the_statistics_are_over_the_kept_pairs():
    t = np.arange(20, dtype=float).reshape(5, 4) / 19.0
    grid = synthetic("C3", "det", ADJ_INTO_VERB, t, wrong=(0, 7))
    assert grid.n_kept == 18 and not grid.keep[0] and not grid.keep[7] and np.allclose(grid.m2, t[None]) and np.allclose(grid.m2_mean, t)
    assert np.allclose(grid.m2_std, 0.0, atol=1e-9) and np.array_equal(grid.m2_verdict == "carries", t >= 0.5)
    noisy = np.array(grid.m2)
    noisy[grid.keep, 2, 1] = np.linspace(0.0, 1.0, 18)
    noisy[~grid.keep] = 99.0
    changed = HeadFinalGrid(**{**grid.__dict__, "m2": noisy})
    assert changed.m2_mean[2, 1] == pytest.approx(0.5) and changed.m2_std[2, 1] == pytest.approx(np.linspace(0.0, 1.0, 18).std()) and changed.m2_mean.max() <= 1.0
    rates = grid.role_rates
    assert rates.shape == (3, 5, 4) and np.allclose(rates.sum(0), 1.0) and np.array_equal(rates[1] == 1.0, t > 0.5)


def test_the_record_and_the_arrays(tmp_path):
    t = np.zeros((5, 2))
    t[4, 1], t[3, 1], t[2, 1] = 1.0, 0.75, 0.25
    grid = synthetic("C1", "bare", VERB_INTO_ADJ, t, wrong=(3,))
    rec = record(grid, 44)
    assert rec["name"] == "C1_bare_verb_into_adj_offset0" and rec["seed"] == 44 and rec["kept_text"] == "19 of 20 pairs translated"
    assert rec["gloss"] == "verb sentence copied into adjective sentence" and (rec["original"], rec["counterfactual"]) == ("adjective sentence", "verb sentence")
    assert rec["site_labels"] == list(SITE_LABELS) and [column["name"] for column in rec["columns"]] == ["<sep>", "M2 reading position"]
    assert rec["columns"][1] == {"name": "M2 reading position", "position": 9, "position_counterfactual": 8, "same_index": False, "token": "dog",
                                 "token_counterfactual": "dog"}
    assert rec["not_patched"] == [{"position": 8, "token": "zany"}] and rec["not_patched_from"] == []
    assert rec["layout"] == {"swap": 3, "verb": 5, "j": 2, "n_original": 6, "n_counterfactual": 6, "read": 9, "read_counterfactual": 8}
    assert np.allclose(rec["m2"]["mean"], t) and rec["m2"]["verdict"][4] == ["none", "carries"] and rec["m2"]["verdict"][2] == ["none", "partial"]
    assert rec["m2"]["ld_original"]["mean"] == pytest.approx(-10.0) and rec["m2"]["ld_counterfactual"]["mean"] == pytest.approx(10.0)
    assert rec["roles"]["names"] == list(ROLES) and rec["flip_rate"] == rec["roles"]["after"][1] and rec["flip_rate"][3] == [0.0, 1.0]
    assert rec["checks"]["last_site_at_read"] == pytest.approx([1.0, 1.0]) and rec["checks"]["last_site_elsewhere"] == 0.0
    assert rec["checks"]["embedding_same_index"] == 0.0 and check_passes(rec) is True
    json.dumps(rec, allow_nan=False)
    with np.load(save_arrays(grid, tmp_path / "deep" / "x.npz")) as stored:
        assert stored["m2"].shape == (20, 5, 2) and stored["m2"].dtype == np.float32 and np.array_equal(stored["keep"], grid.keep)
        assert stored["positions"].tolist() == [7, 9] and stored["positions_counterfactual"].tolist() == [7, 8]
        assert stored["column_names"].tolist() == ["<sep>", "M2 reading position"] and stored["site_labels"].tolist() == list(SITE_LABELS)
        assert stored["top"].dtype == np.int16 and stored["role"].dtype == np.int8 and stored["role_rates"].shape == (3, 5, 2)
        assert str(stored["vocab"][stored["top"][0, 4, 1]]) == "kicks" and str(stored["vocab"][stored["top"][0, 0, 0]]) == "touches"
        assert stored["tokens_original"].shape == (20, 14) and int(stored["read"]) == 9 and int(stored["read_counterfactual"]) == 8


def test_the_checks_fail_when_a_value_known_by_construction_is_off():
    t = np.zeros((5, 2))
    t[4, 1] = 1.0
    assert check_passes(record(synthetic("C1", "bare", ADJ_INTO_VERB, t), 42)) is True
    for site, column, value in ((4, 1, 0.99), (4, 0, 0.01), (0, 0, 0.01)):  # the last site at the reading position, elsewhere; the embedding at <sep>
        off = t.copy()
        off[site, column] = value
        rec = record(synthetic("C1", "bare", ADJ_INTO_VERB, off), 42)
        assert check_passes(rec) is False and "1 of 1 reported grids FAIL" in page([rec], 42)
    off = t.copy()
    off[0, 1] = 0.3  # the embedding at the M2 reading position, whose two positions differ in index: not 0 by construction
    assert check_passes(record(synthetic("C1", "bare", ADJ_INTO_VERB, off), 42)) is True
    det = np.zeros((5, 3))
    det[4, 2], det[0, :2] = 1.0, 0.3  # with determiners <sep> and the head-final word differ in index, and the reading position is checked
    rec = record(synthetic("C1", "det", ADJ_INTO_VERB, det), 42)
    assert check_passes(rec) is True and rec["checks"]["embedding_same_index"] == 0.0
    det[0, 2] = 0.3
    assert check_passes(record(synthetic("C1", "det", ADJ_INTO_VERB, det), 42)) is False
    longer = np.zeros((5, 4))
    longer[4, 3], longer[0, :] = 1.0, 0.3  # C4: no column has one index, so no embedding cell is checked
    none = record(synthetic("C4", "det", VERB_INTO_ADJ, longer), 42)
    assert none["checks"]["embedding_same_index"] is None and check_passes(none) is True and "no such column" in checks_table([none])


def test_a_grid_with_fewer_than_16_kept_pairs_has_its_kept_count_and_no_numbers(tmp_path):
    grid = synthetic("C1", "bare", VERB_INTO_ADJ, 0.5, wrong=tuple(range(5)))
    rec = record(grid, 42)
    assert grid.n_kept == 15 and not grid.reported and rec["kept_text"] == "15 of 20 pairs translated"
    assert np.isnan(grid.m2_mean).all() and set(grid.m2_verdict.ravel()) == {"not reported"} and np.isfinite(grid.m2).all()
    assert rec["m2"]["mean"] == [[None, None]] * 5 and rec["m2"]["ld_original"] == {"mean": None, "std": None}
    assert rec["roles"]["after"] == [[[None, None]] * 5] * 3 and rec["flip_rate"] == [[None, None]] * 5
    assert rec["checks"] == {"last_site_at_read": None, "last_site_elsewhere": None, "embedding_same_index": None} and check_passes(rec) is None
    assert grid_section(rec).splitlines()[-1] == "15 of 20 pairs translated: fewer than 16, not reported."
    assert "No grid is reported." in page([rec], 42) and "| C1_bare_verb_into_adj_offset0 | not reported | not reported | not reported |" in page([rec], 42)
    assert draw(rec, tmp_path / "blank.png").stat().st_size > 10_000
    json.dumps(rec, allow_nan=False)


def test_the_page_is_written_from_the_json_alone_and_says_what_is_not_patched(tmp_path):
    t = np.zeros((5, 2))
    t[4, 1], t[3, 1] = 1.0, 0.75
    records = [record(synthetic("C1", "bare", direction, t), 42) for direction in DIRECTIONS] + [record(synthetic("C1", "bare", VERB_INTO_ADJ, t, offset=99), 42)]
    path = write_records(tmp_path / "headfinal.json", 42, records)
    assert json.loads(path.read_text())["kind"] == "headfinal" and len(path.read_text().splitlines()) == 5  # one line per grid
    read = read_grids(path, 42)
    assert read == {rec["name"]: rec for rec in records}  # numbers are written as they are
    text = page(read.values(), 42)
    assert text == page(records, 42) and text.count("\n### ") == 2 and "All 3 reported grids pass" in text
    assert "### C1, bare, verb_into_adj (verb sentence copied into adjective sentence)" in text
    assert "is read at position 9 of the original, the M2 reading position, after the noun `dog`" in text
    assert "Not patched: position 8 of the original (`zany`), which has no aligned position in the counterfactual." in text
    assert "Not patched from: position 8 of the counterfactual (`zany`), which has no aligned position in the original." in text
    assert "The two positions differ in index for: M2 reading position." in text
    assert "| Layer 2 | 0.00 ± 0.00 | 0.75 ± 0.00 |" in text and "| Layer 2 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |" in text
    # the cell of the M2 reading position after the last layer is 1 by construction, and the page says so where it lists it
    assert "- M2 carries (mean at least 0.5): M2 reading position (position 9): Layer 2 0.75 ± 0.00, Layer 3 1.00 ± 0.00 (1 by construction)\n" in text
    assert text.count(" ± 0.00 (1 by construction)") == text.count("\n### ")  # once per grid section, in no other cell of a list
    assert "- M2 is partial (mean at least 0.2): none" in text
    assert "(headfinal_C1_bare_verb_into_adj_offset0.png)" in text and "| C1_bare_verb_into_adj_offset99 | 1.000000 to 1.000000 |" in text
    for banned in ("readout", "sentence A", "sentence B", "verb_to_adj", "adj_to_verb"):
        assert banned not in text
    figure = draw(records[0], tmp_path / "figures" / records[0]["figure"])
    assert figure.name == "headfinal_C1_bare_verb_into_adj_offset0.png" and figure.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_score_rejects_runs_of_other_positions():
    pairs = sample_pairs("C1", "bare", 4)
    blank = np.zeros((4, 14, VOCAB_SIZE), np.float32)
    patched = np.zeros((4, 5, 2, VOCAB_SIZE), np.float32)
    with pytest.raises(AssertionError):  # the M2 reading position patched from the same index, not from the counterfactual's own
        score(pairs, ADJ_INTO_VERB, HeadFinalRuns(SITES, ((7, 7), (8, 8)), 8, blank, blank, patched))
    with pytest.raises(AssertionError):  # read at another position
        score(pairs, ADJ_INTO_VERB, HeadFinalRuns(SITES, ((7, 7), (8, 9)), 9, blank, blank, patched))
    assert not score(pairs, ADJ_INTO_VERB, HeadFinalRuns(SITES, ((7, 7), (8, 9)), 8, blank, blank, patched)).reported


def test_patch_pairs_asks_for_the_columns_and_reads_at_the_m2_reading_position(monkeypatch):
    asked = []

    def fake(bridge, ids_original, ids_counterfactual, positions, read, offset):
        asked.append((bridge, ids_original, ids_counterfactual, list(positions), read, offset))
        return "runs"

    monkeypatch.setattr(headfinal, "patch_runs", fake)
    pairs = sample_pairs("C3", "det", 3)
    assert patch_pairs("the model", pairs, ADJ_INTO_VERB, 50) == "runs"
    bridge, ids_original, ids_counterfactual, positions, read, offset = asked[0]
    assert bridge == "the model" and offset == 50 and positions == [(13, 12), (14, 13), (15, 14), (16, 16)] and read == 16 == pairs[0].layout.m2_verb
    assert np.array_equal(ids_original, encode([pair.verb for pair in pairs])) and np.array_equal(ids_counterfactual, encode([pair.adjective for pair in pairs]))


# ---------------------------------------------------------------------------------------------------------------------
# the patch itself, on a random model: no checkpoint
# ---------------------------------------------------------------------------------------------------------------------

TINY_POSITIONS = ((2, 2), (3, 5), (6, 4), (8, 11))
"""(position of the original, position of the counterfactual) of the tests on the random model: one index, a later
source, an earlier source, and the reading position from a position the original does not have."""

TINY_READ = 8
"""The position of the original whose patched logits are kept: the last patched position."""


def tiny_ids() -> tuple[np.ndarray, np.ndarray]:
    """Four originals of 10 tokens and four counterfactuals of 12 tokens, random words of the vocabulary, all different."""
    rng = np.random.default_rng(5)
    drawn = rng.permutation(np.arange(4, VOCAB_SIZE))[:4 * 22]
    return drawn[:40].reshape(4, 10), drawn[40:].reshape(4, 12)


def hooked_logits(model, ids_original: np.ndarray, ids_counterfactual: np.ndarray, module, position: int, source: int, offset: int) -> np.ndarray:
    """Reference: the plain model with a forward hook on ``module`` (a block, or the embedding dropout whose output is
    the embedding site) that writes the counterfactual run's output at ``source`` into the original run at
    ``position``. Nothing of ``residualpatching.patch`` or of the bridge is used."""
    kept = {}

    def stream(output):
        return output[0] if isinstance(output, tuple) else output

    def keep(module, args, output):
        kept["stream"] = stream(output)[:, source].clone()

    def overwrite(module, args, output):
        hidden = stream(output).clone()
        hidden[:, position] = kept["stream"]
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    for hook, ids in ((keep, ids_counterfactual), (overwrite, ids_original)):
        handle = module.register_forward_hook(hook)
        try:
            with torch.no_grad():
                logits = hf_logits(model, torch.tensor(ids), offset)
        finally:
            handle.remove()
    return logits.numpy()


@pytest.fixture(scope="module", params=[0, 50])
def tiny_runs(request, tiny_bridge) -> tuple[int, HeadFinalRuns]:
    """``headfinal.patch_runs`` on the random model at one offset, with the two batches of :func:`tiny_ids`."""
    original, counterfactual = tiny_ids()
    return request.param, patch_runs(tiny_bridge, original, counterfactual, TINY_POSITIONS, TINY_READ, request.param)


def test_tiny_runs_have_the_unpatched_logits_of_both_batches(tiny_runs, tiny_hf):
    offset, runs = tiny_runs
    original, counterfactual = tiny_ids()
    assert runs.sites == residual_sites(2) and runs.positions == TINY_POSITIONS and runs.read == TINY_READ
    assert runs.logits.shape == (4, 3, 4, VOCAB_SIZE)
    assert np.allclose(runs.original_logits, hf_logits(tiny_hf, torch.tensor(original), offset).numpy(), atol=1e-4)
    assert np.allclose(runs.counterfactual_logits, hf_logits(tiny_hf, torch.tensor(counterfactual), offset).numpy(), atol=1e-4)


def test_tiny_patch_is_a_forward_hook_on_the_plain_model_from_the_counterfactuals_own_position(tiny_runs, tiny_hf):
    """Every site and every pair of positions against hooks written in this file: the embedding site is the output of
    the embedding (token plus position), the other sites the output of a block."""
    offset, runs = tiny_runs
    original, counterfactual = tiny_ids()
    modules = (tiny_hf.transformer.drop, tiny_hf.transformer.h[0], tiny_hf.transformer.h[1])
    for s, module in enumerate(modules):
        for c, (position, source) in enumerate(TINY_POSITIONS):
            expected = hooked_logits(tiny_hf, original, counterfactual, module, position, source, offset)[:, TINY_READ]
            assert np.allclose(runs.logits[:, s, c], expected, atol=1e-4), (s, position, source)
            if s < 2 or position == TINY_READ:  # the last site reaches only the logits of its own position
                assert np.abs(runs.logits[:, s, c] - runs.original_logits[:, TINY_READ]).max() > 1e-3, (s, position, source)
    # another source position is something else: the cell is patched from the position it names
    other = hooked_logits(tiny_hf, original, counterfactual, modules[1], 3, 3, offset)[:, TINY_READ]
    assert np.abs(runs.logits[:, 1, 1] - other).max() > 1e-3


def test_tiny_embedding_patch_brings_the_counterfactuals_token_and_its_position(tiny_runs, tiny_hf):
    """Site 0 with one index: the original with the counterfactual's token at that position. With two indices the
    copied vector also has the other position embedding, so it is not the original with one token replaced."""
    offset, runs = tiny_runs
    original, counterfactual = tiny_ids()
    for c, (position, source) in enumerate(TINY_POSITIONS[:3]):
        replaced = original.copy()
        replaced[:, position] = counterfactual[:, source]
        expected = hf_logits(tiny_hf, torch.tensor(replaced), offset).detach().numpy()[:, TINY_READ]
        assert np.allclose(runs.logits[:, 0, c], expected, atol=1e-4) == (position == source), (position, source)


def test_tiny_last_site_gives_the_counterfactuals_logits_at_its_own_position_and_nothing_elsewhere(tiny_runs):
    offset, runs = tiny_runs
    for c, (position, source) in enumerate(TINY_POSITIONS):
        expected = runs.counterfactual_logits[:, source] if position == TINY_READ else runs.original_logits[:, TINY_READ]
        assert np.allclose(runs.logits[:, -1, c], expected, atol=1e-4), (position, source)
    assert TINY_POSITIONS[-1] == (TINY_READ, 11) and np.abs(runs.counterfactual_logits[:, 11] - runs.counterfactual_logits[:, 8]).max() > 1e-3


def test_tiny_patch_equals_the_residual_grids_where_the_two_positions_coincide(tiny_runs, tiny_bridge):
    """``closuregrid.patch_runs`` patches a position from the same index: with ``(p, p)`` the two functions agree."""
    offset, _ = tiny_runs
    original, counterfactual = tiny_ids()
    same = ((2, 2), (5, 5), (8, 8))
    ours = patch_runs(tiny_bridge, original, counterfactual, same, TINY_READ, offset)
    theirs = closuregrid.patch_runs(tiny_bridge, original, counterfactual, [p for p, _ in same], (TINY_READ,), offset)
    assert np.allclose(ours.logits, theirs.logits[:, :, :, 0], atol=1e-6) and np.allclose(ours.original_logits, theirs.original_logits, atol=1e-6)
    assert np.abs(ours.logits[:, 1] - ours.original_logits[:, None, TINY_READ]).max() > 1e-3
    with pytest.raises(AssertionError):
        patch_runs(tiny_bridge, original, counterfactual, ((10, 2),), TINY_READ, offset)  # the original has no position 10
    with pytest.raises(AssertionError):
        patch_runs(tiny_bridge, original, counterfactual, ((2, 12),), TINY_READ, offset)  # nor the counterfactual a position 12


def test_tiny_patch_is_from_the_counterfactual_of_the_same_pair(tiny_runs, tiny_bridge):
    offset, runs = tiny_runs
    original, counterfactual = tiny_ids()
    order = [1, 2, 3, 0]
    moved = patch_runs(tiny_bridge, original, counterfactual[order], TINY_POSITIONS, TINY_READ, offset)
    assert np.allclose(moved.counterfactual_logits, runs.counterfactual_logits[order], atol=1e-4)
    assert np.allclose(moved.logits[:, -1, -1], runs.counterfactual_logits[order][:, 11], atol=1e-4)
    assert np.abs(moved.logits[:, 1] - runs.logits[:, 1]).max() > 1e-3


# ---------------------------------------------------------------------------------------------------------------------
# on the paper's model
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def small_grids(bridge) -> dict[tuple[str, str, str, int], HeadFinalGrid]:
    """The grids of :data:`SMALL_GRIDS`, 8 pairs each, reported from one kept pair on."""
    return {key: head_final_grid(bridge, *key, n_pairs=N_SMALL, min_kept=1) for key in SMALL_GRIDS}


@pytest.mark.checkpoint
def test_the_cell_of_the_m2_reading_position_after_layer_3_is_1_for_every_kept_pair(small_grids):
    """The construction check: the logits at a position are a function of the stream at that position after the last layer."""
    for key, grid in small_grids.items():
        assert grid.n_kept == N_SMALL and grid.reported, key
        assert np.abs(grid.m2[grid.keep][:, -1, -1] - 1.0).max() < 1e-4, key
        rec = record(grid, 42)
        low, high = rec["checks"]["last_site_at_read"]
        assert abs(low - 1.0) < 1e-4 and abs(high - 1.0) < 1e-4 and check_passes(rec) is True, key
        assert set(grid.role[grid.keep][:, -1, -1]) == {1}, key  # and the top prediction is the counterfactual's word


@pytest.mark.checkpoint
def test_the_other_cells_after_layer_3_are_0_and_so_is_the_embedding_where_the_two_positions_have_one_index(small_grids):
    seen = set()
    for key, grid in small_grids.items():
        assert np.abs(grid.m2[grid.keep][:, -1, :-1]).max() < 1e-4, key
        for c, column in enumerate(grid.columns):
            largest = np.abs(grid.m2[grid.keep][:, 0, c]).max()
            assert (largest < 1e-4) or not column.same_index, (key, column)
            seen.add((column.name == READ_COLUMN, column.same_index))
    assert seen == {(False, True), (False, False), (True, True), (True, False)}  # both kinds of column with and without one index


@pytest.mark.checkpoint
def test_where_the_two_positions_coincide_the_cell_is_the_residual_grids_patch(bridge):
    """``closuregrid.patch_runs`` at the same position: ``<sep>`` of C1 without determiners, and the M2 reading
    position of C1 and C3 with determiners."""
    for name, variant, direction, column_name in (("C1", "bare", ADJ_INTO_VERB, SEP_COLUMN), ("C1", "det", ADJ_INTO_VERB, READ_COLUMN),
                                                  ("C3", "det", VERB_INTO_ADJ, READ_COLUMN)):
        pairs = sample_pairs(name, variant, N_SMALL)
        found = columns(pairs, direction)
        c = [column.name for column in found].index(column_name)
        assert found[c].same_index, (name, variant, column_name)
        ours = patch_pairs(bridge, pairs, direction)
        theirs = closuregrid.patch_runs(bridge, encode([pair.original(direction) for pair in pairs]),
                                        encode([pair.counterfactual(direction) for pair in pairs]), (found[c].position,), (ours.read,))
        assert np.allclose(ours.logits[:, :, c], theirs.logits[:, :, 0, 0], atol=1e-5), (name, variant, column_name)
        assert np.allclose(ours.original_logits, theirs.original_logits, atol=1e-5)


@pytest.mark.checkpoint
def test_the_grid_is_the_score_of_its_runs_and_has_the_unpatched_values_of_the_residual_grid(bridge):
    key = ("C4", "det", VERB_INTO_ADJ, 50)
    pairs = sample_pairs("C4", "det", N_SMALL)
    grid = score(pairs, VERB_INTO_ADJ, patch_pairs(bridge, pairs, VERB_INTO_ADJ, 50), 50, min_kept=1)
    reference = closuregrid.closure_grid(bridge, *key, n_pairs=N_SMALL, min_kept=1)
    assert np.array_equal(grid.keep, reference.keep) and (grid.read, grid.read_counterfactual) == (reference.read, reference.read_counterfactual)
    assert np.allclose(grid.ld_original, reference.ld_original, atol=1e-4) and np.allclose(grid.ld_counterfactual, reference.ld_counterfactual, atol=1e-4)
    assert not head_final_grid(bridge, "C4", "det", VERB_INTO_ADJ, 50, n_pairs=N_SMALL).reported  # 8 pairs are fewer than 16


@pytest.mark.checkpoint
def test_seed_42_reference_numbers_of_c1(bridge):
    """Numbers of the first run of this module (2026-12-23, seed 42, C1, bare, offset 0, 64 pairs)."""
    for direction, layer2 in ((ADJ_INTO_VERB, "0.79 ± 0.05"), (VERB_INTO_ADJ, "0.74 ± 0.05")):
        grid = head_final_grid(bridge, "C1", "bare", direction)
        assert grid.n_kept == 64 and [column.name for column in grid.columns] == [SEP_COLUMN, READ_COLUMN]
        assert f"{grid.m2_mean[3, 1]:.2f} ± {grid.m2_std[3, 1]:.2f}" == layer2
        assert np.abs(grid.m2_mean[:, 0]).max() < 0.01 and np.abs(grid.m2_mean[:3, 1]).max() < 0.02  # nothing at <sep>, nothing up to layer 1
        assert [str(v) for v in grid.m2_verdict[:, 1]] == ["none", "none", "none", "carries", "carries"]


@pytest.mark.checkpoint
def test_docstring_examples_that_need_the_checkpoint(bridge, monkeypatch):
    """The ``+SKIP`` examples of ``headfinal`` run and give what they say, with the model loaded once."""
    import doctest

    monkeypatch.setattr(closuregrid, "load_seed", lambda seed: bridge)
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    attempted = 0
    for test in doctest.DocTestFinder().find(headfinal, headfinal.__name__):
        if not any(example.options.get(doctest.SKIP) for example in test.examples):
            continue
        for example in test.examples:
            example.options.pop(doctest.SKIP, None)
        runner.run(test)
        attempted += len(test.examples)
    assert runner.failures == 0 and attempted >= 6
