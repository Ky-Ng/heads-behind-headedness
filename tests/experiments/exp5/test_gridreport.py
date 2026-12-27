"""Tests of what is written about a grid of Experiment 5 (``gridreport``): the record, the arrays, the heat map and the
summary page. No model: the grids are scored from hand-made logits.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from experiments.exp5.closuregrid import ClosureGrid, PatchedRuns, blank_grid, encode, read_positions, score
from experiments.exp5.config import (
    ADJ_INTO_VERB, CONTRAST_NAMES, DIRECTIONS, M1_CONTRASTS, M1_NOT_REPORTED, OTHER_TAGS, ROLES, SITE_LABELS, VARIANTS, VERB_INTO_ADJ,
)
from experiments.exp5.gridreport import (
    BEFORE_SWAP, CHECK_TOLERANCE, LIMIT, cells_text, cells_with, check_passes, checks_table, columns_shown, compact_table, draw, grid_name,
    grid_section, largest_difference, offsets_table, order, other_words_lines, panels, plain, predictions_table, rates_text, read_grids, record,
    relativizer_table, save_arrays, summary, title, write_grids,
)
from experiments.exp5.pairs import sample_pairs
from grammar.vocab import VOCAB
from residualpatching.sites import residual_sites

VOCAB_SIZE = len(VOCAB.tokens)
SITES = residual_sites(4)
N = 20
"""Pairs of a hand-made grid."""

OTHER = {VERB_INTO_ADJ: ADJ_INTO_VERB, ADJ_INTO_VERB: VERB_INTO_ADJ}
"""A direction -> the direction whose original is this one's counterfactual."""


def one_hot(ids: np.ndarray, scale: float = 10.0) -> np.ndarray:
    """Logits of a model that translates perfectly: at every position, ``scale`` on the next token of the sequence."""
    logits = np.zeros((*ids.shape, VOCAB_SIZE), np.float32)
    rows, positions = np.meshgrid(np.arange(ids.shape[0]), np.arange(ids.shape[1] - 1), indexing="ij")
    logits[rows, positions, ids[:, 1:]] = scale
    return logits


def synthetic(name: str, variant: str, direction: str, t=0.0, wrong: tuple[int, ...] = (), offset: int = 0) -> ClosureGrid:
    """A grid whose two unpatched runs translate perfectly and whose patched run of cell (site, position) has, at each
    reading position, the logits ``(1 - t) * original + t * counterfactual`` with ``t`` a number or ``[site, position]``
    and the counterfactual read at its own positions. Then M2, M0 and the relativizer measurement of the cell are ``t``,
    its flip rate is ``t > 0.5``, and M1 is ``t`` where ``t`` is 0 or 1. The pairs in ``wrong`` have a mistranslated
    counterfactual."""
    pairs = sample_pairs(name, variant, N)
    at, reads = pairs[0].layout, read_positions(pairs, direction)
    original = one_hot(encode([pair.original(direction) for pair in pairs]))
    counterfactual = one_hot(encode([pair.counterfactual(direction) for pair in pairs]))
    reads_counterfactual = read_positions(pairs, OTHER[direction])
    weight = np.broadcast_to(np.asarray(t, dtype=np.float32), (len(SITES), at.verb))[None, :, :, None, None]
    logits = (1 - weight) * original[:, None, None, list(reads)] + weight * counterfactual[:, None, None, list(reads_counterfactual)]
    for i in wrong:
        counterfactual[i, -2] = 0.0  # the last prediction of the counterfactual is no longer the gold word
    return score(pairs, direction, PatchedRuns(SITES, tuple(range(1, at.verb + 1)), reads, original, counterfactual, logits), offset)


def staircase(name: str, variant: str = "bare") -> np.ndarray:
    """``t`` per cell: 0 before the swapped word; at the swapped word 1 at every site; between it and the shared verb
    0; at the shared verb 0, 0.3, 0.6, 1, 1 from the embedding up."""
    at = sample_pairs(name, variant, 1)[0].layout
    t = np.zeros((len(SITES), at.verb), np.float32)
    t[:, at.swap - 1] = 1.0
    t[:, at.verb - 1] = [0.0, 0.3, 0.6, 1.0, 1.0]
    return t


WRONG_SCALE, WRONG_WEIGHT = 3.0, 5.0
"""A pair of :func:`mixed` that is not kept has logits this many times larger and this weight in every cell from the
swapped word on, so that a statistic that includes it is far from the one over the kept pairs."""


def scales(n_positions: int) -> np.ndarray:
    """``[pair, position]``: the logit a hand-made run of :func:`mixed` gives the next token. It differs by pair and by
    position, so the unpatched values of the measurements differ by pair and from one measurement to the next."""
    return 6.0 + 0.25 * np.arange(N)[:, None] + 0.5 * np.arange(n_positions)[None, :]


def weights(name: str, variant: str = "bare") -> dict[str, np.ndarray]:
    """``[pair, site, position]`` per logit-difference measurement (``m2``, ``m0``, ``mrel``): the mixing weight of
    :func:`mixed`, which is the value the measurement then has. 0 before the swapped word; from there on it grows with
    the site and the position, differs by pair, and M0's is a half and the relativizer measurement's a quarter of M2's."""
    at = sample_pairs(name, variant, 1)[0].layout
    cells = 0.1 * (np.arange(len(SITES))[:, None] + 1) + 0.05 * np.arange(at.verb)[None, :]
    cells[:, :at.swap - 1] = 0.0
    m2 = cells[None] * (1 + 0.02 * np.arange(N))[:, None, None]
    return {"m2": m2, "m0": m2 / 2, "mrel": m2 / 4}


def mixed(name: str, variant: str, direction: str, t: dict[str, np.ndarray], wrong: tuple[int, ...] = ()) -> ClosureGrid:
    """A grid in which every measurement has its own value in every cell and pair. The two unpatched runs translate
    perfectly with the logits of :func:`scales`. The patched run of pair ``i`` and cell (site, position) has, at the
    reading position of a measurement, ``(1 - t) * original + t * counterfactual`` with ``t = t[measurement][i, site,
    position]`` and the counterfactual read at its own position, so the measurement is ``t`` there. At the shared verb
    (M1) the patched run has the original's logits, and the counterfactual's after the last layer at the shared verb.
    The pairs in ``wrong`` have a mistranslated counterfactual, logits ``WRONG_SCALE`` times larger and, from the
    swapped word on, the weight ``WRONG_WEIGHT``."""
    pairs = sample_pairs(name, variant, N)
    at, reads, reads_counterfactual = pairs[0].layout, read_positions(pairs, direction), read_positions(pairs, OTHER[direction])
    ids_original, ids_counterfactual = encode([pair.original(direction) for pair in pairs]), encode([pair.counterfactual(direction) for pair in pairs])
    original = one_hot(ids_original, 1.0) * scales(ids_original.shape[1])[:, :, None]
    counterfactual = one_hot(ids_counterfactual, 1.0) * scales(ids_counterfactual.shape[1])[:, :, None]
    t = {key: values.copy() for key, values in t.items()}
    for i in wrong:
        original[i] *= WRONG_SCALE
        counterfactual[i] *= WRONG_SCALE
        for values in t.values():
            values[i, :, at.swap - 1:] = WRONG_WEIGHT
    t["m1"] = np.zeros((N, len(SITES), at.verb))
    t["m1"][:, -1, at.verb - 1] = 1.0
    logits = np.empty((N, len(SITES), at.verb, len(reads), VOCAB_SIZE), np.float32)
    for r, key in enumerate(("m2", "m1", "m0", "mrel")):  # the order of closuregrid.READ_NAMES
        weight = t[key][:, :, :, None]
        logits[:, :, :, r] = (1 - weight) * original[:, None, None, reads[r]] + weight * counterfactual[:, None, None, reads_counterfactual[r]]
    for i in wrong:
        counterfactual[i, -2] = 0.0  # the last prediction of the counterfactual is no longer the gold word
    return score(pairs, direction, PatchedRuns(SITES, tuple(range(1, at.verb + 1)), reads, original, counterfactual, logits))


@pytest.fixture(scope="module")
def c1() -> dict:
    """The record of a reported C1 grid, ``verb_into_adj``, with the cells of :func:`staircase`."""
    return record(synthetic("C1", "bare", VERB_INTO_ADJ, staircase("C1")), 42)


def test_names_and_order():
    assert grid_name("C2", "det", VERB_INTO_ADJ, 99) == "C2_det_verb_into_adj_offset99"
    records = [{"contrast": c, "variant": v, "direction": d, "offset": o} for o in (50, 0) for d in reversed(DIRECTIONS) for v in reversed(VARIANTS)
               for c in reversed(CONTRAST_NAMES)]
    ordered = sorted(records, key=order)
    assert [r["contrast"] for r in ordered[::8]] == list(CONTRAST_NAMES)
    assert [(r["variant"], r["direction"], r["offset"]) for r in ordered[:4]] == [("bare", VERB_INTO_ADJ, 0), ("bare", VERB_INTO_ADJ, 50),
                                                                                    ("bare", ADJ_INTO_VERB, 0), ("bare", ADJ_INTO_VERB, 50)]


def test_plain_makes_json_types():
    assert plain(np.array([[1.23456789, np.nan], [-np.inf, 2]])) == [[1.234568, None], [None, 2.0]]
    assert plain(np.float32(0.5)) == 0.5 and plain(np.nan) is None and plain(1 / 3, None) == 1 / 3


def test_record_holds_the_statistics_of_the_grid(c1):
    grid = synthetic("C1", "bare", VERB_INTO_ADJ, staircase("C1"))
    assert c1 == json.loads(json.dumps(c1, allow_nan=False))  # strict JSON, and nothing but JSON types
    assert (c1["name"], c1["seed"], c1["figure"], c1["arrays"]) == ("C1_bare_verb_into_adj_offset0", 42, "C1_bare_verb_into_adj_offset0.png",
                                                                    "C1_bare_verb_into_adj_offset0.npz")
    assert (c1["n_pairs"], c1["n_kept"], c1["min_kept"], c1["reported"], c1["kept_text"]) == (N, N, 16, True, f"{N} of {N} pairs translated")
    assert c1["site_labels"] == list(SITE_LABELS) and c1["positions"] == [1, 2, 3, 4, 5]
    assert np.allclose(c1["m2"]["mean"], grid.m2_mean, atol=1e-6) and np.allclose(c1["m2"]["std"], grid.m2_std, atol=1e-6)
    assert np.allclose(c1["m2"]["mean"], staircase("C1"), atol=1e-6) and c1["m2"]["verdict"] == grid.m2_verdict.tolist()
    assert [row[4] for row in c1["m2"]["verdict"]] == ["none", "partial", "carries", "carries", "carries"]
    assert np.allclose(c1["m1"]["mean"], grid.m1_mean, atol=1e-6) and c1["m1"]["reported"] and c1["m1"]["not_reported_because"] is None
    assert np.allclose(c1["raw"]["after"]["mean"], grid.raw_after_mean, atol=1e-6) and c1["raw"]["before"] == {"mean": 10.0, "std": 0.0}
    assert c1["m2"]["ld_original"] == {"mean": -10.0, "std": 0.0} and c1["m2"]["ld_counterfactual"] == {"mean": 10.0, "std": 0.0}
    assert c1["m1"]["d_original"]["mean"] > 0 > c1["m1"]["d_counterfactual"]["mean"]  # a verb is due in the adjective sentence
    assert c1["roles"]["names"] == list(ROLES) and c1["roles"]["before"] == [1.0, 0.0, 0.0]
    assert np.allclose(c1["roles"]["after"], grid.role_rates) and c1["flip_rate"] == c1["roles"]["after"][1]
    assert [row[4] for row in c1["flip_rate"]] == [0.0, 0.0, 1.0, 1.0, 1.0]  # the top prediction flips where t > 0.5
    assert "second" not in c1 and c1["original"] == "adjective sentence" and c1["counterfactual"] == "verb sentence"
    # the control and the relativizer measurement: mean, std and the unpatched values, and no verdict
    for key, values in (("m0", grid.m0_mean), ("mrel", grid.mrel_mean)):
        assert sorted(c1[key]) == ["ld_counterfactual", "ld_original", "mean", "std"], key
        assert np.allclose(c1[key]["mean"], values, atol=1e-6) and np.allclose(c1[key]["mean"], staircase("C1"), atol=1e-6), key
        assert c1[key]["ld_original"] == {"mean": -10.0, "std": 0.0} and c1[key]["ld_counterfactual"] == {"mean": 10.0, "std": 0.0}, key
    assert np.allclose(c1["m0"]["std"], grid.m0_std, atol=1e-6) and np.allclose(c1["mrel"]["std"], grid.mrel_std, atol=1e-6)
    # the top prediction is one of the two gold words everywhere: no other word to name
    other = c1["other_words"]
    assert sorted(other) == ["max_words", "min_share", "rates", "tags", "words"] and (other["min_share"], other["max_words"]) == (0.05, 3)
    assert other["tags"] == list(OTHER_TAGS) and other["rates"] == [[[0.0] * 5] * 5] * 6 and other["words"] == [[[]] * 5] * 5


def test_record_and_tables_keep_the_measurements_apart_and_take_the_kept_pairs():
    """A C4 grid in ``adj_into_verb`` (the three reading positions of the original are 10, 9 and 11, the counterfactual's
    12, 10 and 12), with pair 2 not kept. Each number of the record is compared with the one computed here from the
    weights and the scales: the right measurement, over the kept pairs, with the population standard deviation."""
    t = weights("C4")
    grid = mixed("C4", "bare", ADJ_INTO_VERB, t, wrong=(2,))
    rec = record(grid, 42)
    kept = np.array([i for i in range(N) if i != 2])
    assert grid.keep.tolist() == [i != 2 for i in range(N)] and rec["n_kept"] == N - 1 and rec["reported"]
    at = rec["layout"]
    reads = {"m2": (10, 12), "m0": (9, 10), "mrel": (11, 12)}  # (verb sentence, adjective sentence), counted in test_closuregrid.READS
    assert {key: (at[a], at[b]) for key, (a, b) in (("m2", ("read", "read_counterfactual")), ("m0", ("read_m0", "read_m0_counterfactual")),
                                                     ("mrel", ("read_rel", "read_rel_counterfactual")))} == reads
    scale_original, scale_counterfactual = scales(2 * at["n_original"] + 2), scales(2 * at["n_counterfactual"] + 2)
    expected = {}
    for key, (read, read_counterfactual) in reads.items():
        # the verb sentence prefers its own next word (LD positive), the adjective sentence its own (LD negative)
        ld_original, ld_counterfactual = scale_original[kept, read], -scale_counterfactual[kept, read_counterfactual]
        values = t[key][kept]
        expected[key] = (values.mean(0), values.std(0))
        assert np.allclose(rec[key]["mean"], values.mean(0), atol=2e-5) and np.allclose(rec[key]["std"], values.std(0), atol=2e-5), key
        assert rec[key]["ld_original"]["mean"] == pytest.approx(ld_original.mean(), abs=1e-5), key
        assert rec[key]["ld_original"]["std"] == pytest.approx(ld_original.std(), abs=1e-5), key
        assert rec[key]["ld_counterfactual"]["mean"] == pytest.approx(ld_counterfactual.mean(), abs=1e-5), key
        assert rec[key]["ld_counterfactual"]["std"] == pytest.approx(ld_counterfactual.std(), abs=1e-5), key
        assert abs(ld_original.std() - ld_original.std(ddof=1)) > 0.01 and abs(ld_original.mean() - scale_original[:, read].mean()) > 0.01
        if key == "m2":  # the raw difference is in the original's favour: +LD in adj_into_verb
            raw = (1 - values) * ld_original[:, None, None] + values * ld_counterfactual[:, None, None]
            assert np.allclose(rec["raw"]["after"]["mean"], raw.mean(0), atol=1e-4) and np.allclose(rec["raw"]["after"]["std"], raw.std(0), atol=1e-4)
            assert rec["raw"]["before"]["mean"] == pytest.approx(ld_original.mean(), abs=1e-5)
            assert rec["raw"]["before"]["std"] == pytest.approx(ld_original.std(), abs=1e-5)
            assert np.abs(raw.std(0) - values.std(0)).max() > 0.1  # so the test tells the two standard deviations apart
    # the three measurements and their unpatched values are three different sets of numbers
    for a, b in (("m2", "m0"), ("m2", "mrel"), ("m0", "mrel")):
        assert np.abs(np.array(rec[a]["mean"]) - rec[b]["mean"]).max() > 0.05 and np.abs(np.array(rec[a]["std"]) - rec[b]["std"]).max() > 0.002
        assert abs(rec[a]["ld_original"]["mean"] - rec[b]["ld_original"]["mean"]) > 0.4
    assert np.abs(expected["m2"][0] - grid.m2.mean(0)).max() > 0.1  # the pair that is not kept would move the mean

    def text(key: str, site: int, position: int) -> str:
        return f"{expected[key][0][site, position - 1]:.2f} ± {expected[key][1][site, position - 1]:.2f}"

    # the tables: each column has its own measurement (the columns are positions 5, 6 and 7; the rows the sites from the top)
    table = [[cell.strip() for cell in line.strip("|").split("|")] for line in compact_table(rec).splitlines()[2:]]
    for row, site in zip(table, reversed(range(5))):
        assert row[1:4] == [text("m2", site, position) for position in (5, 6, 7)], site
        assert row[4:7] == [text("m0", site, position) for position in (5, 6, 7)], site
        assert row[4:7] != [text("mrel", site, position) for position in (5, 6, 7)] and row[4:7] != row[1:4], site
    table = [[cell.strip() for cell in line.strip("|").split("|")] for line in relativizer_table(rec).splitlines()[2:]]
    for row, site in zip(table, reversed(range(5))):
        assert row[1:] == [text("mrel", site, position) for position in (5, 6, 7)], site
    # the section names each measurement's own positions and its own unpatched values
    section = grid_section(rec)

    def unpatched(key: str) -> str:
        return (f"{rec[key]['ld_original']['mean']:+.2f} ± {rec[key]['ld_original']['std']:.2f} in the original, "
                f"{rec[key]['ld_counterfactual']['mean']:+.2f} ± {rec[key]['ld_counterfactual']['std']:.2f} in the counterfactual.")

    assert len({unpatched(key) for key in reads}) == 3
    for expected_text in (
            "- M2 is read at position 10 of the original, where the noun (`tiger` in pair 0) has just been written (the counterfactual's own value "
            f"at its position 12). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: {unpatched('m2')}",
            "- M0, the control, is read at position 9 of the original (the counterfactual's own value at its position 10). Unpatched "
            f"`LD = logit(noun) - logit(adjective)`: {unpatched('m0')}",
            "is read at position 11 of the original (the counterfactual's own value at its position 12). Unpatched "
            f"`LD = logit(relativizer) - logit(shared verb)`: {unpatched('mrel')}",
            "- Kept: 19 of 20 pairs translated (original 20, counterfactual 19)."):
        assert expected_text in section, expected_text


def test_record_names_the_other_words():
    """A grid in which the top prediction after a patch at the shared verb is, in half of the pairs, the pair's own
    relativizer and, in the other half, ``<pad>``."""
    pairs = sample_pairs("C1", "bare", N)
    at, reads = pairs[0].layout, read_positions(pairs, VERB_INTO_ADJ)
    original, counterfactual = one_hot(encode([p.adjective for p in pairs])), one_hot(encode([p.verb for p in pairs]))
    logits = np.broadcast_to(original[:, None, None, list(reads)], (N, len(SITES), at.verb, len(reads), VOCAB_SIZE)).copy()
    relativizers = [pair.layout.relativizer for pair in pairs]
    assert sorted(set(relativizers)) == ["which", "who"]
    for i in range(N):
        logits[i, :, at.verb - 1, 0, VOCAB.id(relativizers[i] if i < N // 2 else "<pad>")] = 50.0
    rec = record(score(pairs, VERB_INTO_ADJ, PatchedRuns(SITES, tuple(range(1, at.verb + 1)), reads, original, counterfactual, logits)), 42)
    other = rec["other_words"]
    which, who = relativizers[:N // 2].count("which") / N, relativizers[:N // 2].count("who") / N
    assert [row[4] for row in rec["roles"]["after"][2]] == [1.0] * 5 and [row[3] for row in rec["roles"]["after"][2]] == [0.0] * 5
    assert [other["rates"][OTHER_TAGS.index(tag)][2][4] for tag in OTHER_TAGS] == [0.5, 0.0, 0.0, 0.0, 0.5, 0.0]
    assert other["words"][2][3] == [] and other["words"][2][4][0] == {"word": "<pad>", "share": 0.5, "tag": "absent"}
    assert sorted((word["word"], word["share"], word["tag"]) for word in other["words"][2][4][1:]) == sorted(
        [("which", which, "relativizer"), ("who", who, "relativizer")])
    lines = other_words_lines(rec)
    assert len(lines) == 5 and [line.split(" at ")[0] for line in lines] == ["- Layer 3", "- Layer 2", "- Layer 1", "- Layer 0", "- Embedding"]
    assert lines[0].startswith("- Layer 3 at 5 (shared verb), 1.00: ") and "Most frequent: `<pad>` 0.50 (a word absent from the original), `" in lines[0]
    assert "a relativizer of the original's sentence 0.50" in lines[0] and "a word absent from the original 0.50" in lines[0]
    assert lines[0].endswith(" (a relativizer of the original's sentence).")
    section = grid_section(rec)
    assert "and the most frequent ones:\n\n- Layer 3 at 5 (shared verb), 1.00: " in section and all(line in section for line in lines)


@pytest.mark.parametrize("name", CONTRAST_NAMES)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_record_layout_and_pair_0(name, variant, direction):
    """The positions of a record index pair 0's tokens: the M2 position of each run predicts that run's gold word."""
    grid = blank_grid(name, variant, direction, offset=50)
    rec = record(grid, 44)
    at, pair, layout = grid.pairs[0].layout, rec["pair0"], rec["layout"]
    original, counterfactual = pair["original"]["tokens"], pair["counterfactual"]["tokens"]
    assert (rec["contrast"], rec["variant"], rec["direction"], rec["offset"], rec["seed"]) == (name, variant, direction, 50, 44)
    assert original[0] == counterfactual[0] == "<bos>" and original[layout["n_original"] + 1] == counterfactual[layout["n_counterfactual"] + 1] == "<sep>"
    assert original[1:layout["n_original"] + 1] == pair["original"]["head_initial"] and original[layout["n_original"] + 2:] == pair["original"]["head_final"]
    assert original[layout["read"] + 1] == pair["gold_original"] and counterfactual[layout["read_counterfactual"] + 1] == pair["gold_counterfactual"]
    assert {pair["gold_original"], pair["gold_counterfactual"]} == {pair["shared_verb"], pair["swapped_verb"]}
    assert original[layout["read"]] == counterfactual[layout["read_counterfactual"]] == pair["noun"] == at.noun  # the noun has just been written
    assert sorted(layout) == sorted(["swap", "verb", "j", "n_original", "n_counterfactual", "read", "read_counterfactual", "read_m1", "read_m0",
                                     "read_m0_counterfactual", "read_rel", "read_rel_counterfactual"])
    assert {original[layout["read_m0"] + 1], counterfactual[layout["read_m0_counterfactual"] + 1]} == {pair["adjective"], pair["noun"]}
    assert {original[layout["read_rel"] + 1], counterfactual[layout["read_rel_counterfactual"] + 1]} == {pair["shared_verb"], pair["relativizer"]}
    assert original[:layout["read_m0"] + 1][layout["n_original"] + 1:] == counterfactual[:layout["read_m0_counterfactual"] + 1][
        layout["n_counterfactual"] + 1:]  # up to the M0 position the two sentences have been given the same head-final words
    assert original[layout["verb"]] == counterfactual[layout["verb"]] == pair["shared_verb"] and layout["read_m1"] == layout["verb"] == rec["positions"][-1]
    assert {original[layout["swap"]], counterfactual[layout["swap"]]} == {pair["adjective"], pair["swapped_verb"]}
    assert [o == c for o, c in zip(original[1:layout["verb"] + 1], counterfactual[1:])].count(False) == 1  # one word differs up to the shared verb
    assert layout["read_rel"] == layout["n_original"] + 1 + layout["j"] and layout["read_rel_counterfactual"] == layout["n_counterfactual"] + 1 + layout["j"]
    assert layout["read_m0"] == layout["n_original"] + layout["j"] - 1 and layout["read_m0_counterfactual"] == layout["n_counterfactual"] + layout["j"] - 1
    if direction == ADJ_INTO_VERB:
        assert (layout["read"], layout["read_counterfactual"]) == (at.m2_verb, at.m2_adjective) == (layout["read_rel"] - 1, layout["read_rel_counterfactual"])
        assert (rec["original"], pair["gold_original"]) == ("verb sentence", pair["swapped_verb"])
    else:
        assert (layout["read"], layout["read_counterfactual"]) == (at.m2_adjective, at.m2_verb) == (layout["read_rel"], layout["read_rel_counterfactual"] - 1)
        assert (rec["original"], pair["gold_original"]) == ("adjective sentence", pair["shared_verb"])
    assert "read_second" not in layout and "second" not in rec
    assert rec["m1"]["reported"] == (name in M1_CONTRASTS) and rec["m1"]["not_reported_because"] == M1_NOT_REPORTED.get(name)
    assert (rec["closes_adjective"], rec["frame_adjective"], rec["trained_verb"]) == {"C1": ("relative clause 1", "F005", False), "C5": (
        "relative clause 2", "F050", True)}.get(name, (rec["closes_adjective"], rec["frame_adjective"], rec["trained_verb"]))
    json.dumps(rec, allow_nan=False)


def test_record_of_a_grid_that_is_not_reported_has_no_statistics():
    rec = record(synthetic("C1", "bare", ADJ_INTO_VERB, 0.7, wrong=(0, 1, 2, 3, 4)), 45)
    assert (rec["n_kept"], rec["reported"], rec["kept_text"]) == (15, False, "15 of 20 pairs translated")
    assert (rec["n_translated_original"], rec["n_translated_counterfactual"], rec["pair0"]["kept"]) == (20, 15, False)
    blank = [[None] * 5] * 5
    for values in (rec["m2"]["mean"], rec["m2"]["std"], rec["m1"]["mean"], rec["m1"]["std"], rec["m0"]["mean"], rec["m0"]["std"], rec["mrel"]["mean"],
                   rec["mrel"]["std"], rec["raw"]["after"]["mean"], rec["flip_rate"], *rec["roles"]["after"], *rec["other_words"]["rates"],
                   rec["other_words"]["words"]):
        assert values == blank
    assert rec["m2"]["verdict"] == [["not reported"] * 5] * 5 == rec["m1"]["verdict"] and rec["roles"]["before"] == [None] * 3
    assert rec["raw"]["before"] == rec["m0"]["ld_original"] == rec["m2"]["ld_original"] == rec["m1"]["d_counterfactual"] == {"mean": None, "std": None}
    assert rec["mrel"]["ld_counterfactual"] == {"mean": None, "std": None}
    assert rec["checks"] == {"m2_before_swap": None, "m0_before_swap": None, "m1_before_swap": None, "mrel_before_swap": None,
                             "m1_last_site_at_verb": None} and check_passes(rec) is None
    assert rec["pair0"]["original"]["tokens"][rec["layout"]["read"] + 1] == rec["pair0"]["swapped_verb"]  # the sentences and the layout stay


def test_m1_exists_where_the_design_has_it_and_the_other_measurements_everywhere():
    c4 = record(synthetic("C4", "det", ADJ_INTO_VERB, 0.25), 42)
    assert not c4["m1"]["reported"] and c4["m1"]["mean"] == [[None] * 9] * 5 and c4["m1"]["verdict"] == [["not reported"] * 9] * 5
    assert c4["m1"]["d_original"] == {"mean": None, "std": None} and c4["checks"]["m1_before_swap"] is None
    assert np.allclose(c4["m2"]["mean"], 0.25, atol=1e-6) and c4["reported"]
    assert np.allclose(c4["m0"]["mean"], 0.25, atol=1e-6) and np.allclose(c4["mrel"]["mean"], 0.25, atol=1e-6)
    # one-hot logits of scale 10. The original is the verb sentence: at its M2 position the swapped verb is due, at its M0 position the noun,
    # at its relativizer position the relativizer. The patched run has 10 (1 - t) on that word and 10 t on the counterfactual's.
    for key in ("m2", "m0", "mrel"):
        assert c4[key]["ld_original"] == {"mean": 10.0, "std": 0.0} and c4[key]["ld_counterfactual"] == {"mean": -10.0, "std": 0.0}, key
    assert c4["raw"]["before"] == {"mean": 10.0, "std": 0.0} and np.allclose(c4["raw"]["after"]["mean"], 5.0, atol=1e-5)
    forward = record(synthetic("C4", "det", VERB_INTO_ADJ, 0.25), 42)
    assert forward["m2"]["ld_original"] == {"mean": -10.0, "std": 0.0} and np.allclose(forward["raw"]["after"]["mean"], 5.0, atol=1e-5)
    assert (c4["layout"]["read"], c4["layout"]["read_counterfactual"]) == (14, 16) == (forward["layout"]["read_counterfactual"], forward["layout"]["read"])


def test_construction_checks(c1):
    assert c1["checks"]["m2_before_swap"] == 0.0 == c1["checks"]["m1_before_swap"] and np.allclose(c1["checks"]["m1_last_site_at_verb"], 1.0, atol=1e-6)
    assert c1["checks"]["m0_before_swap"] == 0.0 == c1["checks"]["mrel_before_swap"] and BEFORE_SWAP == ("m2", "m0", "m1", "mrel")
    assert list(c1["checks"]) == ["m2_before_swap", "m0_before_swap", "m1_before_swap", "mrel_before_swap", "m1_last_site_at_verb"]
    assert check_passes(c1) is True
    leaking = staircase("C1")
    leaking[2, 0] = 0.01  # a cell before the swapped word that is not 0
    assert check_passes(record(synthetic("C1", "bare", VERB_INTO_ADJ, leaking), 42)) is False
    top = staircase("C1")
    top[4, 4] = 0.0  # M1 at the shared verb after the last layer is not 1
    rec = record(synthetic("C1", "bare", VERB_INTO_ADJ, top), 42)
    assert rec["checks"]["m2_before_swap"] == 0.0 and check_passes(rec) is False
    # every column before the swapped word is checked, the one next to it as well (in C1 the swapped word is at 3: positions 1 and 2)
    for name, key in (("m2", "m2"), ("m0", "m0"), ("mrel", "mrel")):
        for position in (1, 2):
            t = weights("C1")
            assert mixed("C1", "bare", VERB_INTO_ADJ, t).swap == 3 and not t[name][:, :, :2].any()
            t[name][7, 1, position - 1] = 0.01  # one pair, after Layer 0
            leaking = record(mixed("C1", "bare", VERB_INTO_ADJ, t), 42)
            assert leaking["checks"][f"{key}_before_swap"] == pytest.approx(0.01, abs=1e-5) and check_passes(leaking) is False, (name, position)
            assert [leaking["checks"][f"{other}_before_swap"] for other in BEFORE_SWAP if other != key] == [0.0] * 3, (name, position)
    assert check_passes(record(mixed("C1", "bare", VERB_INTO_ADJ, weights("C1")), 42)) is True
    # the checks are of the kept pairs: a pair that is not kept does not enter them, whatever its cells hold
    t = weights("C1")
    for values in t.values():
        values[4, :, :2] = 0.7
    dropped = record(mixed("C1", "bare", VERB_INTO_ADJ, t, wrong=(4,)), 42)
    assert dropped["n_kept"] == N - 1 and check_passes(dropped) is True and dropped["checks"]["m2_before_swap"] == 0.0 == dropped["checks"]["m0_before_swap"]
    assert check_passes(record(mixed("C1", "bare", VERB_INTO_ADJ, t), 42)) is False  # the same cells in a kept pair fail
    c4 = record(synthetic("C4", "bare", VERB_INTO_ADJ, staircase("C4")), 42)  # without M1 only the cells before the swap are checked
    assert c4["checks"]["m1_last_site_at_verb"] is None and check_passes(c4) is True
    for name in BEFORE_SWAP:  # each of the four measurements is checked before the swapped word
        assert check_passes({**c1, "checks": {**c1["checks"], f"{name}_before_swap": None}}) is False, name  # a value that is not a number fails
        assert check_passes({**c1, "checks": {**c1["checks"], f"{name}_before_swap": CHECK_TOLERANCE * 2}}) is False, name
        assert check_passes({**c1, "checks": {**c1["checks"], f"{name}_before_swap": CHECK_TOLERANCE / 2}}) is True, name
    assert check_passes({**c4, "checks": {**c4["checks"], "m0_before_swap": 0.5}}) is False
    text = checks_table([c1, rec, record(blank_grid("C5", "det", VERB_INTO_ADJ), 42)])
    assert text.splitlines()[0] == "2 of 3 grids are reported; **1 fail a check** (tolerance 0.001): C1_bare_verb_into_adj_offset0."
    assert text.splitlines()[2] == (
        "| Grid | Largest absolute M2 before the swapped word | Largest absolute M0 before the swapped word | Largest absolute M1 before the swapped "
        "word | Largest absolute relativizer measurement before the swapped word | M1 at the shared verb after Layer 3, smallest to largest | Passes |")
    assert "| C1, bare, verb_into_adj, offset 0 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000000 to 1.000000 | yes |" in text
    assert "| C5, det, verb_into_adj, offset 0 | – | – | – | – | – | not reported |" in text and "| **NO** |" in text


def test_save_arrays_keeps_every_pair_and_gives_back_the_statistics(tmp_path, c1):
    grid = synthetic("C1", "bare", ADJ_INTO_VERB, staircase("C1"), wrong=(3,))
    with np.load(save_arrays(grid, tmp_path / "deep" / "grid.npz")) as stored:
        arrays = {name: stored[name] for name in stored.files}
    assert set(grid.arrays()) < set(arrays) and arrays["m2"].shape == (N, 5, 5) and arrays["m2"].dtype == np.float32
    assert arrays["keep"].dtype == bool and arrays["keep"].sum() == N - 1 and not arrays["keep"][3] and arrays["role_after"].dtype == np.int8
    assert np.allclose(arrays["m2"][arrays["keep"]].mean(0), grid.m2_mean, atol=1e-6)  # the mean over the kept pairs is the grid's
    assert np.allclose(arrays["m2"][arrays["keep"]].std(0), grid.m2_std, atol=1e-6) and np.array_equal(arrays["role_after"], grid.role_after)
    assert arrays["tokens_original"].shape == (N, 14) and tuple(arrays["tokens_original"][0]) == grid.tokens_original[0]
    assert tuple(arrays["tokens_counterfactual"][7]) == grid.tokens_counterfactual[7] and list(arrays["site_labels"]) == list(SITE_LABELS)
    assert [int(arrays[name]) for name in ("swap", "verb", "j", "read", "read_counterfactual", "read_m0", "read_m0_counterfactual", "read_rel",
                                           "read_rel_counterfactual", "offset")] == [3, 5, 2, 8, 9, 7, 7, 9, 9, 0]
    assert not [name for name in arrays if "second" in name]
    for name in ("m0", "mrel", "ld0", "ldrel", "ld", "raw_after"):
        assert arrays[name].shape == (N, 5, 5) and arrays[name].dtype == np.float32, name
    for name in ("ld_original", "ld_counterfactual", "ld0_original", "ld0_counterfactual", "ldrel_original", "ldrel_counterfactual", "raw_before"):
        assert arrays[name].shape == (N,), name
    # the top prediction of every pair and cell, as a token id that `vocab` turns into the word
    assert arrays["top_after"].shape == (N, 5, 5) and arrays["top_after"].dtype == np.int16 == arrays["top_before"].dtype and arrays["top_before"].shape == (N,)
    assert list(arrays["vocab"]) == list(VOCAB.tokens) and list(arrays["roles"]) == list(ROLES) and list(arrays["other_tags"]) == list(OTHER_TAGS)
    words = arrays["vocab"][arrays["top_after"]]
    assert list(words[:, 0, 0]) == [pair.layout.swapped_verb for pair in grid.pairs]            # t = 0: the original's gold word
    assert list(words[:, 4, 4]) == [pair.layout.shared_verb for pair in grid.pairs]             # t = 1: the counterfactual's
    assert list(arrays["vocab"][arrays["top_before"]]) == [pair.layout.swapped_verb for pair in grid.pairs]
    assert arrays["tag_after"].dtype == np.int8 and (arrays["tag_after"] == -1).all() and np.array_equal(arrays["top_after"], grid.top_after)
    with np.load(save_arrays(synthetic("C4", "bare", VERB_INTO_ADJ), tmp_path / "c4.npz")) as stored:
        assert np.isnan(stored["m1"]).all() and (int(stored["read"]), int(stored["read_counterfactual"])) == (12, 10)


def test_write_and_read_grids(tmp_path, c1):
    records = [record(blank_grid("C5", "det", ADJ_INTO_VERB, 99), 42), c1, record(blank_grid("C1", "bare", VERB_INTO_ADJ, 50), 42)]
    path = write_grids(tmp_path / "seed42" / "grids.json", 42, records)
    stored = json.loads(path.read_text())
    assert {key: stored[key] for key in ("experiment", "seed", "step", "carries", "partial", "min_kept")} == {
        "experiment": "exp5", "seed": 42, "step": 75_000, "carries": 0.5, "partial": 0.2, "min_kept": 16}
    assert stored["roles"] == list(ROLES) and stored["site_labels"] == list(SITE_LABELS)
    assert list(stored["grids"]) == ["C1_bare_verb_into_adj_offset0", "C1_bare_verb_into_adj_offset50", "C5_det_adj_into_verb_offset99"]
    assert len(path.read_text().splitlines()) == 1 + 3 + 1 and "NaN" not in path.read_text()  # one line per grid
    assert read_grids(path, 42) == stored["grids"] == read_grids(path) and read_grids(path)["C1_bare_verb_into_adj_offset0"] == c1
    with pytest.raises(ValueError, match="seed 42, not of seed 43"):
        read_grids(path, 43)
    with pytest.raises(AssertionError):
        write_grids(tmp_path / "other.json", 43, records)
    assert read_grids(tmp_path / "missing.json", 42) == {}
    assert sorted(found.name for found in path.parent.iterdir()) == ["grids.json"]  # written beside the file first, then moved: nothing is left


def test_write_grids_that_fails_leaves_the_earlier_file_whole(tmp_path, c1):
    path = write_grids(tmp_path / "grids.json", 42, [c1])
    before = path.read_text()
    broken = {**record(blank_grid("C5", "det", ADJ_INTO_VERB, 99), 42), "flip_rate": float("nan")}  # not strict JSON
    with pytest.raises(ValueError):
        write_grids(path, 42, [c1, broken])
    assert path.read_text() == before and list(read_grids(path, 42)) == ["C1_bare_verb_into_adj_offset0"]


def test_title_and_panels(c1):
    assert title(c1) == ("Residual Stream Patching, C1 verb_into_adj, bare, offset 0, seed 42: 20 of 20 pairs translated\n"
                         "M2 read at position 9 of the original, after the noun \"dog\"; pair 0: \"kicks\" (counterfactual) vs. \"touches\" (original)")
    assert [key for key, _ in panels(c1)] == ["m2", "m1", "m0"] and panels(c1)[1][1] == "M1, read at the shared verb (position 5)"
    assert panels(c1)[0][1] == "M2 (primary), read at position 9" and panels(c1)[2][1] == "M0 (control), read at position 7"
    c5 = record(blank_grid("C5", "det", ADJ_INTO_VERB, 99), 46)
    assert [key for key, _ in panels(c5)] == ["m2", "m0"] and panels(c5)[0][1] == f"M2 (primary), read at position {c5['layout']['read']}"
    assert c5["layout"]["read"] == 18 and panels(c5)[1][1] == "M0 (control), read at position 17"
    assert not [text for rec in (c1, c5) for _, text in panels(rec) if "relativizer" in text]  # the relativizer measurement has no panel
    lines = title(c5).splitlines()
    assert lines[0] == "Residual Stream Patching, C5 adj_into_verb, det, offset 99, seed 46: 0 of 64 pairs translated"
    assert lines[2] == "M1 is not reported: the verb sentence ends at the shared verb, and <sep> is not in the training loss"
    assert lines[1] == (f"M2 read at position 18 of the original, after the noun \"{c5['pair0']['noun']}\"; pair 0: "
                        f"\"{c5['pair0']['shared_verb']}\" (counterfactual) vs. \"{c5['pair0']['swapped_verb']}\" (original)")


def test_draw_writes_a_png_for_every_kind_of_grid(tmp_path, c1):
    """Three panels where M1 is reported (M2, M1 and the smaller control M0), two otherwise; a grid that is not reported
    is drawn blank, without an error; so is a cell without a number."""
    two = Image.open(draw(c1, tmp_path / "figures" / "c1.png")).convert("RGB")
    one = Image.open(draw(record(synthetic("C4", "bare", ADJ_INTO_VERB, staircase("C4")), 42), tmp_path / "c4.png")).convert("RGB")
    blank = Image.open(draw(record(blank_grid("C1", "bare", VERB_INTO_ADJ), 45), tmp_path / "blank.png")).convert("RGB")
    assert two.size == blank.size and two.size[0] > 1500 and one.size[0] > 1500 and not (tmp_path / "figures" / "c1.pdf").exists()

    def has(image: Image.Image, colour: str) -> bool:
        wanted = tuple(int(colour[k:k + 2], 16) for k in (1, 3, 5))
        return any(pixel == wanted for _, pixel in image.getcolors(maxcolors=1 << 24))

    dark, grey = "#0d366b", "#f0efec"  # the colour of 1 on the heat map, and the grey of a panel that is not reported
    assert has(two, dark) and not has(two, grey) and has(one, dark)
    assert has(blank, grey) and has(blank, dark)  # the colour bar is still there
    assert len(blank.getcolors(maxcolors=1 << 24)) < len(two.getcolors(maxcolors=1 << 24))
    hole = json.loads(json.dumps(c1))
    hole["m2"]["mean"][2][3] = hole["m2"]["std"][2][3] = None
    hole["m1"]["mean"][0][0], hole["m1"]["mean"][4][1] = -0.8, 1.7  # outside 0 .. 1: the colour is clipped, the number is not
    assert has(Image.open(draw(hole, tmp_path / "hole.png")).convert("RGB"), grey)


def test_cells_and_compact_table(c1):
    assert cells_with(c1, "m2", "carries") == [(3, label, 1.0, 0.0) for label in SITE_LABELS] + [(5, label, m, 0.0) for label, m in zip(
        SITE_LABELS[2:], (0.6, 1.0, 1.0))]
    assert cells_with(c1, "m2", "partial") == [(5, "Layer 0", 0.3, 0.0)]
    assert cells_text(c1, "m2", "partial") == "position 5 (shared verb): Layer 0 0.30 ± 0.00"
    assert cells_text(c1, "m2", "carries").startswith("position 3 (swapped word): Embedding 1.00 ± 0.00, Layer 0 1.00 ± 0.00,")
    assert cells_text(record(synthetic("C1", "bare", VERB_INTO_ADJ, 0.0), 42), "m1", "carries") == "none"
    table = compact_table(c1).splitlines()
    assert table[0] == ("| Site | M2 at 3 (swapped word) | M2 at 4 | M2 at 5 (shared verb) | M1 at 3 (swapped word) | M1 at 4 | M1 at 5 (shared verb) | "
                        "M0 at 3 (swapped word) | M0 at 4 | M0 at 5 (shared verb) | Flip rate at 5 |")
    assert columns_shown(c1) == [2, 3, 4] and table[4].split(" | ")[7:10] == ["1.00 ± 0.00", "0.00 ± 0.00", "0.60 ± 0.00"]  # M0 of Layer 1
    assert [line.split(" | ")[0] for line in table[2:]] == ["| Layer 3", "| Layer 2", "| Layer 1", "| Layer 0", "| Embedding"]  # top to bottom
    assert table[4].split(" | ")[1:4] == ["1.00 ± 0.00", "0.00 ± 0.00", "0.60 ± 0.00"] and table[4].endswith("| 1.00 |")
    assert table[5].split(" | ")[3] == "0.30 ± 0.00" and table[5].endswith("| 0.00 |")
    reverse = compact_table(record(synthetic("C4", "bare", ADJ_INTO_VERB, staircase("C4")), 42)).splitlines()
    assert reverse[0] == ("| Site | M2 at 5 (swapped word) | M2 at 6 | M2 at 7 (shared verb) | M0 at 5 (swapped word) | M0 at 6 | M0 at 7 (shared verb) | "
                          "Flip rate at 7 |")
    assert reverse[2].endswith("| 1.00 ± 0.00 | 1.00 |") and reverse[6].endswith("| 0.00 ± 0.00 | 0.00 |")  # Layer 3 (t = 1), Embedding (t = 0)
    assert "Second number" not in "\n".join(reverse) and "elativizer" not in "\n".join(table)


def test_relativizer_table_has_the_means_and_no_verdict(c1):
    table = relativizer_table(c1).splitlines()
    assert table[0] == "| Site | Relativizer measurement at 3 (swapped word) | at 4 | at 5 (shared verb) |" and len(table) == 7
    assert [line.split(" | ")[0] for line in table[2:]] == ["| Layer 3", "| Layer 2", "| Layer 1", "| Layer 0", "| Embedding"]
    assert table[4] == "| Layer 1 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.60 ± 0.00 |" and table[5] == "| Layer 0 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.30 ± 0.00 |"
    changed = json.loads(json.dumps(c1))
    changed["mrel"]["mean"][1][4], changed["mrel"]["std"][1][4] = 0.3123, 0.118  # the numbers are those of the record's `mrel`
    assert relativizer_table(changed).splitlines()[5] == "| Layer 0 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.31 ± 0.12 |"
    assert "carries" not in "\n".join(table) and "partial" not in "\n".join(table)


def test_predictions_table_has_the_raw_difference_and_the_three_rates_after_the_patch(c1):
    """One-hot logits of scale 10 mixed with weight t: the original's gold word has 10 (1 - t) and the counterfactual's
    10 t, so the raw difference in the original's favour is 10 - 20 t and the top prediction flips where t > 0.5."""
    table = predictions_table(c1).splitlines()
    assert table[0] == ("| Site | Raw difference at 3 (swapped word) | Raw difference at 4 | Raw difference at 5 (shared verb) | "
                        "Top prediction at 3 (swapped word) | Top prediction at 4 | Top prediction at 5 (shared verb) |")
    assert [line.split(" | ")[0] for line in table[2:]] == ["| Layer 3", "| Layer 2", "| Layer 1", "| Layer 0", "| Embedding"] and len(table) == 7
    cells = {line.split(" | ")[0][2:]: [cell.strip(" |") for cell in line.split(" | ")[1:]] for line in table[2:]}
    flipped, kept = "0.00 / 1.00 / 0.00", "1.00 / 0.00 / 0.00"
    assert cells["Layer 3"] == ["-10.00 ± 0.00", "+10.00 ± 0.00", "-10.00 ± 0.00", flipped, kept, flipped]      # t = 1, 0, 1
    assert cells["Layer 1"] == ["-10.00 ± 0.00", "+10.00 ± 0.00", "-2.00 ± 0.00", flipped, kept, flipped]       # t = 1, 0, 0.6
    assert cells["Layer 0"] == ["-10.00 ± 0.00", "+10.00 ± 0.00", "+4.00 ± 0.00", flipped, kept, kept]          # t = 1, 0, 0.3
    assert cells["Embedding"] == ["-10.00 ± 0.00", "+10.00 ± 0.00", "+10.00 ± 0.00", flipped, kept, kept]       # t = 1, 0, 0
    # the numbers are those of the record: the raw difference after the patch and the rates in the order of config.ROLES
    mixed = json.loads(json.dumps(c1))
    for role, rate in enumerate((0.5, 0.3, 0.2)):
        mixed["roles"]["after"][role][2][2] = rate  # Layer 1 at the swapped word
    mixed["raw"]["after"]["mean"][2][2], mixed["raw"]["after"]["std"][2][2] = 1.234, 0.5
    row = [cell.strip(" |") for cell in predictions_table(mixed).splitlines()[4].split(" | ")]
    assert row[0] == "Layer 1" and row[1] == "+1.23 ± 0.50" and row[4] == "0.50 / 0.30 / 0.20" and row[5:] == [kept, flipped]
    assert rates_text([row[2][4] for row in c1["roles"]["after"]]) == flipped and rates_text([None, 0.0, 0.0]) == "–"
    reverse = record(synthetic("C4", "bare", ADJ_INTO_VERB, staircase("C4")), 42)  # the raw difference is in the original's favour in both directions
    assert predictions_table(reverse).splitlines()[6].split(" | ")[1:4] == ["-10.00 ± 0.00", "+10.00 ± 0.00", "+10.00 ± 0.00"]
    blank = predictions_table(record(blank_grid("C1", "bare", VERB_INTO_ADJ), 42)).splitlines()
    assert all(line.split(" | ")[1:] == ["–"] * 5 + ["– |"] for line in blank[2:])


def test_grid_section(c1):
    text = grid_section(c1)
    assert text.splitlines()[0] == "#### C1, bare, verb_into_adj" and text.endswith("![C1_bare_verb_into_adj_offset0](C1_bare_verb_into_adj_offset0.png)")
    for expected in ("- Kept: 20 of 20 pairs translated (original 20, counterfactual 20).",
                     "- Pair 0, original (adjective sentence): `iguana who zany dog touches waits` -> `zany dog touches who iguana waits`.",
                     "- Pair 0, counterfactual (verb sentence): `iguana who kicks dog touches tiger` -> `dog kicks who iguana tiger touches`.",
                     "- M2 is read at position 9 of the original, where the noun (`dog` in pair 0) has just been written (the counterfactual's own "
                     "value at its position 8). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: -10.00 ± 0.00 in the original, "
                     "+10.00 ± 0.00 in the counterfactual. Unpatched raw difference in the original's favour: +10.00 ± 0.00. "
                     "Unpatched top prediction at that position (original / counterfactual / other): 1.00 / 0.00 / 0.00.",
                     "- In this direction the swapped verb does not occur in the original: a patch has to bring the identity of that verb as well as "
                     "the clause decision, so a cell at the shared verb that does not carry there does not show that the translation leaves the "
                     "shared verb's position unused.",
                     "After the patch, at position 9 of the original: the raw difference in the original's favour (mean ± std), and the rates of the top "
                     "prediction (original / counterfactual / other).", predictions_table(c1),
                     "- M2 partial (mean at least 0.2, below 0.5): position 5 (shared verb): Layer 0 0.30 ± 0.00.",
                     "- M1 is read at position 5.", "- M1 carries: position 3 (swapped word): Embedding 1.00 ± 0.00, Layer 0 1.00 ± 0.00,",
                     "- M1 partial: ", compact_table(c1),
                     "- M0, the control, is read at position 7 of the original (the counterfactual's own value at its position 7). Unpatched "
                     "`LD = logit(noun) - logit(adjective)`: -10.00 ± 0.00 in the original, +10.00 ± 0.00 in the counterfactual.",
                     "Cells where another word is the top prediction of at least 5% of the kept pairs, with what those words are in their pairs "
                     "(shares of the kept pairs) and the most frequent ones: none.",
                     "The relativizer measurement (the first design's M2; for the record, without verdicts) is read at position 9 of the original "
                     "(the counterfactual's own value at its position 9). Unpatched `LD = logit(relativizer) - logit(shared verb)`: -10.00 ± 0.00 "
                     "in the original, +10.00 ± 0.00 in the counterfactual.", relativizer_table(c1)):
        assert expected in text, expected
    assert "Second number" not in text and "M1 is not reported" not in text and "swapped verb / other" not in text
    assert "M0 carries" not in text and "M0 partial" not in text and "elativizer measurement carries" not in text  # verdicts for M2 and M1 only
    assert LIMIT.startswith("In `verb_into_adj` the swapped verb does not occur in the original") and not LIMIT.endswith(".")
    assert "cannot raise" not in LIMIT and "0.5" not in LIMIT  # what follows from the design, and no number: the numbers are results
    reverse = grid_section(record(synthetic("C5", "bare", ADJ_INTO_VERB, 0.0), 42))
    assert "- M1 is not reported: the verb sentence ends at the shared verb, and `<sep>` is not in the training loss." in reverse
    assert ("- M2 is read at position 12 of the original, where the noun (`jaguar` in pair 0) has just been written (the counterfactual's own value at "
            "its position 14). Unpatched `LD = logit(swapped verb) - logit(shared verb)`: +10.00 ± 0.00 in the original, -10.00 ± 0.00 in the "
            "counterfactual.") in reverse
    assert "- M2 carries (mean at least 0.5): none." in reverse and "M1 carries" not in reverse
    assert "In this direction the swapped verb" not in reverse and "Second number" not in reverse  # the limit is of verb_into_adj only
    assert "After the patch, at position 12 of the original: " in reverse and "| Site | Raw difference at 7 (swapped word) |" in reverse
    assert "is read at position 13 of the original (the counterfactual's own value at its position 14). Unpatched `LD = logit(relativizer)" in reverse
    blank = grid_section(record(synthetic("C1", "bare", VERB_INTO_ADJ, 1.0, wrong=tuple(range(6))), 43))
    assert "Not reported: 14 of 20 pairs translated (original 20, counterfactual 14), fewer than 16." in blank and "| Site |" not in blank
    assert (text.index(compact_table(c1)) < text.index(predictions_table(c1)) < text.index(relativizer_table(c1))
            < text.index("![C1_bare_verb_into_adj_offset0]"))


def test_other_words_lines_name_a_tag_per_word_only_where_the_cell_has_more_than_one(c1):
    assert other_words_lines(c1) == []
    one = json.loads(json.dumps(c1))
    one["roles"]["after"][2][1][4] = 0.4                                      # Layer 0 at the shared verb
    one["other_words"]["rates"][OTHER_TAGS.index("absent")][1][4] = 0.4
    one["other_words"]["words"][1][4] = [{"word": "upsets", "share": 0.1, "tag": "absent"}, {"word": "naps", "share": 0.05, "tag": "absent"}]
    assert other_words_lines(one) == ["- Layer 0 at 5 (shared verb), 0.40: a word absent from the original 0.40. Most frequent: `upsets` 0.10, `naps` 0.05."]
    one["other_words"]["words"][3][0] = [{"word": "who", "share": 0.3, "tag": "relativizer"}]  # before the swapped word: not shown
    assert len(other_words_lines(one)) == 1
    two = json.loads(json.dumps(one))
    two["other_words"]["rates"][OTHER_TAGS.index("noun")][1][4], two["other_words"]["rates"][OTHER_TAGS.index("absent")][1][4] = 0.1, 0.3
    two["other_words"]["words"][1][4][1] = {"word": "dog", "share": 0.05, "tag": "noun"}
    assert other_words_lines(two)[0] == ("- Layer 0 at 5 (shared verb), 0.40: a word absent from the original 0.30, the noun 0.10. Most frequent: "
                                         "`upsets` 0.10 (a word absent from the original), `dog` 0.05 (the noun).")


def test_offsets_are_compared_with_the_main_offset(c1):
    moved = staircase("C1")
    moved[2, 4] -= 0.07  # Layer 1 at the shared verb, at offset 50
    at_50 = record(synthetic("C1", "bare", VERB_INTO_ADJ, moved, offset=50), 42)
    difference = largest_difference(at_50, c1, "m2")
    assert difference[1:] == ("Layer 1", 5) and difference[0] == pytest.approx(0.07, abs=1e-6)
    assert largest_difference(c1, c1, "m2")[0] == 0.0
    blank_99 = record(blank_grid("C1", "bare", VERB_INTO_ADJ, 99, n_pairs=N), 42)
    assert largest_difference(blank_99, c1, "m2") is None and largest_difference(c1, blank_99, "m1") is None
    c4 = record(synthetic("C4", "bare", ADJ_INTO_VERB, 0.25), 42)  # run at offset 0 only, and without M1
    table = offsets_table([at_50, c4, blank_99, c1]).splitlines()
    assert table[0] == "| Grid | Kept at offset 0 | Kept at offset 50 | Kept at offset 99 | M2, offset 50 | M2, offset 99 | M1, offset 50 | M1, offset 99 |"
    assert table[2].startswith("| C1, bare, verb_into_adj | 20/20 | 20/20 | 0/20 | 0.070 (Layer 1, position 5) | – | ") and table[2].endswith(" | – |")
    assert table[3] == "| C4, bare, adj_into_verb | 20/20 | not run | not run | – | – | – | – |" and len(table) == 4
    assert offsets_table([c1, c4]) == "No grid was run at both offset 0 and another offset." == offsets_table([at_50])


def test_summary_page(c1):
    records = [record(synthetic("C4", "det", ADJ_INTO_VERB, staircase("C4", "det")), 42), c1,
               record(synthetic("C1", "bare", VERB_INTO_ADJ, staircase("C1"), offset=99), 42),
               record(synthetic("C1", "bare", ADJ_INTO_VERB, 1.0, wrong=tuple(range(8))), 42)]
    text = summary(records, 42)
    assert [line for line in text.splitlines() if line.startswith("#")] == [
        "# Experiment 5, seed 42: residual-stream grids", "## Grids at offset 0", "### C1: the shared verb closes relative clause 1 / matrix clause",
        "#### C1, bare, verb_into_adj", "#### C1, bare, adj_into_verb", "### C4: the shared verb closes relative clause 2 / relative clause 1; on the subject",
        "#### C4, det, adj_into_verb", "## Other offsets against offset 0", "## Construction checks"]
    assert "2 of 3 grids are reported. Not reported: C1 bare adj_into_verb (12 of 20 pairs translated)." in text
    assert "Adjective sentence F005 `N [N V _] V` with an adjective, verb sentence F007 `N [_ V N] V N`." in text
    for expected in (
            "- **M2**, the primary measurement: the normalized `LD = logit(swapped verb) - logit(shared verb)`, read where the relative clause's noun "
            "has just been written and its verb comes next.",
            "A cell carries at a mean of at least 0.5 and is partial from 0.2. In `verb_into_adj` the swapped verb does not occur in the original: a "
            "patch has to bring the identity of that verb as well as the clause decision, so a cell at the shared verb that does not carry there "
            "does not show that the translation leaves the shared verb's position unused; `adj_into_verb`, where both verbs are in the original, is "
            "the cleaner direction for the shared verb's column. The swapped word's own column mixes the clause decision with the identity of the "
            "swapped word.",
            "- **The raw difference** is `logit(the original's gold word) - logit(the counterfactual's gold word)` at the M2 position",
            "it is the original's gold word, the counterfactual's gold word (the flip rate) and another word. Where another word is the top prediction "
            "of at least 5% of the kept pairs, the page says what those words are in their pairs (a relativizer of the original's sentence, the "
            "noun, the adjective, another verb of the original's sentence, a word absent from the original, another word of the original) and names "
            "the 3 most frequent. The shares per kind of word count each pair with what the word is in that pair; a named word has the kind it is "
            "in most of the pairs that predict it.",
            "- **M0**, a control that the patch works: the normalized `LD = logit(noun) - logit(adjective)` where the first head-final word on which "
            "the two translations differ is predicted. It is expected near 1 at the swapped word at the Embedding and after Layer 0, and near 0 "
            "at the shared verb at every site; at the swapped word it falls in the upper layers and is 0 after Layer 3 by construction. It has "
            "no part in the reading of the shared verb.",
            "- **The relativizer measurement**, the first design's M2, for the record only and without verdicts:",
            "so every cell there must be 0, for M2, M0, M1 and the relativizer measurement."):
        assert expected in text, expected
    assert "readout" not in text.lower() and "second number" not in text.lower() and "sentence A" not in text and "sentence B" not in text
    assert grid_section(c1) in text and offsets_table(records) in text and checks_table(records) in text
    assert "| C1, bare, verb_into_adj | 20/20 | 20/20 | 0.000 (Embedding, position 1) | 0.000 (Embedding, position 1) |" in text
    assert "3 of 4 grids are reported; all of them pass both checks (tolerance 0.001)." in text
    assert text == summary(reversed(records), 42) and text.endswith("\n") and "nan" not in text.lower()  # the order of the records does not matter
    assert "No grid was run at offset 0." in summary(records[2:3], 42)
    with pytest.raises(AssertionError):
        summary(records, 43)
