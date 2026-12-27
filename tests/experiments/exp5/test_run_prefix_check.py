"""Tests of the extra check of Experiment 5 (``run_prefix_check``): how much of a head-final measurement each side of the
input decides, for M2 and for the relativizer measurement.

The first part needs no model. The second part runs ``check`` on a stand-in for the model that follows a known rule
(:class:`RuleModel`), so that the positions, the hybrid inputs and the tokens of ``check`` are tested without a
checkpoint. The third part, marked ``checkpoint``, runs the check of C1 on the paper's model.
"""

from __future__ import annotations

import json

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.exp5 import run_prefix_check
from experiments.exp5.closuregrid import encode
from experiments.exp5.config import ADJ_INTO_VERB, DIRECTIONS, ROLES, VERB_INTO_ADJ
from experiments.exp5.pairs import sample_pairs
from grammar.vocab import VOCAB
from residualpatching.sites import residual_sites
from experiments.exp5.run_prefix_check import (
    HEADER, JOINT_PATCHES, JOINT_SITES, JSON_FILE, MEASUREMENT_TITLES, MEASUREMENTS, cell, check, check_name, json_text, page_text, row_cells,
)


def one(mean: float | None, std: float | None = 0.0, rates: tuple = (1.0, 0.0, 0.0)) -> dict:
    """One number of a check, as :func:`run_prefix_check.cell` returns it."""
    return {"value": {"mean": mean, "std": std}, "rates": dict(zip(ROLES, rates))}


def made_up(contrast_name: str = "C1", variant: str = "bare", direction: str = VERB_INTO_ADJ, m2: float = 1.0, mrel: float = 0.37) -> dict:
    """A check with chosen values of the source-swapped input for the two measurements; every other value is 0.25."""
    def measurement(source: float, reads: tuple[int, int]) -> dict:
        return {"read_original": reads[0], "read_counterfactual": reads[1],
                "source_swapped": {**one(source, 0.06, (0.0, 1.0, 0.0)), "tokens": ["<bos>", "dog", "<sep>", "cat"], "n_first": 3},
                "words_swapped": {**one(0.25, 0.01), "tokens": ["<bos>", "dog", "<sep>"], "n_first": 3},
                "joint": {patch: {"positions": [3, 5], **{site: one(0.25, 0.02) for site in JOINT_SITES}} for patch in JOINT_PATCHES}}

    return {"contrast": contrast_name, "variant": variant, "direction": direction, "n_pairs": 64, "n_kept": 60, "j": 2, "swap": 3, "verb": 5,
            "m2": measurement(m2, (9, 8)), "mrel": measurement(mrel, (9, 9))}


def test_the_check_is_of_m2_and_of_the_relativizer_measurement():
    assert MEASUREMENTS == ("m2", "mrel") == tuple(MEASUREMENT_TITLES) and JOINT_SITES == ("Layer 0", "Layer 1")
    assert JOINT_PATCHES == ("swap_and_verb", "all_positions") and JSON_FILE == "prefix_check.json"
    assert MEASUREMENT_TITLES == {"m2": "M2", "mrel": "The relativizer measurement (the first design's M2, for the record)"}
    assert check_name("C2-trained", "det", ADJ_INTO_VERB) == "C2-trained_det_adj_into_verb"


def test_cell_is_the_normalized_value_and_the_three_rates_over_the_kept_pairs():
    ld, keep = np.array([-10.0, 0.0, 10.0, 30.0]), np.array([True, True, True, False])
    top, gold_original, gold_counterfactual = np.array([5, 6, 7, 5]), np.full(4, 5), np.full(4, 6)
    found = cell(ld, np.full(4, -10.0), np.full(4, 10.0), top, gold_original, gold_counterfactual, keep)
    assert found["value"] == {"mean": 0.5, "std": pytest.approx(np.std([0.0, 0.5, 1.0]))}  # the pair that is not kept (2.0) is left out
    assert list(found["rates"]) == list(ROLES) and list(found["rates"].values()) == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    # the counterfactual's value read at its own position gives 1, the original's 0
    assert cell(np.full(4, 10.0), np.full(4, -10.0), np.full(4, 10.0), top, gold_original, gold_counterfactual, keep)["value"] == {"mean": 1.0, "std": 0.0}
    assert cell(np.full(4, -10.0), np.full(4, -10.0), np.full(4, 10.0), top, gold_original, gold_counterfactual, keep)["value"] == {"mean": 0.0, "std": 0.0}
    none = cell(ld, np.full(4, -10.0), np.full(4, 10.0), top, gold_original, gold_counterfactual, np.zeros(4, bool))
    assert none == {"value": {"mean": None, "std": None}, "rates": {"original": None, "counterfactual": None, "other": None}}
    json.dumps(none, allow_nan=False)


def test_row_cells_are_the_two_hybrid_inputs_and_the_four_joint_patches():
    numbers = made_up()
    assert row_cells(numbers["m2"]) == ["1.00 ± 0.06", "0.00 / 1.00", "0.25 ± 0.01", "1.00 / 0.00"] + ["0.25 ± 0.02"] * 4
    assert row_cells(numbers["mrel"])[:2] == ["0.37 ± 0.06", "0.00 / 1.00"] and len(HEADER.split("|")) - 2 == 4 + 8
    numbers["m2"]["joint"]["all_positions"]["Layer 1"] = one(0.9, 0.1)
    assert row_cells(numbers["m2"])[-1] == "0.90 ± 0.10" and row_cells(numbers["m2"])[-2] == "0.25 ± 0.02"
    numbers["m2"]["source_swapped"] = one(None, None, (None, None, None))  # no kept pair
    assert row_cells(numbers["m2"])[:2] == ["nan ± nan", "nan / nan"]


def test_page_has_a_table_per_measurement_with_a_row_per_check():
    numbers = [made_up("C1", "bare", VERB_INTO_ADJ), made_up("C4", "det", ADJ_INTO_VERB, m2=0.99, mrel=0.03)]
    page = page_text(42, numbers)
    lines = page.splitlines()
    assert [line for line in lines if line.startswith("#")] == [
        "# Experiment 5, seed 42: how much of a head-final measurement each side of the input decides", "## M2",
        "## The relativizer measurement (the first design's M2, for the record)"]
    assert lines.count(HEADER) == 2 and page.endswith("|\n")
    m2, relativizer = page.split("## M2\n")[1].split("## The relativizer measurement")
    assert "| C1 | bare | verb_into_adj | 60 | 1.00 ± 0.06 | 0.00 / 1.00 | 0.25 ± 0.01 | 1.00 / 0.00 | 0.25 ± 0.02 | 0.25 ± 0.02 | 0.25 ± 0.02 | 0.25 ± 0.02 |" in m2
    assert "| C4 | det | adj_into_verb | 60 | 0.99 ± 0.06 |" in m2 and "| C1 | bare | verb_into_adj | 60 | 0.37 ± 0.06 |" in relativizer
    assert "| C4 | det | adj_into_verb | 60 | 0.03 ± 0.06 |" in relativizer and "0.37 ± 0.06" not in m2
    for expected in ("- **Source swapped:** the counterfactual's head-initial words and `<sep>`, then the original's head-final words up to the "
                     "reading position.",
                     "- **Head-final words swapped:** the original's head-initial words and `<sep>`, then the counterfactual's head-final words up "
                     "to its own reading position.",
                     "- **M2** is `LD = logit(swapped verb) - logit(shared verb)` where the relative clause's noun has just been written.",
                     "- **The relativizer measurement** is `LD = logit(relativizer) - logit(shared verb)` where head-final word `j` is predicted."):
        assert expected in page, expected
    assert "readout" not in page.lower() and "sentence A" not in page and "second number" not in page.lower()


def test_json_file_has_the_same_checks_unrounded_one_per_line():
    numbers = [made_up("C1", "bare", VERB_INTO_ADJ, m2=0.9998099), made_up("C1", "bare", ADJ_INTO_VERB)]
    text = json_text(42, numbers)
    stored = json.loads(text)
    assert {key: value for key, value in stored.items() if key != "checks"} == {
        "experiment": "exp5", "check": "prefix", "seed": 42, "offset": 0, "roles": list(ROLES), "measurements": ["m2", "mrel"],
        "joint_sites": ["Layer 0", "Layer 1"], "joint_patches": ["swap_and_verb", "all_positions"]}
    assert list(stored["checks"]) == ["C1_bare_verb_into_adj", "C1_bare_adj_into_verb"] and stored["checks"]["C1_bare_verb_into_adj"] == numbers[0]
    assert stored["checks"]["C1_bare_verb_into_adj"]["m2"]["source_swapped"]["value"]["mean"] == 0.9998099
    assert len(text.splitlines()) == 1 + 2 + 1 and text.endswith("}}\n")
    with pytest.raises(ValueError):
        json_text(42, [{**numbers[0], "n_kept": float("nan")}])  # strict JSON


def test_main_writes_the_page_and_the_json_file_where_it_is_told(tmp_path, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(run_prefix_check, "checks", lambda seed: asked.append(seed) or [made_up()])
    run_prefix_check.main(["--seed", "44", "--out", str(tmp_path / "deep" / "prefix_check.md")])
    assert asked == [44] and sorted(path.name for path in (tmp_path / "deep").iterdir()) == ["prefix_check.json", "prefix_check.md"]
    assert (tmp_path / "deep" / "prefix_check.md").read_text() == page_text(44, [made_up()])
    assert (tmp_path / "deep" / "prefix_check.json").read_text() == json_text(44, [made_up()])
    assert capsys.readouterr().out.splitlines() == [str(tmp_path / "deep" / "prefix_check.md"), str(tmp_path / "deep" / "prefix_check.json")]


# ---------------------------------------------------------------------------------------------------------------------
# `check` on a stand-in for the model
# ---------------------------------------------------------------------------------------------------------------------

N_RULE = 12
"""Pairs of the checks on the stand-in."""


class RuleModel:
    """A stand-in for the bridge that translates the sentences of some pairs by a rule the head-initial side decides.

    After ``<sep>`` it predicts the first head-final word of the sentence whose head-initial side the input has; after
    a head-final word of that sentence, the word that follows it in that sentence's translation (no word occurs twice
    in a translation of C1 without determiners). The prediction gets 20 on top of a dense pattern of small logits that
    depends on the input so far. An input whose head-initial side is no sentence of the pairs, or whose last word is
    not in that sentence's translation, gets the small logits only.

    Its residual stream is the token ids themselves, so a patch at a position exchanges the token there.
    """

    def __init__(self, n_pairs: int = N_RULE):
        self.cfg = SimpleNamespace(n_layers=4)
        self.final: dict[tuple[int, ...], list[int]] = {}
        for pair in sample_pairs("C1", "bare", n_pairs):
            for sentence in (pair.adjective, pair.verb):
                ids, n = [int(token) for token in encode([sentence])[0]], len(sentence.head_initial)
                assert len(set(ids[n + 2:])) == n  # the rule needs every head-final word once
                self.final[tuple(ids[:n + 2])] = ids[n + 2:]
        self.small = np.random.default_rng(3).normal(size=(997, len(VOCAB.tokens))).astype(np.float32)
        self.hooked: list[tuple[str, list[int]]] = []

    def logits(self, ids: np.ndarray) -> np.ndarray:
        out, sep = np.zeros((*ids.shape, len(VOCAB.tokens)), np.float32), VOCAB.id("<sep>")
        for i, row in enumerate(np.asarray(ids).tolist()):
            n = row.index(sep) - 1
            final = self.final.get(tuple(row[:n + 2]))
            for q, token in enumerate(row):
                out[i, q] = self.small[(31 * token + 7 * q + sum(row[:q + 1])) % len(self.small)]
                if final is not None and q == n + 1:
                    out[i, q, final[0]] += 20.0
                elif final is not None and q > n + 1 and token in final[:-1]:
                    out[i, q, final[final.index(token) + 1]] += 20.0
        return out

    def __call__(self, ids: torch.Tensor, **kwargs) -> torch.Tensor:
        return torch.tensor(self.logits(ids.numpy()))

    def run_with_cache(self, ids: torch.Tensor, names_filter=None, **kwargs):
        return self(ids), {site: ids.clone() for site in residual_sites(4) if names_filter is None or names_filter(site)}

    def run_with_hooks(self, ids: torch.Tensor, fwd_hooks, **kwargs) -> torch.Tensor:
        ((site, hook),) = fwd_hooks
        stream = hook(ids.clone())
        self.hooked.append((site, [q for q in range(ids.shape[1]) if not torch.equal(stream[:, q], ids[:, q])]))
        return self(stream)


def expected_cell(model: RuleModel, ids: np.ndarray, position: int, plus, minus, ld_original, ld_counterfactual, gold_original, gold_counterfactual) -> dict:
    """One number of a check from the stand-in, pair by pair, with each pair's own tokens and gold words."""
    logits, values, roles = model.logits(ids)[:, position], [], []
    for i in range(len(ids)):
        ld = float(logits[i, plus[i]]) - float(logits[i, minus[i]])
        values.append((ld - ld_original[i]) / (ld_counterfactual[i] - ld_original[i]))
        top = int(logits[i].argmax())
        roles.append(0 if top == gold_original[i] else 1 if top == gold_counterfactual[i] else 2)
    return {"value": {"mean": float(np.mean(values)), "std": float(np.std(values))},
            "rates": {role: roles.count(k) / len(roles) for k, role in enumerate(ROLES)}}


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_check_reads_each_measurement_at_its_positions_with_each_pairs_own_words(direction):
    """C1 without determiners, six head-initial words: ``<sep>`` is position 7 and head-final word k position 8 + k.
    The adjective sentence is ``... <sep> zany dog touches who ...`` and the verb sentence ``... <sep> dog kicks who ...``:
    M2 is read at 9 and at 8 (after ``dog``), the relativizer measurement at 9 in both. Every number of the check is
    computed again here from inputs put together by hand."""
    model, pairs = RuleModel(), sample_pairs("C1", "bare", N_RULE)
    found = check(model, "C1", "bare", direction, n_pairs=N_RULE)
    forward = direction == VERB_INTO_ADJ
    adjective, verb = encode([pair.adjective for pair in pairs]), encode([pair.verb for pair in pairs])
    original, counterfactual = (adjective, verb) if forward else (verb, adjective)
    assert {key: found[key] for key in ("contrast", "variant", "direction", "n_pairs", "n_kept", "j", "swap", "verb")} == {
        "contrast": "C1", "variant": "bare", "direction": direction, "n_pairs": N_RULE, "n_kept": N_RULE, "j": 2, "swap": 3, "verb": 5}
    word = {name: [VOCAB.id(pair.words[key]) for pair in pairs] for name, key in (("shared", "vb"), ("swapped", "vx"), ("relativizer", "r1"))}
    assert len(set(word["shared"])) > 6 and len(set(word["swapped"])) > 6  # the pairs have their own verbs
    reads = {"m2": (9, 8), "mrel": (9, 9)}   # (adjective sentence, verb sentence)
    tokens = {"m2": ("swapped", "shared"), "mrel": ("relativizer", "shared")}
    logits_original, logits_counterfactual = model.logits(original), model.logits(counterfactual)
    for name in MEASUREMENTS:
        read_original, read_counterfactual = reads[name] if forward else reads[name][::-1]
        assert (found[name]["read_original"], found[name]["read_counterfactual"]) == (read_original, read_counterfactual), name
        plus, minus = word[tokens[name][0]], word[tokens[name][1]]
        ld_original = [float(logits_original[i, read_original, plus[i]]) - float(logits_original[i, read_original, minus[i]]) for i in range(N_RULE)]
        ld_counterfactual = [float(logits_counterfactual[i, read_counterfactual, plus[i]]) - float(logits_counterfactual[i, read_counterfactual, minus[i]])
                             for i in range(N_RULE)]
        gold_original, gold_counterfactual = original[:, read_original + 1], counterfactual[:, read_counterfactual + 1]
        hybrids = {  # the first 8 tokens (<bos>, six words, <sep>) of one sentence, then the other's head-final words up to its reading position
            "source_swapped": np.concatenate([counterfactual[:, :8], original[:, 8:read_original + 1]], 1),
            "words_swapped": np.concatenate([original[:, :8], counterfactual[:, 8:read_counterfactual + 1]], 1)}
        for hybrid, ids in hybrids.items():
            expected = expected_cell(model, ids, ids.shape[1] - 1, plus, minus, ld_original, ld_counterfactual, gold_original, gold_counterfactual)
            assert found[name][hybrid]["tokens"] == VOCAB.decode(ids[0].tolist()) and found[name][hybrid]["n_first"] == 8, (name, hybrid)
            assert found[name][hybrid]["value"]["mean"] == pytest.approx(expected["value"]["mean"], abs=1e-5), (name, hybrid)
            assert found[name][hybrid]["value"]["std"] == pytest.approx(expected["value"]["std"], abs=1e-5), (name, hybrid)
            assert found[name][hybrid]["rates"] == pytest.approx(expected["rates"]), (name, hybrid)
        for patch, positions in (("swap_and_verb", [3, 5]), ("all_positions", [1, 2, 3, 4, 5])):
            assert found[name]["joint"][patch]["positions"] == positions
            ids = original.copy()
            ids[:, positions] = counterfactual[:, positions]  # the stand-in's stream is its tokens
            expected = expected_cell(model, ids, read_original, plus, minus, ld_original, ld_counterfactual, gold_original, gold_counterfactual)
            for site in JOINT_SITES:
                assert found[name]["joint"][patch][site]["value"]["mean"] == pytest.approx(expected["value"]["mean"], abs=1e-5), (name, patch, site)
                assert found[name]["joint"][patch][site]["rates"] == pytest.approx(expected["rates"]), (name, patch, site)
    # by the stand-in's rule the head-initial side decides M2: its verb after the noun is the one of the side the input has
    assert found["m2"]["source_swapped"]["rates"] == {"original": 0.0, "counterfactual": 1.0, "other": 0.0}
    assert found["m2"]["words_swapped"]["rates"] == {"original": 1.0, "counterfactual": 0.0, "other": 0.0}
    assert found["m2"]["source_swapped"]["value"]["mean"] == pytest.approx(1.0, abs=0.15)
    assert found["m2"]["words_swapped"]["value"]["mean"] == pytest.approx(0.0, abs=0.15)
    # the joint patches are written after layer 0 and after layer 1, at the swapped word and the shared verb (the only position of 1 to 5
    # where the two sentences differ is the swapped word, so the stand-in's stream changes there alone)
    sites = residual_sites(4)
    assert model.hooked == [(sites[1], [3]), (sites[2], [3]), (sites[1], [3]), (sites[2], [3])]
    json.dumps(found, allow_nan=False)


# ---------------------------------------------------------------------------------------------------------------------
# on the paper's model
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def c1(bridge) -> dict[str, dict]:
    """The checks of C1 without determiners, 64 pairs, by direction."""
    return {direction: check(bridge, "C1", "bare", direction) for direction in (VERB_INTO_ADJ, ADJ_INTO_VERB)}


@pytest.mark.checkpoint
def test_hybrid_inputs_of_pair_0_are_the_ones_the_page_describes(c1):
    """Pair 0 of C1: ``iguana who zany dog touches waits`` (``zany dog touches who ...``) against ``iguana who kicks dog
    touches tiger`` (``dog kicks who ...``). M2 is read after ``dog``; the relativizer measurement where head-final
    word 2 is predicted."""
    adjective, verb = "<bos> iguana who zany dog touches waits <sep>", "<bos> iguana who kicks dog touches tiger <sep>"
    forward, reverse = c1[VERB_INTO_ADJ], c1[ADJ_INTO_VERB]
    assert {key: forward[key] for key in ("contrast", "variant", "direction", "n_pairs", "n_kept", "j", "swap", "verb")} == {
        "contrast": "C1", "variant": "bare", "direction": VERB_INTO_ADJ, "n_pairs": 64, "n_kept": 64, "j": 2, "swap": 3, "verb": 5}

    def tokens(numbers: dict, measurement: str, hybrid: str) -> str:
        assert numbers[measurement][hybrid]["n_first"] == 8  # <bos>, six head-initial words and <sep>
        return " ".join(numbers[measurement][hybrid]["tokens"])

    assert (forward["m2"]["read_original"], forward["m2"]["read_counterfactual"]) == (9, 8) == (reverse["m2"]["read_counterfactual"], reverse["m2"]["read_original"])
    assert tokens(forward, "m2", "source_swapped") == f"{verb} zany dog" == tokens(reverse, "m2", "words_swapped")
    assert tokens(forward, "m2", "words_swapped") == f"{adjective} dog" == tokens(reverse, "m2", "source_swapped")
    assert (forward["mrel"]["read_original"], forward["mrel"]["read_counterfactual"]) == (9, 9) == (reverse["mrel"]["read_original"], reverse["mrel"]["read_counterfactual"])
    assert tokens(forward, "mrel", "source_swapped") == f"{verb} zany dog" == tokens(reverse, "mrel", "words_swapped")
    assert tokens(forward, "mrel", "words_swapped") == f"{adjective} dog kicks" == tokens(reverse, "mrel", "source_swapped")
    for numbers in (forward, reverse):
        for measurement in MEASUREMENTS:
            assert numbers[measurement]["joint"]["swap_and_verb"]["positions"] == [3, 5]
            assert numbers[measurement]["joint"]["all_positions"]["positions"] == [1, 2, 3, 4, 5]
    json.dumps(forward, allow_nan=False)


@pytest.mark.checkpoint
def test_the_head_initial_side_decides_m2_and_not_the_relativizer_measurement(c1):
    """Seed 42, C1 without determiners, 64 pairs (the numbers are those of a run of this check on 2026-12-22).

    With the whole head-initial side swapped M2 is 1 and with only the head-final words swapped it is 0, in both
    directions: the head-final words M2 is read after do not decide it. The relativizer measurement is the other way
    round, which is why it was replaced: 0.37 and 0.04 with the head-initial side swapped (the 0.37 ± 0.06 and
    0.04 ± 0.02 of the README's tables of the first design), 0.96 and 0.63 with the head-final words swapped.
    """
    forward, reverse = c1[VERB_INTO_ADJ], c1[ADJ_INTO_VERB]

    def text(numbers: dict, measurement: str, hybrid: str) -> str:
        value = numbers[measurement][hybrid]["value"]
        return f"{value['mean']:.2f} ± {value['std']:.2f}"

    for numbers in (forward, reverse):
        assert numbers["m2"]["source_swapped"]["value"]["mean"] == pytest.approx(1.0, abs=0.005)
        assert numbers["m2"]["words_swapped"]["value"]["mean"] == pytest.approx(0.0, abs=0.005)
        assert numbers["m2"]["source_swapped"]["rates"] == {"original": 0.0, "counterfactual": 1.0, "other": 0.0}
        assert numbers["m2"]["words_swapped"]["rates"] == {"original": 1.0, "counterfactual": 0.0, "other": 0.0}
        for patch in JOINT_PATCHES:  # the swapped word and the shared verb together are enough, after layer 0 and after layer 1
            for site in JOINT_SITES:
                assert numbers["m2"]["joint"][patch][site]["value"]["mean"] == pytest.approx(1.0, abs=0.02), (patch, site)
    assert (text(forward, "mrel", "source_swapped"), text(forward, "mrel", "words_swapped")) == ("0.37 ± 0.06", "0.96 ± 0.02")
    assert (text(reverse, "mrel", "source_swapped"), text(reverse, "mrel", "words_swapped")) == ("0.04 ± 0.02", "0.63 ± 0.06")
    # the two directions are one experiment seen from both ends: a hybrid input of one is a hybrid input of the other
    assert forward["mrel"]["source_swapped"]["value"]["mean"] + reverse["mrel"]["words_swapped"]["value"]["mean"] == pytest.approx(1.0, abs=1e-6)
    assert forward["m2"]["source_swapped"]["value"]["mean"] + reverse["m2"]["words_swapped"]["value"]["mean"] == pytest.approx(1.0, abs=1e-6)
