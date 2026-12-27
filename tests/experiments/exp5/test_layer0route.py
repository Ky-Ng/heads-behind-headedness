"""Tests of the layer 0 route test (``experiments.exp5.layer0route``)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.exp5 import layer0route as lr
from experiments.exp5.closuregrid import patch_pairs, unpatched
from experiments.exp5.closurepaths import m2_scorer
from experiments.exp5.config import DIRECTIONS, OFFSETS
from experiments.exp5.pairs import sample_pairs


@pytest.mark.parametrize("contrast, variant", [("C1", "bare"), ("C2", "det"), ("C5", "bare")])
@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("offset", OFFSETS[:2])
def test_keys_and_values_together_are_the_residual_patch_after_layer_0(tiny_bridge, contrast, variant, direction, offset) -> None:
    """The identity the experiment rests on, on a random model, against the code of the residual grids."""
    pairs = sample_pairs(contrast, variant, 4)
    before = unpatched(tiny_bridge, pairs, offset)
    found = lr.route_patches(tiny_bridge, pairs, direction, before, offset)
    runs, scorer, verb = patch_pairs(tiny_bridge, pairs, direction, offset), m2_scorer(pairs, direction, before), pairs[0].layout.verb
    assert runs.sites[1] == "blocks.0.hook_resid_post"
    logits = runs.logits[:, 1, runs.positions.index(verb), runs.read_positions.index(scorer.position)]
    assert np.allclose(found.values[:, lr.SETS.index("kv")], scorer.normalized(logits[:, None])[:, 0], atol=2e-3)
    assert not np.allclose(found.values[:, lr.SETS.index("v")], found.values[:, lr.SETS.index("kv")], atol=1e-6)  # the keys do something too


def test_only_layer_0_heads_read_at_the_shared_verb_are_patched() -> None:
    for kinds, count in (("v", 2), ("k", 2), ("kv", 4)):
        found = lr.edges(kinds, 3, 5)
        assert len(found) == count and {(one.layer, one.position, one.query) for one in found} == {(0, 3, 5)} and {one.head for one in found} == {0, 1}


def test_the_saved_runs_pass_their_check_and_the_page_shows_them() -> None:
    files = sorted(lr.OUT.glob("seed*.json"))
    if not files:
        pytest.skip("the test has not been run")
    seeds = {int(path.stem.removeprefix("seed")): json.loads(path.read_text()) for path in files}
    for saved in seeds.values():
        assert len(saved["grids"]) == 96
        for rec in saved["grids"].values():
            assert rec["reported"] == (rec["n_kept"] >= 16)
            if rec["reported"]:
                assert rec["check"] < lr.TOLERANCE and abs(rec["sets"]["kv"]["mean"] - rec["residual"][0]) < lr.TOLERANCE
    assert (lr.OUT / "layer0route.md").read_text() == lr.page(seeds)
