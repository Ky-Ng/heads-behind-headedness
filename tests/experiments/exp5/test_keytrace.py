"""Tests of the tracing of the key at the shared verb (``experiments.exp5.keytrace``)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.exp5 import keytrace as kt
from experiments.exp5.closurepaths import aligned, edge_input, senders_into
from experiments.exp5.config import DIRECTIONS
from experiments.exp5.pairs import sample_pairs
from residualpatching import pathpatch
from residualpatching.pathpatch import Receiver, Sender

DIRECTION = "adj_into_verb"


@pytest.fixture(scope="module", params=DIRECTIONS)
def tiny(request, tiny_bridge):
    """Runs of four C1 pairs on the random two-layer model."""
    pairs = sample_pairs("C1", n_pairs=4)
    runs, query = kt.cached_runs(tiny_bridge, pairs, request.param)
    return runs, query, pairs, request.param


def close(a: torch.Tensor, b: torch.Tensor, atol: float = 1e-4) -> bool:
    return torch.allclose(a, b, atol=atol)


def test_recomputed_components_equal_the_cached_run(tiny) -> None:
    """With nothing swapped a head and an MLP give what they give in the run."""
    runs, *_ = tiny
    for layer in range(2):
        assert close(runs.mlp_out(layer, runs.original[f"blocks.{layer}.hook_resid_mid"][:, 5]), runs.original[f"blocks.{layer}.hook_mlp_out"][:, 5])
        for head in range(2):
            assert close(runs.head_out(layer, head, 5, {}), pathpatch.sender_output(runs.bridge, runs.original, Sender("attn", layer, head), 5))


@torch.no_grad()
def test_a_swapped_input_equals_a_patched_run(tiny) -> None:
    """The head's output with one K, V or Q swapped is that of a run patched by ``run_with_receiver_inputs``."""
    runs, query, pairs, direction = tiny
    ids = torch.as_tensor(kt.encode([pair.original(direction) for pair in pairs])[:, :6])
    for kind, j in (("k", 3), ("v", 3), ("q", 5), ("k", 4), ("v", 5)):
        receiver = Receiver(1, 1, kind, j, 5)
        new, seen = pathpatch.node_input(runs.counterfactual, receiver), {}
        handle = runs.bridge.blocks[1].attn.W_O[1]
        original_hooks = runs.bridge.run_with_hooks

        def with_z(ids, fwd_hooks, **rest):
            return original_hooks(ids, fwd_hooks=[*fwd_hooks, ("blocks.1.attn.hook_z", lambda t, hook: seen.update(z=t.clone()))], **rest)

        runs.bridge.run_with_hooks = with_z
        try:
            pathpatch.run_with_receiver_inputs(runs.bridge, ids, [(receiver, new)])
        finally:
            del runs.bridge.run_with_hooks
        assert close(runs.head_out(1, 1, 5, {(kind, j): new}), seen["z"][:, 5, 1] @ handle), (kind, j)


@torch.no_grad()
def test_all_inputs_swapped_give_the_counterfactual_output(tiny) -> None:
    """The positions before the swapped word are left out because they are identical: swapping the rest is swapping all."""
    runs, *_ = tiny
    for layer in range(2):
        for head in range(2):
            swap = {("q", 5): pathpatch.node_input(runs.counterfactual, Receiver(layer, head, "q", 5, 5))}
            swap |= {(kind, j): pathpatch.node_input(runs.counterfactual, Receiver(layer, head, kind, j, 5)) for kind in "kv" for j in (3, 4, 5)}
            assert close(runs.head_out(layer, head, 5, swap), pathpatch.sender_output(runs.bridge, runs.counterfactual, Sender("attn", layer, head), 5))


@torch.no_grad()
def test_first_level_is_the_score_decomposition(tiny) -> None:
    """The parts of the senders are those of ``closurepaths``: the score with one sender's edge, minus the original's."""
    runs, query, pairs, direction = tiny
    found = kt.trace(runs, 1, 0, 5, 3, query, np.ones(4, bool), follow=0.0)
    receiver, alignment = Receiver(1, 0, "k", 5, query), aligned(pairs[0].layout, direction)
    q, k = runs.original["blocks.1.attn.hook_q"][:, query, 0], pathpatch.node_input(runs.original, receiver)
    for sender, one in zip(senders_into(receiver, 2, False), found.steps, strict=True):
        edge = edge_input(runs.bridge, runs.original, runs.counterfactual, receiver, sender, alignment)
        assert one.name == sender.name
        np.testing.assert_allclose(one.part, ((q * (edge - k)).sum(-1) / runs.bridge.cfg.d_head ** 0.5).cpu().numpy(), atol=1e-4)


def test_shares_use_the_kept_pairs_only(tiny) -> None:
    runs, query, *_ = tiny
    keep = np.array([True, False, True, False])
    found = kt.trace(runs, 1, 0, 5, 3, query, keep)
    for one in found.steps:
        assert one.share == pytest.approx(one.part[keep].mean() / found.change[keep].mean(), rel=1e-4)
        assert one.share == one.root_share and bool(one.steps) <= one.followed


def test_a_path_ends_at_the_swapped_word_and_nowhere_else(tiny) -> None:
    runs, query, *_ = tiny

    def walk(steps):
        for one in steps:
            yield one
            yield from walk(one.steps)

    every = list(walk(kt.trace(runs, 1, 0, 5, 3, query, np.ones(4, bool)).steps))
    for one in every:
        if one.end:
            assert one.kind == "input" and one.position == 3 and one.followed and not one.steps
        if one.kind == "input" and one.position == 3 and one.followed:
            assert one.end
    embedding = [one for one in every if one.name == "emb" and one.position == 5]
    assert embedding and all(np.abs(one.part).max() < 1e-4 for one in embedding)  # the shared verb is the same word


@pytest.mark.checkpoint
def test_the_example_shown_to_the_researcher(bridge) -> None:
    """Seed 42, C3: the parts equal the ones saved in ``paths.json`` for the same key."""
    import json

    from experiments.exp5.config import RESULTS

    saved = json.loads((RESULTS / "seed42" / "paths.json").read_text())["grids"][f"C3_bare_{DIRECTION}_offset0"]["m2"]
    pairs = sample_pairs("C3")
    runs, query = kt.cached_runs(bridge, pairs, DIRECTION)
    at = pairs[0].layout
    found = kt.trace(runs, 2, 0, at.verb, at.swap, query, np.ones(64, bool))
    node = next(n for n in saved["nodes"] if n["name"] == f"K of L2H0@{at.verb} (query {query})")
    assert found.score_original.mean() == pytest.approx(node["score"]["original"], abs=1e-2)
    for one, stored in zip(found.steps, node["score"]["senders"], strict=True):
        assert one.name == stored["sender"] and one.part.mean() == pytest.approx(stored["mean"], abs=1e-2)


def test_the_arrows_of_the_route_figure_are_followed_components_and_start_at_the_swapped_word():
    from experiments.exp5.keytrace_figures import EXAMPLES, FOLDER, arrows, load, main_trace

    for seed, name in EXAMPLES:
        if not (FOLDER / f"seed{seed}.json").is_file():
            pytest.skip("the trace has not been run")
        record = load(seed)[name]
        layer = next(k for k, v in record["layers"].items() if v["verdict"] == "key")
        links = arrows(main_trace(record, layer), record["swap"], record["verb"])
        followed = {s["name"]: s["share"] for s in main_trace(record, layer)["steps"] if s["followed"]}
        assert {sender: inputs[""][0] for (sender, receiver), inputs in links.items() if receiver == "key"} == followed
        assert set(links["MLP0", "L1H1"]) == {"K", "V"}  # both followed inputs of one head are named
        assert any(sender == "swap" for sender, _ in links)
        assert {sender for sender, _ in links} - {"swap"} <= {receiver for _, receiver in links}  # every component drawn is itself reached
