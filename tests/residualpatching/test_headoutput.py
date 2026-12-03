"""Tests of ``residualpatching.headoutput``: reading one head, overwriting its output, greedy decoding under the overwrite.

The hook mechanics are tested on the random two-layer model (``tiny_bridge``). The paper's checkpoint is used
for what only a trained model can show: that it translates at every position offset, and that the one-pass
exact-match test agrees with greedy decoding under an overwrite.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from grammar.vocab import VOCAB
from residualpatching import headoutput
from residualpatching.counterfactuals import pairs_for_frame
from residualpatching.headoutput import (
    HeadActivations, greedy_decode, read_head, run_with_head_output, teacher_forced_correct, translate,
    translate_with_head_output, translated_correctly, written,
)
from residualpatching.model import PROBE, position_ids
from residualpatching.patch import pair_fields

SWAP_OFFSETS = (0, 1, 10, 37, 80)
"""The position offsets of the swap experiment of Sec 5 (``experiments/exp2anchortokenhead/config.py``)."""


@pytest.fixture(scope="module")
def ids() -> torch.Tensor:
    """Four sequences of one frame (F006, determiner skeleton): seven words per side, 16 positions, ``<sep>`` at 8."""
    return torch.tensor(pair_fields(pairs_for_frame("F006", "det", 4))["ids_original"])


def test_read_head_returns_the_hooked_activations(tiny_bridge, ids):
    _, cache = tiny_bridge.run_with_cache(ids)
    for layer in range(2):
        for head in range(2):
            got = read_head(tiny_bridge, ids, layer, head)
            assert isinstance(got, HeadActivations)
            assert torch.equal(got.pattern, cache[f"blocks.{layer}.attn.hook_pattern"][:, head])
            assert torch.equal(got.values, cache[f"blocks.{layer}.attn.hook_v"][:, :, head])
            assert torch.equal(got.output, cache[f"blocks.{layer}.attn.hook_z"][:, :, head])


def test_read_head_shapes_and_the_identity_output_is_pattern_times_values(tiny_bridge, ids):
    head = read_head(tiny_bridge, ids, 1, 0)
    assert head.pattern.shape == (4, 16, 16) and head.values.shape == (4, 16, 16) and head.output.shape == (4, 16, 16)
    assert torch.allclose(head.pattern.sum(-1), torch.ones(4, 16), atol=1e-6)
    assert float(head.pattern.triu(1).abs().max()) == 0.0  # a query sees no later key
    assert torch.allclose(head.pattern @ head.values, head.output, atol=1e-6)


def test_read_head_at_an_offset(tiny_bridge, ids):
    _, cache = tiny_bridge.run_with_cache(ids, **position_ids(ids, 37))
    shifted = read_head(tiny_bridge, ids, 1, 1, offset=37)
    assert torch.equal(shifted.output, cache["blocks.1.attn.hook_z"][:, :, 1])
    assert not torch.allclose(shifted.output, read_head(tiny_bridge, ids, 1, 1).output, atol=1e-4)


def test_writing_the_own_output_changes_nothing(tiny_bridge, ids):
    queries = [3, 4, 9]
    for offset in (0, 37):
        own = read_head(tiny_bridge, ids, 1, 0, offset).output[:, queries]
        logits = run_with_head_output(tiny_bridge, ids, 1, 0, queries, own, offset)
        assert torch.allclose(logits, tiny_bridge(ids, **position_ids(ids, offset)), atol=1e-5)


def test_an_overwrite_is_the_write_on_the_hooked_tensor_and_changes_nothing_before_it(tiny_bridge, ids):
    queries = [5, 7]
    new = torch.full((4, 2, 16), 0.5)
    original = read_head(tiny_bridge, ids, 0, 1)
    logits = run_with_head_output(tiny_bridge, ids, 0, 1, queries, new)
    unpatched = tiny_bridge(ids)
    assert torch.allclose(logits[:, :5], unpatched[:, :5], atol=1e-6)  # causal: positions before the first query
    assert not torch.allclose(logits[:, 5], unpatched[:, 5], atol=1e-4)

    def by_hand(z, hook):  # the same overwrite on the full [batch, position, head, d_head] tensor
        z[:, queries, 1, :] = new
        return z

    assert torch.equal(logits, tiny_bridge.run_with_hooks(ids, fwd_hooks=[("blocks.0.attn.hook_z", by_hand)]))
    assert torch.equal(read_head(tiny_bridge, ids, 0, 1).output, original.output)  # no hook is left behind


def test_an_overwrite_leaves_the_other_head_and_other_positions(tiny_bridge, ids):
    queries, new = [5, 7], torch.zeros(4, 2, 16)
    kept = {}

    def record(z, hook):
        kept["z"] = z.detach().clone()
        return z

    def overwrite_then_record(z, hook):
        z[:, queries, 0, :] = new
        kept["after"] = z.detach().clone()
        return z

    tiny_bridge.run_with_hooks(ids, fwd_hooks=[("blocks.1.attn.hook_z", record)])
    tiny_bridge.run_with_hooks(ids, fwd_hooks=[("blocks.1.attn.hook_z", overwrite_then_record)])
    assert torch.equal(kept["after"][:, :, 1], kept["z"][:, :, 1])
    others = [p for p in range(16) if p not in queries]
    assert torch.equal(kept["after"][:, others, 0], kept["z"][:, others, 0])
    assert float(kept["after"][:, queries, 0].abs().max()) == 0.0


def test_no_queries_is_the_unpatched_run(tiny_bridge, ids):
    assert torch.equal(run_with_head_output(tiny_bridge, ids, 1, 0, [], torch.zeros(4, 0, 16)), tiny_bridge(ids))


@pytest.mark.parametrize("queries, shape", [([3, 3], (4, 2, 16)), ([16], (4, 1, 16)), ([-1], (4, 1, 16)), ([3], (4, 2, 16)), ([3], (4, 1, 8))])
def test_overwrite_rejects_bad_queries_and_shapes(tiny_bridge, ids, queries, shape):
    with pytest.raises(ValueError):
        run_with_head_output(tiny_bridge, ids, 1, 0, queries, torch.zeros(shape))


def test_greedy_decode_reruns_the_whole_sequence():
    lengths = []

    def successor(sequence):
        lengths.append(sequence.shape[1])
        return torch.nn.functional.one_hot((sequence + 1) % 7, 7).float()

    decoded = greedy_decode(successor, torch.tensor([[0, 1, 2], [3, 4, 5]]), 4)
    assert decoded.tolist() == [[3, 4, 5, 6], [6, 0, 1, 2]]
    assert lengths == [3, 4, 5, 6]


def test_translate_is_greedy_decoding_from_the_prefix(tiny_bridge, ids):
    decoded = translate(tiny_bridge, ids, offset=10)
    assert decoded.shape == (4, 7)
    grown = ids[:, :9]
    for _ in range(7):
        grown = torch.cat([grown, tiny_bridge(grown, **position_ids(grown, 10))[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(decoded, grown[:, 9:])


def test_odd_lengths_are_rejected(tiny_bridge):
    with pytest.raises(ValueError, match="even length"):
        translate(tiny_bridge, torch.zeros(1, 7, dtype=torch.long))


def test_translate_with_head_output_applies_the_overwrite_at_every_step(tiny_bridge, ids):
    queries = [2, 6, 8]  # two words and <sep>
    new = torch.full((4, 3, 16), -0.7)
    decoded = translate_with_head_output(tiny_bridge, ids, 1, 1, queries, new, offset=1)
    grown = ids[:, :9]
    for _ in range(7):
        logits = run_with_head_output(tiny_bridge, grown, 1, 1, queries, new, offset=1)
        grown = torch.cat([grown, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(decoded, grown[:, 9:])
    own = read_head(tiny_bridge, ids, 1, 1, offset=1).output[:, queries]
    assert torch.equal(translate_with_head_output(tiny_bridge, ids, 1, 1, queries, own, offset=1), translate(tiny_bridge, ids, offset=1))


def test_translate_with_head_output_rejects_queries_after_sep(tiny_bridge, ids):
    with pytest.raises(ValueError, match="past <sep>"):
        translate_with_head_output(tiny_bridge, ids, 1, 0, [9], torch.zeros(4, 1, 16))


def test_teacher_forced_correct_reads_the_head_final_predictions_only():
    ids = torch.tensor([[1, 5, 6, 2, 6, 5]] * 3)  # <bos> a b <sep> b a
    predictions = torch.tensor([[0, 0, 0, 6, 5, 0],   # right at <sep> and at the first head-final word
                                [9, 9, 9, 6, 5, 9],   # the head-initial positions and the last position are not read
                                [0, 0, 0, 6, 6, 0]])  # second head-final word wrong
    logits = torch.nn.functional.one_hot(predictions, 10).float()
    assert teacher_forced_correct(logits, ids).tolist() == [True, True, False]
    assert teacher_forced_correct(logits, ids).dtype == np.bool_


def test_written_is_the_heads_share_of_the_attention_output(tiny_bridge, ids):
    _, cache = tiny_bridge.run_with_cache(ids)
    for layer in range(2):
        z = cache[f"blocks.{layer}.attn.hook_z"]
        bias = tiny_bridge.original_model.transformer.h[layer].attn.c_proj.bias
        total = written(tiny_bridge, layer, 0, z[:, :, 0]) + written(tiny_bridge, layer, 1, z[:, :, 1]) + bias
        assert total.shape == (4, 16, 32)
        assert torch.allclose(total, cache[f"blocks.{layer}.hook_attn_out"], atol=1e-5)


@pytest.mark.checkpoint
def test_written_on_the_checkpoint(bridge, ids):
    _, cache = bridge.run_with_cache(ids)
    z = cache["blocks.1.attn.hook_z"]
    bias = bridge.original_model.transformer.h[1].attn.c_proj.bias
    total = written(bridge, 1, 0, z[:, :, 0]) + written(bridge, 1, 1, z[:, :, 1]) + bias
    assert total.shape == (4, 16, 256)
    assert torch.allclose(total, cache["blocks.1.hook_attn_out"], atol=1e-4)


@pytest.mark.checkpoint
def test_the_checkpoint_translates_at_every_offset(bridge):
    probe = torch.tensor([VOCAB.encode(PROBE)])
    originals = torch.tensor(pair_fields(pairs_for_frame("F006", "det", 16))["ids_original"])
    for offset in SWAP_OFFSETS:
        assert VOCAB.decode(translate(bridge, probe, offset)[0].tolist()) == ["the", "dog", "this", "cat", "chases"]
        assert translated_correctly(bridge, originals, offset).all()
        assert teacher_forced_correct(bridge(originals, **position_ids(originals, offset)), originals).all()


@pytest.mark.checkpoint
def test_the_anchor_token_head_of_fig_7a(bridge):
    head = read_head(bridge, torch.tensor([VOCAB.encode(PROBE)]), layer=1, head=0)
    assert head.values.shape == (1, 12, 128)
    assert head.pattern[0, 1:6].argmax(-1).tolist() == [0, 0, 3, 3, 3]  # the dog -> <bos>; chases this cat -> chases
    assert float(head.pattern[0, [1, 2, 3, 4, 5], [0, 0, 3, 3, 3]].min()) > 0.9


@pytest.mark.checkpoint
def test_one_pass_and_greedy_agree_under_an_overwrite(bridge):
    """Zeroing layer 1 head 0 at the head-initial words breaks some sentences of F047 and F125; both tests name the same ones."""
    broken = 0
    for frame_id in ("F047", "F125"):
        originals = torch.tensor(pair_fields(pairs_for_frame(frame_id, "full", 8))["ids_original"])
        n = (originals.shape[1] - 2) // 2
        queries = list(range(1, n + 1))
        zero = torch.zeros(len(originals), n, 128)
        one_pass = teacher_forced_correct(run_with_head_output(bridge, originals, 1, 0, queries, zero), originals)
        decoded = translate_with_head_output(bridge, originals, 1, 0, queries, zero)
        greedy = (decoded == originals[:, n + 2:]).all(-1).numpy()
        assert (one_pass == greedy).all()
        broken += int((~greedy).sum())
    assert broken > 0


@pytest.mark.checkpoint
def test_docstring_examples_that_need_the_checkpoint(checkpoint, run_skipped_examples):
    failed, attempted = run_skipped_examples(headoutput)
    assert attempted >= 20 and failed == 0
