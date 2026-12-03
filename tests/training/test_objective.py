"""Tests of training/objective.py: model inputs with shifted positions, and the loss with ``<sep>`` and padding left out."""

from __future__ import annotations

import pytest
import torch

from grammar.vocab import VOCAB
from training.batches import encode, training_batch
from training.model import Architecture, build_model
from training.objective import loss_mask, masked_mean, model_inputs, token_losses, training_loss, word_masks

#       0      1    2    3       4     5      6    7    8     9       10..
PAIR = ("the", "dog", "chases", "cats"), ("the", "dog", "cats", "chases")


def pair_ids(length: int = 12) -> torch.Tensor:
    """``<bos> the dog chases cats <sep> the dog cats chases`` padded to ``length``."""
    return torch.tensor([encode(*PAIR)[:length]])


def test_model_inputs_on_a_hand_checked_example() -> None:
    ids = pair_ids(12)
    input_ids, attention_mask, position_ids = model_inputs(ids, torch.tensor([50]), n_positions=189)
    assert input_ids.tolist() == [ids[0, :-1].tolist()] and input_ids.shape == (1, 11)
    assert attention_mask.tolist() == [[True] * 10 + [False]]
    assert position_ids.tolist() == [list(range(50, 61))]


def test_position_ids_are_capped_at_the_end_of_the_table_only_on_padding() -> None:
    batch = training_batch(1)
    input_ids, attention_mask, position_ids = model_inputs(batch.ids, batch.offsets, n_positions=189)
    assert int(position_ids.max()) == 188
    uncapped = torch.arange(89)[None, :] + batch.offsets[:, None]
    assert torch.equal(position_ids[attention_mask], uncapped[attention_mask])      # real tokens: position + offset
    assert bool((uncapped[~attention_mask] >= position_ids[~attention_mask]).all())


def test_word_masks_on_a_hand_checked_example() -> None:
    head_initial, head_final = word_masks(pair_ids(12))
    assert head_initial.int().tolist() == [[0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]]
    assert head_final.int().tolist() == [[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0]]


def test_loss_mask_leaves_out_the_separator_and_padding() -> None:
    ids = pair_ids(12)
    mask = loss_mask(ids)
    # entry p is about predicting token p + 1: four English words, <sep> (left out), four Zapanese words, two pads
    assert mask.int().tolist() == [[1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0]]
    targets = ids[0, 1:][mask[0]]
    assert VOCAB.decode(targets.tolist()) == [*PAIR[0], *PAIR[1]]
    assert "<eos>" not in VOCAB.tokens                                   # nothing else exists to leave out


def test_masked_mean_is_a_mean_over_tokens_of_the_whole_batch() -> None:
    per_token = torch.tensor([[1.0, 2.0, 4.0, 100.0], [3.0, 100.0, 100.0, 100.0]], requires_grad=True)
    mask = torch.tensor([[True, True, True, False], [True, False, False, False]])
    loss = masked_mean(per_token, mask)
    assert loss.item() == pytest.approx((1 + 2 + 4 + 3) / 4)             # not the mean of the sentence means, (7/3 + 3) / 2
    loss.backward()
    assert per_token.grad.tolist() == [[0.25, 0.25, 0.25, 0.0], [0.25, 0.0, 0.0, 0.0]]


def test_token_losses_are_the_cross_entropy_of_the_next_token(tiny: Architecture) -> None:
    model = build_model(tiny, seed=0)
    ids, offsets = pair_ids(12), torch.tensor([7])
    per_token, logits = token_losses(model, ids, offsets)
    assert per_token.shape == (1, 11) and logits.shape == (1, 11, 271)
    by_hand = -torch.log_softmax(logits[0], dim=-1)[torch.arange(11), ids[0, 1:]]
    assert torch.allclose(per_token[0], by_hand, atol=1e-6)
    direct = model(input_ids=ids[:, :-1], attention_mask=ids[:, :-1] != 0, position_ids=torch.arange(7, 18)[None]).logits
    assert torch.equal(logits, direct)


def test_training_loss_ignores_what_is_predicted_at_the_separator_and_at_padding(tiny: Architecture) -> None:
    model = build_model(tiny, seed=0)
    ids, offsets = pair_ids(12), torch.tensor([0])
    loss, per_token = training_loss(model, ids, offsets)
    assert loss.item() == pytest.approx(per_token[0, [0, 1, 2, 3, 5, 6, 7, 8]].mean().item(), rel=1e-6)
    longer = torch.tensor([encode(*PAIR)[:20]])                           # more padding: the same loss
    assert training_loss(model, longer, offsets)[0].item() == pytest.approx(loss.item(), rel=1e-5)


def test_the_offset_changes_the_prediction(tiny: Architecture) -> None:
    model = build_model(tiny, seed=0)
    ids = pair_ids(12)
    at_0, at_50 = (token_losses(model, ids, torch.tensor([offset]))[1] for offset in (0, 50))
    assert not torch.allclose(at_0, at_50)


def test_loss_at_initialisation_is_about_log_vocabulary_size() -> None:
    batch = training_batch(1, batch_size=16)
    loss, _ = training_loss(build_model(seed=42), batch.ids, batch.offsets)
    assert loss.item() == pytest.approx(torch.log(torch.tensor(271.0)).item(), abs=0.1)
