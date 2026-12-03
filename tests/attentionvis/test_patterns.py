"""Attention extraction (``attentionvis.patterns``): the stored probabilities, the translation check, the cut of Fig 7.

Reference values of the paper's checkpoint come from the research repository: its ``attentionvis.patterns.collect``
and ``paper_l1h0.english_quadrant`` were run on the sentence of Fig 7a with its own interpreter, and the values
below are that output at two decimals.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from attentionvis import patterns
from attentionvis.patterns import SentencePatterns, collect, head_initial_attention, load_eager
from grammar.vocab import VOCAB

FIG7A = ("<bos>", "the", "dog", "chases", "this", "cat", "<sep>", "the", "dog", "this", "cat", "chases")
"""The sentence of Fig 7a with its head-final translation."""

FIG7C = ("<bos>", "the", "dog", "which", "birds", "who", "fly", "see", "chases", "this", "cat",
         "<sep>", "the", "fly", "who", "birds", "see", "which", "dog", "this", "cat", "chases")
"""The sentence of Fig 7c with its head-final translation."""


def test_load_eager_sets_eager_attention_and_evaluation_mode(tiny_dir, tiny_model):
    assert tiny_model.config._attn_implementation == "eager"
    assert not tiny_model.training
    assert (tiny_model.config.n_layer, tiny_model.config.n_head) == (2, 2)
    out = tiny_model(input_ids=torch.tensor([VOCAB.encode(FIG7A)]), output_attentions=True)
    assert len(out.attentions) == 2 and out.attentions[0].shape == (1, 2, 12, 12)


def test_load_eager_needs_a_model_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_eager(tmp_path)


def test_collect_keeps_every_head_in_half_precision(tiny_model):
    result = collect(tiny_model, FIG7A)
    assert result.tokens == FIG7A and result.sep == 6
    assert result.patterns.shape == (2, 2, 12, 12) and result.patterns.dtype == np.float16
    values = result.patterns.astype(np.float64)
    assert np.allclose(values.sum(-1), 1, atol=2e-3)
    assert np.triu(values, 1).max() == 0  # causal: no attention to later positions
    assert values[:, :, 0, 0].min() == 1  # <bos> sees only itself


def test_collect_equals_the_models_attention_probabilities(tiny_model):
    ids = torch.tensor([VOCAB.encode(FIG7A)])
    with torch.no_grad():
        out = tiny_model(input_ids=ids, output_attentions=True)
    expected = torch.stack(out.attentions, 1)[0].half().numpy()
    assert np.array_equal(collect(tiny_model, FIG7A).patterns, expected)


def test_correct_is_teacher_forced_exact_match(tiny_model):
    # the head-final side is the random model's own greedy continuation, so the model "translates" it
    tokens = ["<bos>", "the", "dog", "naps", "<sep>"]
    for _ in range(3):
        with torch.no_grad():
            logits = tiny_model(input_ids=torch.tensor([VOCAB.encode(tokens)])).logits
        tokens.append(VOCAB.decode([int(logits[0, -1].argmax())])[0])
    assert collect(tiny_model, tokens).correct is True
    for position in (5, 6, 7):  # one wrong word anywhere after <sep> makes the sentence wrong
        wrong = list(tokens)
        wrong[position] = "cat" if tokens[position] != "cat" else "dog"
        assert collect(tiny_model, wrong).correct is False
    assert collect(tiny_model, FIG7A).correct is False  # a random model does not translate


def test_correct_is_the_rule_of_the_interventions(tiny_model):
    """Fig 7 and the interventions of Sec 5 filter sentences with the same exact-match rule."""
    from residualpatching.headoutput import teacher_forced_correct

    ids = torch.tensor([VOCAB.encode(FIG7A)])
    with torch.no_grad():
        logits = tiny_model(input_ids=ids).logits
    assert collect(tiny_model, FIG7A).correct is bool(teacher_forced_correct(logits, ids)[0])
    with pytest.raises(ValueError, match="even length"):
        collect(tiny_model, FIG7A[:-1])  # not a full sequence <bos> head-initial <sep> head-final


def test_head_initial_attention_is_the_block_before_sep():
    values = np.arange(2 * 2 * 6 * 6, dtype=np.float16).reshape(2, 2, 6, 6) / 256
    result = SentencePatterns(("<bos>", "dogs", "nap", "<sep>", "dogs", "nap"), values, True)
    cut = head_initial_attention(result, 1, 0)
    assert cut.shape == (3, 3) and cut.dtype == np.float64
    assert np.array_equal(cut, values[1, 0, :3, :3].astype(np.float64))
    assert not np.array_equal(cut, head_initial_attention(result, 1, 1))


@pytest.mark.checkpoint
def test_checkpoint_model(model):
    assert (model.config.n_layer, model.config.n_head, model.config.n_embd) == (4, 2, 256)
    assert model.config._attn_implementation == "eager"


@pytest.mark.checkpoint
def test_fig7a_attention_of_layer_1_head_0(model):
    result = collect(model, FIG7A)
    assert result.correct is True
    assert result.patterns.shape == (4, 2, 12, 12)
    attention = head_initial_attention(result, 1, 0)
    assert attention.shape == (6, 6)
    # research code, at two decimals: the -> <bos>, dog -> <bos>, chases -> chases, this -> chases, cat -> chases
    reference = {(1, 0): 0.92, (2, 0): 0.94, (3, 3): 0.99, (4, 3): 0.97, (5, 3): 0.94}
    for (query, key), value in reference.items():
        assert round(float(attention[query, key]), 2) == value, (query, key)


@pytest.mark.checkpoint
def test_patterns_equal_the_bridge_hook_pattern(model, checkpoint):
    """Fig 7 reads the Hugging Face model; the interventions of Sec 5 hook the TransformerLens bridge. Same numbers."""
    from residualpatching.model import load_bridge

    result = collect(model, FIG7C)
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(4)]
    _, cache = load_bridge(checkpoint).run_with_cache(torch.tensor([VOCAB.encode(FIG7C)]), names_filter=lambda name: name in names)
    bridge_patterns = torch.stack([cache[name] for name in names], 1)[0].float().numpy()
    assert bridge_patterns.shape == result.patterns.shape
    assert np.abs(bridge_patterns - result.patterns.astype(np.float32)).max() < 1e-3  # half-precision storage


@pytest.mark.checkpoint
def test_examples_that_need_the_checkpoint(run_skipped_examples, checkpoint):
    failed, attempted = run_skipped_examples(patterns)
    assert attempted > 0 and failed == 0
