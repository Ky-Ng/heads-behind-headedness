"""Invariants of the hook-based residual-stream patcher (``residualpatching.hf_patch``) on a tiny random Gemma 3 text model.

No download: the model is built from a config with random weights.
"""

from __future__ import annotations

import pytest
import torch
import transformers

from residualpatching.hf_patch import decoder_stack, patch_grid, run_with_cache, site_names

ORIGINAL = torch.tensor([1, 2, 3, 4, 5, 6])
COUNTERFACTUAL = torch.tensor([1, 2, 9, 4, 5, 6])  # differs at position 2 only
TOKENS = torch.tensor([7, 8, 10])


@pytest.fixture(scope="module")
def tiny():
    """A 3-layer random Gemma 3 text model on the CPU."""
    torch.manual_seed(0)
    config = transformers.Gemma3TextConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                                           num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    return transformers.Gemma3ForCausalLM(config).eval()


@pytest.fixture(scope="module")
def runs(tiny):
    """Unpatched logits at the last position for both prompts, the counterfactual stream, and the full patch grid."""
    _, og_logits = run_with_cache(tiny, ORIGINAL[None])
    stream, cf_logits = run_with_cache(tiny, COUNTERFACTUAL[None])
    grid = patch_grid(tiny, ORIGINAL, stream[:, 0], list(range(len(ORIGINAL))), TOKENS)
    return og_logits[0, -1, TOKENS], cf_logits[0, -1, TOKENS], stream[:, 0], grid


def test_sites_are_embedding_plus_layers(tiny, runs):
    _, layers = decoder_stack(tiny)
    assert len(layers) == 3 and site_names(3) == ["Embedding", "Layer 0", "Layer 1", "Layer 2"]
    assert runs[2].shape == (4, 6, 16) and runs[3].shape == (4, 6, 3) and runs[3].dtype == torch.float32


def test_a_model_without_a_decoder_stack_is_refused():
    with pytest.raises(ValueError, match="embed_tokens"):
        decoder_stack(torch.nn.Linear(2, 2))


def test_cached_stream_is_the_stream_of_the_forward_pass():
    """Site 0 is what enters layer 0 and site l + 1 what leaves layer l: the hidden states the model itself reports.

    The model reports its last hidden state after the final normalisation, so the last site is compared after it.
    A model of its own is used because ``output_hidden_states=True`` leaves transformers' own hooks on the modules.
    """
    torch.manual_seed(1)
    config = transformers.Gemma3TextConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                                           num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    model = transformers.Gemma3ForCausalLM(config).eval()
    stream, logits = run_with_cache(model, ORIGINAL[None])
    with torch.no_grad():
        reported = model(input_ids=ORIGINAL[None], output_hidden_states=True)
        last = model.model.norm(stream[3])
    assert len(reported.hidden_states) == 4
    for site in range(3):
        assert torch.allclose(stream[site], reported.hidden_states[site], atol=1e-6)
    assert torch.allclose(last, reported.hidden_states[3], atol=1e-6) and torch.allclose(logits, reported.logits, atol=1e-6)


def test_unpatched_prompts_differ(runs):
    og, cf, _, _ = runs
    assert not torch.allclose(og, cf, atol=1e-4)


def test_positions_before_the_first_difference_are_a_no_op(runs):
    """Positions 0 and 1 have the same tokens and the same left context in both prompts: patching them changes nothing."""
    og, _, _, grid = runs
    assert torch.allclose(grid[:, :2], og.expand(4, 2, 3), atol=1e-5)


def test_embedding_patch_at_the_only_different_token_gives_the_counterfactual(runs):
    _, cf, _, grid = runs
    assert torch.allclose(grid[0, 2], cf, atol=1e-5)


def test_last_layer_patch_moves_the_output_only_at_the_last_position(runs):
    og, cf, _, grid = runs
    assert torch.allclose(grid[-1, -1], cf, atol=1e-5)
    assert torch.allclose(grid[-1, :-1], og.expand(5, 3), atol=1e-5)


def test_every_cell_equals_one_patched_run_written_by_hand(tiny, runs):
    """``grid[site, position]`` is a single forward pass of the original prompt with one activation replaced."""
    _, _, stream, grid = runs
    embed, layers = decoder_stack(tiny)
    for site, module in enumerate((embed, *layers)):
        for position in (0, 2, 5):
            def replace(_module, _args, output, site=site, position=position):
                (output[0] if isinstance(output, tuple) else output)[0, position] = stream[site, position]

            handle = module.register_forward_hook(replace)
            try:
                with torch.no_grad():
                    by_hand = tiny(input_ids=ORIGINAL[None]).logits[0, -1, TOKENS]
            finally:
                handle.remove()
            assert torch.allclose(grid[site, position], by_hand, atol=1e-6), (site, position)


def test_a_subset_of_positions_gives_the_same_columns(tiny, runs):
    """Each patched run is independent of the others in its batch."""
    _, _, stream, grid = runs
    some = patch_grid(tiny, ORIGINAL, stream, [5, 2], TOKENS)
    assert some.shape == (4, 2, 3)
    assert torch.allclose(some[:, 0], grid[:, 5], atol=1e-6) and torch.allclose(some[:, 1], grid[:, 2], atol=1e-6)


def test_hooks_are_removed(tiny, runs):
    """An unpatched run after patching reproduces the unpatched logits: no hook is left on the model."""
    og, _, _, _ = runs
    _, logits = run_with_cache(tiny, ORIGINAL[None])
    assert torch.allclose(logits[0, -1, TOKENS], og, atol=1e-6)
    embed, layers = decoder_stack(tiny)
    assert all(len(module._forward_hooks) == 0 for module in (embed, *layers))


def test_source_must_match_the_model_and_the_prompt(tiny, runs):
    _, _, stream, _ = runs
    with pytest.raises(AssertionError):
        patch_grid(tiny, ORIGINAL, stream[:-1], [0], TOKENS)  # one site short
    with pytest.raises(AssertionError):
        patch_grid(tiny, ORIGINAL[:-1], stream, [0], TOKENS)  # other prompt length
