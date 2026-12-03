"""Residual-stream activation patching (Sec 3.3) of a Hugging Face decoder through plain forward hooks.

Used for Gemma-3-4b-it in Sec 6 and App. B.3 (Figs 9, 10, 11), where the toy pipeline (word-level vocabulary,
TransformerLens) does not apply. The patch sites are the rows of those figures:

    site 0      output of the token-embedding module (the stream entering layer 0)
    site l + 1  output of decoder layer ``l`` (the stream leaving layer ``l``)

One patched run replaces the original run's activation at one site and one position by the counterfactual run's
activation at the same site and position, and reads the logits of chosen tokens at the last position.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import torch
from jaxtyping import Float, Int
from torch import Tensor, nn


def decoder_stack(model: nn.Module) -> tuple[nn.Module, list[nn.Module]]:
    """Find the token-embedding module and the decoder layers of a Hugging Face causal language model.

    Parameters
    ----------
    model : nn.Module
        A model with a submodule that owns both ``embed_tokens`` and ``layers`` (Gemma and most other decoders).

    Returns
    -------
    tuple[nn.Module, list[nn.Module]]
        The embedding module and the layers in order: the ``n_layers + 1`` patch sites.

    Raises
    ------
    ValueError
        When no submodule has both attributes.

    Examples
    --------
    >>> from transformers import Gemma3ForCausalLM, Gemma3TextConfig
    >>> tiny = Gemma3ForCausalLM(Gemma3TextConfig(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
    ...                                           num_attention_heads=2, num_key_value_heads=1, head_dim=4))
    >>> embed, layers = decoder_stack(tiny)
    >>> type(embed).__name__, len(layers)
    ('Gemma3TextScaledWordEmbedding', 2)
    """
    for module in model.modules():
        if hasattr(module, "embed_tokens") and hasattr(module, "layers"):
            return module.embed_tokens, list(module.layers)
    raise ValueError("no submodule with both `embed_tokens` and `layers`")


def site_names(n_layers: int) -> list[str]:
    """Row labels of the patch sites, bottom to top, with 0-indexed layers as in Figs 4, 9, 10, 11.

    Parameters
    ----------
    n_layers : int

    Returns
    -------
    list[str]
        ``n_layers + 1`` labels.

    Examples
    --------
    >>> site_names(2)
    ['Embedding', 'Layer 0', 'Layer 1']
    """
    return ["Embedding"] + [f"Layer {layer}" for layer in range(n_layers)]


def _stream(output: Tensor | tuple) -> Tensor:
    """The residual stream in a module's output.

    Parameters
    ----------
    output : Tensor | tuple
        What a forward hook receives: a tensor, or a tuple whose first element is the stream, depending on the
        module and on the version of ``transformers``.

    Returns
    -------
    Tensor
        The stream itself (not a copy), so writing to it in a hook changes the forward pass.

    Examples
    --------
    >>> x = torch.zeros(1, 2, 3)
    >>> _stream(x) is x, _stream((x, None)) is x
    (True, True)
    """
    return output[0] if isinstance(output, tuple) else output


@torch.no_grad()
def run_with_cache(model: nn.Module, ids: Int[Tensor, "batch seq"]) -> tuple[Float[Tensor, "site batch seq d"],
                                                                             Float[Tensor, "batch seq vocab"]]:
    """Run the model once and keep the residual stream at every site.

    Parameters
    ----------
    model : nn.Module
        A Hugging Face causal language model (see :func:`decoder_stack`).
    ids : Int[Tensor, "batch seq"]
        Token ids on the model's device, without padding.

    Returns
    -------
    tuple[Float[Tensor, "site batch seq d"], Float[Tensor, "batch seq vocab"]]
        The stream at the ``n_layers + 1`` sites and the logits.

    Examples
    --------
    >>> from transformers import Gemma3ForCausalLM, Gemma3TextConfig
    >>> tiny = Gemma3ForCausalLM(Gemma3TextConfig(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
    ...                                           num_attention_heads=2, num_key_value_heads=1, head_dim=4)).eval()
    >>> stream, logits = run_with_cache(tiny, torch.tensor([[1, 2, 3, 4]]))
    >>> tuple(stream.shape), tuple(logits.shape)
    ((3, 1, 4, 8), (1, 4, 32))
    """
    embed, layers = decoder_stack(model)
    kept: list[Tensor] = []
    handles = [module.register_forward_hook(lambda _module, _args, output: kept.append(_stream(output).detach().clone()))
               for module in (embed, *layers)]
    try:
        logits = model(input_ids=ids).logits
    finally:
        for handle in handles:
            handle.remove()
    assert len(kept) == len(layers) + 1, (len(kept), len(layers))
    return torch.stack(kept), logits


def _overwrite(_module: nn.Module, _args: tuple, output: Tensor | tuple, *, rows: Int[Tensor, " position"],
               where: Int[Tensor, " position"], source: Float[Tensor, "seq d"]) -> None:
    """Forward hook of one patched site: write the source stream into the module's output, in place.

    Row ``j`` of the batch is overwritten at position ``where[j]`` and nowhere else, so every row is its own patched
    run. The hook returns nothing; the forward pass goes on with the changed tensor.

    Parameters
    ----------
    _module : nn.Module
        The hooked module (unused).
    _args : tuple
        Its inputs (unused).
    output : Tensor | tuple
        Its output, ``[position, seq, d]`` once reduced by :func:`_stream`.
    rows : Int[Tensor, " position"]
        ``0 .. position - 1``: the rows of the batch.
    where : Int[Tensor, " position"]
        The patched position of each row.
    source : Float[Tensor, "seq d"]
        The counterfactual run's stream at this site.

    Examples
    --------
    >>> output = torch.zeros(2, 3, 1)
    >>> _overwrite(None, (), (output,), rows=torch.tensor([0, 1]), where=torch.tensor([2, 0]),
    ...            source=torch.tensor([[1.0], [2.0], [3.0]]))
    >>> output[..., 0].tolist()
    [[0.0, 0.0, 3.0], [1.0, 0.0, 0.0]]
    """
    stream = _stream(output)
    stream[rows, where] = source[where].to(stream.dtype)


@torch.no_grad()
def patch_grid(model: nn.Module, original: Int[Tensor, " seq"], source: Float[Tensor, "site seq d"],
               positions: Sequence[int], tokens: Int[Tensor, " k"]) -> Float[Tensor, "site position k"]:
    """Patch one site at one position at a time into the original run and read the logits of ``tokens`` at the last position.

    For every site there is one forward pass over a batch holding one copy of the original prompt per patched position.

    Parameters
    ----------
    model : nn.Module
        A Hugging Face causal language model (see :func:`decoder_stack`).
    original : Int[Tensor, " seq"]
        Token ids of the original prompt.
    source : Float[Tensor, "site seq d"]
        The counterfactual run's stream at every site (:func:`run_with_cache` on the counterfactual prompt, one row
        of the batch). The two prompts have the same length.
    positions : Sequence[int]
        Token positions to patch, one patched run each.
    tokens : Int[Tensor, " k"]
        Token ids whose logits are read.

    Returns
    -------
    Float[Tensor, "site position k"]
        ``out[s, j]``: the logits of ``tokens`` at the last position when site ``s`` is patched at ``positions[j]``,
        as float32.

    Examples
    --------
    Patching the last layer at the last position gives the counterfactual's logits there.

    >>> from transformers import Gemma3ForCausalLM, Gemma3TextConfig
    >>> _ = torch.manual_seed(0)
    >>> tiny = Gemma3ForCausalLM(Gemma3TextConfig(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
    ...                                           num_attention_heads=2, num_key_value_heads=1, head_dim=4)).eval()
    >>> og, cf = torch.tensor([1, 2, 3, 4]), torch.tensor([1, 9, 3, 4])
    >>> stream, cf_logits = run_with_cache(tiny, cf[None])
    >>> out = patch_grid(tiny, og, stream[:, 0], [1, 3], torch.tensor([5, 6]))
    >>> tuple(out.shape), torch.allclose(out[-1, 1], cf_logits[0, -1, [5, 6]], atol=1e-5)
    ((3, 2, 2), True)
    """
    embed, layers = decoder_stack(model)
    modules = (embed, *layers)
    assert source.shape[0] == len(modules) and source.shape[1] == original.shape[0], (tuple(source.shape), len(modules))
    rows = torch.arange(len(positions), device=original.device)
    where = torch.as_tensor(list(positions), device=original.device)
    batch = original[None].expand(len(positions), -1)
    out = []
    for site, module in enumerate(modules):
        handle = module.register_forward_hook(partial(_overwrite, rows=rows, where=where, source=source[site]))
        try:
            logits = model(input_ids=batch).logits
        finally:
            handle.remove()
        out.append(logits[:, -1][:, tokens].float())
    return torch.stack(out)
