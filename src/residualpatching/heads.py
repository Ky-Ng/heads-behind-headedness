"""Activation patching of single attention heads of the toy model (Sec 4.2, Table 2, Fig 6).

Sec 4.2: "Residual stream patching modifies the activations of both attention heads in each layer
simultaneously; thus, we perform activation patching at the level of individual attention heads. [...] we
patch each head individually and both heads simultaneously."

What is patched is a head's ``blocks.L.attn.hook_z``: its attention-weighted sum of value vectors, before the
output projection that writes it to the residual stream. For every layer, every head set of
:data:`HEAD_SETS` and every prediction position ``p``, the counterfactual run's ``z`` at ``p`` replaces the
original run's ``z`` at ``p``, and the logits at ``p`` are kept. Only the prediction position is patched: the
head-initial positions keep the original's activations.

Patching both heads of a layer replaces the whole attention output of that layer at ``p`` and nothing else:
the residual stream that enters the layer at ``p`` stays the original's. It is therefore not the residual-stream
patch of ``residualpatching.patch``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from jaxtyping import Float, Int
from torch import Tensor

from residualpatching.counterfactuals import CounterfactualPair
from residualpatching.patch import BATCH_SIZE, PatchResult, pair_fields

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

HEAD_SETS: Mapping[str, tuple[int, ...]] = MappingProxyType({"h0": (0,), "h1": (1,), "both": (0, 1)})
"""Name of a head set -> the heads of a layer patched together, in the order of the head-set axis:
the columns "Head 0", "Head 1" and "Both" of Table 2. The paper's model has two heads per layer."""


@dataclass(frozen=True)
class HeadPatchResult(PatchResult):
    """The single-head patching of one frame (the data of Table 2 and Fig 6).

    Parameters
    ----------
    head_sets : tuple[str, ...]
        Keys of :data:`HEAD_SETS`, in the order of the ``head_set`` axis.

    Notes
    -----
    ``logits`` is ``Float[np.ndarray, "pair layer head_set prediction vocab"]``: ``logits[i, L, h, k]`` are the
    logits at ``prediction_positions[k]`` of pair ``i``'s original run with ``z`` of the heads ``head_sets[h]``
    of layer ``L`` replaced at that position by the counterfactual's.

    Examples
    --------
    >>> from residualpatching.counterfactuals import pairs_for_frame
    >>> from residualpatching.model import load_bridge
    >>> result = patch_heads(load_bridge(), pairs_for_frame("F007", "det", 2))  # doctest: +SKIP
    >>> result.head_sets, result.logits.shape  # doctest: +SKIP
    (('h0', 'h1', 'both'), (2, 4, 3, 9, 271))
    """

    head_sets: tuple[str, ...]


@torch.no_grad()
def run_head_patched(bridge: TransformerBridge, ids: Int[Tensor, "batch seq"], layer: int, heads: tuple[int, ...],
                     positions: Int[Tensor, " batch"], z: Float[Tensor, "batch head d_head"]) -> Float[Tensor, "batch seq vocab"]:
    """Run sequences with the ``z`` of some heads of one layer replaced at one position each.

    Parameters
    ----------
    bridge : TransformerBridge
    ids : Int[Tensor, "batch seq"]
        The original sequences.
    layer : int
    heads : tuple[int, ...]
        Heads of ``layer`` to patch.
    positions : Int[Tensor, " batch"]
        The patched position of each sequence.
    z : Float[Tensor, "batch head d_head"]
        ``z[b, h]`` replaces ``blocks.<layer>.attn.hook_z`` of sequence ``b`` at ``(positions[b], h)`` for every
        ``h`` in ``heads``. All heads of the layer are passed; the others are ignored.

    Returns
    -------
    Float[Tensor, "batch seq vocab"]

    Examples
    --------
    Layer 3 moves determiners (Table 2). Position 8 of this pair predicts the object's determiner: with both
    layer-3 heads patched there, the model predicts the counterfactual's ``the`` instead of ``every``.

    >>> from grammar.vocab import VOCAB
    >>> from residualpatching.counterfactuals import pairs_for_frame
    >>> from residualpatching.model import load_bridge
    >>> bridge, stimuli = load_bridge(), pair_fields(pairs_for_frame("F002", "det", 1))  # doctest: +SKIP
    >>> original, counterfactual = torch.tensor(stimuli["ids_original"]), torch.tensor(stimuli["ids_counterfactual"])  # doctest: +SKIP
    >>> VOCAB.decode([int(original[0, 9]), int(counterfactual[0, 9])])  # doctest: +SKIP
    ['every', 'the']
    >>> _, cache = bridge.run_with_cache(counterfactual)  # doctest: +SKIP
    >>> patched = run_head_patched(bridge, original, 3, (0, 1), torch.tensor([8]), cache["blocks.3.attn.hook_z"][:, 8])  # doctest: +SKIP
    >>> VOCAB.decode([int(bridge(original)[0, 8].argmax()), int(patched[0, 8].argmax())])  # doctest: +SKIP
    ['every', 'the']
    """
    rows = torch.arange(ids.shape[0], device=ids.device)
    chosen = list(heads)

    def overwrite(z_original: Tensor, hook: Any) -> Tensor:  # forward hook: the chosen heads at positions[b], in place
        z_original[rows[:, None], positions[:, None], chosen, :] = z[:, chosen, :].to(z_original.dtype)
        return z_original

    return bridge.run_with_hooks(ids, fwd_hooks=[(f"blocks.{layer}.attn.hook_z", overwrite)])


@torch.no_grad()
def patch_heads(bridge: TransformerBridge, pairs: Sequence[CounterfactualPair]) -> HeadPatchResult:
    """Patch every layer and head set at every prediction position, for all pairs of a frame (the experiment of Sec 4.2).

    Parameters
    ----------
    bridge : TransformerBridge
        From ``model.load_bridge``.
    pairs : Sequence[CounterfactualPair]
        Pairs of one frame and one skeleton (``counterfactuals.pairs_for_frame``).

    Returns
    -------
    HeadPatchResult
        ``logits`` has shape ``[pair, layer, head_set, prediction, vocab]``, float32, without NaN.

    Examples
    --------
    >>> from residualpatching.counterfactuals import pairs_for_frame
    >>> from residualpatching.model import load_bridge
    >>> result = patch_heads(load_bridge(), pairs_for_frame("F007", "det", 32))  # about 4 s on 2 CPU threads  # doctest: +SKIP
    >>> result.logits.shape, result.prediction_positions  # doctest: +SKIP
    ((32, 4, 3, 9, 271), (10, 11, 12, 13, 14, 15, 16, 17, 18))
    """
    device = next(bridge.parameters()).device
    stimuli = pair_fields(pairs)
    ids_original = torch.tensor(stimuli["ids_original"], device=device)
    ids_counterfactual = torch.tensor(stimuli["ids_counterfactual"], device=device)
    n_pairs = ids_original.shape[0]
    predictions = torch.tensor(stimuli["prediction_positions"], device=device)
    z_names = [f"blocks.{layer}.attn.hook_z" for layer in range(bridge.cfg.n_layers)]

    original_logits = bridge(ids_original)
    counterfactual_logits, cache = bridge.run_with_cache(ids_counterfactual, names_filter=lambda name: name in z_names)
    logits = np.full((n_pairs, len(z_names), len(HEAD_SETS), len(predictions), original_logits.shape[-1]), np.nan,
                     dtype=np.float32)
    pair_index = torch.arange(n_pairs, device=device).repeat_interleave(len(predictions))  # one run per (pair, prediction)
    prediction_index = torch.arange(len(predictions), device=device).repeat(n_pairs)
    position_index = predictions[prediction_index]
    for layer, z_name in enumerate(z_names):
        z_counterfactual = cache[z_name]  # [pair, seq, head, d_head]
        for h, heads in enumerate(HEAD_SETS.values()):
            for start in range(0, n_pairs * len(predictions), BATCH_SIZE):
                batch = slice(start, start + BATCH_SIZE)
                i, k, q = pair_index[batch], prediction_index[batch], position_index[batch]
                patched = run_head_patched(bridge, ids_original[i], layer, heads, q, z_counterfactual[i, q])
                rows = torch.arange(len(i), device=device)
                logits[i.cpu().numpy(), layer, h, k.cpu().numpy()] = patched[rows, q].float().cpu().numpy()
    return HeadPatchResult(**stimuli, original_logits=original_logits.float().cpu().numpy(),
                           counterfactual_logits=counterfactual_logits.float().cpu().numpy(), logits=logits,
                           head_sets=tuple(HEAD_SETS))
