"""Residual-stream activation patching of the toy model: one counterfactual activation written into the original run (Sec 3.3, Sec 4.1, Fig 4).

Sec 3.3: "we run a forward pass on a counterfactual prompt x_cf and cache the activation of a component a'.
The intervened output of the model is a forward pass on the original input x_og, except that the original
activation of the specific component is replaced with a'."

:func:`patch_grid` does this for every residual-stream site (``residualpatching.sites.residual_sites``) and
every position of the sequence, one (site, position) per patched run, for all pairs of a frame at once. The
pairs of a frame have the same length, so a site is a batch holding one copy of each original per position,
each copy with one position overwritten from the cache of its counterfactual. Everything after the patch is
recomputed by the model. The logits at every prediction position are kept, so each metric of
``residualpatching.metrics`` is computed afterwards without another run.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from jaxtyping import Float, Int
from torch import Tensor

from grammar.vocab import VOCAB, sequence
from residualpatching.counterfactuals import CounterfactualPair
from residualpatching.model import position_ids
from residualpatching.sites import predicted_parts_of_speech, prediction_positions, residual_sites, source_positions

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

BATCH_SIZE: int = 512
"""Sequences per forward pass of the patched runs. Not stated in the paper; the value of the research code."""


@dataclass(frozen=True)
class PatchResult:
    """What a patching experiment on the pairs of one frame returns: the pairs, the two unpatched runs, the patched logits.

    Parameters
    ----------
    frame_id : str
    tokens_original : tuple[tuple[str, ...], ...]
        Per pair, the original as words: ``<bos> head-initial <sep> head-final``. The summaries of
        ``residualpatching.metrics`` name a position by the words of pair 0.
    ids_original, ids_counterfactual : Int[np.ndarray, "pair seq"]
        The original and the counterfactual sequences as token ids.
    prediction_positions : tuple[int, ...]
        Positions whose next-token logits are scored (``sites.prediction_positions``); the same for every pair.
    source_positions : tuple[int, ...]
        Per prediction position, the head-initial position of the word it predicts.
    parts_of_speech : tuple[str, ...]
        Per prediction position, the part of speech of the word it predicts.
    original_logits, counterfactual_logits : Float[np.ndarray, "pair seq vocab"]
        Logits of the unpatched runs on the original and on the counterfactual.
    logits : Float[np.ndarray, "pair *patch prediction vocab"]
        Logits at each prediction position in each patched run. The axes between ``pair`` and ``prediction``
        name the patch; the subclasses say what they are.

    Examples
    --------
    >>> result = PatchResult("F001", (("<bos>", "cat", "naps", "<sep>", "cat", "naps"),), np.array([[1, 5, 9, 2, 5, 9]]),
    ...                      np.array([[1, 6, 8, 2, 6, 8]]), (3, 4), (1, 2), ("noun", "verb"),
    ...                      np.zeros((1, 6, 12), np.float32), np.zeros((1, 6, 12), np.float32), np.zeros((1, 2, 12), np.float32))
    >>> result.ids_original.shape, result.logits.shape
    ((1, 6), (1, 2, 12))
    """

    frame_id: str
    tokens_original: tuple[tuple[str, ...], ...]
    ids_original: np.ndarray
    ids_counterfactual: np.ndarray
    prediction_positions: tuple[int, ...]
    source_positions: tuple[int, ...]
    parts_of_speech: tuple[str, ...]
    original_logits: np.ndarray
    counterfactual_logits: np.ndarray
    logits: np.ndarray


@dataclass(frozen=True)
class ResidualPatchResult(PatchResult):
    """The residual-stream patching grid of one frame (the data of Fig 4).

    Parameters
    ----------
    sites : tuple[str, ...]
        Hook names of the patched sites, in the order of the ``site`` axis (``sites.residual_sites``).

    Notes
    -----
    ``logits`` is ``Float[np.ndarray, "pair site position prediction vocab"]``: ``logits[i, s, q, k]`` are the
    logits at ``prediction_positions[k]`` of pair ``i``'s original run with the counterfactual's residual stream
    written at site ``s`` and position ``q``. Entries with ``q > prediction_positions[k]`` are NaN: the model is
    causal, so a patch after the prediction position cannot reach it.

    Examples
    --------
    >>> from residualpatching.counterfactuals import pairs_for_frame
    >>> from residualpatching.model import load_bridge
    >>> result = patch_grid(load_bridge(), pairs_for_frame("F002", "det", 2))  # doctest: +SKIP
    >>> result.sites  # doctest: +SKIP
    ('blocks.0.hook_resid_pre', 'blocks.0.hook_resid_post', 'blocks.1.hook_resid_post', 'blocks.2.hook_resid_post', 'blocks.3.hook_resid_post')
    >>> result.logits.shape, bool(np.isnan(result.logits[:, :, 7:, 0]).all())  # doctest: +SKIP
    ((2, 5, 12, 5, 271), True)
    """

    sites: tuple[str, ...]


def pair_fields(pairs: Sequence[CounterfactualPair], same_layout: bool = True) -> dict[str, Any]:
    """The fields of a :class:`PatchResult` that describe the pairs of a frame.

    Parameters
    ----------
    pairs : Sequence[CounterfactualPair]
        Pairs of one frame and one skeleton, hence of one sequence layout; or, with ``same_layout=False``, pairs
        whose originals share one layout and whose counterfactuals share another of the same length (the minimal
        pairs of ``counterfactuals.minimal_pairs_for_frame``).
    same_layout : bool
        Whether every sentence of every pair must have the layout of the first original. When False the
        prediction positions, source positions and parts of speech are those of the originals; the source
        positions of the counterfactuals differ, which is the point of such pairs.

    Returns
    -------
    dict[str, Any]
        ``frame_id``, ``tokens_original``, ``ids_original``, ``ids_counterfactual``, ``prediction_positions``,
        ``source_positions`` and ``parts_of_speech``, as :class:`PatchResult` holds them.

    Raises
    ------
    ValueError
        When the pairs do not share one layout; with ``same_layout=False``, when the originals do not, the
        counterfactuals do not, or the two sides differ in length.

    Examples
    --------
    >>> from residualpatching.counterfactuals import pairs_for_frame
    >>> described = pair_fields(pairs_for_frame("F002", "det", 2))
    >>> " ".join(described["tokens_original"][0])
    '<bos> this cat rescues every vulture <sep> this cat every vulture rescues'
    >>> described["ids_original"].shape, described["prediction_positions"], described["source_positions"]
    ((2, 12), (6, 7, 8, 9, 10), (1, 2, 4, 5, 3))
    >>> described["parts_of_speech"]
    ('determiner', 'noun', 'determiner', 'noun', 'verb')

    Minimal pairs: the originals start their head-final side at position 1, the counterfactuals at position 5.

    >>> from residualpatching.counterfactuals import minimal_pairs_for_frame
    >>> pairs = minimal_pairs_for_frame("F007", "det_to_adj", 2)
    >>> pair_fields(pairs)
    Traceback (most recent call last):
    ...
    ValueError: pairs of F007 with different sequence layouts
    >>> described = pair_fields(pairs, same_layout=False)
    >>> described["prediction_positions"][0], described["source_positions"][0], pairs[0].counterfactual.source[0] + 1
    (10, 1, 5)
    """
    first = pairs[0].original
    first_counterfactual = first if same_layout else pairs[0].counterfactual
    if len(first_counterfactual.head_initial) != len(first.head_initial):
        raise ValueError(f"pairs of {pairs[0].frame_id} with sentences of different lengths")
    for pair in pairs:
        if any(sentence.head_final_tokens != reference.head_final_tokens or sentence.source != reference.source
               for sentence, reference in ((pair.original, first), (pair.counterfactual, first_counterfactual))):
            raise ValueError(f"pairs of {pairs[0].frame_id} with different sequence layouts")
    tokens_original = tuple(tuple(sequence(p.original.head_initial, p.original.head_final)) for p in pairs)
    counterfactuals = (sequence(p.counterfactual.head_initial, p.counterfactual.head_final) for p in pairs)
    return {
        "frame_id": pairs[0].frame_id,
        "tokens_original": tokens_original,
        "ids_original": np.array([VOCAB.encode(tokens) for tokens in tokens_original]),
        "ids_counterfactual": np.array([VOCAB.encode(tokens) for tokens in counterfactuals]),
        "prediction_positions": prediction_positions(first),
        "source_positions": source_positions(first),
        "parts_of_speech": predicted_parts_of_speech(first),
    }


@torch.no_grad()
def run_patched(bridge: TransformerBridge, ids: Int[Tensor, "batch seq"], site: str, positions: Int[Tensor, " batch"],
                activations: Float[Tensor, "batch d_model"], offset: int = 0) -> Float[Tensor, "batch seq vocab"]:
    """Run sequences with one residual-stream activation each replaced.

    Parameters
    ----------
    bridge : TransformerBridge
    ids : Int[Tensor, "batch seq"]
        The original sequences.
    site : str
        A hook name from ``sites.residual_sites``.
    positions : Int[Tensor, " batch"]
        The patched position of each sequence.
    activations : Float[Tensor, "batch d_model"]
        ``activations[b]`` replaces the residual stream of sequence ``b`` at ``(site, positions[b])``.
    offset : int
        Position offset of the run (``model.position_ids``); the activations must come from a run at the same offset.

    Returns
    -------
    Float[Tensor, "batch seq vocab"]
        Logits of the patched runs. Positions before ``positions[b]`` are unaffected.

    Examples
    --------
    Writing the counterfactual's last-layer output at position 10 gives the counterfactual's logits there.

    >>> from residualpatching.counterfactuals import pairs_for_frame
    >>> from residualpatching.model import load_bridge
    >>> bridge, stimuli = load_bridge(), pair_fields(pairs_for_frame("F002", "det", 1))  # doctest: +SKIP
    >>> original, counterfactual = torch.tensor(stimuli["ids_original"]), torch.tensor(stimuli["ids_counterfactual"])  # doctest: +SKIP
    >>> counterfactual_logits, cache = bridge.run_with_cache(counterfactual)  # doctest: +SKIP
    >>> site = "blocks.3.hook_resid_post"  # doctest: +SKIP
    >>> patched = run_patched(bridge, original, site, torch.tensor([10]), cache[site][:, 10])  # doctest: +SKIP
    >>> patched.shape, torch.allclose(patched[0, 10], counterfactual_logits[0, 10], atol=1e-4)  # doctest: +SKIP
    (torch.Size([1, 12, 271]), True)
    """
    rows = torch.arange(ids.shape[0], device=ids.device)

    def overwrite(stream: Tensor, hook: Any) -> Tensor:  # forward hook: sequence b is patched at positions[b], in place
        stream[rows, positions, :] = activations.to(stream.dtype)
        return stream

    return bridge.run_with_hooks(ids, fwd_hooks=[(site, overwrite)], **position_ids(ids, offset))


@torch.no_grad()
def patch_grid(bridge: TransformerBridge, pairs: Sequence[CounterfactualPair], offset: int = 0,
               same_layout: bool = True) -> ResidualPatchResult:
    """Patch every residual-stream site at every position, for all pairs of a frame (the experiment of Sec 4.1).

    Parameters
    ----------
    bridge : TransformerBridge
        From ``model.load_bridge``.
    pairs : Sequence[CounterfactualPair]
        Pairs of one frame and one skeleton (``counterfactuals.pairs_for_frame``), or minimal pairs
        (``counterfactuals.minimal_pairs_for_frame``) with ``same_layout=False``.
    offset : int
        Position offset of every run (``model.position_ids``). The paper's grids are at 0.
    same_layout : bool
        Passed to :func:`pair_fields`.

    Returns
    -------
    ResidualPatchResult
        ``logits`` has shape ``[pair, site, position, prediction, vocab]``, float32.

    Examples
    --------
    >>> from residualpatching.counterfactuals import pairs_for_frame
    >>> from residualpatching.model import load_bridge
    >>> result = patch_grid(load_bridge(), pairs_for_frame("F006", "det", 32))  # about 3 s on 2 CPU threads  # doctest: +SKIP
    >>> result.logits.shape, result.prediction_positions  # doctest: +SKIP
    ((32, 5, 16, 7, 271), (8, 9, 10, 11, 12, 13, 14))
    """
    device = next(bridge.parameters()).device
    stimuli = pair_fields(pairs, same_layout)
    ids_original = torch.tensor(stimuli["ids_original"], device=device)
    ids_counterfactual = torch.tensor(stimuli["ids_counterfactual"], device=device)
    n_pairs, seq_len = ids_original.shape
    predictions = torch.tensor(stimuli["prediction_positions"], device=device)
    sites = residual_sites(bridge.cfg.n_layers)

    original_logits = bridge(ids_original, **position_ids(ids_original, offset))
    counterfactual_logits, cache = bridge.run_with_cache(ids_counterfactual, names_filter=lambda name: name in sites,
                                                         **position_ids(ids_counterfactual, offset))
    logits = np.full((n_pairs, len(sites), seq_len, len(predictions), original_logits.shape[-1]), np.nan, dtype=np.float32)
    pair_index = torch.arange(n_pairs, device=device).repeat_interleave(seq_len)  # one patched run per (pair, position)
    position_index = torch.arange(seq_len, device=device).repeat(n_pairs)
    for s, site in enumerate(sites):
        activations = cache[site]
        for start in range(0, n_pairs * seq_len, BATCH_SIZE):
            i, q = pair_index[start:start + BATCH_SIZE], position_index[start:start + BATCH_SIZE]
            patched = run_patched(bridge, ids_original[i], site, q, activations[i, q], offset)
            logits[i.cpu().numpy(), s, q.cpu().numpy()] = patched[:, predictions, :].float().cpu().numpy()
    for k, p in enumerate(stimuli["prediction_positions"]):  # a patch after the prediction position cannot reach it
        logits[:, :, p + 1:, k, :] = np.nan
    return ResidualPatchResult(**stimuli, original_logits=original_logits.float().cpu().numpy(),
                               counterfactual_logits=counterfactual_logits.float().cpu().numpy(), logits=logits, sites=sites)
