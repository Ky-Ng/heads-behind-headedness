"""Reading one attention head of the toy model and overwriting its output (Sec 5, the interventions on the Anchor Token Head).

An attention head computes, at every query position ``q``, an attention pattern ``A[q, k]`` over the key
positions ``k <= q`` and reads the value vectors ``v[k]`` through it. Its **output** at ``q`` is

    z[q] = sum_k A[q, k] v[k]

a vector of the head's own width (128 for the paper's model), before the layer's output projection writes it
to the residual stream. In TransformerLens names these are ``blocks.L.attn.hook_pattern``, ``hook_v`` and
``hook_z``.

This module holds what the three interventions of Sec 5 share and what does not depend on the grammar:

- :func:`read_head` reads pattern, values and output of one head on an unpatched run;
- :func:`run_with_head_output` reruns sequences with the head's output overwritten at chosen query positions.
  The pattern, the values, the head's output at every other position and the layer's other head are left
  as they are; everything after the head is recomputed;
- :func:`translate`, :func:`translate_with_head_output` decode the head-final side greedily, without and with
  that overwrite applied at every decoding step; :func:`translated_correctly` and :func:`teacher_forced_correct`
  are the two exact-match tests;
- :func:`written` is what an output vector adds to the residual stream.

Every function that runs the model takes a position ``offset`` (``model.position_ids``): the model was
trained on sequences shifted by a random offset (Sec 3.2), and the swap experiment of Sec 5 is run at several.

Sequences are full sequences ``<bos> head-initial <sep> head-final`` of one length, ``2n + 2`` positions for
``n`` words per side (``grammar.vocab.sequence``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from residualpatching.model import position_ids

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge


class HeadActivations(NamedTuple):
    """The activations of one attention head on one run (:func:`read_head`).

    Parameters
    ----------
    pattern : Float[Tensor, "batch query key"]
        Attention probabilities; row ``q`` sums to 1 over the keys ``0 .. q``.
    values : Float[Tensor, "batch key d_head"]
        The value vector of every key position.
    output : Float[Tensor, "batch query d_head"]
        ``pattern @ values``: the head's output before the output projection.

    Examples
    --------
    >>> activations = HeadActivations(torch.eye(3)[None], torch.ones(1, 3, 2), torch.ones(1, 3, 2))
    >>> bool(torch.equal(activations.pattern @ activations.values, activations.output))
    True
    """

    pattern: Float[Tensor, "batch query key"]
    values: Float[Tensor, "batch key d_head"]
    output: Float[Tensor, "batch query d_head"]


@torch.no_grad()
def read_head(bridge: TransformerBridge, ids: Int[Tensor, "batch seq"], layer: int, head: int,
              offset: int = 0) -> HeadActivations:
    """Attention pattern, value vectors and output of one head on an unpatched run.

    Parameters
    ----------
    bridge : TransformerBridge
        From ``model.load_bridge``.
    ids : Int[Tensor, "batch seq"]
    layer, head : int
        Zero-based; the Anchor Token Head is ``(1, 0)``.
    offset : int
        Position offset of the run.

    Returns
    -------
    HeadActivations

    Examples
    --------
    In ``the dog chases this cat`` (Fig 7a) the subject attends to ``<bos>`` and the object to the verb:

    >>> from grammar.vocab import VOCAB
    >>> from residualpatching.model import PROBE, load_bridge
    >>> head = read_head(load_bridge(), torch.tensor([VOCAB.encode(PROBE)]), layer=1, head=0)  # doctest: +SKIP
    >>> head.pattern.shape, head.values.shape, head.output.shape  # doctest: +SKIP
    (torch.Size([1, 12, 12]), torch.Size([1, 12, 128]), torch.Size([1, 12, 128]))
    >>> head.pattern[0, 1:6].argmax(-1).tolist()  # the dog chases this cat  # doctest: +SKIP
    [0, 0, 3, 3, 3]
    >>> bool(torch.allclose(head.pattern @ head.values, head.output, atol=1e-5))  # doctest: +SKIP
    True
    """
    store: dict[str, Tensor] = {}

    def keep(name: str, pick: Callable[[Tensor], Tensor]) -> Callable[[Tensor, Any], Tensor]:
        def hook(activation: Tensor, hook: Any) -> Tensor:
            store[name] = pick(activation).detach().clone()
            return activation
        return hook

    hooks = [(f"blocks.{layer}.attn.hook_pattern", keep("pattern", lambda x: x[:, head])),
             (f"blocks.{layer}.attn.hook_v", keep("values", lambda x: x[:, :, head, :])),
             (f"blocks.{layer}.attn.hook_z", keep("output", lambda x: x[:, :, head, :]))]
    bridge.run_with_hooks(ids, fwd_hooks=hooks, **position_ids(ids, offset))
    return HeadActivations(store["pattern"], store["values"], store["output"])


@torch.no_grad()
def run_with_head_output(bridge: TransformerBridge, ids: Int[Tensor, "batch seq"], layer: int, head: int,
                         queries: Sequence[int], output: Float[Tensor, "batch n_queries d_head"],
                         offset: int = 0) -> Float[Tensor, "batch seq vocab"]:
    """Logits with one head's output overwritten at the given query positions; all later computation reruns.

    The head's attention pattern, its values, its output at every other query and the layer's other head are
    untouched. The residual stream at an overwritten query changes by ``written(output - own output)``.

    Parameters
    ----------
    bridge : TransformerBridge
    ids : Int[Tensor, "batch seq"]
    layer, head : int
    queries : Sequence[int]
        Sequence positions, the same for every row of the batch. No repeats.
    output : Float[Tensor, "batch n_queries d_head"]
        ``output[b, j]`` replaces ``blocks.<layer>.attn.hook_z`` of sequence ``b`` at ``(queries[j], head)``.
    offset : int

    Returns
    -------
    Float[Tensor, "batch seq vocab"]

    Raises
    ------
    ValueError
        When a query repeats or lies outside the sequence, or ``output`` has another shape.

    Examples
    --------
    Writing a head's own output back changes nothing; writing zeros does:

    >>> from grammar.vocab import VOCAB
    >>> from residualpatching.model import PROBE, load_bridge
    >>> bridge, ids = load_bridge(), torch.tensor([VOCAB.encode(PROBE)])  # doctest: +SKIP
    >>> own = read_head(bridge, ids, 1, 0).output[:, [4, 5]]  # doctest: +SKIP
    >>> same = run_with_head_output(bridge, ids, 1, 0, [4, 5], own)  # doctest: +SKIP
    >>> zero = run_with_head_output(bridge, ids, 1, 0, [4, 5], torch.zeros_like(own))  # doctest: +SKIP
    >>> bool(torch.allclose(same, bridge(ids), atol=1e-4)), bool(torch.allclose(zero, bridge(ids), atol=1e-4))  # doctest: +SKIP
    (True, False)
    """
    queries = [int(q) for q in queries]
    if len(set(queries)) != len(queries) or not all(0 <= q < ids.shape[1] for q in queries):
        raise ValueError(f"query positions {queries} repeat or lie outside a sequence of length {ids.shape[1]}")

    def overwrite(z: Tensor, hook: Any) -> Tensor:  # forward hook on [batch, position, head, d_head], in place
        expected = (z.shape[0], len(queries), z.shape[-1])
        if tuple(output.shape) != expected:
            raise ValueError(f"output has shape {tuple(output.shape)}, expected {expected}")
        if queries:
            z[:, queries, head, :] = output.to(device=z.device, dtype=z.dtype)
        return z

    return bridge.run_with_hooks(ids, fwd_hooks=[(f"blocks.{layer}.attn.hook_z", overwrite)], **position_ids(ids, offset))


def greedy_decode(run: Callable[[Tensor], Tensor], prefix: Int[Tensor, "batch prefix"],
                  n_steps: int) -> Int[Tensor, "batch n_steps"]:
    """Greedy continuation of a prefix, rerunning the whole sequence at every step.

    Parameters
    ----------
    run : Callable[[Tensor], Tensor]
        Ids ``[batch, seq]`` -> logits ``[batch, seq, vocab]``. A run that overwrites an activation closes over
        the overwrite, which is therefore applied at every step.
    prefix : Int[Tensor, "batch prefix"]
        ``<bos> head-initial <sep>``.
    n_steps : int
        Tokens to decode.

    Returns
    -------
    Int[Tensor, "batch n_steps"]
        The decoded ids only.

    Examples
    --------
    A stand-in model over five tokens that always predicts the token after the last one:

    >>> def successor(ids):
    ...     return torch.nn.functional.one_hot((ids + 1) % 5, 5).float()
    >>> greedy_decode(successor, torch.tensor([[0, 1], [2, 3]]), 3).tolist()
    [[2, 3, 4], [4, 0, 1]]
    """
    ids = prefix
    for _ in range(n_steps):
        following = run(ids)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, following], dim=1)
    return ids[:, prefix.shape[1]:]


def _n_words(ids: Int[Tensor, "batch seq"]) -> int:
    """Words per side of full sequences ``<bos> head-initial <sep> head-final``.

    Parameters
    ----------
    ids : Int[Tensor, "batch seq"]

    Returns
    -------
    int
        ``(seq - 2) / 2``.

    Raises
    ------
    ValueError
        When the sequences have an odd length.

    Examples
    --------
    >>> _n_words(torch.zeros(4, 12, dtype=torch.long))
    5
    """
    if ids.ndim != 2 or ids.shape[1] % 2:
        raise ValueError(f"expected full sequences of even length, got shape {tuple(ids.shape)}")
    return (ids.shape[1] - 2) // 2


@torch.no_grad()
def translate(bridge: TransformerBridge, ids: Int[Tensor, "batch seq"], offset: int = 0) -> Int[Tensor, "batch n"]:
    """The model's own greedy translation of ``<bos> head-initial <sep>``, without any intervention.

    Parameters
    ----------
    bridge : TransformerBridge
    ids : Int[Tensor, "batch seq"]
        Full sequences. The head-final half is ignored except for its length.
    offset : int

    Returns
    -------
    Int[Tensor, "batch n"]
        The ``n`` decoded ids, ``n`` being the number of head-initial words.

    Examples
    --------
    >>> from grammar.vocab import VOCAB
    >>> from residualpatching.model import PROBE, load_bridge
    >>> VOCAB.decode(translate(load_bridge(), torch.tensor([VOCAB.encode(PROBE)]), offset=37)[0].tolist())  # doctest: +SKIP
    ['the', 'dog', 'this', 'cat', 'chases']
    """
    n = _n_words(ids)
    return greedy_decode(lambda x: bridge(x, **position_ids(x, offset)), ids[:, : n + 2], n)


@torch.no_grad()
def translate_with_head_output(bridge: TransformerBridge, ids: Int[Tensor, "batch seq"], layer: int, head: int,
                               queries: Sequence[int], output: Float[Tensor, "batch n_queries d_head"],
                               offset: int = 0) -> Int[Tensor, "batch n"]:
    """Greedy translation with :func:`run_with_head_output` applied at every decoding step.

    The queries must be positions of ``<bos> head-initial <sep>``. Those exist at every step, and by the causal
    mask the head's own output there does not depend on what has been decoded, so one ``output`` tensor serves
    all steps.

    Parameters
    ----------
    bridge : TransformerBridge
    ids : Int[Tensor, "batch seq"]
        Full sequences. The head-final half is ignored except for its length.
    layer, head : int
    queries : Sequence[int]
    output : Float[Tensor, "batch n_queries d_head"]
        As in :func:`run_with_head_output`.
    offset : int

    Returns
    -------
    Int[Tensor, "batch n"]
        The decoded head-final ids.

    Raises
    ------
    ValueError
        When a query lies after ``<sep>``.

    Examples
    --------
    >>> from grammar.vocab import VOCAB
    >>> from residualpatching.model import PROBE, load_bridge
    >>> bridge, ids = load_bridge(), torch.tensor([VOCAB.encode(PROBE)])  # doctest: +SKIP
    >>> own = read_head(bridge, ids, 1, 0).output[:, [4, 5]]  # doctest: +SKIP
    >>> VOCAB.decode(translate_with_head_output(bridge, ids, 1, 0, [4, 5], own)[0].tolist())  # doctest: +SKIP
    ['the', 'dog', 'this', 'cat', 'chases']
    """
    n = _n_words(ids)
    if any(int(q) > n + 1 for q in queries):
        raise ValueError(f"query positions {list(queries)} reach past <sep> at position {n + 1}")
    return greedy_decode(lambda x: run_with_head_output(bridge, x, layer, head, queries, output, offset), ids[:, : n + 2], n)


def teacher_forced_correct(logits: Float[Tensor, "batch seq vocab"], ids: Int[Tensor, "batch seq"]) -> Bool[np.ndarray, " batch"]:
    """Whether every head-final word is the top prediction given the gold prefix.

    Greedy decoding reproduces the gold head-final side exactly when, at ``<sep>`` and at every head-final
    position but the last, the top prediction given the gold prefix is the next gold word. One forward pass
    of the full sequence therefore gives the same exact-match verdict as greedy decoding, also under an
    overwrite at head-initial positions (whose effect on a position does not depend on later tokens).

    Parameters
    ----------
    logits : Float[Tensor, "batch seq vocab"]
        Logits of the full sequences ``ids``, from an unpatched or an overwritten run.
    ids : Int[Tensor, "batch seq"]

    Returns
    -------
    Bool[np.ndarray, " batch"]

    Examples
    --------
    Two words per side, vocabulary of four; the first row predicts its head-final side, the second does not:

    >>> ids = torch.tensor([[0, 2, 3, 1, 3, 2], [0, 2, 3, 1, 3, 2]])
    >>> logits = torch.nn.functional.one_hot(torch.tensor([[0, 0, 0, 3, 2, 0], [0, 0, 0, 3, 3, 0]]), 4).float()
    >>> teacher_forced_correct(logits, ids).tolist()
    [True, False]
    """
    n = _n_words(ids)
    return (logits[:, n + 1: -1].argmax(-1) == ids[:, n + 2:]).all(-1).cpu().numpy()


@torch.no_grad()
def translated_correctly(bridge: TransformerBridge, ids: Int[Tensor, "batch seq"], offset: int = 0) -> Bool[np.ndarray, " batch"]:
    """Whether the model's own greedy translation equals the head-final side of each sequence.

    Parameters
    ----------
    bridge : TransformerBridge
    ids : Int[Tensor, "batch seq"]
        Full sequences of one length.
    offset : int

    Returns
    -------
    Bool[np.ndarray, " batch"]

    Examples
    --------
    >>> from grammar.vocab import VOCAB
    >>> from residualpatching.model import PROBE, load_bridge
    >>> translated_correctly(load_bridge(), torch.tensor([VOCAB.encode(PROBE)]), offset=80).tolist()  # doctest: +SKIP
    [True]
    """
    return (translate(bridge, ids, offset) == ids[:, _n_words(ids) + 2:]).all(-1).cpu().numpy()


def written(bridge: TransformerBridge, layer: int, head: int,
            output: Float[Tensor, "... d_head"]) -> Float[Tensor, "... d_model"]:
    """What a head with a given output adds to the residual stream: the output through the head's projection.

    GPT-2 concatenates the outputs of a layer's heads, head 0 first, and applies one projection
    ``x @ W + b``. The head's share is ``output @ W[head rows]``; the bias, shared by the layer's heads, is left
    out. The map is linear, so the change an overwrite makes to the stream is ``written(new - own)``.

    Parameters
    ----------
    bridge : TransformerBridge
        Around a Hugging Face GPT-2 (``bridge.original_model``).
    layer, head : int
    output : Float[Tensor, "... d_head"]

    Returns
    -------
    Float[Tensor, "... d_model"]

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> written(load_bridge(), 1, 0, torch.zeros(3, 128)).shape  # doctest: +SKIP
    torch.Size([3, 256])
    """
    projection = bridge.original_model.transformer.h[layer].attn.c_proj.weight.detach()  # [n_heads * d_head, d_model]
    d_head = output.shape[-1]
    return output @ projection[head * d_head: (head + 1) * d_head].to(output.dtype)
