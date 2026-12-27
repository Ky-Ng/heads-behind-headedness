"""Node and edge patching of one component input, restricted to one scored query (Experiment 4).

A **receiver** is the input of one component at one position: the query, key or value of one attention head, or
the input of an MLP. A **sender** is the output of one component at that same position in an earlier layer: the
token embedding, one attention head's contribution to the residual stream, or one MLP's output. Every patch is
restricted to the computation of one query position ``query``:

- ``q`` at ``position == query``: the head's query vector at ``query`` is replaced.
- ``k`` at a key ``position``: only the attention score ``[query, position]`` is recomputed from the replaced key;
  the scores of every other query keep the original key.
- ``v`` at a key ``position``: only the head's output at ``query`` is changed, by
  ``pattern[query, position] * (v_new - v_original)``; the outputs at other queries keep the original value.
- ``mlp`` at ``position``: the MLP's input at that position, the stream after its layer norm ``ln2``, is replaced
  (an MLP reads one position, so there is nothing to restrict; ``query`` is the position).

A **node patch** replaces the receiver's input by the counterfactual run's input vector. An **edge patch** recomputes
the receiver's input from the original run's residual stream at that position with one sender's output swapped
for the counterfactual's (:func:`edge_input`): ``resid - sender_original + sender_counterfactual``, then the
layer norm and the head's weight. Everything else in the run is the original's. The logits at ``query`` are kept.

The identities this relies on, checked on the paper's checkpoint to float32 precision: ``hook_attn_scores`` is
``q . k / sqrt(d_head)``; ``hook_q`` is ``ln1(resid_pre) @ W_Q[h] + b_Q[h]`` (same for k, v); ``hook_attn_out`` is
``sum_h z[h] @ W_O[h] + b_O``; ``hook_resid_mid = hook_resid_pre + hook_attn_out``; ``blocks.0.hook_resid_pre =
hook_embed + hook_pos_embed``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from jaxtyping import Float, Int
from torch import Tensor

from residualpatching.counterfactuals import CounterfactualPair
from residualpatching.metrics import normalized_logit_difference
from residualpatching.model import position_ids
from residualpatching.patch import pair_fields

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

KINDS: tuple[str, ...] = ("q", "k", "v", "mlp")
"""The receiver kinds."""


@dataclass(frozen=True)
class Receiver:
    """The input of one component at one position, read for one query position.

    Parameters
    ----------
    layer : int
    head : int
        Head of the layer; ignored (``-1``) for ``mlp``.
    kind : str
        One of :data:`KINDS`.
    position : int
        Position whose input is replaced: the query position for ``q`` and ``mlp``, a key position for ``k`` and ``v``.
    query : int
        The query position whose computation sees the patch. Equal to ``position`` for ``q`` and ``mlp``; at least
        ``position`` for ``k`` and ``v``.

    Examples
    --------
    >>> Receiver(3, 0, "k", 5, 10).name
    'K of L3H0@5 (query 10)'
    >>> Receiver(1, -1, "mlp", 5, 5).name
    'MLP1@5'
    """

    layer: int
    head: int
    kind: str
    position: int
    query: int

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}")
        if self.kind in ("q", "mlp") and self.query != self.position:
            raise ValueError(f"{self.kind} receiver must have query == position")
        if self.position > self.query:
            raise ValueError("a key position after the query is masked")

    @property
    def name(self) -> str:
        """Short label."""
        if self.kind == "mlp":
            return f"MLP{self.layer}@{self.position}"
        return f"{self.kind.upper()} of L{self.layer}H{self.head}@{self.position}" + ("" if self.kind == "q" else f" (query {self.query})")


@dataclass(frozen=True)
class Sender:
    """The output of one component: the token embedding, one attention head, or one MLP.

    Parameters
    ----------
    kind : str
        ``"embed"``, ``"attn"`` or ``"mlp"``.
    layer : int
        ``-1`` for the embedding.
    head : int
        ``-1`` unless ``attn``.

    Examples
    --------
    >>> Sender("attn", 0, 1).name, Sender("embed", -1, -1).name, Sender("mlp", 2, -1).name
    ('L0H1', 'emb', 'MLP2')
    """

    kind: str
    layer: int
    head: int

    @property
    def name(self) -> str:
        """Short label."""
        return {"embed": "emb", "attn": f"L{self.layer}H{self.head}", "mlp": f"MLP{self.layer}"}[self.kind]


def senders_below(receiver: Receiver, n_heads: int) -> tuple[Sender, ...]:
    """The senders whose output reaches a receiver's input directly: every component at its position in earlier layers.

    For an attention receiver these are the embedding and the heads and MLPs of layers below it. For an MLP
    receiver the heads of its own layer are included, since the MLP reads the residual stream after them.

    Parameters
    ----------
    receiver : Receiver
    n_heads : int

    Returns
    -------
    tuple[Sender, ...]
        In order: embedding, then per layer its heads and its MLP.

    Examples
    --------
    >>> [s.name for s in senders_below(Receiver(2, 1, "v", 5, 10), 2)]
    ['emb', 'L0H0', 'L0H1', 'MLP0', 'L1H0', 'L1H1', 'MLP1']
    >>> [s.name for s in senders_below(Receiver(1, -1, "mlp", 5, 5), 2)]
    ['emb', 'L0H0', 'L0H1', 'MLP0', 'L1H0', 'L1H1']
    """
    senders = [Sender("embed", -1, -1)]
    for layer in range(receiver.layer):
        senders += [Sender("attn", layer, head) for head in range(n_heads)] + [Sender("mlp", layer, -1)]
    if receiver.kind == "mlp":
        senders += [Sender("attn", receiver.layer, head) for head in range(n_heads)]
    return tuple(senders)


def cache_names(n_layers: int) -> tuple[str, ...]:
    """The hook names a run must cache for node and edge patching.

    Examples
    --------
    >>> cache_names(1)
    ('hook_embed', 'blocks.0.hook_resid_pre', 'blocks.0.hook_resid_mid', 'blocks.0.attn.hook_q', 'blocks.0.attn.hook_k', 'blocks.0.attn.hook_v', 'blocks.0.attn.hook_z', 'blocks.0.mlp.hook_in', 'blocks.0.hook_mlp_out')
    """
    names = ["hook_embed"]
    for layer in range(n_layers):
        names += [f"blocks.{layer}.hook_resid_pre", f"blocks.{layer}.hook_resid_mid"]
        names += [f"blocks.{layer}.attn.hook_{kind}" for kind in ("q", "k", "v", "z")]
        names += [f"blocks.{layer}.mlp.hook_in", f"blocks.{layer}.hook_mlp_out"]
    return tuple(names)


@torch.no_grad()
def run_cached(bridge: TransformerBridge, ids: Int[Tensor, "batch seq"], offset: int = 0) -> tuple[Tensor, dict[str, Tensor]]:
    """Logits and the cache of :func:`cache_names` of a run at an offset.

    Examples
    --------
    >>> from grammar.vocab import VOCAB
    >>> from residualpatching.model import PROBE, load_bridge
    >>> logits, cache = run_cached(load_bridge(), torch.tensor([VOCAB.encode(PROBE)]))  # doctest: +SKIP
    >>> logits.shape, sorted(cache)[:2]  # doctest: +SKIP
    (torch.Size([1, 12, 271]), ['blocks.0.attn.hook_k', 'blocks.0.attn.hook_q'])
    """
    names = set(cache_names(bridge.cfg.n_layers))
    logits, cache = bridge.run_with_cache(ids, names_filter=lambda name: name in names, **position_ids(ids, offset))
    return logits, dict(cache)


def layer_norm(bridge: TransformerBridge, layer: int, which: str, resid: Float[Tensor, "batch d_model"]) -> Float[Tensor, "batch d_model"]:
    """``ln1`` or ``ln2`` of a block applied to a residual-stream vector, with the block's weight, bias and epsilon.

    Examples
    --------
    >>> from grammar.vocab import VOCAB
    >>> from residualpatching.model import PROBE, load_bridge
    >>> bridge = load_bridge(); _, cache = run_cached(bridge, torch.tensor([VOCAB.encode(PROBE)]))  # doctest: +SKIP
    >>> bool(torch.allclose(layer_norm(bridge, 3, "ln2", cache["blocks.3.hook_resid_mid"][:, 5]), cache["blocks.3.mlp.hook_in"][:, 5], atol=1e-4))  # doctest: +SKIP
    True
    """
    ln = getattr(bridge.blocks[layer], which)._original_component
    mean = resid.mean(-1, keepdim=True)
    var = ((resid - mean) ** 2).mean(-1, keepdim=True)
    return (resid - mean) / torch.sqrt(var + ln.eps) * ln.weight + ln.bias


def head_input(bridge: TransformerBridge, layer: int, head: int, kind: str, resid: Float[Tensor, "batch d_model"]) -> Float[Tensor, "batch d_head"]:
    """One head's query, key or value computed from a residual-stream vector: ``ln1`` then ``W_kind[head]`` and its bias.

    Examples
    --------
    >>> from grammar.vocab import VOCAB
    >>> from residualpatching.model import PROBE, load_bridge
    >>> bridge = load_bridge(); _, cache = run_cached(bridge, torch.tensor([VOCAB.encode(PROBE)]))  # doctest: +SKIP
    >>> k = head_input(bridge, 3, 0, "k", cache["blocks.3.hook_resid_pre"][:, 5])  # doctest: +SKIP
    >>> bool(torch.allclose(k, cache["blocks.3.attn.hook_k"][:, 5, 0], atol=1e-4))  # doctest: +SKIP
    True
    """
    attn = bridge.blocks[layer].attn
    weight, bias = getattr(attn, f"W_{kind.upper()}")[head], getattr(attn, f"b_{kind.upper()}")[head]
    return layer_norm(bridge, layer, "ln1", resid) @ weight + bias


def receiver_input_from_resid(bridge: TransformerBridge, receiver: Receiver, resid: Float[Tensor, "batch d_model"]) -> Float[Tensor, "batch d"]:
    """The receiver's input vector computed from the residual stream entering its component.

    For a head that is :func:`head_input`; for an MLP it is ``ln2`` of the stream, what ``blocks.L.mlp.hook_in`` holds.
    """
    if receiver.kind == "mlp":
        return layer_norm(bridge, receiver.layer, "ln2", resid)
    return head_input(bridge, receiver.layer, receiver.head, receiver.kind, resid)


def entering_resid(cache: dict[str, Tensor], receiver: Receiver) -> Float[Tensor, "batch d_model"]:
    """The residual stream a receiver's component reads at its position: ``resid_pre`` for a head, ``resid_mid`` for an MLP."""
    site = "hook_resid_mid" if receiver.kind == "mlp" else "hook_resid_pre"
    return cache[f"blocks.{receiver.layer}.{site}"][:, receiver.position]


def node_input(cache: dict[str, Tensor], receiver: Receiver) -> Float[Tensor, "batch d"]:
    """The receiver's input vector in a cached run: the head's q, k or v at its position, or the MLP's input after ``ln2``.

    Examples
    --------
    >>> from grammar.vocab import VOCAB
    >>> from residualpatching.model import PROBE, load_bridge
    >>> _, cache = run_cached(load_bridge(), torch.tensor([VOCAB.encode(PROBE)]))  # doctest: +SKIP
    >>> node_input(cache, Receiver(3, 0, "k", 5, 10)).shape, node_input(cache, Receiver(1, -1, "mlp", 5, 5)).shape  # doctest: +SKIP
    (torch.Size([1, 128]), torch.Size([1, 256]))
    """
    if receiver.kind == "mlp":
        return cache[f"blocks.{receiver.layer}.mlp.hook_in"][:, receiver.position]
    return cache[f"blocks.{receiver.layer}.attn.hook_{receiver.kind}"][:, receiver.position, receiver.head]


def sender_output(bridge: TransformerBridge, cache: dict[str, Tensor], sender: Sender, position: int) -> Float[Tensor, "batch d_model"]:
    """What a sender adds to the residual stream at a position in a cached run.

    The embedding is the token embedding (the position embedding is the same in both runs and cancels in a
    difference); a head's contribution is ``z[head] @ W_O[head]`` (the shared ``b_O`` cancels too); an MLP's is its output.

    Examples
    --------
    >>> from grammar.vocab import VOCAB
    >>> from residualpatching.model import PROBE, load_bridge
    >>> bridge = load_bridge(); _, cache = run_cached(bridge, torch.tensor([VOCAB.encode(PROBE)]))  # doctest: +SKIP
    >>> both = sum(sender_output(bridge, cache, Sender("attn", 3, h), 5) for h in range(2)) + bridge.blocks[3].attn.b_O  # doctest: +SKIP
    >>> bool(torch.allclose(both, cache["blocks.3.hook_resid_mid"][:, 5] - cache["blocks.3.hook_resid_pre"][:, 5], atol=1e-3))  # doctest: +SKIP
    True
    """
    if sender.kind == "embed":
        return cache["hook_embed"][:, position]
    if sender.kind == "mlp":
        return cache[f"blocks.{sender.layer}.hook_mlp_out"][:, position]
    z = cache[f"blocks.{sender.layer}.attn.hook_z"][:, position, sender.head]
    return z @ bridge.blocks[sender.layer].attn.W_O[sender.head]


def edge_input(bridge: TransformerBridge, cache_original: dict[str, Tensor], cache_counterfactual: dict[str, Tensor],
               receiver: Receiver, sender: Sender) -> Float[Tensor, "batch d"]:
    """The receiver's input with one sender's output swapped for the counterfactual's, everything else original.

    ``resid = resid_original - sender_original + sender_counterfactual`` at the receiver's position, then
    :func:`receiver_input_from_resid`.
    """
    resid = (entering_resid(cache_original, receiver)
             - sender_output(bridge, cache_original, sender, receiver.position)
             + sender_output(bridge, cache_counterfactual, sender, receiver.position))
    return receiver_input_from_resid(bridge, receiver, resid)


@torch.no_grad()
def run_with_receiver_inputs(bridge: TransformerBridge, ids: Int[Tensor, "batch seq"], patches: Sequence[tuple[Receiver, Tensor]],
                             offset: int = 0) -> Float[Tensor, "batch seq vocab"]:
    """Run sequences with several receivers' inputs replaced at once, each for its own query only.

    Parameters
    ----------
    bridge : TransformerBridge
    ids : Int[Tensor, "batch seq"]
        The original sequences.
    patches : Sequence[tuple[Receiver, Tensor]]
        Per receiver its replacement, ``[batch, d_head]`` for a head, ``[batch, d_model]`` for an MLP. Two patches
        of the same receiver are applied in order, the second overriding the first.
    offset : int

    Returns
    -------
    Float[Tensor, "batch seq vocab"]

    Examples
    --------
    Patching the keys of both layer-3 heads at position 1 in one run:

    >>> from grammar.vocab import VOCAB
    >>> from residualpatching.model import PROBE, load_bridge
    >>> bridge = load_bridge(); ids = torch.tensor([VOCAB.encode(PROBE)]); logits, cache = run_cached(bridge, ids)  # doctest: +SKIP
    >>> receivers = [Receiver(3, 0, "k", 1, 6), Receiver(3, 1, "k", 1, 6)]  # doctest: +SKIP
    >>> out = run_with_receiver_inputs(bridge, ids, [(r, node_input(cache, r)) for r in receivers])  # doctest: +SKIP
    >>> bool(torch.allclose(out[:, 6], logits[:, 6], atol=1e-3))  # doctest: +SKIP
    True
    """
    rows = torch.arange(ids.shape[0], device=ids.device)
    scale = bridge.cfg.d_head ** 0.5
    by_layer: dict[int, dict[str, list[tuple[Receiver, Tensor]]]] = {}
    for receiver, new_input in patches:
        by_layer.setdefault(receiver.layer, {}).setdefault(receiver.kind, []).append((receiver, new_input))
    captured: dict[str, Tensor] = {}
    hooks: list[tuple[str, Any]] = []

    def capture(name: str):
        def hook(tensor: Tensor, hook: Any) -> Tensor:
            captured[name] = tensor.clone()
            return tensor
        return hook

    for layer, kinds in by_layer.items():
        prefix = f"blocks.{layer}"
        if "mlp" in kinds:
            def overwrite_mlp_in(tensor: Tensor, hook: Any, items=kinds["mlp"]) -> Tensor:
                for receiver, new_input in items:
                    tensor[rows, receiver.position, :] = new_input.to(tensor.dtype)
                return tensor
            hooks.append((f"{prefix}.mlp.hook_in", overwrite_mlp_in))
        if "q" in kinds:
            def overwrite_q(tensor: Tensor, hook: Any, items=kinds["q"]) -> Tensor:
                for receiver, new_input in items:
                    tensor[rows, receiver.query, receiver.head, :] = new_input.to(tensor.dtype)
                return tensor
            hooks.append((f"{prefix}.attn.hook_q", overwrite_q))
        if "k" in kinds:
            def overwrite_scores(tensor: Tensor, hook: Any, items=kinds["k"], prefix=prefix) -> Tensor:  # [batch, head, query, key]
                for receiver, new_input in items:
                    q_vectors = captured[f"{prefix}.q"][rows, receiver.query, receiver.head, :]
                    tensor[rows, receiver.head, receiver.query, receiver.position] = (q_vectors * new_input.to(tensor.dtype)).sum(-1) / scale
                return tensor
            hooks += [(f"{prefix}.attn.hook_q", capture(f"{prefix}.q")), (f"{prefix}.attn.hook_attn_scores", overwrite_scores)]
        if "v" in kinds:
            def overwrite_z(tensor: Tensor, hook: Any, items=kinds["v"], prefix=prefix) -> Tensor:  # [batch, query, head, d_head]
                for receiver, new_input in items:
                    weight = captured[f"{prefix}.pattern"][rows, receiver.head, receiver.query, receiver.position][:, None]
                    v_original = captured[f"{prefix}.v"][rows, receiver.position, receiver.head, :]
                    tensor[rows, receiver.query, receiver.head, :] = tensor[rows, receiver.query, receiver.head, :] + weight * (new_input.to(tensor.dtype) - v_original)
                return tensor
            hooks += [(f"{prefix}.attn.hook_v", capture(f"{prefix}.v")), (f"{prefix}.attn.hook_pattern", capture(f"{prefix}.pattern")),
                      (f"{prefix}.attn.hook_z", overwrite_z)]
    return bridge.run_with_hooks(ids, fwd_hooks=hooks, **position_ids(ids, offset))


def run_with_receiver_input(bridge: TransformerBridge, ids: Int[Tensor, "batch seq"], receiver: Receiver,
                            new_input: Float[Tensor, "batch d"], offset: int = 0) -> Float[Tensor, "batch seq vocab"]:
    """Run sequences with one receiver's input replaced, for its query only (:func:`run_with_receiver_inputs` of one patch).

    Examples
    --------
    Putting a run's own input back changes nothing:

    >>> from grammar.vocab import VOCAB
    >>> from residualpatching.model import PROBE, load_bridge
    >>> bridge = load_bridge(); ids = torch.tensor([VOCAB.encode(PROBE)]); logits, cache = run_cached(bridge, ids)  # doctest: +SKIP
    >>> receiver = Receiver(3, 0, "k", 4, 6)  # doctest: +SKIP
    >>> bool(torch.allclose(run_with_receiver_input(bridge, ids, receiver, node_input(cache, receiver))[:, 6], logits[:, 6], atol=1e-3))  # doctest: +SKIP
    True
    """
    return run_with_receiver_inputs(bridge, ids, [(receiver, new_input)], offset)


@dataclass(frozen=True)
class PathPatchResult:
    """LogitDif at one query of a set of patches on the pairs of a frame.

    Parameters
    ----------
    labels : tuple[str, ...]
        One per patch, in the order of the ``patch`` axis.
    query : int
        The scored position; its gold tokens are the next tokens of the two sentences. Not necessarily the
        receivers' query: a receiver deeper in the recursion is read at its own query and scored at ``<sep>``.
    logit_dif : Float[np.ndarray, "pair patch"]
    keep : Bool[np.ndarray, " pair"]
        Pairs whose two sentences the model translates correctly (``metrics.sentence_correct``).

    Examples
    --------
    >>> result = PathPatchResult(("a", "b"), 10, np.array([[1.0, 0.0], [0.5, 0.0]]), np.array([True, False]))
    >>> result.mean().tolist(), result.std().tolist()
    ([1.0, 0.0], [0.0, 0.0])
    """

    labels: tuple[str, ...]
    query: int
    logit_dif: np.ndarray
    keep: np.ndarray

    def mean(self) -> Float[np.ndarray, " patch"]:
        """Mean LogitDif over the kept pairs."""
        return self.logit_dif[self.keep].mean(0)

    def std(self) -> Float[np.ndarray, " patch"]:
        """Population standard deviation over the kept pairs."""
        return self.logit_dif[self.keep].std(0)


def _score(stimuli: dict[str, Any], original_logits: Tensor, counterfactual_logits: Tensor, patched: np.ndarray, query: int) -> np.ndarray:
    """LogitDif per pair and patch at ``query`` from the patched logits ``[pair, patch, vocab]``."""
    gold_original = stimuli["ids_original"][:, query + 1][:, None]
    gold_counterfactual = stimuli["ids_counterfactual"][:, query + 1][:, None]
    return normalized_logit_difference(patched[:, :, None, :], gold_original, gold_counterfactual,
                                       original_logits.float().cpu().numpy(), counterfactual_logits.float().cpu().numpy(), (query,))[:, :, 0]


def _correct(stimuli: dict[str, Any], original_logits: Tensor, counterfactual_logits: Tensor) -> np.ndarray:
    """Teacher-forced correctness of both sentences from ``<sep>`` on (the check of ``metrics.sentence_correct``)."""
    first = stimuli["prediction_positions"][0]
    out = []
    for ids, logits in ((stimuli["ids_original"], original_logits), (stimuli["ids_counterfactual"], counterfactual_logits)):
        top = logits[:, first:-1].argmax(-1).cpu().numpy()
        out.append((top == ids[:, first + 1:]).all(1))
    return out[0] & out[1]


@torch.no_grad()
def node_patches(bridge: TransformerBridge, pairs: Sequence[CounterfactualPair], receivers: Sequence[Receiver], offset: int = 0,
                 same_layout: bool = False, scored: int | None = None) -> PathPatchResult:
    """Node-patch every receiver (the counterfactual's input vector) on the pairs of a frame, one run per receiver.

    Parameters
    ----------
    scored : int, optional
        The position whose logits are scored. Default: the receivers' common query, which they must then share.

    Examples
    --------
    >>> from residualpatching.counterfactuals import minimal_pairs_for_frame
    >>> from residualpatching.model import load_bridge
    >>> pairs = minimal_pairs_for_frame("F007", "det_to_adj", 32)  # doctest: +SKIP
    >>> result = node_patches(load_bridge(), pairs, [Receiver(3, 0, "k", 1, 10), Receiver(3, 0, "k", 5, 10), Receiver(3, 0, "q", 10, 10)])  # doctest: +SKIP
    >>> result.labels, result.logit_dif.shape  # doctest: +SKIP
    (('K of L3H0@1 (query 10)', 'K of L3H0@5 (query 10)', 'Q of L3H0@10'), (32, 3))
    """
    if scored is None:
        queries = {receiver.query for receiver in receivers}
        if len(queries) != 1:
            raise ValueError(f"receivers with different queries: {sorted(queries)}; pass scored")
        scored, = queries
    query = scored
    device = next(bridge.parameters()).device
    stimuli = pair_fields(pairs, same_layout)
    ids_original = torch.tensor(stimuli["ids_original"], device=device)
    ids_counterfactual = torch.tensor(stimuli["ids_counterfactual"], device=device)
    original_logits, _ = run_cached(bridge, ids_original, offset)
    counterfactual_logits, cache_counterfactual = run_cached(bridge, ids_counterfactual, offset)
    patched = np.stack([run_with_receiver_input(bridge, ids_original, receiver, node_input(cache_counterfactual, receiver), offset)[:, query]
                        .float().cpu().numpy() for receiver in receivers], axis=1)
    return PathPatchResult(tuple(receiver.name for receiver in receivers), query, _score(stimuli, original_logits, counterfactual_logits, patched, query),
                           _correct(stimuli, original_logits, counterfactual_logits))


@torch.no_grad()
def edge_patches(bridge: TransformerBridge, pairs: Sequence[CounterfactualPair], receiver: Receiver, senders: Sequence[Sender] | None = None,
                 offset: int = 0, same_layout: bool = False, scored: int | None = None) -> PathPatchResult:
    """Edge-patch one receiver from each of its senders on the pairs of a frame, one run per sender.

    Parameters
    ----------
    senders : Sequence[Sender], optional
        Default :func:`senders_below`.
    scored : int, optional
        The position whose logits are scored; default the receiver's query.

    Examples
    --------
    >>> from residualpatching.counterfactuals import minimal_pairs_for_frame
    >>> from residualpatching.model import load_bridge
    >>> result = edge_patches(load_bridge(), minimal_pairs_for_frame("F007", "det_to_adj", 32), Receiver(3, 0, "k", 1, 10))  # doctest: +SKIP
    >>> result.labels  # doctest: +SKIP
    ('emb', 'L0H0', 'L0H1', 'MLP0', 'L1H0', 'L1H1', 'MLP1', 'L2H0', 'L2H1', 'MLP2')
    """
    senders = tuple(senders) if senders is not None else senders_below(receiver, bridge.cfg.n_heads)
    device = next(bridge.parameters()).device
    stimuli = pair_fields(pairs, same_layout)
    ids_original = torch.tensor(stimuli["ids_original"], device=device)
    ids_counterfactual = torch.tensor(stimuli["ids_counterfactual"], device=device)
    original_logits, cache_original = run_cached(bridge, ids_original, offset)
    counterfactual_logits, cache_counterfactual = run_cached(bridge, ids_counterfactual, offset)
    query = receiver.query if scored is None else scored
    patched = np.stack([run_with_receiver_input(bridge, ids_original, receiver, edge_input(bridge, cache_original, cache_counterfactual, receiver, sender), offset)[:, query]
                        .float().cpu().numpy() for sender in senders], axis=1)
    return PathPatchResult(tuple(sender.name for sender in senders), query, _score(stimuli, original_logits, counterfactual_logits, patched, query),
                           _correct(stimuli, original_logits, counterfactual_logits))
