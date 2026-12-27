"""What writes the key at the shared verb: the tracing rule confirmed on 2026-12-23 (Q1), and the key-or-value verdict (Q2).

Path patching (``closurepaths``) shows that the key a layer 2 or layer 3 head reads at the shared verb carries the
closure decision, but its rule (follow a sender whose edge patch moves M2 by 0.2) names no route: attention from the
M2 reading position goes almost entirely to the verb with the higher score, and one sender alone does not lift the
shared verb's score past the swapped verb's. Here every step is scored by that attention score instead of by M2.

**Root.** The score ``q[M2 reading position] . k[shared verb] / sqrt(d_head)`` of one head, with the original's query. Its
change is the score with the counterfactual's key minus the original's.

**A sender's part** of the change: the score recomputed with that sender's output at the shared verb swapped for the
counterfactual's, minus the original's score (``closurepaths.KeyScore``). A sender with at least 20% of the change is
followed.

**The next level** is path-specific. For a followed head, one of its own inputs is swapped for the counterfactual's (its
query at its position, the key or the value of one earlier token), the head's output is recomputed, and only the change
of that output is carried into the root score. For a followed MLP, one sender into its input is swapped, the MLP is
recomputed, and only the change of its output is carried on. The share is the part produced divided by the part of the
component it belongs to. An input at the swapped word with at least 20% ends a path: that component reads the swapped
word. An input elsewhere with at least 20% is followed into the senders at its position.

Parts need not add up to the change they decompose: the layer norm, the softmax and the MLP are not linear. A part is
negative when it works against the change.

**Where.** Layers whose joint patches in ``paths.json`` read "key" by the confirmed rule (:func:`layer_verdict`: the keys of
both heads at the shared verb together reach 0.2 and the two values together do not), offset 0. Everything is computed from
one cached run of each sentence; no patched run is needed. Import-only; ``run_keytrace.py`` is the command.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from jaxtyping import Bool, Float
from torch import Tensor

from experiments.exp5.closuregrid import encode
from experiments.exp5.closurepaths import layer_joint, sentences
from experiments.exp5.config import PARTIAL
from experiments.exp5.pairs import Pair
from residualpatching import pathpatch
from residualpatching.pathpatch import Receiver, Sender, run_cached, senders_below

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

FOLLOW: float = 0.2
"""Share of a change from which a component or an input is followed (confirmed on 2026-12-23)."""

Carry = Callable[[Tensor], Tensor]
"""Change of one component's output at one position, ``[pair, d_model]`` -> change of the root score, ``[pair]``."""


def layer_verdict(key: float, value: float, partial: float = PARTIAL) -> str:
    """Key or value, for both heads of a layer together (Q2).

    Examples
    --------
    >>> layer_verdict(0.41, 0.0), layer_verdict(0.0, 0.3), layer_verdict(0.51, 0.25), layer_verdict(0.12, 0.0)
    ('key', 'value', 'both', 'neither')
    """
    return {(True, False): "key", (False, True): "value", (True, True): "both", (False, False): "neither"}[key >= partial, value >= partial]


def layer_verdicts(joints: Sequence[Mapping[str, Any]], n_layers: int = 4) -> dict[int, dict[str, Any]]:
    """Per layer the joint key and value patches at the shared verb of a saved grid (``paths.json``) and their verdict.

    Examples
    --------
    >>> joints = [{"name": layer_joint(0, kind, "verb"), "mean": mean} for kind, mean in (("k", 0.41), ("v", 0.0))]
    >>> layer_verdicts(joints, 1)
    {0: {'key': 0.41, 'value': 0.0, 'verdict': 'key'}}
    """
    means = {joint["name"]: joint["mean"] for joint in joints}
    found = {}
    for layer in range(n_layers):
        key, value = means[layer_joint(layer, "k", "verb")], means[layer_joint(layer, "v", "verb")]
        found[layer] = {"key": key, "value": value, "verdict": layer_verdict(key, value)}
    return found


@dataclass
class Step:
    """One component or input on a path.

    Parameters
    ----------
    name : str
        ``"L1H1"`` for a component, ``"V@3"`` for an input of the head above it.
    position : int
    part : Float[np.ndarray, " pair"]
        Change of the root score it produces, every pair.
    share : float
        Mean part over the kept pairs, divided by that of the step it belongs to.
    root_share : float
        The same divided by the root's change.
    kind : str
        ``"component"`` or ``"input"``.
    end : bool
        Whether the path ends here at the swapped word.
    steps : list[Step]
        What it was decomposed into; empty when it was not followed.
    """

    name: str
    position: int
    part: np.ndarray
    share: float
    root_share: float
    kind: str
    end: bool = False
    steps: list["Step"] = field(default_factory=list)

    @property
    def followed(self) -> bool:
        """Whether its share reaches :data:`FOLLOW`."""
        return self.share >= FOLLOW


@dataclass(frozen=True)
class Runs:
    """The cached runs of the two sentences of every pair, and what the recomputations need of the model."""

    bridge: TransformerBridge
    original: Mapping[str, Tensor]
    counterfactual: Mapping[str, Tensor]

    def head_out(self, layer: int, head: int, position: int, swap: Mapping[tuple[str, int], Tensor]) -> Float[Tensor, "pair d_model"]:
        """A head's contribution at a position in the original run with some of its inputs replaced.

        ``swap`` maps ``("q", position)``, ``("k", j)`` or ``("v", j)`` to the replacing vector.
        """
        prefix = f"blocks.{layer}.attn.hook_"
        q = swap.get(("q", position), self.original[prefix + "q"][:, position, head])
        k = self.original[prefix + "k"][:, :position + 1, head].clone()
        v = self.original[prefix + "v"][:, :position + 1, head].clone()
        for (kind, j), vector in swap.items():
            if kind != "q":
                (k if kind == "k" else v)[:, j] = vector
        weights = (torch.einsum("pd,pjd->pj", q, k) / self.bridge.cfg.d_head ** 0.5).softmax(-1)
        return torch.einsum("pj,pjd->pd", weights, v) @ self.bridge.blocks[layer].attn.W_O[head]

    def mlp_out(self, layer: int, resid: Float[Tensor, "pair d_model"]) -> Float[Tensor, "pair d_model"]:
        """An MLP's output for the residual stream it reads (before its layer norm)."""
        mlp = self.bridge.blocks[layer].mlp._original_component
        return mlp(pathpatch.layer_norm(self.bridge, layer, "ln2", resid)[:, None])[:, 0]

    def delta(self, sender: Sender, position: int) -> Float[Tensor, "pair d_model"]:
        """Counterfactual minus original of what a sender adds to the stream at a head-initial position."""
        return (pathpatch.sender_output(self.bridge, self.counterfactual, sender, position)
                - pathpatch.sender_output(self.bridge, self.original, sender, position))


@dataclass
class KeyTrace:
    """The trace of one key: the root score and the tree of what makes its change."""

    layer: int
    head: int
    score_original: np.ndarray
    score_counterfactual_key: np.ndarray
    steps: list[Step]

    @property
    def change(self) -> np.ndarray:
        """Root change of every pair."""
        return self.score_counterfactual_key - self.score_original


@torch.no_grad()
def trace(runs: Runs, layer: int, head: int, verb: int, swap: int, query: int, keep: Bool[np.ndarray, " pair"],
          follow: float = FOLLOW) -> KeyTrace:
    """Trace the key of one head at the shared verb.

    Parameters
    ----------
    runs : Runs
    layer, head : int
    verb, swap : int
        Positions of the shared verb and of the swapped word, the same in both runs.
    query : int
        The original's M2 reading position.
    keep : Bool[np.ndarray, " pair"]
        The kept pairs: the shares, and so what is followed, are of their means.
    follow : float
    """
    n_heads, scale = runs.bridge.cfg.n_heads, runs.bridge.cfg.d_head ** 0.5
    keep = np.asarray(keep, dtype=bool)
    q = runs.original[f"blocks.{layer}.attn.hook_q"][:, query, head]

    def mean(part: np.ndarray) -> float:
        return float(part[keep].mean())

    def score(key: Tensor) -> Tensor:
        return (q * key).sum(-1) / scale

    root = Receiver(layer, head, "k", verb, query)
    resid, before = pathpatch.entering_resid(runs.original, root), score(pathpatch.node_input(runs.original, root))
    after = score(pathpatch.node_input(runs.counterfactual, root))
    total = mean((after - before).cpu().numpy())

    def step(name: str, position: int, part: Tensor, whole: float, kind: str) -> Step:
        values = part.cpu().numpy()
        return Step(name, position, values, mean(values) / whole if whole else 0.0, mean(values) / total if total else 0.0, kind)

    def components(receiver: Receiver, position: int, carry: Carry, whole: float) -> list[Step]:
        """The senders at a position into one input, each carried on by ``carry`` (of the change of the stream)."""
        found = []
        for sender in senders_below(receiver, n_heads):
            one = step(sender.name, position, carry(runs.delta(sender, position)), whole, "component")
            if one.share >= follow:
                one.steps = inside(sender, position, carry, mean(one.part))
            found.append(one)
        return found

    def inside(sender: Sender, position: int, carry: Carry, whole: float) -> list[Step]:
        """The inputs of a followed component; ``carry`` takes the change of the component's output."""
        if sender.kind == "embed":
            return []
        if sender.kind == "mlp":
            entering = runs.original[f"blocks.{sender.layer}.hook_resid_mid"][:, position]
            base = runs.mlp_out(sender.layer, entering)
            receiver = Receiver(sender.layer, -1, "mlp", position, position)
            return components(receiver, position, lambda change: carry(runs.mlp_out(sender.layer, entering + change) - base), whole)
        base = runs.head_out(sender.layer, sender.head, position, {})
        found = []
        for kind, j in [("q", position), *((kind, j) for j in range(swap, position + 1) for kind in ("k", "v"))]:
            receiver = Receiver(sender.layer, sender.head, kind, j, position)
            one = step(f"{kind.upper()}@{j}", j, carry(runs.head_out(sender.layer, sender.head, position,
                       {(kind, j): pathpatch.node_input(runs.counterfactual, receiver)}) - base), whole, "input")
            one.end = j == swap and one.share >= follow
            if one.share >= follow and not one.end:
                stream = pathpatch.entering_resid(runs.original, receiver)

                def onward(change: Tensor, receiver=receiver, stream=stream, kind=kind, j=j) -> Tensor:
                    vector = pathpatch.receiver_input_from_resid(runs.bridge, receiver, stream + change)
                    return carry(runs.head_out(sender.layer, sender.head, position, {(kind, j): vector}) - base)

                one.steps = components(receiver, j, onward, mean(one.part))
            found.append(one)
        return found

    def into_key(change: Tensor) -> Tensor:
        return score(pathpatch.receiver_input_from_resid(runs.bridge, root, resid + change)) - before

    return KeyTrace(layer, head, before.cpu().numpy(), after.cpu().numpy(), components(root, verb, into_key, total))


@torch.no_grad()
def cached_runs(bridge: TransformerBridge, pairs: Sequence[Pair], direction: str) -> tuple[Runs, int]:
    """One cached run of each sentence at offset 0, and the original's M2 reading position."""
    at, device = pairs[0].layout, next(bridge.parameters()).device
    query = at.m2(sentences(direction)[0])
    original = torch.as_tensor(encode([pair.original(direction) for pair in pairs])[:, :query + 1], device=device)
    counterfactual = torch.as_tensor(encode([pair.counterfactual(direction) for pair in pairs])[:, :at.verb + 1], device=device)
    return Runs(bridge, run_cached(bridge, original)[1], run_cached(bridge, counterfactual)[1]), query


def paths_of(steps: Sequence[Step], above: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], float, bool]]:
    """Every followed path as ``(names, share of the root's change, reaches the swapped word)``, from the key upwards.

    Examples
    --------
    >>> value = Step("V@3", 3, np.ones(1), 0.9, 0.5, "input", end=True)
    >>> head = Step("L1H1", 5, np.ones(1), 0.6, 0.6, "component", steps=[value, Step("K@3", 3, np.ones(1), 0.1, 0.05, "input")])
    >>> paths_of([head, Step("MLP1", 5, np.ones(1), 0.1, 0.1, "component")])
    [(('L1H1@5', 'V@3'), 0.5, True)]
    """
    found = []
    for one in steps:
        if not one.followed:
            continue
        names = (*above, f"{one.name}@{one.position}" if one.kind == "component" else one.name)
        deeper = paths_of(one.steps, names)
        found += deeper if deeper else [(names, one.root_share, one.end)]
    return found
