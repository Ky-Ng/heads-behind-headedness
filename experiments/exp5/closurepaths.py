"""Path patching of Experiment 5 by Experiment 4's rule: which component inputs carry the closure decision to the M2
reading position, and which bring the swapped word to the shared verb.

The rule is Experiment 4's (``experiments/exp4/pathpatching.py``, ``residualpatching.pathpatch``), with the two
differences named below:

- A **receiver** is the Q, K or V input of one head at one position, or the input of one MLP. Every patch is restricted
  to one query: a Q patch replaces that query's vector, a K patch at position ``i`` replaces the attention score
  ``[query, i]`` only, a V patch at ``i`` replaces ``i``'s share of the head's output at the query only.
- A **node patch** replaces the receiver's input by the counterfactual run's input vector. An **edge patch** swaps the
  output of one sender (the token embedding, a lower head, a lower MLP) at the receiver's position.
- A receiver whose node patch reaches ``config.PARTIAL`` is edge-patched from each sender below it. A head sender whose
  edge reaches ``PARTIAL`` becomes a receiver read at its own query (its Q at that position, its K and V at the
  positions up to it), an MLP sender becomes its input; the embedding ends a path. Every patch of an exploration is
  scored at the exploration's one scored position.

Two things differ from Experiment 4. The first is **which receivers are edge-patched**: Experiment 4 edge-patches every
initial receiver, whatever its node patch (``run_edges = depth == 0 or node_mean >= PARTIAL`` in
``experiments/exp4/pathpatching.py``), and here an initial receiver is edge-patched only when its node patch reaches
``PARTIAL``, as a receiver the recursion reached (:func:`explore`). An initial receiver below ``PARTIAL`` therefore has
no edge patch; a K receiver among them still has the per-sender parts of its score change at offset 0.

The recursion follows one sender at a time. Where the change of a receiver's input is spread over several senders, no
single edge reaches ``PARTIAL`` and the recursion stops there, although the node patch is large; the joint node
patches and the score decomposition are what is left to read there.

The second is that the two sentences of a pair are not aligned position by position on the
head-final side, so every receiver names its position in the original and :func:`aligned` gives the position of the
counterfactual its input is taken from:

- ``<bos>`` and the head-initial positions 1 to the shared verb have the same index in both runs;
- ``<sep>`` is aligned with the counterfactual's ``<sep>``;
- the head-final words before the relative clause's noun that both translations share (none in C1) are aligned word by word;
- the original's M2 reading position is aligned with the counterfactual's own M2 reading position: both hold the
  relative clause's noun.

The head-initial positions after the shared verb hold different words in the two sentences, and the adjective sentence's
head-final adjective has no counterpart in the verb sentence: those positions are **not aligned and get no receiver**.
Where an aligned position has another index in the counterfactual, the position embedding differs too, and it is one
more sender (:data:`POSITION`), so that the edges into a receiver still add up to its node patch.

Two explorations per grid (:func:`closure_paths`):

- **P-M2**, every grid. Scored at the original's M2 reading position ``q*`` by the grid's normalized M2
  (``logit(swapped verb) - logit(shared verb)``, 0 = the original, 1 = the counterfactual at its own M2 reading
  position), with the role of the top prediction of every patch. Initial receivers (:func:`m2_receivers`): Q of every
  head at ``q*``; K and V of every head at each source position (:func:`m2_sources`); the input of every MLP at ``q*``.
- **P-M1**, where the contrast reports M1. Scored at the shared verb by the grid's normalized M1 (the class log-odds
  ``closuregrid.class_log_odds``). Initial receivers (:func:`m1_receivers`): Q of every head at the shared verb, K and
  V of every head from the swapped word to the shared verb, the input of every MLP at the shared verb.

Beside the single node patches each exploration runs **joint node patches** (:func:`m2_joints`, :func:`m1_joints`:
several receivers in one run) and, for every K receiver, the **score decomposition** of Experiment 4: the attention
score ``[query, position]`` in the original run and with the counterfactual's key, and the part of the change that each
sender's edge accounts for (from the cached runs, no extra run).

The patched runs are those of ``residualpatching.pathpatch.run_with_receiver_inputs``; this module only chooses the
vectors. Because attention is causal, every run is cut after its scored position: the logits there do not depend on
later tokens. Import-only; ``run_closure_paths.py`` is the command and ``pathsreport.py`` writes the files.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from experiments.exp4 import pathpatching as exp4
from experiments.exp5.closuregrid import Unpatched, class_log_odds, encode, logit_difference, normalized, token_ids, unpatched
from experiments.exp5.config import DIRECTIONS, M1_CONTRASTS, MAIN_OFFSET, MIN_KEPT, N_PAIRS, PARTIAL, ROLES, VERB_INTO_ADJ
from experiments.exp5.contrasts import Layout
from experiments.exp5.pairs import Pair, sample_pairs
from residualpatching import pathpatch
from residualpatching.pathpatch import Receiver, Sender, run_cached, run_with_receiver_inputs

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

MAX_DEPTH: int = 4
"""How deep the recursion goes (Experiment 4's value): an initial receiver has depth 0."""

MEASUREMENTS: tuple[str, ...] = ("m2", "m1")
"""The two explorations, by the measurement that scores them."""


@dataclass(frozen=True)
class PositionEmbedding(Sender):
    """The position embedding as a sender: it differs between the two runs only where an aligned position has another
    index in the counterfactual.

    Examples
    --------
    >>> POSITION.name, POSITION.kind
    ('pos', 'pos')
    """

    @property
    def name(self) -> str:
        """Short label."""
        return "pos"


POSITION: Sender = PositionEmbedding("pos", -1, -1)
"""The position embedding (:class:`PositionEmbedding`)."""


def sentences(direction: str) -> tuple[str, str]:
    """``(original, counterfactual)`` of a direction as the names ``contrasts.Layout`` takes.

    Examples
    --------
    >>> sentences("adj_into_verb"), sentences("verb_into_adj")
    (('verb', 'adjective'), ('adjective', 'verb'))
    """
    assert direction in DIRECTIONS, direction
    return ("adjective", "verb") if direction == VERB_INTO_ADJ else ("verb", "adjective")


def lengths(at: Layout, direction: str) -> tuple[int, int]:
    """Number of head-initial words of the original and of the counterfactual; ``<sep>`` is one position after them.

    Examples
    --------
    >>> at = sample_pairs("C4", n_pairs=1)[0].layout
    >>> lengths(at, "adj_into_verb"), lengths(at, "verb_into_adj")
    ((8, 9), (9, 8))
    """
    return (at.n_adjective, at.n_verb) if direction == VERB_INTO_ADJ else (at.n_verb, at.n_adjective)


def aligned(at: Layout, direction: str) -> dict[int, int]:
    """Position of the original -> position of the counterfactual, for every position up to the original's M2 reading
    position that has one (module docstring).

    Parameters
    ----------
    at : Layout
        Of one pair (``Pair.layout``); the alignment depends on the positions only.
    direction : str

    Returns
    -------
    dict[int, int]
        Increasing in both: ``<bos>`` and positions 1 to the shared verb onto themselves, ``<sep>`` onto ``<sep>``,
        the shared head-final words before the noun word by word, the M2 reading position onto the M2 reading position.

    Examples
    --------
    C1 without determiners: the verb sentence is read at position 8, the adjective sentence at 9; position 6 (``tiger``
    against ``waits``) and the adjective sentence's position 8 (``zany``) are not aligned.

    >>> at = sample_pairs("C1", n_pairs=1)[0].layout
    >>> aligned(at, "adj_into_verb")
    {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 7: 7, 8: 9}
    >>> aligned(at, "verb_into_adj")
    {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 7: 7, 9: 8}
    >>> at = sample_pairs("C2", "det", 1)[0].layout  # three shared head-final words: this pauses which
    >>> {o: c for o, c in aligned(at, "verb_into_adj").items() if o > at.verb}
    {10: 11, 11: 12, 12: 13, 13: 14, 15: 15}
    """
    first, second = sentences(direction)
    n_original, n_counterfactual = lengths(at, direction)
    found = {position: position for position in range(at.verb + 1)}
    found[n_original + 1] = n_counterfactual + 1
    for word in range(at.j - 2):  # head-final words 0 .. j - 3 are the same words in both translations
        found[n_original + 2 + word] = n_counterfactual + 2 + word
    found[at.m2(first)] = at.m2(second)
    assert list(found) == sorted(found) and list(found.values()) == sorted(set(found.values())), found
    return found


def identity(last: int) -> dict[int, int]:
    """The alignment of positions 0 to ``last`` onto themselves: that of P-M1, whose positions end at the shared verb.

    Examples
    --------
    >>> identity(2)
    {0: 0, 1: 1, 2: 2}
    """
    return {position: position for position in range(last + 1)}


def unaligned(alignment: Mapping[int, int], last: int) -> list[int]:
    """The positions 0 to ``last`` of the original without an aligned position: no receiver is placed there.

    Examples
    --------
    >>> at = sample_pairs("C1", n_pairs=1)[0].layout
    >>> unaligned(aligned(at, "adj_into_verb"), 8), unaligned(aligned(at, "verb_into_adj"), 9)
    ([6], [6, 8])
    """
    return [position for position in range(last + 1) if position not in alignment]


# ----------------------------------------------------------------------------------------------------------------------
# the receivers and the joint sets
# ----------------------------------------------------------------------------------------------------------------------

def m2_sources(at: Layout, direction: str) -> dict[int, str]:
    """The source positions of P-M2 in the original -> what each is: the positions at which K and V of every head are
    initial receivers.

    They are the head-initial positions from the swapped word to the shared verb, ``<sep>``, the head-final words before
    the noun that both translations share (an addition to the three kinds of the design; none in C1), and the M2
    reading position itself. The positions before the swapped word are identical in the two runs at every layer and
    are left out.

    Examples
    --------
    >>> m2_sources(sample_pairs("C1", n_pairs=1)[0].layout, "adj_into_verb")
    {3: 'swap', 4: 'between', 5: 'verb', 7: 'sep', 8: 'read'}
    >>> m2_sources(sample_pairs("C2", n_pairs=1)[0].layout, "verb_into_adj")
    {3: 'swap', 4: 'between', 5: 'between', 6: 'between', 7: 'verb', 9: 'sep', 10: 'prefix', 11: 'prefix', 13: 'read'}
    """
    n_original, read = lengths(at, direction)[0], at.m2(sentences(direction)[0])
    found = {position: "between" for position in range(at.swap, at.verb + 1)}
    found[at.swap], found[at.verb], found[n_original + 1] = "swap", "verb", "sep"
    found.update({n_original + 2 + word: "prefix" for word in range(at.j - 2)})
    found[read] = "read"
    return found


def m1_sources(at: Layout) -> dict[int, str]:
    """The source positions of P-M1 -> what each is: from the swapped word to the shared verb, which is the query.

    Examples
    --------
    >>> m1_sources(sample_pairs("C1", n_pairs=1)[0].layout)
    {3: 'swap', 4: 'between', 5: 'read'}
    """
    found = {position: "between" for position in range(at.swap, at.verb + 1)}
    found[at.swap], found[at.verb] = "swap", "read"
    return found


def initial_receivers(query: int, sources: Sequence[int], n_layers: int = 4, n_heads: int = 2) -> list[Receiver]:
    """The initial receivers of an exploration: per head Q at the query, then K at every source, then V at every
    source; then the input of every layer's MLP at the query.

    Unlike ``experiments.exp4.pathpatching.initial_receivers`` this takes every head of every layer and any list of
    source positions.

    Examples
    --------
    >>> receivers = initial_receivers(8, [3, 4, 5, 7, 8])
    >>> len(receivers), receivers[0].name, receivers[1].name, receivers[10].name, receivers[-1].name
    (92, 'Q of L0H0@8', 'K of L0H0@3 (query 8)', 'V of L0H0@8 (query 8)', 'MLP3@8')
    """
    found = []
    for layer in range(n_layers):
        for head in range(n_heads):
            found.append(Receiver(layer, head, "q", query, query))
            found += [Receiver(layer, head, kind, position, query) for kind in ("k", "v") for position in sources]
    return found + [Receiver(layer, -1, "mlp", query, query) for layer in range(n_layers)]


def m2_receivers(at: Layout, direction: str, n_layers: int = 4, n_heads: int = 2) -> list[Receiver]:
    """The initial receivers of P-M2: :func:`initial_receivers` at the original's M2 reading position over :func:`m2_sources`.

    Examples
    --------
    >>> len(m2_receivers(sample_pairs("C3", "det", 1)[0].layout, "adj_into_verb"))  # 8 heads x (1 + 2 x 7 sources) + 4
    124
    """
    return initial_receivers(at.m2(sentences(direction)[0]), list(m2_sources(at, direction)), n_layers, n_heads)


def m1_receivers(at: Layout, n_layers: int = 4, n_heads: int = 2) -> list[Receiver]:
    """The initial receivers of P-M1: :func:`initial_receivers` at the shared verb over :func:`m1_sources`.

    Examples
    --------
    >>> receivers = m1_receivers(sample_pairs("C1", n_pairs=1)[0].layout)
    >>> len(receivers), receivers[0].name, receivers[3].name
    (60, 'Q of L0H0@5', 'K of L0H0@5 (query 5)')
    """
    return initial_receivers(at.verb, list(m1_sources(at)), n_layers, n_heads)


PLACE_WORDS: Mapping[str, str] = {"swap": "the swapped word", "between": "the positions between the swapped word and the shared verb",
                                  "verb": "the shared verb", "sep": "<sep>", "prefix": "the head-final words before the noun",
                                  "read": "the reading position"}
"""What a kind of source position is called in the name of a joint set."""

KIND_WORDS: Mapping[str, str] = {"k": "K", "v": "V", "kv": "K and V"}
"""How the patched inputs are named in a joint set."""


def layer_joint(layer: int, kinds: str, place: str) -> str:
    """Name of the joint set of one layer: the inputs ``kinds`` of both heads at one kind of source position.

    Examples
    --------
    >>> layer_joint(2, "kv", "verb"), layer_joint(0, "k", "swap")
    ('L2: K and V of both heads at the shared verb', 'L0: K of both heads at the swapped word')
    """
    return f"L{layer}: {KIND_WORDS[kinds]} of both heads at {PLACE_WORDS[place]}"


def all_joint(place: str) -> str:
    """Name of the joint set of every head of every layer at one kind of source position.

    Examples
    --------
    >>> all_joint("swap")
    'All layers: K and V of all heads at the swapped word'
    """
    return f"All layers: K and V of all heads at {PLACE_WORDS[place]}"


HEAD_INITIAL_JOINT: str = "All layers: K and V of all heads from the swapped word to the shared verb"
"""Name of the joint set of every head's K and V at every head-initial source position."""

Q_JOINT: str = "All layers: Q of all heads at the reading position"
"""Name of the joint set of every head's query vector at the scored query."""

QUERY_JOINT: str = "All layers: Q of all heads and every MLP input at the reading position"
"""Name of the joint set of everything read at the scored query itself. The input of a layer's MLP holds what the heads
up to that layer wrote at the query, so this set includes what they moved there from the source positions."""

EVERYTHING: str = "Everything together"
"""Name of the joint set of all initial receivers of an exploration."""


def head_joint(layer: int, head: int) -> str:
    """Name of the joint set of one head: its Q at the query and its K and V at every source position.

    Examples
    --------
    >>> head_joint(3, 1)
    'L3H1: Q, and K and V at every source position'
    """
    return f"L{layer}H{head}: Q, and K and V at every source position"


def _joints(roots: Sequence[Receiver], sources: Mapping[int, str], layer_places: Sequence[str], all_places: Sequence[str],
            head_initial: Sequence[int]) -> dict[str, list[Receiver]]:
    """The joint sets of an exploration, chosen among its initial receivers ``roots``; ``head_initial`` are the source
    positions from the swapped word to the shared verb."""
    layers = sorted({r.layer for r in roots})
    heads = sorted({(r.layer, r.head) for r in roots if r.kind != "mlp"})
    at_place = {place: [position for position, kind in sources.items() if kind == place] for place in PLACE_WORDS}

    def kv(kinds: str, positions: Sequence[int], layer: int | None = None) -> list[Receiver]:
        return [r for r in roots if r.kind in kinds and r.position in positions and (layer is None or r.layer == layer)]

    found: dict[str, list[Receiver]] = {}
    for layer in layers:
        for place in layer_places:
            for kinds in ("k", "v", "kv"):
                found[layer_joint(layer, kinds, place)] = kv(kinds, at_place[place], layer)
    for place in all_places:
        if at_place[place]:
            found[all_joint(place)] = kv("kv", at_place[place])
    found[HEAD_INITIAL_JOINT] = kv("kv", head_initial)
    found[Q_JOINT] = [r for r in roots if r.kind == "q"]
    found[QUERY_JOINT] = [r for r in roots if r.kind in ("q", "mlp")]
    for layer, head in heads:
        found[head_joint(layer, head)] = [r for r in roots if (r.layer, r.head) == (layer, head)]
    found[EVERYTHING] = list(roots)
    return found


def m2_joints(at: Layout, direction: str, n_layers: int = 4, n_heads: int = 2) -> dict[str, list[Receiver]]:
    """The joint node patches of P-M2: name -> the receivers replaced together in one run.

    Per layer: K of both heads, V of both heads, K and V of both heads, each at the shared verb and at the swapped word.
    Over all layers: K and V of all heads at the shared verb; at the swapped word; at the positions between the two; at
    ``<sep>``; at the head-final words before the noun (where there are any); at the M2 reading position; at every
    head-initial position from the swapped word to the shared verb; Q of all heads at the M2 reading position; Q of all
    heads with every MLP input there. Per head: all its inputs (which heads move the verb). And everything together:
    all initial receivers. The sets beyond the per-layer ones at the two words, the two over all layers at the two
    words, the one over the head-initial positions, Q with the MLP inputs and everything are additions to the design.

    Examples
    --------
    >>> sets = m2_joints(sample_pairs("C1", n_pairs=1)[0].layout, "adj_into_verb")
    >>> len(sets), list(sets)[:2], [r.name for r in sets["L2: K of both heads at the shared verb"]]
    (41, ['L0: K of both heads at the shared verb', 'L0: V of both heads at the shared verb'], ['K of L2H0@5 (query 8)', 'K of L2H1@5 (query 8)'])
    >>> [len(sets[n]) for n in (all_joint("verb"), all_joint("between"), all_joint("sep"), all_joint("read"), HEAD_INITIAL_JOINT, Q_JOINT, QUERY_JOINT, head_joint(2, 0), EVERYTHING)]
    [16, 16, 16, 16, 48, 8, 12, 11, 92]
    """
    return _joints(m2_receivers(at, direction, n_layers, n_heads), m2_sources(at, direction), ("verb", "swap"), ("verb", "swap", "between", "sep", "prefix", "read"),
                   range(at.swap, at.verb + 1))


def m1_joints(at: Layout, n_layers: int = 4, n_heads: int = 2) -> dict[str, list[Receiver]]:
    """The joint node patches of P-M1: name -> receivers.

    Per layer: K of both heads, V of both heads, K and V of both heads at the swapped word. Over all layers: K and V of
    all heads at the swapped word; at the positions between it and the shared verb; at every position from the swapped
    word to the shared verb; Q of all heads at the shared verb; Q of all heads with every MLP input there. Per head: all
    its inputs. And everything together, which makes the run at the shared verb the counterfactual's and gives 1 by
    construction.

    Examples
    --------
    >>> sets = m1_joints(sample_pairs("C1", n_pairs=1)[0].layout)
    >>> len(sets), [len(sets[name]) for name in (layer_joint(1, "kv", "swap"), all_joint("swap"), all_joint("between"), HEAD_INITIAL_JOINT, QUERY_JOINT, EVERYTHING)]
    (26, [4, 16, 16, 48, 12, 60])
    """
    return _joints(m1_receivers(at, n_layers, n_heads), m1_sources(at), ("swap",), ("swap", "between"), range(at.swap, at.verb + 1))


# ----------------------------------------------------------------------------------------------------------------------
# the vectors of a patch
# ----------------------------------------------------------------------------------------------------------------------

def counterfactual_input(cache_counterfactual: Mapping[str, Tensor], receiver: Receiver, alignment: Mapping[int, int]) -> Float[Tensor, "batch d"]:
    """The vector of a node patch: the receiver's input in the counterfactual run, at the aligned position.

    Where the aligned position is the receiver's own this is ``residualpatching.pathpatch.node_input``.

    Examples
    --------
    >>> cache = {"blocks.1.attn.hook_k": torch.arange(24.0).reshape(1, 6, 2, 2), "blocks.1.mlp.hook_in": torch.arange(12.0).reshape(1, 6, 2)}
    >>> counterfactual_input(cache, Receiver(1, 1, "k", 2, 5), {2: 3, 5: 5}).tolist(), counterfactual_input(cache, Receiver(1, -1, "mlp", 5, 5), {5: 4}).tolist()
    ([[14.0, 15.0]], [[8.0, 9.0]])
    """
    position = alignment[receiver.position]
    if receiver.kind == "mlp":
        return cache_counterfactual[f"blocks.{receiver.layer}.mlp.hook_in"][:, position]
    return cache_counterfactual[f"blocks.{receiver.layer}.attn.hook_{receiver.kind}"][:, position, receiver.head]


def senders_into(receiver: Receiver, n_heads: int, moved: bool) -> tuple[Sender, ...]:
    """The senders of a receiver: ``residualpatching.pathpatch.senders_below``, with the position embedding after the
    token embedding when the receiver's aligned position has another index in the counterfactual (``moved``).

    Examples
    --------
    >>> [s.name for s in senders_into(Receiver(1, 0, "q", 8, 8), 2, moved=True)]
    ['emb', 'pos', 'L0H0', 'L0H1', 'MLP0']
    >>> senders_into(Receiver(1, 0, "k", 5, 8), 2, moved=False) == pathpatch.senders_below(Receiver(1, 0, "k", 5, 8), 2)
    True
    """
    below = pathpatch.senders_below(receiver, n_heads)
    return (below[0], POSITION, *below[1:]) if moved else below


def sender_output(bridge: TransformerBridge, cache: Mapping[str, Tensor], sender: Sender, position: int) -> Float[Tensor, "batch d_model"]:
    """What a sender adds to the residual stream at a position: ``residualpatching.pathpatch.sender_output``, and for
    :data:`POSITION` the position embedding, ``blocks.0.hook_resid_pre - hook_embed``."""
    if sender.kind == "pos":
        return cache["blocks.0.hook_resid_pre"][:, position] - cache["hook_embed"][:, position]
    return pathpatch.sender_output(bridge, cache, sender, position)


def edge_input(bridge: TransformerBridge, cache_original: Mapping[str, Tensor], cache_counterfactual: Mapping[str, Tensor],
               receiver: Receiver, sender: Sender, alignment: Mapping[int, int]) -> Float[Tensor, "batch d"]:
    """The vector of an edge patch: the receiver's input recomputed from the original's residual stream with one
    sender's output swapped for the counterfactual's at the aligned position.

    Where the aligned position is the receiver's own this is ``residualpatching.pathpatch.edge_input`` (the tests
    compare the two). With every sender of :func:`senders_into` swapped at once the stream is the counterfactual's.
    """
    resid = (pathpatch.entering_resid(cache_original, receiver)
             - sender_output(bridge, cache_original, sender, receiver.position)
             + sender_output(bridge, cache_counterfactual, sender, alignment[receiver.position]))
    return pathpatch.receiver_input_from_resid(bridge, receiver, resid)


def next_receivers(receiver: Receiver, sender: Sender, alignment: Mapping[int, int]) -> list[Receiver]:
    """The receivers a sender becomes when recursed into: ``experiments.exp4.pathpatching.next_receivers`` (a head's Q
    at the receiver's position and its K and V at positions 0 to it; an MLP's input), without the positions that have
    no aligned position in the counterfactual. The token and position embeddings end a path.

    Examples
    --------
    >>> at = sample_pairs("C1", n_pairs=1)[0].layout
    >>> [r.name for r in next_receivers(Receiver(3, 1, "q", 8, 8), Sender("attn", 2, 0), aligned(at, "adj_into_verb")) if r.kind == "k"][-3:]
    ['K of L2H0@5 (query 8)', 'K of L2H0@7 (query 8)', 'K of L2H0@8 (query 8)']
    >>> next_receivers(Receiver(3, 1, "q", 8, 8), POSITION, {8: 9})
    []
    """
    if sender.kind == "pos":
        return []
    return [r for r in exp4.next_receivers(receiver, sender) if r.position in alignment]


# ----------------------------------------------------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Scorer:
    """How the patched runs of an exploration are scored: one measurement at one position.

    Parameters
    ----------
    measurement : str
        ``"m2"`` or ``"m1"``.
    position, position_counterfactual : int
        The scored position of the original (every patched run is read there) and the position at which the
        counterfactual's unpatched value is read.
    value : Callable
        The raw measurement of logits ``[pair, *patch, vocab]`` -> ``[pair, *patch]``: M2's ``LD`` or M1's ``D``.
    original, counterfactual : Float[np.ndarray, " pair"]
        The unpatched value of the original at ``position`` and of the counterfactual at ``position_counterfactual``.
    gold_original, gold_counterfactual : Int[np.ndarray, " pair"], optional
        Token ids of the word each sentence has next at its scored position; ``None`` for M1, which has no such word.

    Examples
    --------
    >>> scorer = Scorer("m2", 1, 1, lambda logits: logits[..., 0] - logits[..., 1], np.array([-2.0]), np.array([2.0]), np.array([1]), np.array([0]))
    >>> logits = np.array([[[0.0, 2.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 3.0]]])  # one pair, three patches
    >>> scorer.normalized(logits).tolist(), scorer.roles(logits.argmax(-1)).tolist()
    ([[0.0, 0.5, 1.0]], [[0, 1, 2]])
    """

    measurement: str
    position: int
    position_counterfactual: int
    value: Callable[[np.ndarray], np.ndarray]
    original: np.ndarray
    counterfactual: np.ndarray
    gold_original: np.ndarray | None = None
    gold_counterfactual: np.ndarray | None = None

    def normalized(self, logits: Float[np.ndarray, "pair *patch vocab"]) -> Float[np.ndarray, "pair *patch"]:
        """``closuregrid.normalized`` of the raw measurement: 0 = the original's value, 1 = the counterfactual's."""
        return normalized(self.value(logits), self.original, self.counterfactual)

    def roles(self, top: Int[np.ndarray, "pair *patch"]) -> Int[np.ndarray, "pair *patch"] | None:
        """Role of a top prediction as an index into ``config.ROLES`` (the grid's rule: an equal pair of gold words
        counts as the original's); ``None`` when the measurement has no gold words."""
        if self.gold_original is None or self.gold_counterfactual is None:
            return None
        shape = (-1, *([1] * (top.ndim - 1)))
        return np.select([top == self.gold_original.reshape(shape), top == self.gold_counterfactual.reshape(shape)], [0, 1], default=2)


def m2_scorer(pairs: Sequence[Pair], direction: str, before: Unpatched) -> Scorer:
    """The scorer of P-M2: the grid's M2 at the original's M2 reading position.

    ``LD = logit(swapped verb) - logit(shared verb)``; the unpatched values are those of ``closuregrid.unpatched`` (the
    original's at its M2 reading position, the counterfactual's at its own). The gold word is the shared verb in the
    adjective sentence and the swapped verb in the verb sentence, as in the grid.

    Examples
    --------
    >>> pairs = sample_pairs("C1", n_pairs=2); zeros = np.zeros(2)
    >>> before = Unpatched(zeros == 0, zeros == 0, zeros - 9.0, zeros + 7.0, zeros, zeros, zeros, zeros, zeros, zeros)
    >>> scorer = m2_scorer(pairs, "adj_into_verb", before)
    >>> scorer.position, scorer.position_counterfactual, scorer.original.tolist(), scorer.counterfactual.tolist()
    (8, 9, [7.0, 7.0], [-9.0, -9.0])
    >>> from grammar.vocab import VOCAB
    >>> VOCAB.decode([int(scorer.gold_original[0]), int(scorer.gold_counterfactual[0])])
    ['kicks', 'touches']
    """
    first, second = sentences(direction)
    at, ids = pairs[0].layout, token_ids(pairs)
    gold_original, gold_counterfactual = (ids.shared, ids.swapped) if direction == VERB_INTO_ADJ else (ids.swapped, ids.shared)
    return Scorer("m2", at.m2(first), at.m2(second), lambda logits: logit_difference(logits, ids.swapped, ids.shared),
                  getattr(before, f"ld_{first}"), getattr(before, f"ld_{second}"), gold_original, gold_counterfactual)


def m1_scorer(pairs: Sequence[Pair], direction: str, before: Unpatched) -> Scorer:
    """The scorer of P-M1: the grid's M1, ``closuregrid.class_log_odds`` at the shared verb, without gold words.

    Examples
    --------
    >>> pairs = sample_pairs("C1", n_pairs=2); zeros = np.zeros(2)
    >>> before = Unpatched(zeros == 0, zeros == 0, zeros, zeros, zeros, zeros, zeros, zeros, zeros + 5.0, zeros - 4.0)
    >>> scorer = m1_scorer(pairs, "verb_into_adj", before)
    >>> scorer.position, scorer.position_counterfactual, scorer.original.tolist(), scorer.counterfactual.tolist(), scorer.roles(np.zeros((2, 1), int))
    (5, 5, [5.0, 5.0], [-4.0, -4.0], None)
    """
    first, second = sentences(direction)
    verb = pairs[0].layout.verb
    return Scorer("m1", verb, verb, class_log_odds, getattr(before, f"d_{first}"), getattr(before, f"d_{second}"))


@dataclass(frozen=True)
class Patched:
    """The score of a set of patched runs, one column per run.

    Parameters
    ----------
    values : Float[np.ndarray, "pair patch"]
        The normalized measurement at the scored position.
    top : Int[np.ndarray, "pair patch"]
        Token id of the top prediction there.
    """

    values: np.ndarray
    top: np.ndarray

    @staticmethod
    def empty(n_pairs: int) -> Patched:
        """No run."""
        return Patched(np.empty((n_pairs, 0)), np.empty((n_pairs, 0), dtype=np.int64))

    def joined(self, other: Patched) -> Patched:
        """The columns of both, this one's first."""
        return Patched(np.concatenate([self.values, other.values], 1), np.concatenate([self.top, other.top], 1))


@torch.no_grad()
def run_patches(bridge: TransformerBridge, ids: Int[Tensor, "pair seq"], patch_sets: Sequence[Sequence[tuple[Receiver, Tensor]]],
                scorer: Scorer, offset: int = 0) -> Patched:
    """Run the original once per set of patches (``residualpatching.pathpatch.run_with_receiver_inputs``) and score
    every run at the scorer's position.

    Parameters
    ----------
    bridge : TransformerBridge
    ids : Int[Tensor, "pair seq"]
        The originals, at least up to the scored position.
    patch_sets : Sequence[Sequence[tuple[Receiver, Tensor]]]
        Per run, the receivers replaced in it with their new input vectors.
    scorer : Scorer
    offset : int

    Returns
    -------
    Patched
        One column per set.
    """
    if not patch_sets:
        return Patched.empty(len(ids))
    logits = np.stack([run_with_receiver_inputs(bridge, ids, list(patches), offset)[:, scorer.position].float().cpu().numpy()
                       for patches in patch_sets], axis=1)
    return Patched(scorer.normalized(logits), logits.argmax(-1))


# ----------------------------------------------------------------------------------------------------------------------
# one exploration
# ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Node:
    """One receiver of an exploration and how the rule reached it.

    Parameters
    ----------
    receiver : Receiver
        Position and query are positions of the original.
    position_counterfactual : int
        The position of the counterfactual its node patch is taken from.
    depth : int
        0 for an initial receiver, 1 for a receiver reached from one, ...
    sender, parent : str, optional
        The edge that led here, ``sender -> parent`` (names); ``None`` for an initial receiver.
    """

    receiver: Receiver
    position_counterfactual: int
    depth: int
    sender: str | None = None
    parent: str | None = None


@dataclass(frozen=True)
class KeyScore:
    """The score decomposition of one K receiver.

    Parameters
    ----------
    original, node : Float[np.ndarray, " pair"]
        The attention score ``[query, position]`` of the head in the original run, and with the counterfactual's key
        (the original's query vector in both).
    senders : tuple[str, ...]
    change : Float[np.ndarray, "pair sender"]
        Per sender, the part of the change its edge accounts for: ``q . (k_edge - k_original) / sqrt(d_head)``. No
        column when the edges were not asked for.
    """

    original: np.ndarray
    node: np.ndarray
    senders: tuple[str, ...]
    change: np.ndarray


@dataclass
class Exploration:
    """One exploration: every patch of one measurement of one grid, per pair.

    The arrays hold every pair, kept or not; ``keep`` is the mask and the statistics are over the kept pairs.

    Parameters
    ----------
    scorer : Scorer
    alignment : dict[int, int]
        Position of the original -> position of the counterfactual.
    sources : dict[int, str]
        The source positions of the initial receivers -> what each is (:func:`m2_sources`, :func:`m1_sources`).
    keep : Bool[np.ndarray, " pair"]
    full : bool
        Whether the edges and the recursion were run.
    nodes : list[Node]
        The initial receivers, then those the recursion reached, in the order they were patched.
    node : Patched
        One column per node.
    joint_names : tuple[str, ...]
    joint_receivers : tuple[tuple[str, ...], ...]
        Per joint set the names of its receivers.
    joint : Patched
        One column per joint set.
    edges : dict[int, tuple[tuple[str, ...], Patched]]
        Index of a node -> the names of its senders and one column per edge patch; only the nodes whose node patch
        reached ``config.PARTIAL``.
    scores : dict[int, KeyScore]
        Index of a K node -> its score decomposition.
    own_names : tuple[str, ...]
    own : Patched
        The check that a patch with the original's own input changes nothing: one column per receiver kind, and one
        for all initial receivers together.

    Examples
    --------
    >>> scorer = Scorer("m1", 5, 5, class_log_odds, np.zeros(2), np.ones(2))
    >>> ex = Exploration(scorer, identity(5), {3: "swap", 5: "read"}, np.array([True, False]), False, [Node(Receiver(0, 0, "q", 5, 5), 5, 0)],
    ...                  Patched(np.array([[0.25], [9.0]]), np.zeros((2, 1), int)))
    >>> ex.mean(ex.node).tolist(), ex.std(ex.node).tolist(), ex.rates(ex.node)
    ([0.25], [0.0], None)
    """

    scorer: Scorer
    alignment: dict[int, int]
    sources: dict[int, str]
    keep: np.ndarray
    full: bool
    nodes: list[Node]
    node: Patched
    joint_names: tuple[str, ...] = ()
    joint_receivers: tuple[tuple[str, ...], ...] = ()
    joint: Patched | None = None
    edges: dict[int, tuple[tuple[str, ...], Patched]] = field(default_factory=dict)
    scores: dict[int, KeyScore] = field(default_factory=dict)
    own_names: tuple[str, ...] = ()
    own: Patched | None = None

    def mean(self, patched: Patched) -> Float[np.ndarray, " patch"]:
        """Mean of the normalized measurement over the kept pairs."""
        return patched.values[self.keep].astype(np.float64).mean(0)

    def std(self, patched: Patched) -> Float[np.ndarray, " patch"]:
        """Population standard deviation over the kept pairs."""
        return patched.values[self.keep].astype(np.float64).std(0)

    def rates(self, patched: Patched) -> Float[np.ndarray, "role patch"] | None:
        """Share of the kept pairs whose top prediction has each role of ``config.ROLES``; ``None`` without gold words."""
        roles = self.scorer.roles(patched.top)
        if roles is None:
            return None
        return np.stack([(roles[self.keep] == role).mean(0) for role in range(len(ROLES))])


@torch.no_grad()
def explore(bridge: TransformerBridge, ids_original: Int[np.ndarray, "pair seq_original"], ids_counterfactual: Int[np.ndarray, "pair seq_counterfactual"],
            alignment: Mapping[int, int], scorer: Scorer, roots: Sequence[Receiver], joints: Mapping[str, Sequence[Receiver]],
            keep: Bool[np.ndarray, " pair"], sources: Mapping[int, str] | None = None, offset: int = 0, full: bool = True,
            max_depth: int = MAX_DEPTH, partial: float = PARTIAL) -> Exploration:
    """Node-patch the initial receivers and the joint sets; with ``full``, edge-patch every receiver whose node patch
    reaches ``partial`` and recurse into the senders whose edge reaches it (Experiment 4's rule).

    Parameters
    ----------
    bridge : TransformerBridge
    ids_original, ids_counterfactual : Int[np.ndarray, "pair seq"]
        Token ids of the two sentences of every pair (``closuregrid.encode``). Both runs are cut after their scored
        position.
    alignment : Mapping[int, int]
        Position of the original -> position of the counterfactual (:func:`aligned`, :func:`identity`); every position
        of a receiver must be in it.
    scorer : Scorer
    roots : Sequence[Receiver]
        The initial receivers.
    joints : Mapping[str, Sequence[Receiver]]
        Name -> receivers node-patched together in one run.
    keep : Bool[np.ndarray, " pair"]
        The kept pairs: only they decide which receivers are edge-patched and recursed into. At least one.
    sources : Mapping[int, str], optional
        Recorded in the result.
    offset : int
    full : bool
        Without it only the node patches, the joint sets and the attention scores under the node patches are computed.
    max_depth : int
        Receivers at this depth are edge-patched and not recursed into.
    partial : float

    Returns
    -------
    Exploration

    Examples
    --------
    >>> from experiments.exp5.closuregrid import load_seed
    >>> pairs = sample_pairs("C1"); bridge = load_seed(42); before = unpatched(bridge, pairs)  # doctest: +SKIP
    >>> ids = [encode([pair.original("adj_into_verb") for pair in pairs]), encode([pair.counterfactual("adj_into_verb") for pair in pairs])]  # doctest: +SKIP
    >>> at = pairs[0].layout; roots = m2_receivers(at, "adj_into_verb")  # doctest: +SKIP
    >>> ex = explore(bridge, *ids, aligned(at, "adj_into_verb"), m2_scorer(pairs, "adj_into_verb", before), roots, {}, before.keep, full=False)  # doctest: +SKIP
    >>> ex.node.values.shape  # doctest: +SKIP
    (64, 92)
    """
    assert keep.any(), "no kept pair: an exploration needs at least one"
    assert all(r.position in alignment and r.query in alignment for r in [*roots, *(r for joint in joints.values() for r in joint)])
    device = next(bridge.parameters()).device
    original = torch.as_tensor(np.asarray(ids_original)[:, :scorer.position + 1], device=device)
    counterfactual = torch.as_tensor(np.asarray(ids_counterfactual)[:, :scorer.position_counterfactual + 1], device=device)
    _, cache_original = run_cached(bridge, original, offset)
    _, cache_counterfactual = run_cached(bridge, counterfactual, offset)
    scale, n_heads = bridge.cfg.d_head ** 0.5, bridge.cfg.n_heads

    def node_runs(receivers: Sequence[Receiver]) -> Patched:
        return run_patches(bridge, original, [[(r, counterfactual_input(cache_counterfactual, r, alignment))] for r in receivers], scorer, offset)

    def key_score(receiver: Receiver, senders: Sequence[Sender]) -> KeyScore:
        q = cache_original[f"blocks.{receiver.layer}.attn.hook_q"][:, receiver.query, receiver.head]
        k_original = pathpatch.node_input(cache_original, receiver)
        k_node = counterfactual_input(cache_counterfactual, receiver, alignment)
        change = [((q * (edge_input(bridge, cache_original, cache_counterfactual, receiver, sender, alignment) - k_original)).sum(-1) / scale).cpu().numpy()
                  for sender in senders]
        return KeyScore(((q * k_original).sum(-1) / scale).cpu().numpy(), ((q * k_node).sum(-1) / scale).cpu().numpy(),
                        tuple(sender.name for sender in senders), np.stack(change, 1) if change else np.empty((len(keep), 0)))

    nodes = [Node(r, alignment[r.position], 0) for r in roots]
    ex = Exploration(scorer, dict(alignment), dict(sources or {}), np.asarray(keep, dtype=bool), full, nodes, node_runs(roots))
    ex.joint_names = tuple(joints)
    ex.joint_receivers = tuple(tuple(r.name for r in joint) for joint in joints.values())
    ex.joint = run_patches(bridge, original, [[(r, counterfactual_input(cache_counterfactual, r, alignment)) for r in joint] for joint in joints.values()],
                           scorer, offset)
    # the check: the original's own input put back changes nothing
    own = {kind: next(r for r in roots if r.kind == kind) for kind in pathpatch.KINDS if any(r.kind == kind for r in roots)}
    own_sets = [[r] for r in own.values()] + [list(roots)]
    ex.own_names = (*(r.name for r in own.values()), "all initial receivers")
    ex.own = run_patches(bridge, original, [[(r, pathpatch.node_input(cache_original, r)) for r in receivers] for receivers in own_sets], scorer, offset)

    seen, index = set(roots), 0
    while index < len(ex.nodes):
        node, node_mean = ex.nodes[index], float(ex.mean(ex.node)[index])
        receiver = node.receiver
        carries = full and node_mean >= partial
        senders = senders_into(receiver, n_heads, moved=node.position_counterfactual != receiver.position)
        if receiver.kind == "k":
            ex.scores[index] = key_score(receiver, senders if full else ())
        if carries:
            edges = run_patches(bridge, original, [[(receiver, edge_input(bridge, cache_original, cache_counterfactual, receiver, sender, alignment))]
                                                   for sender in senders], scorer, offset)
            ex.edges[index] = (tuple(sender.name for sender in senders), edges)
            if node.depth < max_depth:
                new = []
                for sender, edge_mean in zip(senders, ex.mean(edges)):
                    if edge_mean >= partial:
                        for found in next_receivers(receiver, sender, alignment):
                            if found not in seen:
                                seen.add(found)
                                new.append(Node(found, alignment[found.position], node.depth + 1, sender.name, receiver.name))
                if new:
                    ex.nodes += new
                    ex.node = ex.node.joined(node_runs([found.receiver for found in new]))
        index += 1
    return ex


# ----------------------------------------------------------------------------------------------------------------------
# one grid
# ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ClosurePaths:
    """The path patching of one grid: a contrast, a variant, a direction and an offset.

    Parameters
    ----------
    contrast, variant, direction : str
    offset : int
    pairs : tuple[Pair, ...]
    keep : Bool[np.ndarray, " pair"]
        Pairs with both sentences translated at this offset (``closuregrid.Unpatched.keep``, the grid's rule).
    full : bool
        Whether the edges and the recursion were asked for (offset 0 by default).
    m2 : Exploration, optional
        P-M2; ``None`` when the grid is not reported.
    m1 : Exploration, optional
        P-M1; ``None`` when the grid is not reported or the contrast does not report M1.
    min_kept : int
    partial : float
        The mean from which a receiver was edge-patched and a sender recursed into.
    max_depth : int
        The depth at which the recursion stopped.

    Examples
    --------
    >>> found = blank_paths("C4", "det", "adj_into_verb", offset=50)
    >>> found.reported, found.kept_text, found.m2, found.m1_reported, found.read, found.read_counterfactual
    (False, '0 of 64 pairs translated', None, False, 14, 16)
    """

    contrast: str
    variant: str
    direction: str
    offset: int
    pairs: tuple[Pair, ...]
    keep: np.ndarray
    full: bool
    m2: Exploration | None = None
    m1: Exploration | None = None
    min_kept: int = MIN_KEPT
    partial: float = PARTIAL
    max_depth: int = MAX_DEPTH

    @property
    def n_pairs(self) -> int:
        """All pairs of the grid."""
        return len(self.keep)

    @property
    def n_kept(self) -> int:
        """Pairs with both sentences translated."""
        return int(self.keep.sum())

    @property
    def reported(self) -> bool:
        """Whether at least ``min_kept`` pairs are kept; otherwise nothing was patched."""
        return self.n_kept >= self.min_kept

    @property
    def kept_text(self) -> str:
        """The kept count in the words of the grids, e.g. ``"5 of 64 pairs translated"``."""
        return f"{self.n_kept} of {self.n_pairs} pairs translated"

    @property
    def m1_reported(self) -> bool:
        """Whether the contrast reports M1 (``config.M1_CONTRASTS``)."""
        return self.contrast in M1_CONTRASTS

    @property
    def read(self) -> int:
        """The original's M2 reading position, the scored query of P-M2."""
        return self.pairs[0].layout.m2(sentences(self.direction)[0])

    @property
    def read_counterfactual(self) -> int:
        """The counterfactual's own M2 reading position."""
        return self.pairs[0].layout.m2(sentences(self.direction)[1])


@torch.no_grad()
def closure_paths(bridge: TransformerBridge, contrast_name: str, variant: str, direction: str, offset: int = 0, n_pairs: int = N_PAIRS,
                  full: bool | None = None, min_kept: int = MIN_KEPT, max_depth: int = MAX_DEPTH, partial: float = PARTIAL) -> ClosurePaths:
    """Run the path patching of one grid: P-M2 and, where the contrast reports M1, P-M1.

    The pairs, the translation check and the unpatched values are the grid's (``pairs.sample_pairs``,
    ``closuregrid.unpatched``).

    Parameters
    ----------
    bridge : TransformerBridge
        From ``closuregrid.load_seed``.
    contrast_name, variant, direction : str
    offset : int
    n_pairs : int
    full : bool, optional
        Edge patches and recursion. Default: at ``config.MAIN_OFFSET`` only.
    min_kept : int
        With fewer kept pairs nothing is patched and the result is not reported.
    max_depth : int
    partial : float
        The cut-off of the rule; ``config.PARTIAL`` in every run of the experiment (the tests lower it on a random model).

    Returns
    -------
    ClosurePaths

    Examples
    --------
    >>> from experiments.exp5.closuregrid import load_seed
    >>> found = closure_paths(load_seed(42), "C1", "bare", "adj_into_verb")  # about 20 s on 2 CPU threads  # doctest: +SKIP
    >>> found.kept_text, found.m2.node.values.shape[0], found.m1.scorer.position  # doctest: +SKIP
    ('64 of 64 pairs translated', 64, 5)
    """
    assert direction in DIRECTIONS, direction
    pairs = sample_pairs(contrast_name, variant, n_pairs)
    before = unpatched(bridge, pairs, offset)
    full = offset == MAIN_OFFSET if full is None else full
    found = ClosurePaths(contrast_name, variant, direction, offset, pairs, before.keep, full, min_kept=min_kept, partial=partial, max_depth=max_depth)
    if not found.reported:
        return found
    at = pairs[0].layout
    ids_original, ids_counterfactual = encode([pair.original(direction) for pair in pairs]), encode([pair.counterfactual(direction) for pair in pairs])
    n_layers, n_heads = bridge.cfg.n_layers, bridge.cfg.n_heads
    m2 = explore(bridge, ids_original, ids_counterfactual, aligned(at, direction), m2_scorer(pairs, direction, before),
                 m2_receivers(at, direction, n_layers, n_heads), m2_joints(at, direction, n_layers, n_heads), before.keep,
                 m2_sources(at, direction), offset, full, max_depth, partial)
    m1 = None
    if found.m1_reported:
        m1 = explore(bridge, ids_original, ids_counterfactual, identity(at.verb), m1_scorer(pairs, direction, before),
                     m1_receivers(at, n_layers, n_heads), m1_joints(at, n_layers, n_heads), before.keep, m1_sources(at), offset, full, max_depth, partial)
    return dataclasses.replace(found, m2=m2, m1=m1)


def blank_paths(contrast_name: str, variant: str, direction: str, offset: int = 0, n_pairs: int = N_PAIRS) -> ClosurePaths:
    """The path patching of a grid in which no pair is kept: what a run looks like when the model translates nothing.
    For the layout of pages without a model, and for tests.

    Examples
    --------
    >>> blank_paths("C1", "bare", "verb_into_adj", n_pairs=3).kept_text
    '0 of 3 pairs translated'
    """
    assert direction in DIRECTIONS, direction
    return ClosurePaths(contrast_name, variant, direction, offset, sample_pairs(contrast_name, variant, n_pairs), np.zeros(n_pairs, dtype=bool),
                        offset == MAIN_OFFSET)
