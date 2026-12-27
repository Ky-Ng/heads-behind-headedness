"""Path patching of Experiment 4: which component inputs, and which edges into them, carry the Det / Adj fact to ``<sep>``.

The rule (fixed before the grids were run). Receivers are the Q inputs of the two layer-2 heads and of the two
layer-3 heads at ``<sep>``, and their K and V inputs at head-initial positions 1 to ``target + 1`` (the rule named
layer 3 head 0 alone; head 1 was added after the attention table showed it tracking the same positions). Every receiver is
node-patched first (the counterfactual's input vector, restricted to the ``<sep>`` query). Every initial receiver is
then edge-patched from each sender at its position (:func:`residualpatching.pathpatch.senders_below`), one run per
edge, which gives one sender-by-position table per head and input kind. A receiver whose node patch reaches
``config.PARTIAL`` is recursed into: every sender whose edge reaches ``PARTIAL`` becomes the next receiver, read at
its own query (the receiver's position) and still scored at ``<sep>``: a head sender's Q at that position and its K
and V at positions 0 to that position; an MLP sender's input; the embedding ends a path.

Two additions after the first F007 run. **Joint node patches** (:func:`joint_sets`): several receivers replaced in
one run, because a head's attention is a softmax over keys and no single key, value or head need move it alone.
**Score decomposition** for every K receiver: the change of the attention score ``[query, position]`` under the node
patch, and the part of it each sender's edge accounts for (``q_original . (k_edge - k_original) / sqrt(d_head)``,
from the caches, no extra run). It is linear in the senders up to the layer norm, so the shares roughly add up,
and it shows a distributed contribution that LogitDif hides when the softmax is saturated. Import-only;
``run_path_patching.py`` is the command.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from experiments.exp4.config import MIN_KEPT, N_PAIRS, PARTIAL, construction_name
from grammar.vocab import VOCAB, sequence
from residualpatching.counterfactuals import SUBJECT_PATH, CounterfactualPair, minimal_pairs_for_frame, word_source
from residualpatching.heatmap import draw_heatmap
from residualpatching.metrics import normalized_logit_difference
from residualpatching.patch import pair_fields
from residualpatching.pathpatch import (PathPatchResult, Receiver, Sender, edge_input, edge_patches, node_input, node_patches,
                                        run_cached, run_with_receiver_inputs, senders_below)

if TYPE_CHECKING:  # imported lazily elsewhere: importing transformer_lens takes several seconds
    from transformer_lens import TransformerBridge

INITIAL_HEADS: tuple[tuple[int, int], ...] = ((2, 0), (2, 1), (3, 0), (3, 1))
"""(layer, head) of the initial receivers: the two layer-2 heads and the two layer-3 heads."""


def joint_sets(sep: int, source: int, target: int) -> dict[str, list[Receiver]]:
    """Named sets of receivers patched together in one run.

    Per layer of :data:`INITIAL_HEADS`: the keys of its heads at the source position, at the target, at both; keys and
    values at the source, at both; the queries at ``<sep>``; and everything (Q, and K and V at every head-initial
    position).

    Examples
    --------
    >>> sets = joint_sets(10, 1, 5)
    >>> list(sets)[:4], len(sets["L3: K+V both heads @1 and @5"])
    (['L2: K both heads @1', 'L2: K both heads @5', 'L2: K both heads @1 and @5', 'L2: K+V both heads @1'], 8)
    """
    out: dict[str, list[Receiver]] = {}
    for layer in sorted({layer for layer, _ in INITIAL_HEADS}):
        heads = [head for l, head in INITIAL_HEADS if l == layer]
        kv = lambda kinds, positions: [Receiver(layer, h, k, p, sep) for h in heads for k in kinds for p in positions]
        out[f"L{layer}: K both heads @{source}"] = kv("k", [source])
        out[f"L{layer}: K both heads @{target}"] = kv("k", [target])
        out[f"L{layer}: K both heads @{source} and @{target}"] = kv("k", [source, target])
        out[f"L{layer}: K+V both heads @{source}"] = kv("kv", [source])
        out[f"L{layer}: K+V both heads @{source} and @{target}"] = kv("kv", [source, target])
        out[f"L{layer}: Q both heads @{sep}"] = [Receiver(layer, h, "q", sep, sep) for h in heads]
        out[f"L{layer}: Q, and K+V @1..{sep - 1}, both heads"] = out[f"L{layer}: Q both heads @{sep}"] + kv("kv", range(1, sep))
    return out


def initial_receivers(query: int, last_position: int, more: Sequence[int] = (), n_layers: int = 4) -> list[Receiver]:
    """The initial receivers: Q at the scored query and K, V at positions ``1 .. last_position`` (and ``more``) of
    :data:`INITIAL_HEADS`, then the input of every layer's MLP at the query (the route to the logits that is not an
    attention input: added after F006, where the layer-3 heads' inputs together accounted for only half the effect).

    Examples
    --------
    >>> receivers = initial_receivers(10, 6)
    >>> len(receivers), receivers[0].name, receivers[-1].name
    (56, 'Q of L2H0@10', 'MLP3@10')
    >>> len(initial_receivers(12, 9, range(10, 12)))
    96
    """
    out = []
    for layer, head in INITIAL_HEADS:
        out.append(Receiver(layer, head, "q", query, query))
        for kind in ("k", "v"):
            out += [Receiver(layer, head, kind, position, query) for position in [*range(1, last_position + 1), *more]]
    out += [Receiver(layer, -1, "mlp", query, query) for layer in range(n_layers)]
    return out


def next_receivers(receiver: Receiver, sender: Sender) -> list[Receiver]:
    """The receivers a sender becomes when recursed into: read at the receiver's position, which is the sender's query.

    Examples
    --------
    >>> [r.name for r in next_receivers(Receiver(3, 0, "k", 5, 10), Sender("attn", 0, 1))][:4]
    ['Q of L0H1@5', 'K of L0H1@0 (query 5)', 'K of L0H1@1 (query 5)', 'K of L0H1@2 (query 5)']
    >>> [r.name for r in next_receivers(Receiver(3, 0, "k", 5, 10), Sender("mlp", 1, -1))], next_receivers(Receiver(3, 0, "k", 5, 10), Sender("embed", -1, -1))
    (['MLP1@5'], [])
    """
    p = receiver.position
    if sender.kind == "embed":
        return []
    if sender.kind == "mlp":
        return [Receiver(sender.layer, -1, "mlp", p, p)]
    out = [Receiver(sender.layer, sender.head, "q", p, p)]
    for kind in ("k", "v"):
        out += [Receiver(sender.layer, sender.head, kind, position, p) for position in range(p + 1)]
    return out


@dataclass(frozen=True)
class ReceiverReport:
    """What was measured for one receiver.

    Parameters
    ----------
    receiver : Receiver
    depth : int
        0 for an initial receiver, 1 for a receiver reached from one, ...
    reached_from : str
        ``"initial"`` or ``"<sender> -> <receiver>"`` of the edge that led here.
    node_mean, node_std : float
    edges : tuple[tuple[str, float, float], ...]
        Per sender: name, mean, std of the edge patch. Empty when no edges were run.
    score_original, score_node : float
        For a K receiver: the mean attention score ``[query, position]`` in the original run and under the node patch.
    score_edges : tuple[tuple[str, float, float], ...]
        For a K receiver: per sender the mean and std of the score change its edge accounts for.

    Examples
    --------
    >>> ReceiverReport(Receiver(3, 0, "k", 1, 10), 0, "initial", 0.88, 0.1, (("emb", 0.9, 0.1),)).edges[0]
    ('emb', 0.9, 0.1)
    """

    receiver: Receiver
    depth: int
    reached_from: str
    node_mean: float
    node_std: float
    edges: tuple[tuple[str, float, float], ...] = ()
    score_original: float = float("nan")
    score_node: float = float("nan")
    score_edges: tuple[tuple[str, float, float], ...] = ()


@dataclass
class Exploration:
    """The path patching of one frame, direction and offset.

    Examples
    --------
    >>> Exploration("F007", "det_to_adj", 0, 10, 1, 5, 32, 32).n_kept
    32
    """

    frame_id: str
    direction: str
    offset: int
    sep: int
    source_position: int
    target_position: int
    n_pairs: int
    n_kept: int
    tokens_original: tuple[str, ...] = ()
    tokens_counterfactual: tuple[str, ...] = ()
    reports: list[ReceiverReport] = field(default_factory=list)
    joints: list[tuple[str, float, float]] = field(default_factory=list)
    scored_word: int = 0
    """The head-final word scored; ``sep`` holds the scored query, ``<sep> + scored_word``."""


def explore(bridge: TransformerBridge, frame_id: str, direction: str, offset: int, n_pairs: int = N_PAIRS, rc_adverb: bool = False,
            max_depth: int = 4, noun_path: str = SUBJECT_PATH, roots: Sequence[Receiver] | None = None,
            joints: dict[str, list[Receiver]] | None = None) -> Exploration:
    """Node-patch the initial receivers, edge-patch all of them, recurse into the senders that carry the fact.

    Parameters
    ----------
    roots : sequence of Receiver, optional
        The depth-0 receivers. Default: :func:`initial_receivers` at the scored query. Pass the receivers of one
        component (:func:`next_receivers`) to continue a recursion the rule did not enter.
    joints : dict, optional
        Named sets of receivers patched together. Default: :func:`joint_sets`.

    Examples
    --------
    >>> from residualpatching.model import load_bridge
    >>> ex = explore(load_bridge(), "F007", "det_to_adj", 0)  # a few minutes on 2 CPU threads  # doctest: +SKIP
    >>> [(r.receiver.name, round(r.node_mean, 2)) for r in ex.reports if r.node_mean >= 0.5]  # doctest: +SKIP
    [('K of L3H0@1 (query 10)', 0.88)]
    """
    pairs = minimal_pairs_for_frame(frame_id, direction, n_pairs, rc_adverb, noun_path)
    k = pairs[0].scored_word
    sep = len(pairs[0].original.head_initial) + 1 + k  # the scored query: <sep> itself for the subject, <sep> + 2 for the object
    source, target = word_source(pairs[0].original, k), word_source(pairs[0].counterfactual, k)
    # K, V also at the head-final positions before the query
    receivers = list(roots) if roots is not None else initial_receivers(sep, max(source, target) + 1, range(sep - k, sep))
    nodes = node_patches(bridge, pairs, receivers, offset, scored=sep)
    if nodes.keep.sum() < MIN_KEPT:
        raise RuntimeError(f"{frame_id} {direction} offset {offset}: only {int(nodes.keep.sum())} of {n_pairs} pairs translated correctly")
    ex = Exploration(construction_name(frame_id, rc_adverb, noun_path), direction, offset, sep, source, target, n_pairs, int(nodes.keep.sum()),
                     tuple(sequence(pairs[0].original.head_initial, pairs[0].original.head_final)),
                     tuple(sequence(pairs[0].counterfactual.head_initial, pairs[0].counterfactual.head_final)), scored_word=k)
    # caches of the two unpatched runs: for the joint patches and the score decomposition
    device = next(bridge.parameters()).device
    stimuli = pair_fields(pairs, False)
    ids_original = torch.tensor(stimuli["ids_original"], device=device)
    ids_counterfactual = torch.tensor(stimuli["ids_counterfactual"], device=device)
    original_logits, cache_original = run_cached(bridge, ids_original, offset)
    counterfactual_logits, cache_counterfactual = run_cached(bridge, ids_counterfactual, offset)
    gold_original = stimuli["ids_original"][:, sep + 1][:, None]
    gold_counterfactual = stimuli["ids_counterfactual"][:, sep + 1][:, None]
    for name, joint in (joints if joints is not None else joint_sets(sep, source, target)).items():
        logits = run_with_receiver_inputs(bridge, ids_original, [(r, node_input(cache_counterfactual, r)) for r in joint], offset)[:, sep]
        values = normalized_logit_difference(logits.float().cpu().numpy()[:, None, None, :], gold_original, gold_counterfactual,
                                             original_logits.float().cpu().numpy(), counterfactual_logits.float().cpu().numpy(), (sep,))[:, 0, 0]
        ex.joints.append((name, float(values[nodes.keep].mean()), float(values[nodes.keep].std())))
    scale = bridge.cfg.d_head ** 0.5

    @torch.no_grad()
    def score_decomposition(receiver: Receiver, senders: Sequence[Sender]) -> tuple[float, float, tuple[tuple[str, float, float], ...]]:
        q = cache_original[f"blocks.{receiver.layer}.attn.hook_q"][:, receiver.query, receiver.head]
        k_original, k_node = node_input(cache_original, receiver), node_input(cache_counterfactual, receiver)
        base = ((q * k_original).sum(-1) / scale).cpu().numpy()[nodes.keep]
        under_node = ((q * k_node).sum(-1) / scale).cpu().numpy()[nodes.keep]
        per_sender = []
        for sender in senders:
            k_edge = edge_input(bridge, cache_original, cache_counterfactual, receiver, sender)
            change = ((q * (k_edge - k_original)).sum(-1) / scale).cpu().numpy()[nodes.keep]
            per_sender.append((sender.name, float(change.mean()), float(change.std())))
        return float(base.mean()), float(under_node.mean()), tuple(per_sender)

    seen = {receiver for receiver in receivers}
    frontier: list[tuple[Receiver, int, str, float, float]] = [(r, 0, "initial", float(m), float(s)) for r, m, s in zip(receivers, nodes.mean(), nodes.std())]
    while frontier:
        receiver, depth, origin, node_mean, node_std = frontier.pop(0)
        run_edges = depth == 0 or node_mean >= PARTIAL
        edges: tuple[tuple[str, float, float], ...] = ()
        score_original = score_node = float("nan")
        score_edges: tuple[tuple[str, float, float], ...] = ()
        if run_edges:
            senders = senders_below(receiver, bridge.cfg.n_heads)
            result = edge_patches(bridge, pairs, receiver, senders, offset, scored=sep)
            edges = tuple((name, float(m), float(s)) for name, m, s in zip(result.labels, result.mean(), result.std()))
            if receiver.kind == "k":
                score_original, score_node, score_edges = score_decomposition(receiver, senders)
            if node_mean >= PARTIAL and depth < max_depth:
                carrying = [sender for sender, (_, m, _) in zip(senders, edges) if m >= PARTIAL]
                new = [r for sender in carrying for r in next_receivers(receiver, sender) if r not in seen]
                if new:
                    seen.update(new)
                    new_nodes = node_patches(bridge, pairs, new, offset, scored=sep)
                    for r, m, s in zip(new, new_nodes.mean(), new_nodes.std()):
                        origin_r = next(f"{sender.name} -> {receiver.name}" for sender in carrying if (sender.kind, sender.layer, sender.head) == (("attn" if r.kind != "mlp" else "mlp"), r.layer, r.head))
                        frontier.append((r, depth + 1, origin_r, float(m), float(s)))
        ex.reports.append(ReceiverReport(receiver, depth, origin, node_mean, node_std, edges, score_original, score_node, score_edges))
    return ex


def markdown(ex: Exploration) -> str:
    """The exploration as Markdown: node patches, then the edge tables of the receivers that were edge-patched.

    Examples
    --------
    >>> ex = Exploration("F007", "det_to_adj", 0, 10, 1, 5, 32, 32, ("<bos>",), ("<bos>",),
    ...                  [ReceiverReport(Receiver(3, 0, "k", 1, 10), 0, "initial", 0.88, 0.1, (("emb", 0.9, 0.1),))])
    >>> print(markdown(ex))
    ## det_to_adj, offset 0 (32/32 pairs kept; original starts at 1, counterfactual at 5; scored at <sep> = 10)
    <BLANKLINE>
    ### Node patches
    <BLANKLINE>
    | receiver | depth | reached from | mean LogitDif | std |
    |---|---|---|---|---|
    | K of L3H0@1 (query 10) | 0 | initial | 0.880 | 0.100 |
    <BLANKLINE>
    ### Edge patches: K of L3H0@1 (query 10) (node 0.880)
    <BLANKLINE>
    | sender | mean LogitDif | std |
    |---|---|---|
    | emb | 0.900 | 0.100 |
    """
    where = f"scored at <sep> = {ex.sep}" if ex.scored_word == 0 else f"scored at position {ex.sep}, head-final word {ex.scored_word}"
    out = [f"## {ex.direction}, offset {ex.offset} ({ex.n_kept}/{ex.n_pairs} pairs kept; original starts at {ex.source_position}, counterfactual at {ex.target_position}; {where})", "",
           "### Node patches", "", "| receiver | depth | reached from | mean LogitDif | std |", "|---|---|---|---|---|"]
    out += [f"| {r.receiver.name} | {r.depth} | {r.reached_from} | {r.node_mean:.3f} | {r.node_std:.3f} |" for r in ex.reports]
    if ex.joints:
        out += ["", "### Joint node patches", "", "| receivers | mean LogitDif | std |", "|---|---|---|"]
        out += [f"| {name} | {m:.3f} | {s:.3f} |" for name, m, s in ex.joints]
    for r in ex.reports:
        if not r.edges:
            continue
        if r.score_edges:
            total = r.score_node - r.score_original
            out += ["", f"### Edge patches: {r.receiver.name} (node {r.node_mean:.3f}; score {r.score_original:+.2f} -> {r.score_node:+.2f} under the node patch)", "",
                    "| sender | mean LogitDif | std | score change | std | share of node |", "|---|---|---|---|---|---|"]
            by_name = dict((name, (m, s)) for name, m, s in r.score_edges)
            out += [f"| {name} | {m:.3f} | {s:.3f} | {by_name[name][0]:+.3f} | {by_name[name][1]:.3f} | {by_name[name][0] / total if total else float('nan'):+.0%} |" for name, m, s in r.edges]
        else:
            out += ["", f"### Edge patches: {r.receiver.name} (node {r.node_mean:.3f})", "", "| sender | mean LogitDif | std |", "|---|---|---|"]
            out += [f"| {name} | {m:.3f} | {s:.3f} |" for name, m, s in r.edges]
    return "\n".join(out)


def draw_edges(ex: Exploration, folder: Path, name: str) -> list[Path]:
    """One heat map per initial (head, kind): senders on the vertical axis, receiver positions on the horizontal.

    Columns are numbered by receiver position (the Q receiver's column is the query). Position 0 (``<bos>``) and
    positions without an edge table are left out.

    Examples
    --------
    >>> import tempfile
    >>> ex = Exploration("F007", "det_to_adj", 0, 10, 1, 5, 32, 32, tuple(f"o{i}" for i in range(20)), tuple(f"c{i}" for i in range(20)),
    ...                  [ReceiverReport(Receiver(3, 0, "k", p, 10), 0, "initial", 0.0, 0.0, (("emb", 0.9, 0.1), ("L0H0", 0.0, 0.0))) for p in (1, 2)])
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     [p.name for p in draw_edges(ex, Path(tmp), "F007")]
    ['F007_edges_det_to_adj_offset0_L3H0_k.png']
    """
    paths = []
    folder.mkdir(parents=True, exist_ok=True)
    heads = sorted({(r.receiver.layer, r.receiver.head) for r in ex.reports if r.depth == 0 and r.receiver.kind != "mlp"})
    for layer, head in heads:
        for kind in ("k", "v", "q"):
            reports = [r for r in ex.reports if r.depth == 0 and r.edges and (r.receiver.layer, r.receiver.head, r.receiver.kind) == (layer, head, kind)]
            if not reports:
                continue
            reports.sort(key=lambda r: r.receiver.position)
            reports = [r for r in reports if r.receiver.position > 0]  # <bos> is left out, as in the grids
            query = reports[0].receiver.query
            senders = [name for name, _, _ in reports[0].edges]
            values = np.array([[m for _, m, _ in r.edges] for r in reports]).T  # [sender, position]
            spread = np.array([[s for _, _, s in r.edges] for r in reports]).T
            positions = [r.receiver.position for r in reports]
            original = [ex.tokens_original[p] for p in positions]
            counterfactual = [ex.tokens_counterfactual[p] for p in positions]
            title = (f"Edge patching, {ex.frame_id} {ex.direction}, offset {ex.offset}: senders into {kind.upper()} of L{layer}H{head}"
                     f" (query {query}), scored at {ex.sep}")
            path = folder / f"{name}_edges_{ex.direction}_offset{ex.offset}_L{layer}H{head}_{kind}.png"
            paths.append(draw_heatmap(values, spread, original, counterfactual, path, senders, title, positions))
            if kind == "k" and all(r.score_edges for r in reports):
                # each sender edge's attention-score change, as a fraction of the largest node change over positions, signed so
                # that a positive cell pushes the score the way the node patch does (the colour scale is 0..1)
                totals_per = [r.score_node - r.score_original for r in reports]
                largest = max(abs(t) for t in totals_per) or 1.0
                values = np.array([[m * np.sign(t) / largest for _, m, _ in r.score_edges] for r, t in zip(reports, totals_per)]).T
                spread = np.array([[s / largest for _, _, s in r.score_edges] for r in reports]).T
                totals = ", ".join(f"@{r.receiver.position}: {r.score_original:+.1f}->{r.score_node:+.1f}" for r in reports)
                title = (f"Score change of L{layer}H{head} at {query} per sender edge / largest node change ({largest:.1f}), "
                         f"{ex.frame_id} {ex.direction}, offset {ex.offset} (node: {totals})")
                path = folder / f"{name}_kscore_{ex.direction}_offset{ex.offset}_L{layer}H{head}.png"
                paths.append(draw_heatmap(values, spread, original, counterfactual, path, senders, title, positions))
    return paths
