"""What is written about the path patching of Experiment 5 (``closurepaths``): the record of a grid, its per-pair
arrays, ``paths.json``, the page ``paths.md`` and the figures.

A **record** (:func:`record`) holds everything a page or a figure shows of one grid as JSON types, numbers unrounded
and ``null`` where a number does not exist. ``paths.json`` (:func:`write_paths`) holds the records of one seed, one line
each. The page (:func:`page`) and the figures (:func:`draw_map`, :func:`draw_edges`) are made from records alone, so
they can be written again without a model. Every file name starts with ``paths``, so none collides with the files of
the residual-stream grids in the same folder.

The page also says what the rule does not show: the receivers that are not edge-patched, the routes that no single edge
carries, the near-ties at the cut-off (:func:`near_ties`) and why a large node patch of an MLP input at the query names
no route (:func:`page`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from experiments.exp5.closuregrid import verdict
from experiments.exp5.closurepaths import (
    EVERYTHING, MAX_DEPTH, PLACE_WORDS, ClosurePaths, Exploration, Patched, aligned, layer_joint, lengths, unaligned,
)
from experiments.exp5.config import CARRIES, CONTRAST_NAMES, M1_NOT_REPORTED, MAIN_OFFSET, MIN_KEPT, PARTIAL, ROLES, STEP, VERB_INTO_ADJ
from experiments.exp5.gridreport import SENTENCE_NAMES, grid_name, mean_std_text, order, rates_text
from grammar.vocab import VOCAB
from residualpatching.heatmap import COLOURS, GREY, PNG_DPI, SPREAD_SHOWN_FROM, WHITE_TEXT_ABOVE, cell_text

Record = dict[str, Any]
"""The path patching of one grid as JSON types; :func:`record` lists the keys."""

PATHS_FILE: str = "paths.json"
"""Name of the file of all records of a seed, in the seed's folder."""

PAGE_FILE: str = "paths.md"
"""Name of the page of a seed, in the seed's folder."""

PREFIX: str = "paths_"
"""What the name of every array file and figure of the path patching starts with."""

CHECK_TOLERANCE: float = 1e-3
"""A value that is 0 or 1 by construction passes when it is within this of it, pair by pair."""

NEAR: float = 0.01
"""A mean within this of the rule's cut-off is listed on the page as a near-tie (:func:`near_ties`)."""

EDGE_LEGEND: str = ("Each cell swaps one sender's output at the receiver's position for the counterfactual's; grey: no such edge (the sender is "
                    "not below the receiver, or it is \"pos\" and the receiver's position has the same index in both runs)")
"""The last line of the title of an edge drawing (:func:`draw_edges`)."""

MEASUREMENT_TEXT: Mapping[str, str] = {
    "m2": "normalized M2, `logit(swapped verb) - logit(shared verb)`",
    "m1": "normalized M1, `log P(any verb) - log P(any determiner, adjective or noun)`",
}
"""Measurement -> how the page names the score of an exploration."""

SOURCE_WORDS: Mapping[str, str] = {"swap": "swapped word", "between": "", "verb": "shared verb", "sep": "<sep>", "prefix": "head-final word",
                                   "read": "reading position"}
"""Kind of source position (``closurepaths.m2_sources``) -> the words over its column of a receiver map."""


def source_words(kind: str, key: str) -> str:
    """What a kind of source position is called in an exploration: :data:`SOURCE_WORDS`, except that the reading
    position of P-M1 is the shared verb.

    Examples
    --------
    >>> source_words("read", "m2"), source_words("read", "m1"), source_words("between", "m1")
    ('reading position', 'shared verb', '')
    """
    return "shared verb" if (kind, key) == ("read", "m1") else SOURCE_WORDS[kind]


def gloss(direction: str) -> str:
    """A direction in words.

    Examples
    --------
    >>> gloss("adj_into_verb"), gloss("verb_into_adj")
    ('adjective sentence copied into verb sentence', 'verb sentence copied into adjective sentence')
    """
    original, counterfactual = SENTENCE_NAMES[direction]
    return f"{counterfactual} copied into {original}"


def finite(value: Any) -> float | None:
    """A number for the JSON file, unrounded: ``None`` when it does not exist.

    Examples
    --------
    >>> finite(np.float32(0.5)), finite(float("nan")), finite(np.inf)
    (0.5, None, None)
    """
    value = float(value)
    return value if math.isfinite(value) else None


def arrays_name(name: str) -> str:
    """File name of the per-pair arrays of a grid.

    Examples
    --------
    >>> arrays_name("C1_bare_adj_into_verb_offset0")
    'paths_C1_bare_adj_into_verb_offset0.npz'
    """
    return f"{PREFIX}{name}.npz"


def figure_names(name: str, m1: bool) -> dict[str, str | None]:
    """File names of the figures of a grid: the receiver map and the edge drawing of each exploration.

    Examples
    --------
    >>> figure_names("C4_det_adj_into_verb_offset0", False)
    {'m2': 'paths_C4_det_adj_into_verb_offset0_m2.png', 'm2_edges': 'paths_C4_det_adj_into_verb_offset0_m2_edges.png', 'm1': None, 'm1_edges': None}
    """
    found: dict[str, str | None] = {"m2": f"{PREFIX}{name}_m2.png", "m2_edges": f"{PREFIX}{name}_m2_edges.png", "m1": None, "m1_edges": None}
    if m1:
        found.update(m1=f"{PREFIX}{name}_m1.png", m1_edges=f"{PREFIX}{name}_m1_edges.png")
    return found


# ----------------------------------------------------------------------------------------------------------------------
# the record
# ----------------------------------------------------------------------------------------------------------------------

def _cells(ex: Exploration, patched: Patched) -> list[dict[str, Any]]:
    """Per column of a set of patched runs: mean, std, verdict and the rates of the three roles over the kept pairs."""
    means, stds, rates = ex.mean(patched), ex.std(patched), ex.rates(patched)
    return [{"mean": finite(mean), "std": finite(std), "verdict": verdict(float(mean)),
             "rates": None if rates is None else {role: finite(rates[r, column]) for r, role in enumerate(ROLES)}}
            for column, (mean, std) in enumerate(zip(means, stds))]


def _kept(ex: Exploration, values: np.ndarray) -> dict[str, float | None]:
    kept = np.asarray(values)[ex.keep].astype(np.float64)
    return {"mean": finite(kept.mean()), "std": finite(kept.std())}


def exploration_record(ex: Exploration, verb: int) -> dict[str, Any]:
    """One exploration as JSON types.

    Parameters
    ----------
    ex : Exploration
    verb : int
        Position of the shared verb, for the check on the layer 0 heads there.

    Returns
    -------
    dict[str, Any]
        - ``measurement``; ``scored`` and ``scored_counterfactual``, the scored position of the original and the position
          at which the counterfactual's unpatched value is read; ``full`` (whether edges and recursion were run);
          ``unpatched`` (``original`` and ``counterfactual``, each ``{"mean", "std"}`` of the raw measurement).
        - ``sources``: the source positions of the initial receivers, each ``{"position", "position_counterfactual",
          "kind"}`` (``closurepaths.m2_sources``).
        - ``nodes``: every receiver, the initial ones first and then those the recursion reached, each with ``name``,
          ``layer``, ``head`` (null for an MLP), ``kind`` (``q``, ``k``, ``v``, ``mlp``), ``position``,
          ``position_counterfactual``, ``query``, ``depth``, ``reached_from`` (null, or ``{"sender", "receiver"}``),
          ``mean``, ``std``, ``verdict``, ``rates`` (role -> share of the kept pairs; null for M1), ``score`` (for a K
          receiver: ``original`` and ``node``, the mean attention score ``[query, position]`` in the original run and
          with the counterfactual's key, and ``senders``, per sender ``{"sender", "mean", "std"}`` of the part of the
          change its edge accounts for, null when the edges were not asked for) and ``edges`` (null, or per sender
          ``{"sender", "mean", "std", "verdict", "rates"}``).
        - ``joints``: per joint set ``name``, ``receivers`` (names), ``mean``, ``std``, ``verdict``, ``rates``.
        - ``recursion``: the receivers the recursion reached, each ``{"receiver", "depth", "mean", "sender", "parent",
          "edge_mean"}``: reached through the edge ``sender -> parent``, whose edge patch has mean ``edge_mean``. With
          ``parent`` this is the tree.
        - ``checks``: ``own_input`` (largest absolute value of a kept pair when the original's own input is put back: 0
          by construction; ``own_input_patches`` names the patches), ``layer0_kv_at_verb`` (largest absolute value of a
          kept pair for K and V of the layer 0 heads at the shared verb: 0 by construction) and ``everything``
          (smallest and largest value of a kept pair with all initial receivers patched together).

    Examples
    --------
    >>> from experiments.exp5.closurepaths import Node, Scorer, identity
    >>> from experiments.exp5.closuregrid import class_log_odds
    >>> from residualpatching.pathpatch import Receiver
    >>> ex = Exploration(Scorer("m1", 5, 5, class_log_odds, np.zeros(2), np.ones(2)), identity(5), {3: "swap", 5: "read"}, np.array([True, False]),
    ...                  False, [Node(Receiver(0, 0, "k", 5, 5), 5, 0)], Patched(np.array([[0.25], [9.0]]), np.zeros((2, 1), int)))
    >>> rec = exploration_record(ex, 5)
    >>> rec["nodes"][0]["name"], rec["nodes"][0]["mean"], rec["nodes"][0]["verdict"], rec["nodes"][0]["rates"], rec["checks"]["layer0_kv_at_verb"]
    ('K of L0H0@5 (query 5)', 0.25, 'partial', None, 0.25)
    """
    cells = _cells(ex, ex.node)
    edge_mean: dict[tuple[str, str], float | None] = {}
    nodes = []
    for index, (node, cell) in enumerate(zip(ex.nodes, cells)):
        r = node.receiver
        entry: dict[str, Any] = {
            "name": r.name, "layer": r.layer, "head": None if r.kind == "mlp" else r.head, "kind": r.kind, "position": r.position,
            "position_counterfactual": node.position_counterfactual, "query": r.query, "depth": node.depth,
            "reached_from": None if node.sender is None else {"sender": node.sender, "receiver": node.parent}, **cell, "score": None, "edges": None}
        if index in ex.scores:
            score = ex.scores[index]
            entry["score"] = {"original": _kept(ex, score.original)["mean"], "node": _kept(ex, score.node)["mean"],
                              "senders": [{"sender": sender, **_kept(ex, score.change[:, s])} for s, sender in enumerate(score.senders)] or None}
        if index in ex.edges:
            senders, patched = ex.edges[index]
            entry["edges"] = [{"sender": sender, **one} for sender, one in zip(senders, _cells(ex, patched))]
            edge_mean.update({(sender, r.name): one["mean"] for sender, one in zip(senders, entry["edges"])})
        nodes.append(entry)
    joints = [] if ex.joint is None else [{"name": name, "receivers": list(receivers), **cell}
                                           for name, receivers, cell in zip(ex.joint_names, ex.joint_receivers, _cells(ex, ex.joint))]
    with np.errstate(invalid="ignore"):
        layer0 = [index for index, node in enumerate(ex.nodes) if node.depth == 0 and node.receiver.layer == 0
                  and node.receiver.kind in ("k", "v") and node.receiver.position == verb]
        everything = None if ex.joint is None or EVERYTHING not in ex.joint_names else ex.joint.values[ex.keep][:, ex.joint_names.index(EVERYTHING)]
        checks = {"own_input": None if ex.own is None else finite(np.abs(ex.own.values[ex.keep]).max()), "own_input_patches": list(ex.own_names),
                  "layer0_kv_at_verb": finite(np.abs(ex.node.values[ex.keep][:, layer0]).max()) if layer0 else None,
                  "everything": None if everything is None else [finite(everything.min()), finite(everything.max())]}
    return {
        "measurement": ex.scorer.measurement, "scored": ex.scorer.position, "scored_counterfactual": ex.scorer.position_counterfactual,
        "full": ex.full, "unpatched": {"original": _kept(ex, ex.scorer.original), "counterfactual": _kept(ex, ex.scorer.counterfactual)},
        "sources": [{"position": position, "position_counterfactual": ex.alignment[position], "kind": kind} for position, kind in ex.sources.items()],
        "nodes": nodes, "joints": joints,
        "recursion": [{"receiver": entry["name"], "depth": entry["depth"], "mean": entry["mean"], "sender": entry["reached_from"]["sender"],
                       "parent": entry["reached_from"]["receiver"],
                       "edge_mean": edge_mean.get((entry["reached_from"]["sender"], entry["reached_from"]["receiver"]))}
                      for entry in nodes if entry["depth"] > 0],
        "checks": checks,
    }


def record(paths: ClosurePaths, seed: int, prefix_check: Mapping[str, Any] | None = None) -> Record:
    """Everything a page or a figure shows of the path patching of one grid, as JSON types.

    Parameters
    ----------
    paths : ClosurePaths
        From ``closurepaths.closure_paths``; reported or not.
    seed : int
    prefix_check : Mapping[str, Any], optional
        The check of the same contrast, variant and direction from the seed's ``prefix_check.json``
        (``run_prefix_check.check``), for the comparison of "everything together" with the whole head-initial side
        swapped. Used at offset 0 and only when it was run on the same number of pairs.

    Returns
    -------
    Record
        - ``name`` (the residual grid's name), ``seed``, ``contrast``, ``variant``, ``direction``, ``gloss``, ``offset``;
          ``original`` and ``counterfactual`` (``"adjective sentence"`` or ``"verb sentence"``).
        - ``n_pairs``, ``n_kept``, ``min_kept``, ``reported``, ``kept_text``; ``full`` (edges and recursion asked for);
          ``partial``, ``carries``, ``max_depth``.
        - ``arrays`` and ``figures`` (``m2``, ``m2_edges``, ``m1``, ``m1_edges``): file names next to ``paths.json``; a
          figure that does not exist is null (every figure of a grid that is not reported or not at offset 0; the edge
          drawing of an exploration without edge patches).
        - ``layout``: ``swap``, ``verb``, ``j``, ``n_original``, ``n_counterfactual``, ``sep``, ``sep_counterfactual``,
          ``read`` and ``read_counterfactual`` (the M2 reading position of each sentence), ``read_m1``, ``aligned``
          (``[original, counterfactual]`` position pairs up to ``read``; ``closurepaths.aligned``) and ``unaligned``
          (the positions of the original up to ``read`` that get no receiver).
        - ``pair0``: ``kept``; ``original`` and ``counterfactual``, each with ``head_initial``, ``head_final`` and
          ``tokens`` (index = position); ``shared_verb``, ``swapped_verb``, ``adjective``, ``noun``; ``gold_original``
          and ``gold_counterfactual``, the word each sentence has next at its M2 reading position.
        - ``m2``: :func:`exploration_record` of P-M2, null when the grid is not reported. Its ``checks`` have one more
          entry, ``source_swapped``: the residual grid's value with the whole head-initial side swapped (``{"mean",
          "std", "rates"}`` from ``prefix_check.json``), or null.
        - ``m1``: ``reported`` (whether the contrast reports M1), ``not_reported_because``, and ``exploration``
          (:func:`exploration_record` of P-M1, or null).

    Examples
    --------
    >>> from experiments.exp5.closurepaths import blank_paths
    >>> rec = record(blank_paths("C4", "det", "adj_into_verb", offset=50), seed=43)
    >>> rec["name"], rec["gloss"], rec["reported"], rec["kept_text"], rec["m2"], rec["m1"]["reported"], rec["figures"]["m2"]
    ('C4_det_adj_into_verb_offset50', 'adjective sentence copied into verb sentence', False, '0 of 64 pairs translated', None, False, None)
    >>> rec["layout"]["read"], rec["layout"]["read_counterfactual"], rec["layout"]["unaligned"], rec["layout"]["aligned"][-3:]
    (14, 16, [10], [[12, 13], [13, 14], [14, 16]])
    >>> _ = json.dumps(rec, allow_nan=False)  # strict JSON: no NaN
    """
    pair, direction = paths.pairs[0], paths.direction
    at = pair.layout
    name = grid_name(paths.contrast, paths.variant, direction, paths.offset)
    original, counterfactual = pair.original(direction), pair.counterfactual(direction)
    tokens_original, tokens_counterfactual = pair.tokens(direction)
    n_original, n_counterfactual = lengths(at, direction)
    alignment = aligned(at, direction)  # of the layout, with or without an exploration
    forward = direction == VERB_INTO_ADJ
    gold_original, gold_counterfactual = (at.shared_verb, at.swapped_verb) if forward else (at.swapped_verb, at.shared_verb)
    drawn = paths.reported and paths.offset == MAIN_OFFSET
    figures = figure_names(name, paths.m1 is not None) if drawn else dict.fromkeys(figure_names(name, True))
    m2 = None if paths.m2 is None else exploration_record(paths.m2, at.verb)
    m1 = None if paths.m1 is None else exploration_record(paths.m1, at.verb)
    for key, exploration in (("m2_edges", m2), ("m1_edges", m1)):
        if exploration is None or not any(node["edges"] for node in exploration["nodes"]):
            figures[key] = None
    if m2 is not None:
        swapped = None
        if prefix_check is not None and paths.offset == MAIN_OFFSET and prefix_check.get("n_pairs") == paths.n_pairs:
            source = prefix_check["m2"]["source_swapped"]
            swapped = {"mean": source["value"]["mean"], "std": source["value"]["std"], "rates": source["rates"]}
        m2["checks"]["source_swapped"] = swapped
    return {
        "name": name, "seed": seed, "contrast": paths.contrast, "variant": paths.variant, "direction": direction, "gloss": gloss(direction),
        "offset": paths.offset, "original": SENTENCE_NAMES[direction][0], "counterfactual": SENTENCE_NAMES[direction][1],
        "n_pairs": paths.n_pairs, "n_kept": paths.n_kept, "min_kept": paths.min_kept, "reported": paths.reported, "kept_text": paths.kept_text,
        "full": paths.full, "partial": paths.partial, "carries": CARRIES, "max_depth": paths.max_depth,
        "arrays": arrays_name(name), "figures": figures,
        "layout": {"swap": at.swap, "verb": at.verb, "j": at.j, "n_original": n_original, "n_counterfactual": n_counterfactual,
                   "sep": n_original + 1, "sep_counterfactual": n_counterfactual + 1, "read": paths.read,
                   "read_counterfactual": paths.read_counterfactual, "read_m1": at.verb,
                   "aligned": [[o, c] for o, c in alignment.items()], "unaligned": unaligned(alignment, paths.read)},
        "pair0": {"kept": bool(paths.keep[0]),
                  "original": {"head_initial": list(original.head_initial), "head_final": list(original.head_final), "tokens": list(tokens_original)},
                  "counterfactual": {"head_initial": list(counterfactual.head_initial), "head_final": list(counterfactual.head_final),
                                     "tokens": list(tokens_counterfactual)},
                  "shared_verb": at.shared_verb, "swapped_verb": at.swapped_verb, "adjective": at.adjective, "noun": at.noun,
                  "gold_original": gold_original, "gold_counterfactual": gold_counterfactual},
        "m2": m2,
        "m1": {"reported": paths.m1_reported, "not_reported_because": M1_NOT_REPORTED.get(paths.contrast), "exploration": m1},
    }


def save_arrays(paths: ClosurePaths, path: Path) -> Path:
    """Store the per-pair arrays of the path patching of a grid, so that any statistic can be computed again.

    Parameters
    ----------
    paths : ClosurePaths
    path : Path
        A compressed ``.npz``. Missing parent folders are created.

    Returns
    -------
    Path
        ``path``. Always: ``keep`` (the mask of the kept pairs), ``tokens_original``, ``tokens_counterfactual``
        (``[pair, position]`` of words), ``vocab``, ``roles``, ``read``, ``read_counterfactual``, ``verb``, ``swap``,
        ``offset``. Per exploration that was run, with the prefix ``m2_`` or ``m1_``: ``nodes`` (``[pair, receiver]``,
        the normalized measurement of every node patch), ``node_names``, ``node_depth``, ``node_top`` (the top
        prediction as a token id); ``joints``, ``joint_names``, ``joint_top``; ``edges`` (``[pair, edge]``, all edge
        patches side by side), ``edge_names`` (``sender -> receiver``), ``edge_top``; ``score_names`` (the K receivers),
        ``score_original`` and ``score_node`` (``[pair, K receiver]``, the attention score in the original run and with
        the counterfactual's key), ``score_edges`` and ``score_edge_names`` (the part of each sender's edge);
        ``own`` and ``own_names`` (the check with the original's own input); ``original`` and ``counterfactual``
        (``[pair]``, the unpatched raw measurement). Floats are float32, token ids int16.

    Examples
    --------
    >>> import tempfile
    >>> from experiments.exp5.closurepaths import blank_paths
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     with np.load(save_arrays(blank_paths("C1", "bare", "verb_into_adj", n_pairs=3), Path(tmp) / "x.npz")) as stored:
    ...         print(sorted(stored)[:3], stored["tokens_original"].shape, int(stored["read"]), int(stored["read_counterfactual"]))
    ['keep', 'offset', 'read'] (3, 14) 9 8
    """
    at, tokens = paths.pairs[0].layout, [pair.tokens(paths.direction) for pair in paths.pairs]
    arrays: dict[str, np.ndarray] = {
        "keep": paths.keep, "tokens_original": np.array([original for original, _ in tokens]),
        "tokens_counterfactual": np.array([counterfactual for _, counterfactual in tokens]), "vocab": np.array(VOCAB.tokens), "roles": np.array(ROLES),
        "read": np.array(paths.read), "read_counterfactual": np.array(paths.read_counterfactual), "verb": np.array(at.verb),
        "swap": np.array(at.swap), "offset": np.array(paths.offset)}
    for key, ex in (("m2", paths.m2), ("m1", paths.m1)):
        if ex is None:
            continue
        n_pairs = len(ex.keep)
        edges = [(f"{sender} -> {ex.nodes[index].receiver.name}", patched.values[:, s], patched.top[:, s])
                 for index, (senders, patched) in ex.edges.items() for s, sender in enumerate(senders)]
        scored = sorted(ex.scores)
        score_edges = [(f"{sender} -> {ex.nodes[index].receiver.name}", ex.scores[index].change[:, s])
                       for index in scored for s, sender in enumerate(ex.scores[index].senders)]

        def stacked(columns: Sequence[np.ndarray], dtype: type) -> np.ndarray:
            return np.stack(columns, 1).astype(dtype) if columns else np.empty((n_pairs, 0), dtype)

        arrays.update({
            f"{key}_nodes": ex.node.values.astype(np.float32), f"{key}_node_top": ex.node.top.astype(np.int16),
            f"{key}_node_names": np.array([node.receiver.name for node in ex.nodes]), f"{key}_node_depth": np.array([node.depth for node in ex.nodes]),
            f"{key}_joints": ex.joint.values.astype(np.float32), f"{key}_joint_top": ex.joint.top.astype(np.int16),
            f"{key}_joint_names": np.array(ex.joint_names),
            f"{key}_edges": stacked([values for _, values, _ in edges], np.float32), f"{key}_edge_top": stacked([top for _, _, top in edges], np.int16),
            f"{key}_edge_names": np.array([name for name, _, _ in edges], dtype=str),
            f"{key}_score_names": np.array([ex.nodes[index].receiver.name for index in scored], dtype=str),
            f"{key}_score_original": stacked([ex.scores[index].original for index in scored], np.float32),
            f"{key}_score_node": stacked([ex.scores[index].node for index in scored], np.float32),
            f"{key}_score_edges": stacked([values for _, values in score_edges], np.float32),
            f"{key}_score_edge_names": np.array([name for name, _ in score_edges], dtype=str),
            f"{key}_own": ex.own.values.astype(np.float32), f"{key}_own_names": np.array(ex.own_names),
            f"{key}_original": np.asarray(ex.scorer.original, dtype=np.float32), f"{key}_counterfactual": np.asarray(ex.scorer.counterfactual, dtype=np.float32)})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def write_paths(path: Path, seed: int, records: Iterable[Mapping[str, Any]]) -> Path:
    """Write the records of a seed as one JSON file, one line per grid, in the order of ``gridreport.order``.

    Returns
    -------
    Path
        ``path``. The file is ``{"experiment": "exp5", "what": "path patching", "seed", "step", "carries", "partial",
        "min_kept", "max_depth", "roles", "grids": {name: record}}``, strict JSON. It is written beside ``path`` first
        and moved into place in one step.

    Examples
    --------
    >>> import tempfile
    >>> from experiments.exp5.closurepaths import blank_paths
    >>> records = [record(blank_paths("C1", "bare", direction), 42) for direction in ("adj_into_verb", "verb_into_adj")]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = write_paths(Path(tmp) / "paths.json", 42, records)
    ...     print(len(path.read_text().splitlines()), list(read_paths(path, 42)))
    4 ['C1_bare_verb_into_adj_offset0', 'C1_bare_adj_into_verb_offset0']
    """
    records = sorted(records, key=order)
    assert all(rec["seed"] == seed for rec in records), (seed, sorted({rec["seed"] for rec in records}))
    head = {"experiment": "exp5", "what": "path patching", "seed": seed, "step": STEP, "carries": CARRIES, "partial": PARTIAL, "min_kept": MIN_KEPT,
            "max_depth": MAX_DEPTH, "roles": list(ROLES)}
    lines = [f"{json.dumps(rec['name'])}: {json.dumps(rec, allow_nan=False)}" for rec in records]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(json.dumps(head, allow_nan=False)[:-1] + ', "grids": {\n' + ",\n".join(lines) + "\n}}\n")
    partial.replace(path)
    return path


def read_paths(path: Path, seed: int | None = None) -> dict[str, Record]:
    """The records of a ``paths.json``, by name; empty when the file does not exist.

    Raises
    ------
    ValueError
        When the file holds the records of another seed.

    Examples
    --------
    >>> read_paths(Path("no/such/paths.json"))
    {}
    """
    if not path.is_file():
        return {}
    stored = json.loads(path.read_text())
    if seed is not None and stored["seed"] != seed:
        raise ValueError(f"{path} holds the path patching of seed {stored['seed']}, not of seed {seed}")
    return stored["grids"]


# ----------------------------------------------------------------------------------------------------------------------
# the page
# ----------------------------------------------------------------------------------------------------------------------

def heading(rec: Mapping[str, Any]) -> str:
    """The heading of a grid: contrast, variant and direction with its gloss.

    Examples
    --------
    >>> heading({"contrast": "C1", "variant": "bare", "direction": "adj_into_verb", "gloss": gloss("adj_into_verb")})
    'C1, bare, adj_into_verb (adjective sentence copied into verb sentence)'
    """
    return f"{rec['contrast']}, {rec['variant']}, {rec['direction']} ({rec['gloss']})"


def _value(cell: Mapping[str, Any] | None) -> str:
    """Mean ± std of a node, joint or edge patch; a dash when there is none."""
    return "–" if cell is None else mean_std_text(cell["mean"], cell["std"])


def _rates(cell: Mapping[str, Any]) -> str:
    return "–" if cell["rates"] is None else rates_text([cell["rates"][role] for role in ROLES])


def _reaches(cell: Mapping[str, Any], cut: float) -> bool:
    return cell["mean"] is not None and cell["mean"] >= cut


def ranked_table(ex: Mapping[str, Any], cut: float = PARTIAL) -> str:
    """The node patches of an exploration whose mean reaches ``cut``, largest first, as a Markdown table.

    Examples
    --------
    >>> node = {"name": "K of L2H0@5 (query 8)", "depth": 0, "reached_from": None, "mean": 0.456, "std": 0.1, "verdict": "partial",
    ...         "rates": {"original": 0.5, "counterfactual": 0.25, "other": 0.25}}
    >>> print(ranked_table({"nodes": [node, {**node, "name": "MLP1@5", "depth": 1, "mean": 0.7, "verdict": "carries",
    ...                                      "reached_from": {"sender": "MLP1", "receiver": "K of L2H0@5 (query 8)"}}, {**node, "mean": 0.1}]}))
    | Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
    |---|---|---|---|---|---|
    | MLP1@5 | 1 | MLP1 → K of L2H0@5 (query 8) | 0.70 ± 0.10 | carries | 0.50 / 0.25 / 0.25 |
    | K of L2H0@5 (query 8) | 0 | initial | 0.46 ± 0.10 | partial | 0.50 / 0.25 / 0.25 |
    """
    reaching = sorted((node for node in ex["nodes"] if _reaches(node, cut)), key=lambda node: -node["mean"])
    if not reaching:
        return f"No node patch reaches {cut}."
    out = ["| Receiver | Depth | Reached from | Mean ± std | Verdict | Top prediction: original / counterfactual / other |", "|---|---|---|---|---|---|"]
    for node in reaching:
        origin = "initial" if node["reached_from"] is None else f"{node['reached_from']['sender']} → {node['reached_from']['receiver']}"
        out.append(f"| {node['name']} | {node['depth']} | {origin} | {_value(node)} | {node['verdict']} | {_rates(node)} |")
    return "\n".join(out)


def key_value_table(ex: Mapping[str, Any], places: Mapping[str, int]) -> str:
    """Key against value, per layer, at the named source positions: K and V of each head alone (node patches) and of
    both heads together (joint patches), and K and V of both heads together.

    Parameters
    ----------
    ex : Mapping[str, Any]
        An exploration's record.
    places : Mapping[str, int]
        Kind of source position (``"verb"``, ``"swap"``) -> its position in the original.

    Examples
    --------
    >>> one = {"mean": 0.3, "std": 0.1}
    >>> nodes = [{"name": "n", "layer": 2, "head": h, "kind": k, "position": 5, "depth": 0, **one} for h in (0, 1) for k in "kv"]
    >>> joints = [{"name": layer_joint(2, kinds, "verb"), **one, "mean": 0.6} for kinds in ("k", "v", "kv")]
    >>> print(key_value_table({"nodes": nodes, "joints": joints}, {"verb": 5}))
    | Layer | At | K, head 0 | K, head 1 | K, both heads | V, head 0 | V, head 1 | V, both heads | K and V, both heads |
    |---|---|---|---|---|---|---|---|---|
    | 2 | the shared verb (position 5) | 0.30 ± 0.10 | 0.30 ± 0.10 | 0.60 ± 0.10 | 0.30 ± 0.10 | 0.30 ± 0.10 | 0.60 ± 0.10 | 0.60 ± 0.10 |
    """
    single = {(node["layer"], node["head"], node["kind"], node["position"]): node for node in ex["nodes"] if node["depth"] == 0}
    joint = {one["name"]: one for one in ex["joints"]}
    layers = sorted({layer for layer, head, _, _ in single if head is not None})
    heads = sorted({head for _, head, _, _ in single if head is not None})
    out = ["| Layer | At | " + " | ".join(f"{kind.upper()}, head {head}" if head is not None else f"{kind.upper()}, both heads"
                                         for kind in "kv" for head in (*heads, None)) + " | K and V, both heads |"]
    out.append("|" + "---|" * (out[0].count("|") - 1))
    for layer in layers:
        for place, position in places.items():
            cells = [_value(single.get((layer, head, kind, position)) if head is not None else joint.get(layer_joint(layer, kind, place)))
                     for kind in "kv" for head in (*heads, None)]
            out.append(f"| {layer} | {PLACE_WORDS[place]} (position {position}) | " + " | ".join(cells) + f" | {_value(joint.get(layer_joint(layer, 'kv', place)))} |")
    return "\n".join(out)


def score_table(ex: Mapping[str, Any], places: Mapping[str, int]) -> str:
    """The score decomposition of the initial K receivers at the named source positions as a Markdown table: the
    attention score from the query to the position in the original run and with the counterfactual's key, the change,
    and the part of the change that each sender's edge accounts for, all in units of the score (before the softmax).

    Examples
    --------
    >>> score = {"original": 12.0, "node": 2.0, "senders": [{"sender": "emb", "mean": 0.0, "std": 0.0}, {"sender": "MLP0", "mean": -9.5, "std": 1.0}]}
    >>> node = {"name": "K of L1H0@5 (query 8)", "layer": 1, "kind": "k", "position": 5, "depth": 0, "mean": 0.07, "std": 0.02, "score": score}
    >>> print(score_table({"nodes": [node, {**node, "position": 4}]}, {"verb": 5}))
    | K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb | MLP0 |
    |---|---|---|---|---|---|---|
    | K of L1H0@5 (query 8) | 0.07 ± 0.02 | +12.00 | +2.00 | -10.00 | +0.00 | -9.50 |
    """
    rows = [node for position in places.values() for node in ex["nodes"]
            if node["depth"] == 0 and node["kind"] == "k" and node["position"] == position and node["score"] and node["score"]["senders"]]
    if not rows:
        return "The score decomposition was not run."
    senders = sender_order(one["sender"] for node in rows for one in node["score"]["senders"])
    out = ["| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | " + " | ".join(senders) + " |"]
    out.append("|" + "---|" * (out[0].count("|") - 1))
    for node in rows:
        score = node["score"]
        parts = {one["sender"]: one["mean"] for one in score["senders"]}
        cells = " | ".join(f"{parts[sender]:+.2f}" if parts.get(sender) is not None else "–" for sender in senders)
        out.append(f"| {node['name']} | {_value(node)} | {score['original']:+.2f} | {score['node']:+.2f} | {score['node'] - score['original']:+.2f} | {cells} |")
    return "\n".join(out)


def joints_table(ex: Mapping[str, Any], leave_out: Sequence[str] = ()) -> str:
    """The joint node patches of an exploration as a Markdown table, in the order they were run, without those named
    in ``leave_out``.

    Examples
    --------
    >>> print(joints_table({"joints": [{"name": "Everything together", "receivers": ["a", "b"], "mean": 0.99, "std": 0.01, "verdict": "carries", "rates": None}]}))
    | Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |
    |---|---|---|---|---|
    | Everything together | 2 | 0.99 ± 0.01 | carries | – |
    """
    out = ["| Receivers patched together | How many | Mean ± std | Verdict | Top prediction: original / counterfactual / other |", "|---|---|---|---|---|"]
    out += [f"| {one['name']} | {len(one['receivers'])} | {_value(one)} | {one['verdict']} | {_rates(one)} |".replace("<sep>", "`<sep>`")
            for one in ex["joints"] if one["name"] not in leave_out]
    return "\n".join(out)


def edge_tables(ex: Mapping[str, Any]) -> list[str]:
    """Per receiver that was edge-patched, a line that names it and a Markdown table of its senders. For a K receiver
    the table also has the part of the attention-score change that each sender's edge accounts for.

    Examples
    --------
    >>> edge = {"sender": "MLP1", "mean": 0.31, "std": 0.2, "verdict": "partial", "rates": None}
    >>> node = {"name": "K of L2H0@5 (query 8)", "mean": 0.45, "std": 0.1, "edges": [edge],
    ...         "score": {"original": 12.0, "node": 2.0, "senders": [{"sender": "MLP1", "mean": -4.0, "std": 1.0}]}}
    >>> print("\\n".join(edge_tables({"nodes": [node]})))
    **K of L2H0@5 (query 8)**: node patch 0.45 ± 0.10; attention score +12.00 in the original, +2.00 with the counterfactual's key.
    <BLANKLINE>
    | Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other | Score change (mean ± std) | Share of the node's change |
    |---|---|---|---|---|---|
    | MLP1 | 0.31 ± 0.20 | partial | – | -4.00 ± 1.00 | +40% |
    <BLANKLINE>
    """
    out: list[str] = []
    for node in ex["nodes"]:
        if not node["edges"]:
            continue
        score = node["score"] if node["score"] and node["score"]["senders"] else None
        line = f"**{node['name']}**: node patch {_value(node)}"
        if score:
            line += f"; attention score {score['original']:+.2f} in the original, {score['node']:+.2f} with the counterfactual's key"
        header = "| Sender | Mean ± std | Verdict | Top prediction: original / counterfactual / other |"
        if score:
            header += " Score change (mean ± std) | Share of the node's change |"
            total = score["node"] - score["original"]
            parts = {one["sender"]: one for one in score["senders"]}
        out += [line + ".", "", header, "|" + "---|" * (header.count("|") - 1)]
        for edge in node["edges"]:
            row = f"| {edge['sender']} | {_value(edge)} | {edge['verdict']} | {_rates(edge)} |"
            if score:
                part = parts[edge["sender"]]
                share = f"{part['mean'] / total:+.0%}" if total else "–"
                row += f" {mean_std_text(part['mean'], part['std'], signed=True)} | {share} |"
            out.append(row)
        out.append("")
    return out


def stands_for(ex: Mapping[str, Any], node: Mapping[str, Any], sender: str) -> list[Mapping[str, Any]]:
    """The receivers of an exploration that a sender of one receiver becomes by the rule: for a head its Q, K and V
    read at the receiver's position as the query, for an MLP its input at that position; none for an embedding.

    They are found among the exploration's receivers, new or not: a receiver that was already there when the edge was
    followed (an initial receiver, or one reached through another edge) is not patched a second time, and it is one of
    these all the same.

    Examples
    --------
    >>> one = {"layer": 2, "head": 1, "kind": "k", "position": 3, "query": 8}
    >>> nodes = [{**one, "name": "a"}, {**one, "name": "b", "query": 5}, {**one, "name": "c", "kind": "mlp", "head": None, "position": 8, "query": 8}]
    >>> parent = {"position": 8}
    >>> [n["name"] for n in stands_for({"nodes": nodes}, parent, "L2H1")], [n["name"] for n in stands_for({"nodes": nodes}, parent, "MLP2")]
    (['a'], ['c'])
    >>> stands_for({"nodes": nodes}, parent, "emb"), stands_for({"nodes": nodes}, parent, "pos")
    ([], [])
    """
    if sender in ("emb", "pos"):
        return []
    position = node["position"]
    if sender.startswith("MLP"):
        return [one for one in ex["nodes"] if one["kind"] == "mlp" and one["layer"] == int(sender[3:]) and one["position"] == position]
    layer, head = (int(part) for part in sender[1:].split("H"))
    return [one for one in ex["nodes"] if one["kind"] != "mlp" and (one["layer"], one["head"]) == (layer, head) and one["query"] == position]


def tree_lines(ex: Mapping[str, Any], cut: float = PARTIAL) -> list[str]:
    """The recursion as an indented list: under each receiver that was edge-patched, the senders whose edge reaches
    ``cut`` and, under each, the receivers that sender becomes (:func:`stands_for`) which reach ``cut`` themselves; the
    others are counted. A receiver that was already in the exploration when the edge was followed is named with what
    it is and is not expanded again: when it was edge-patched its own edges stand where it was first reached.

    Examples
    --------
    >>> top = {"name": "K of L2H0@5 (query 8)", "layer": 2, "head": 0, "kind": "k", "position": 5, "query": 8, "depth": 0, "reached_from": None,
    ...        "mean": 0.45, "std": 0.1, "edges": [{"sender": "MLP1", "mean": 0.31, "std": 0.2}, {"sender": "emb", "mean": 0.25, "std": 0.0}]}
    >>> below = {"name": "MLP1@5", "layer": 1, "head": None, "kind": "mlp", "position": 5, "query": 5, "depth": 1,
    ...          "reached_from": {"sender": "MLP1", "receiver": "K of L2H0@5 (query 8)"}, "mean": 0.7, "std": 0.1, "edges": None}
    >>> print("\\n".join(tree_lines({"nodes": [top, below, {**below, "name": "x", "mean": 0.0}]})))
    - K of L2H0@5 (query 8): 0.45 ± 0.10
      - edge from MLP1: 0.31 ± 0.20; it becomes 2 receivers (2 new, 0 already in the exploration), 1 below 0.2
        - MLP1@5: 0.70 ± 0.10
      - edge from emb: 0.25 ± 0.00; a path ends here

    An edge into a receiver whose sender is a head with receivers already in the exploration:

    >>> mlp = {"name": "MLP3@8", "layer": 3, "head": None, "kind": "mlp", "position": 8, "query": 8, "depth": 0, "reached_from": None,
    ...        "mean": 0.9, "std": 0.1, "edges": [{"sender": "L2H1", "mean": 0.3, "std": 0.1}]}
    >>> there = {"name": "K of L2H1@3 (query 8)", "layer": 2, "head": 1, "kind": "k", "position": 3, "query": 8, "depth": 0, "reached_from": None,
    ...          "mean": 0.6, "std": 0.2, "edges": None}
    >>> new = {**there, "name": "K of L2H1@0 (query 8)", "position": 0, "depth": 1, "mean": 0.0, "reached_from": {"sender": "L2H1", "receiver": "MLP3@8"}}
    >>> print("\\n".join(tree_lines({"nodes": [mlp, there, new]})))
    - MLP3@8: 0.90 ± 0.10
      - edge from L2H1: 0.30 ± 0.10; it becomes 2 receivers (1 new, 1 already in the exploration), 1 below 0.2
        - K of L2H1@3 (query 8): 0.60 ± 0.20 (already in the exploration: an initial receiver)
    """
    children: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for node in ex["nodes"]:
        if node["reached_from"] is not None:
            children.setdefault((node["reached_from"]["sender"], node["reached_from"]["receiver"]), []).append(node)

    def lines(node: Mapping[str, Any], indent: int) -> list[str]:
        out = ["  " * indent + f"- {node['name']}: {_value(node)}"]
        for edge in node["edges"] or []:
            if not _reaches(edge, cut):
                continue
            new = children.get((edge["sender"], node["name"]), [])
            new_names = {child["name"] for child in new}
            there = [one for one in stands_for(ex, node, edge["sender"]) if one["name"] not in new_names]
            both = [*new, *there]
            low = sum(not _reaches(one, cut) for one in both)
            became = ("; a path ends here" if edge["sender"] in ("emb", "pos") else "; no receiver" if not both else
                      f"; it becomes {len(both)} receiver{'s' if len(both) != 1 else ''} ({len(new)} new, {len(there)} already in the exploration), "
                      f"{low} below {cut}")
            out.append("  " * (indent + 1) + f"- edge from {edge['sender']}: {_value(edge)}{became}")
            for child in new:
                if _reaches(child, cut):
                    out += lines(child, indent + 2)
            for one in there:
                if _reaches(one, cut):
                    what = "an initial receiver" if one["depth"] == 0 else "reached through another edge"
                    out.append("  " * (indent + 2) + f"- {one['name']}: {_value(one)} (already in the exploration: {what})")
        return out

    found: list[str] = []
    for node in ex["nodes"]:
        if node["depth"] == 0 and node["edges"]:
            found += lines(node, 0)
    return found


def near_ties(ex: Mapping[str, Any], cut: float = PARTIAL, margin: float = NEAR) -> list[str]:
    """The node and edge patches of an exploration whose mean is within ``margin`` of ``cut``, as text: which
    receivers are edge-patched and which senders are followed turns on these.

    Examples
    --------
    >>> edges = [{"sender": "L2H0", "mean": 0.1931}, {"sender": "L2H1", "mean": 0.291}, {"sender": "emb", "mean": None}]
    >>> nodes = [{"name": "MLP3@8", "mean": 0.98, "edges": edges}, {"name": "K of L2H1@10 (query 16)", "mean": 0.202, "edges": None},
    ...          {"name": "K of L2H0@10 (query 16)", "mean": 0.188, "edges": None}]
    >>> near_ties({"nodes": nodes})
    ['L2H0 → MLP3@8 0.193 (below)', 'K of L2H1@10 (query 16) 0.202 (reaches it)']
    >>> near_ties({"nodes": nodes}, margin=0.02)[-1]
    'K of L2H0@10 (query 16) 0.188 (below)'
    """
    def near(cell: Mapping[str, Any]) -> bool:
        return cell["mean"] is not None and abs(cell["mean"] - cut) <= margin

    def text(name: str, cell: Mapping[str, Any]) -> str:
        return f"{name} {cell['mean']:.3f} ({'reaches it' if cell['mean'] >= cut else 'below'})"

    found = []
    for node in ex["nodes"]:
        if near(node):
            found.append(text(node["name"], node))
        found += [text(f"{edge['sender']} → {node['name']}", edge) for edge in node["edges"] or [] if near(edge)]
    return found


def exploration_section(rec: Mapping[str, Any], key: str) -> list[str]:
    """The lines of one exploration of a grid on the page: its ranked node patches, key against value, the joint sets,
    the edge tables, the recursion, the checks and its figures."""
    at, pair = rec["layout"], rec["pair0"]
    ex = rec["m2"] if key == "m2" else rec["m1"]["exploration"]
    if key == "m2":
        where = (f"the M2 reading position, position {at['read']} of the original (after the noun `{pair['noun']}` in pair 0; the counterfactual's "
                 f"own is position {at['read_counterfactual']})")
        out = [f"#### P-M2: {MEASUREMENT_TEXT['m2']}, read at {where}", ""]
        places = {"verb": at["verb"], "swap": at["swap"]}
    else:
        out = [f"#### P-M1: {MEASUREMENT_TEXT['m1']}, read at the shared verb (position {at['verb']})", ""]
        places = {"swap": at["swap"]}
    unpatched, checks = ex["unpatched"], ex["checks"]
    layers = sorted({node["layer"] for node in ex["nodes"] if node["depth"] == 0})
    shown = [layer_joint(layer, kinds, place) for layer in layers for kinds in ("k", "v", "kv") for place in places]  # in the key-against-value table
    sources = ", ".join(f"{s['position']}" + (f" ({source_words(s['kind'], key)})" if source_words(s["kind"], key) else "") for s in ex["sources"])
    depth0 = sum(node["depth"] == 0 for node in ex["nodes"])
    out += [f"Unpatched value of the measurement before it is normalized: {mean_std_text(**unpatched['original'], signed=True)} in the original, "
            f"{mean_std_text(**unpatched['counterfactual'], signed=True)} in the counterfactual. Source positions: {sources}. "
            f"{depth0} initial receivers.".replace("<sep>", "`<sep>`"), "",
            f"Node patches that reach partial ({rec['partial']}), largest first:", "", ranked_table(ex, rec["partial"]), "",
            "Key against value, per layer (one head alone is a node patch; both heads are one joint patch):", "", key_value_table(ex, places), "",
            "The other joint node patches:", "", joints_table(ex, shown), ""]
    if ex["full"]:
        out += ["Attention score from the query to " + " and to ".join(f"{PLACE_WORDS[place]} (position {position})" for place, position in places.items())
                + ", per K receiver: the score in the original run and with the counterfactual's key, and the part of the change that each "
                "sender's edge accounts for (score units, before the softmax; no run of the model):", "", score_table(ex, places), ""]
        tables = edge_tables(ex)
        if tables:
            reached = len(ex["recursion"])
            out += [f"Edge patches of the receivers whose node patch reaches {rec['partial']} (one sender's output at the receiver's position swapped "
                    "for the counterfactual's):", "", *tables,
                    f"The recursion (depth at most {rec['max_depth']}) reached {reached} more receiver{'s' if reached != 1 else ''}; those that reach "
                    f"{rec['partial']} are in the first table. The tree, with the edges and receivers that reach {rec['partial']} (under an edge "
                    "stand the receivers its sender becomes; one that was already in the exploration is named and not expanded again):", "",
                    *tree_lines(ex, rec["partial"]), ""]
        else:
            out += [f"No node patch reaches {rec['partial']}, so no receiver was edge-patched.", ""]
        ties = near_ties(ex, rec["partial"])
        out += [f"Node and edge patches whose mean is within {NEAR} of the cut-off {rec['partial']} (which receivers are edge-patched and which "
                "senders are followed turns on these): " + ("; ".join(ties) if ties else "none") + ".", ""]
    else:
        out += ["Edge patches and the recursion were not run at this offset.", ""]
    lines = [f"- The original's own input put back ({len(checks['own_input_patches'])} patches): largest absolute value of a kept pair "
             f"{_check(checks['own_input'])} (0 by construction).",
             f"- K and V of the layer 0 heads at the shared verb: largest absolute value of a kept pair {_check(checks['layer0_kv_at_verb'])} "
             "(0 by construction)."]
    everything = next((one for one in ex["joints"] if one["name"] == EVERYTHING), None)
    if key == "m1":
        low, high = checks["everything"] or (None, None)
        lines.append(f"- Everything together, kept pair by kept pair: {_check(low)} to {_check(high)} (1 by construction: with every input at the "
                     "shared verb replaced, the run there is the counterfactual's).")
    else:
        swapped = checks.get("source_swapped")
        lines.append(f"- Everything together: {_value(everything)}. The residual grid's value with the whole head-initial side swapped "
                     "(`prefix_check.json`, source swapped): " + ("not available" if swapped is None else mean_std_text(swapped["mean"], swapped["std"]))
                     + ". The two need not be equal: the patch leaves the positions without an aligned position as the original has them.")
    out += ["Checks:", "", *lines, ""]
    figures = [rec["figures"][key], rec["figures"][f"{key}_edges"]]
    out += [line for figure in figures if figure for line in (f"![{figure.removesuffix('.png')}]({figure})", "")]
    return out


def _check(value: float | None) -> str:
    """A check value with enough digits to see how far it is from 0 or 1."""
    return "–" if value is None else f"{value:.2g}" if abs(value) < 0.01 else f"{value:.4f}"


def grid_section(rec: Mapping[str, Any]) -> str:
    """The section of one grid on the page.

    Examples
    --------
    >>> from experiments.exp5.closurepaths import blank_paths
    >>> print(grid_section(record(blank_paths("C5", "bare", "verb_into_adj"), 45)))
    ### C5, bare, verb_into_adj (verb sentence copied into adjective sentence)
    <BLANKLINE>
    Not reported: 0 of 64 pairs translated, fewer than 16.
    """
    out = [f"### {heading(rec)}", ""]
    if not rec["reported"]:
        return "\n".join(out + [f"Not reported: {rec['kept_text']}, fewer than {rec['min_kept']}."])
    at, pair = rec["layout"], rec["pair0"]

    def sentence(which: str) -> str:
        return f"`{' '.join(pair[which]['head_initial'])}` -> `{' '.join(pair[which]['head_final'])}`"

    moved = [f"{o} → {c}" for o, c in at["aligned"] if o != c]
    out += [f"- Kept: {rec['kept_text']}.",
            f"- Pair 0, original ({rec['original']}): {sentence('original')}.",
            f"- Pair 0, counterfactual ({rec['counterfactual']}): {sentence('counterfactual')}.",
            f"- Swapped word at position {at['swap']}, shared verb at position {at['verb']}, `<sep>` at position {at['sep']} of the original "
            f"({at['sep_counterfactual']} of the counterfactual), M2 reading position {at['read']} of the original ({at['read_counterfactual']} of "
            "the counterfactual).",
            "- Aligned positions with another index in the counterfactual (original → counterfactual): " + (", ".join(moved) if moved else "none") + ".",
            "- Positions of the original up to its M2 reading position without an aligned position (no receiver there): "
            + (", ".join(f"{p} (`{pair['original']['tokens'][p]}`)" for p in at["unaligned"]) if at["unaligned"] else "none") + ".", ""]
    out += exploration_section(rec, "m2")
    if rec["m1"]["exploration"] is not None:
        out += exploration_section(rec, "m1")
    else:
        out += [f"P-M1 was not run: M1 is not reported for {rec['contrast']} ({rec['m1']['not_reported_because']}).".replace("<sep>", "`<sep>`"), ""]
    return "\n".join(out).rstrip("\n")


def check_rows(records: Sequence[Mapping[str, Any]], tolerance: float = CHECK_TOLERANCE) -> tuple[str, bool | None]:
    """The construction checks of every reported record as one Markdown table, and whether all pass.

    Returns
    -------
    tuple[str, bool | None]
        The table, and ``None`` when no record is reported.

    Examples
    --------
    >>> from experiments.exp5.closurepaths import blank_paths
    >>> check_rows([record(blank_paths("C1", "bare", "verb_into_adj"), 42)])[1] is None
    True
    """
    out = ["| Grid | P-M2: own input (0) | P-M2: layer 0 K, V at the shared verb (0) | P-M1: own input (0) | P-M1: layer 0 K, V at the shared verb (0) "
           "| P-M1: everything together (1) |", "|---|---|---|---|---|---|"]
    passed: list[bool] = []
    for rec in records:
        if not rec["reported"]:
            continue
        m2, m1 = rec["m2"]["checks"], (rec["m1"]["exploration"] or {}).get("checks")
        zeros = [m2["own_input"], m2["layer0_kv_at_verb"], *([m1["own_input"], m1["layer0_kv_at_verb"]] if m1 else [])]
        ones = list(m1["everything"]) if m1 else []
        passed.append(all(value is not None and abs(value) <= tolerance for value in zeros)
                      and all(value is not None and abs(value - 1) <= tolerance for value in ones))
        everything = f"{_check(ones[0])} to {_check(ones[1])}" if ones else "–"
        out.append(f"| {rec['name']} | {_check(m2['own_input'])} | {_check(m2['layer0_kv_at_verb'])} | {_check(m1['own_input']) if m1 else '–'} | "
                   f"{_check(m1['layer0_kv_at_verb']) if m1 else '–'} | {everything} |")
    return "\n".join(out), (all(passed) if passed else None)


def page(records: Iterable[Mapping[str, Any]], seed: int, main_offset: int = MAIN_OFFSET) -> str:
    """The page of a seed, from its records alone.

    Parameters
    ----------
    records : Iterable[Mapping[str, Any]]
        From :func:`record` or :func:`read_paths`, all of ``seed``; any subset of the grids.
    seed : int
    main_offset : int
        The offset whose grids are described one by one.

    Returns
    -------
    str
        Markdown: what was patched and how it is scored; per grid at ``main_offset`` a section (:func:`grid_section`),
        grouped by contrast; then, for the other offsets, the node and joint patches that reach partial at any offset;
        then the construction checks of every record.

    Examples
    --------
    >>> from experiments.exp5.closurepaths import blank_paths
    >>> text = page([record(blank_paths("C1", "bare", "verb_into_adj", offset), 42) for offset in (0, 50)], 42)
    >>> [line for line in text.splitlines() if line.startswith("#")]  # doctest: +NORMALIZE_WHITESPACE
    ['# Experiment 5, seed 42: path patching', '## Grids at offset 0', '### C1, bare, verb_into_adj (verb sentence copied into adjective sentence)',
     '## Other offsets against offset 0', '## Construction checks']
    """
    records = sorted(records, key=order)
    assert all(rec["seed"] == seed for rec in records), (seed, sorted({rec["seed"] for rec in records}))
    mains = [rec for rec in records if rec["offset"] == main_offset]
    blank = [rec for rec in mains if not rec["reported"]]
    out = [f"# Experiment 5, seed {seed}: path patching", "",
           f"Written by `run_closure_paths.py` from `{PATHS_FILE}` ({len(records)} grids, step {STEP:,}). Experiment 4's rule, with the one "
           "difference named below under \"Which receivers are edge-patched\": a receiver is the Q, K "
           "or V input of one head at one position, or the input of one MLP, and every patch is restricted to one query. A Q patch replaces "
           "that query's vector; a K patch at a position replaces the attention score from the query to that position only; a V patch at a "
           "position replaces that position's share of the head's output at the query only. A node patch replaces the receiver's input by the "
           "counterfactual's input at the aligned position. An edge patch swaps the output of one sender (the token embedding `emb`, the "
           "position embedding `pos` where the aligned position has another index, a lower head, a lower MLP) at the receiver's position. A "
           f"receiver whose node patch reaches {PARTIAL} is edge-patched; a head whose edge reaches {PARTIAL} becomes a receiver read at its "
           "own query (its Q there, its K and V at the positions up to it), an MLP becomes its input, and the embeddings end a path "
           f"(depth at most {MAX_DEPTH}).", "",
           "A value is the mean ± population standard deviation, over the kept pairs, of the normalized measurement: 0 = the original's value, "
           f"1 = the counterfactual's. A patch carries at a mean of at least {CARRIES} and is partial from {PARTIAL}. A pair is kept when the "
           f"model translates both of its sentences at the offset of the run; a grid with fewer than {MIN_KEPT} kept pairs is not reported.", "",
           "- **P-M2**, every grid: scored by M2 at the original's M2 reading position, where the relative clause's noun has just been written. "
           "The counterfactual's inputs are taken at the aligned positions: the same index from the swapped word to the shared verb, `<sep>` "
           "for `<sep>`, the shared head-final words before the noun word by word, and the counterfactual's own M2 reading position for the "
           "original's. Positions without an aligned position get no receiver. The top prediction is given as the shares of the kept pairs "
           "for which it is the original's gold word / the counterfactual's gold word / another word.",
           "- **P-M1**, where M1 is reported: scored by M1 at the shared verb, the query: in its tables \"the reading position\" is the shared verb. "
           "Every position has the same index in both runs.",
           "- **Single patches do not add up.** A patch of one input of one head can stay near 0 where the same inputs of both heads together carry; "
           "the joint node patches are there for that, and the rule's recursion, which follows single patches, does not see it.",
           f"- **Which receivers are edge-patched.** Experiment 4 edge-patches every initial receiver. Here an initial receiver is edge-patched "
           f"only when its node patch reaches {PARTIAL}, as a receiver the recursion reached; one below {PARTIAL} has no edge patch.",
           "- **What the edge tables and the tree are.** The recursion follows one sender at a time. Where the change of a receiver's input is "
           f"spread over several senders, no single edge reaches {PARTIAL} and the recursion stops there, although the node patch is large. The "
           "edge tables and the tree are therefore the routes that one edge carries alone, not every route; where they stop, the joint node "
           "patches and the score change are what there is to read.",
           "- **The MLP inputs at the reading position are not a route of their own.** The input of a layer's MLP at the query is the stream there "
           "after that layer's heads, so it holds everything written at the query up to that layer, and what the heads moved there from the "
           "source positions with it. The input of the last MLP is nearly the whole final stream: a large node patch of it says that the "
           "decision has arrived at the query by then, not through what.",
           "- **Key against value**: at one source position a head's K decides how much the query attends to that position, and its V decides "
           "what is copied from it.",
           "- **Score change**, for a K receiver: the attention score from the query to the position in the original run and with the "
           "counterfactual's key, and the part of the change each sender's edge accounts for.", "",
           f"## Grids at offset {main_offset}", ""]
    if not mains:
        out += [f"No grid was run at offset {main_offset}.", ""]
    else:
        out += [f"{len(mains) - len(blank)} of {len(mains)} grids are reported."
                + ("" if not blank else " Not reported: " + "; ".join(f"{rec['contrast']} {rec['variant']} {rec['direction']} ({rec['kept_text']})"
                                                                     for rec in blank) + "."), ""]
    for name in CONTRAST_NAMES:
        for rec in mains:
            if rec["contrast"] == name:
                out += [grid_section(rec), ""]
    out += [f"## Other offsets against offset {main_offset}", "",
            "Node and joint patches only. One row per patch of an initial receiver or joint set whose mean reaches "
            f"{PARTIAL} at some offset of the grid; a dash where the grid is not reported or was not run at that offset.", "", offsets_table(records, main_offset), "",
            "## Construction checks", ""]
    table, passed = check_rows(records)
    out += [("No grid is reported." if passed is None else f"All reported grids pass within {CHECK_TOLERANCE}." if passed
             else f"**At least one reported grid fails a check by more than {CHECK_TOLERANCE}.**"), "", table, ""]
    return "\n".join(out)


def offsets_table(records: Sequence[Mapping[str, Any]], main_offset: int = MAIN_OFFSET) -> str:
    """The initial node patches and the joint patches that reach partial at some offset, with their mean at every offset.

    Examples
    --------
    >>> from experiments.exp5.closurepaths import blank_paths
    >>> print(offsets_table([record(blank_paths("C1", "bare", "verb_into_adj", offset), 42) for offset in (0, 50)]))
    No patch of a grid with another offset reaches 0.2.
    """
    groups: dict[tuple[str, str, str], dict[int, Mapping[str, Any]]] = {}
    for rec in records:
        groups.setdefault((rec["contrast"], rec["variant"], rec["direction"]), {})[rec["offset"]] = rec
    offsets = sorted({rec["offset"] for rec in records})
    rows = []
    for (contrast_name, variant, direction), by_offset in groups.items():
        if len(by_offset) < 2:
            continue
        for key in ("m2", "m1"):
            values: dict[str, dict[int, float | None]] = {}
            for offset, rec in by_offset.items():
                ex = rec["m2"] if key == "m2" else rec["m1"]["exploration"]
                if ex is None:
                    continue
                for one in [node for node in ex["nodes"] if node["depth"] == 0] + ex["joints"]:
                    values.setdefault(one["name"], {})[offset] = one["mean"]
            for name, by in values.items():
                if any(value is not None and value >= PARTIAL for value in by.values()):
                    cells = " | ".join("–" if by.get(offset) is None else cell_text(by[offset]) for offset in offsets)
                    rows.append(f"| {contrast_name} {variant} {direction} | P-{key.upper()} | {name} | {cells} |".replace("<sep>", "`<sep>`"))
    if not rows:
        return f"No patch of a grid with another offset reaches {PARTIAL}."
    head = "| Grid | Exploration | Patch | " + " | ".join(f"Offset {offset}" for offset in offsets) + " |"
    return "\n".join([head, "|" + "---|" * (head.count("|") - 1), *rows])


# ----------------------------------------------------------------------------------------------------------------------
# the figures
# ----------------------------------------------------------------------------------------------------------------------

def _exploration(rec: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    return rec["m2"] if key == "m2" else rec["m1"]["exploration"]


def title_lines(rec: Mapping[str, Any], key: str, what: str) -> list[str]:
    """The lines of a figure's title: what was run, and what is measured where.

    Examples
    --------
    >>> from experiments.exp5.closurepaths import blank_paths
    >>> rec = record(blank_paths("C1", "bare", "adj_into_verb"), 42)
    >>> print("\\n".join(title_lines(rec, "m2", "node patches")))
    Path patching, node patches: seed 42, C1, bare, adj_into_verb (adjective sentence copied into verb sentence), offset 0; 0 of 64 pairs translated
    Cell: mean normalized M2 over the kept pairs, read at position 8 of the original (its M2 reading position, after the noun "dog"); 0 = original, 1 = counterfactual
    >>> print(title_lines(rec, "m1", "edge patches")[1])
    Cell: mean normalized M1 over the kept pairs, read at the shared verb (position 5); 0 = original, 1 = counterfactual
    """
    at = rec["layout"]
    where = (f"read at position {at['read']} of the original (its M2 reading position, after the noun \"{rec['pair0']['noun']}\")" if key == "m2"
             else f"read at the shared verb (position {at['verb']})")
    return [f"Path patching, {what}: seed {rec['seed']}, {heading(rec)}, offset {rec['offset']}; {rec['kept_text']}",
            f"Cell: mean normalized {key.upper()} over the kept pairs, {where}; 0 = original, 1 = counterfactual"]


def map_arrays(ex: Mapping[str, Any]) -> dict[str, Any]:
    """The initial node patches of an exploration arranged for the receiver map.

    Returns
    -------
    dict[str, Any]
        ``heads`` (``[layer, head]``, bottom row first), ``layers``, ``positions`` (the source positions) and, as
        ``{"mean", "std"}`` arrays, ``k`` and ``v`` (``[head, source]``), ``q`` (``[head, 1]``) and ``mlp`` (``[layer, 1]``).

    Examples
    --------
    >>> one = {"depth": 0, "mean": 0.5, "std": 0.1}
    >>> nodes = [{**one, "layer": 0, "head": 0, "kind": "k", "position": 3}, {**one, "layer": 0, "head": 0, "kind": "q", "position": 8},
    ...          {**one, "layer": 0, "head": None, "kind": "mlp", "position": 8}, {**one, "layer": 0, "head": 0, "kind": "v", "position": 3, "depth": 1}]
    >>> found = map_arrays({"nodes": nodes, "sources": [{"position": 3}]})
    >>> found["heads"], found["k"]["mean"].tolist(), bool(np.isnan(found["v"]["mean"]).all()), found["mlp"]["mean"].tolist()
    ([[0, 0]], [[0.5]], True, [[0.5]])
    """
    initial = [node for node in ex["nodes"] if node["depth"] == 0]
    heads = sorted({(node["layer"], node["head"]) for node in initial if node["head"] is not None})
    layers = sorted({node["layer"] for node in initial})
    positions = [source["position"] for source in ex["sources"]]
    found: dict[str, Any] = {"heads": [list(head) for head in heads], "layers": layers, "positions": positions}
    shapes = {"k": (len(heads), len(positions)), "v": (len(heads), len(positions)), "q": (len(heads), 1), "mlp": (len(layers), 1)}
    for kind, shape in shapes.items():
        found[kind] = {"mean": np.full(shape, np.nan), "std": np.full(shape, np.nan)}
    for node in initial:
        row = layers.index(node["layer"]) if node["kind"] == "mlp" else heads.index((node["layer"], node["head"]))
        column = positions.index(node["position"]) if node["kind"] in ("k", "v") else 0
        for name in ("mean", "std"):
            found[node["kind"]][name][row, column] = np.nan if node[name] is None else node[name]
    return found


def _draw_cells(ax: Any, mean: np.ndarray, std: np.ndarray, cmap: Any, fontsize: float = 7) -> None:
    """One heat map panel: the colour is the mean clipped to 0 .. 1, the number is the mean, with the spread under it."""
    ax.imshow(np.nan_to_num(mean), cmap=cmap, vmin=0, vmax=1, aspect="auto", origin="lower")
    n_rows, n_columns = mean.shape
    for row in range(n_rows):
        for column in range(n_columns):
            value, spread = mean[row, column], std[row, column]
            if not np.isfinite(value):  # no such patch
                ax.axvspan(column - 0.5, column + 0.5, row / n_rows, (row + 1) / n_rows, color=GREY, zorder=2)
                continue
            colour = "white" if value > WHITE_TEXT_ABOVE else "black"
            with_spread = bool(spread >= SPREAD_SHOWN_FROM)
            ax.text(column, row + 0.12 * with_spread, cell_text(value), ha="center", va="center", fontsize=fontsize, color=colour)
            if with_spread:
                ax.text(column, row - 0.2, f"±{spread:.2f}", ha="center", va="center", fontsize=fontsize - 1, color=colour)
    ax.set_xlim(-0.5, n_columns - 0.5)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.tick_params(length=0)
    for edge in ax.spines.values():
        edge.set_visible(False)


def _colour_bar(fig: Any, axes: Sequence[Any], cmap: Any, label: str) -> None:
    import matplotlib.pyplot as plt

    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), ax=list(axes), fraction=0.025, pad=0.02, ticks=[0.0, PARTIAL, CARRIES, 1.0])
    bar.ax.set_yticklabels(["0.0 original", f"{PARTIAL} partial", f"{CARRIES} carries", "1.0 counterfactual"], fontsize=7)
    bar.ax.tick_params(length=2)
    bar.set_label(label, fontsize=8, color="black")
    bar.outline.set_visible(False)


def draw_map(rec: Mapping[str, Any], key: str, path: Path) -> Path:
    """Draw the receiver map of one exploration of a reported grid from its record and save it as a PNG.

    Four panels with the heads as rows, layer 0 at the bottom: K at every source position, V at every source position,
    Q at the query, and (one row per layer) the MLP input at the query. A column of K and V is one source position,
    labelled with its position and pair 0's word in the original and in the counterfactual (with the counterfactual's
    position where it differs); what the position is stands over the column. A cell is the mean of the normalized
    measurement over the kept pairs with the population standard deviation under it; the colour is the mean clipped
    to 0 .. 1 (one hue, light to dark: the palette of ``residualpatching.heatmap``), the numbers are not clipped.

    Parameters
    ----------
    rec : Mapping[str, Any]
        From :func:`record`, reported.
    key : str
        ``"m2"`` or ``"m1"``.
    path : Path
        The PNG. Missing parent folders are created.

    Returns
    -------
    Path
        ``path``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ex = _exploration(rec, key)
    grids = map_arrays(ex)
    sources, heads, layers = ex["sources"], grids["heads"], grids["layers"]
    original, counterfactual = rec["pair0"]["original"]["tokens"], rec["pair0"]["counterfactual"]["tokens"]
    cmap = LinearSegmentedColormap.from_list("seq", list(COLOURS))
    n_sources = len(sources)
    width = max(9.5, 2 * n_sources * 0.8 + 2 * 0.95 + 3.4)
    fig, axes = plt.subplots(1, 4, figsize=(width, len(heads) * 0.46 + 2.5), layout="constrained", facecolor="white",
                             gridspec_kw={"width_ratios": [n_sources, n_sources, 1.15, 1.15]})

    def source_label(source: Mapping[str, Any]) -> str:
        o, c = source["position"], source["position_counterfactual"]
        return f"{o}\n{original[o]}\n{counterfactual[c]}" + (f" @{c}" if c != o else "")

    query, query_counterfactual = ex["scored"], ex["scored_counterfactual"]
    query_label = f"{query}\n{original[query]}\n{counterfactual[query_counterfactual]}" + (f" @{query_counterfactual}" if query_counterfactual != query else "")
    titles = {"k": "K: how much the query\nattends to the source", "v": "V: what is copied\nfrom the source", "q": "Q", "mlp": "MLP input"}
    for ax, kind in zip(axes, ("k", "v", "q", "mlp")):
        _draw_cells(ax, grids[kind]["mean"], grids[kind]["std"], cmap)
        if kind in ("k", "v"):
            labels = [source_label(source) for source in sources]
            if kind == "k":  # the tick on the left edge names the three lines under a column
                ax.set_xticks([-0.5, *range(n_sources)])
                ax.set_xticklabels(["Position\nOriginal\nCounterfactual", *labels], fontsize=7)
                ax.get_xticklabels()[0].set_ha("right")
            else:
                ax.set_xticks(range(n_sources))
                ax.set_xticklabels(labels, fontsize=7)
            marks = ax.secondary_xaxis("top")
            named = [(column, source_words(source["kind"], key)) for column, source in enumerate(sources) if source_words(source["kind"], key)]
            marks.set_xticks([column for column, _ in named])
            marks.set_xticklabels([words.replace(" ", "\n") for _, words in named], fontsize=6.5, fontstyle="italic", linespacing=0.95)
            marks.tick_params(length=0, pad=2)
            for edge in marks.spines.values():
                edge.set_visible(False)
            ax.set_xlabel("Source position", fontsize=9, color="black")
        else:
            ax.set_xticks([0])
            ax.set_xticklabels([query_label], fontsize=7)
            ax.set_xlabel("At the query", fontsize=9, color="black")
        if kind == "k":
            ax.set_yticks(range(len(heads)))
            ax.set_yticklabels([f"Layer {layer}, head {head}" for layer, head in heads], fontsize=8)
            ax.set_ylabel("Head whose input is patched", fontsize=9, color="black")
        elif kind == "mlp":
            ax.yaxis.tick_right()
            ax.set_yticks(range(len(layers)))
            ax.set_yticklabels([f"Layer {layer}" for layer in layers], fontsize=8)
        else:
            ax.set_yticks([])
        ax.set_title(titles[kind], fontsize=9, color="black", y=1.0, pad=24 if kind in ("k", "v") else 6)
    _colour_bar(fig, axes, cmap, f"Normalized {key.upper()}")
    lines = title_lines(rec, key, "node patches")
    lines.append("Each cell replaces one input of one head (or one MLP) for this one query by the counterfactual's input at the aligned position")
    fig.suptitle("\n".join(lines), fontsize=9.5, color="black", linespacing=1.35)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def sender_order(names: Iterable[str]) -> list[str]:
    """Sender names from the bottom of the model to the top: ``emb``, ``pos``, then per layer its heads and its MLP.

    Examples
    --------
    >>> sender_order(["MLP1", "L1H0", "emb", "L0H1", "MLP0", "pos", "L0H0"])
    ['emb', 'pos', 'L0H0', 'L0H1', 'MLP0', 'L1H0', 'MLP1']
    """
    def rank(name: str) -> tuple[int, int, int]:
        if name in ("emb", "pos"):
            return (-1, 0, ("emb", "pos").index(name))
        if name.startswith("MLP"):
            return (int(name[3:]), 1, 0)
        layer, head = name[1:].split("H")
        return (int(layer), 0, int(head))

    return sorted(set(names), key=rank)


def draw_edges(rec: Mapping[str, Any], key: str, path: Path) -> Path | None:
    """Draw the edge patches of one exploration from its record: one column per receiver that was edge-patched, one row
    per sender (the bottom of the model at the bottom), as in Experiment 4's edge drawing.

    ``experiments.exp4.pathpatching.draw_edges`` itself is not used: it draws one file per head and input kind with
    every position edge-patched and labels a column with the two runs' tokens at one index, and here only the receivers
    that reach partial are edge-patched and a position can have another index in the counterfactual. A cell is the mean
    of the normalized measurement with that one edge patched. A cell without an edge is grey: a sender that is not
    below the receiver, and ``pos`` for a receiver whose position has the same index in both runs (:data:`EDGE_LEGEND`).
    Under a column stand the receiver, its position with pair 0's word, its depth and the mean of its node patch.

    Returns
    -------
    Path | None
        ``path``, or ``None`` (and no file) when no receiver was edge-patched.
    """
    ex = _exploration(rec, key)
    receivers = [node for node in ex["nodes"] if node["edges"]]
    if not receivers:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    senders = sender_order(edge["sender"] for node in receivers for edge in node["edges"])
    mean, std = np.full((len(senders), len(receivers)), np.nan), np.full((len(senders), len(receivers)), np.nan)
    for column, node in enumerate(receivers):
        for edge in node["edges"]:
            row = senders.index(edge["sender"])
            mean[row, column], std[row, column] = (np.nan if edge[name] is None else edge[name] for name in ("mean", "std"))
    tokens = rec["pair0"]["original"]["tokens"]

    def label(node: Mapping[str, Any]) -> str:
        what = f"MLP{node['layer']}" if node["kind"] == "mlp" else f"{node['kind'].upper()} L{node['layer']}H{node['head']}"
        query = "" if node["kind"] in ("q", "mlp") else f" (query {node['query']})"
        return f"{what}\n@{node['position']} {tokens[node['position']]}{query}\ndepth {node['depth']}\nnode {cell_text(node['mean'])}"

    cmap = LinearSegmentedColormap.from_list("seq", list(COLOURS))
    fig, ax = plt.subplots(figsize=(max(9.5, len(receivers) * 0.95 + 2.6), len(senders) * 0.42 + 2.6), layout="constrained", facecolor="white")
    _draw_cells(ax, mean, std, cmap)
    ax.set_box_aspect(len(senders) * 0.42 / (len(receivers) * 0.95))  # cells of one size, however few the receivers
    ax.set_xticks(range(len(receivers)))
    ax.set_xticklabels([label(node) for node in receivers], fontsize=6.5)
    ax.set_yticks(range(len(senders)))
    ax.set_yticklabels(senders, fontsize=8)
    ax.set_xlabel(f"Receiver whose node patch reaches {rec['partial']} (input, position in the original with pair 0's word, depth, node patch)",
                  fontsize=9, color="black")
    ax.set_ylabel("Sender swapped at the receiver's position", fontsize=9, color="black")
    _colour_bar(fig, [ax], cmap, f"Normalized {key.upper()}")
    lines = title_lines(rec, key, "edge patches")
    lines.append(EDGE_LEGEND)
    fig.suptitle("\n".join(lines), fontsize=9.5, color="black", linespacing=1.35)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def draw(rec: Mapping[str, Any], folder: Path) -> list[Path]:
    """Draw every figure a record names (``rec["figures"]``) into a folder.

    Examples
    --------
    >>> import tempfile
    >>> from experiments.exp5.closurepaths import blank_paths
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     draw(record(blank_paths("C1", "bare", "verb_into_adj"), 42), Path(tmp))  # not reported: no figure
    []
    """
    drawn = []
    for key in ("m2", "m1"):
        if rec["figures"][key]:
            drawn.append(draw_map(rec, key, folder / rec["figures"][key]))
        if rec["figures"][f"{key}_edges"]:
            found = draw_edges(rec, key, folder / rec["figures"][f"{key}_edges"])
            drawn += [found] if found else []
    return drawn


def remove_stale_figures(rec: Mapping[str, Any], folder: Path) -> list[Path]:
    """Delete the figures of a grid that an earlier run left in a folder and that the grid's record does not name any
    more: an edge drawing when no receiver is edge-patched now, every figure when the grid is not reported now.

    Only the four names of :func:`figure_names` of this grid are looked at, so no other file of the folder is touched.

    Returns
    -------
    list[Path]
        The files deleted.

    Examples
    --------
    >>> import tempfile
    >>> from experiments.exp5.closurepaths import blank_paths
    >>> rec = record(blank_paths("C1", "bare", "verb_into_adj"), 42)  # not reported: it names no figure
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     for name in ("paths_C1_bare_verb_into_adj_offset0_m2_edges.png", "C1_bare_verb_into_adj_offset0.png", "paths_C1_bare_verb_into_adj_offset50_m2.png"):
    ...         _ = (Path(tmp) / name).write_bytes(b"")
    ...     print([path.name for path in remove_stale_figures(rec, Path(tmp))], sorted(path.name for path in Path(tmp).iterdir()))
    ['paths_C1_bare_verb_into_adj_offset0_m2_edges.png'] ['C1_bare_verb_into_adj_offset0.png', 'paths_C1_bare_verb_into_adj_offset50_m2.png']
    """
    named = {name for name in rec["figures"].values() if name}
    stale = [folder / name for name in figure_names(rec["name"], True).values() if name not in named and (folder / name).is_file()]
    for path in stale:
        path.unlink()
    return stale
