"""Tests of what is written about the path patching of Experiment 5 (``pathsreport``): the record, the arrays,
``paths.json``, the page and the figures.

Most tests run on a random two-layer model (``tiny_bridge``) with every pair counted as kept, so that a record with
numbers exists without a checkpoint. The last ones, marked ``checkpoint``, write the files of one grid of the paper's
model and check the construction checks and the comparison with the residual grid's prefix check.
"""

from __future__ import annotations

import dataclasses
import json
import re

import numpy as np
import pytest

from experiments.exp5 import closurepaths
from experiments.exp5.closuregrid import unpatched
from experiments.exp5.closurepaths import (
    EVERYTHING, MAX_DEPTH, ClosurePaths, Exploration, KeyScore, Node, Patched, Scorer, aligned, blank_paths, closure_paths, layer_joint,
)
from experiments.exp5.config import ADJ_INTO_VERB, CARRIES, PARTIAL, RESULTS, ROLES, VERB_INTO_ADJ
from experiments.exp5.pathsreport import (
    EDGE_LEGEND, NEAR, PAGE_FILE, PATHS_FILE, PREFIX, arrays_name, check_rows, draw, draw_edges, draw_map, edge_tables, exploration_record,
    figure_names, finite, gloss, grid_section, heading, joints_table, key_value_table, map_arrays, near_ties, offsets_table, page, ranked_table,
    read_paths, record, remove_stale_figures, save_arrays, score_table, sender_order, source_words, stands_for, title_lines, tree_lines, write_paths,
)
from residualpatching.pathpatch import Receiver


CUT: float = 0.001
"""The cut-off of the rule in these tests, in place of ``config.PARTIAL``."""


def all_kept(bridge, pairs, offset=0):
    """``closuregrid.unpatched`` with every pair counted as translated: a random model translates nothing."""
    before = unpatched(bridge, pairs, offset)
    return dataclasses.replace(before, translated_adjective=np.ones(len(pairs), bool), translated_verb=np.ones(len(pairs), bool))


@pytest.fixture(scope="module")
def tiny_paths(tiny_bridge) -> dict[tuple[str, str, int], ClosurePaths]:
    """The path patching of three grids on the random model, 4 pairs, all kept: C1 at offsets 0 and 50, and C4 (no M1).
    The cut-off of the rule is lowered to :data:`CUT` and the depth to 2, so that the random model has edge patches and a recursion."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(closurepaths, "unpatched", all_kept)
        return {(name, direction, offset): closure_paths(tiny_bridge, name, "bare", direction, offset, n_pairs=4, min_kept=4, max_depth=2, partial=CUT)
                for name, direction, offset in (("C1", ADJ_INTO_VERB, 0), ("C1", ADJ_INTO_VERB, 50), ("C4", VERB_INTO_ADJ, 0))}


@pytest.fixture(scope="module")
def tiny_records(tiny_paths) -> dict[tuple[str, str, int], dict]:
    return {key: record(paths, 42) for key, paths in tiny_paths.items()}


def test_names_and_words():
    assert (PATHS_FILE, PAGE_FILE, PREFIX) == ("paths.json", "paths.md", "paths_")
    assert arrays_name("C1_bare_adj_into_verb_offset0") == "paths_C1_bare_adj_into_verb_offset0.npz"
    names = figure_names("C1_bare_adj_into_verb_offset0", True)
    assert list(names) == ["m2", "m2_edges", "m1", "m1_edges"] and all(name.startswith(PREFIX) and name.endswith(".png") for name in names.values())
    assert len(set(names.values())) == 4 and figure_names("x", False)["m1"] is None
    assert gloss(ADJ_INTO_VERB) == "adjective sentence copied into verb sentence" and gloss(VERB_INTO_ADJ) == "verb sentence copied into adjective sentence"
    assert finite(np.float64(0.1234567891234)) == 0.1234567891234 and finite(float("nan")) is None  # unrounded
    assert source_words("read", "m1") == "shared verb" and source_words("read", "m2") == "reading position" and source_words("sep", "m2") == "<sep>"
    assert sender_order(["MLP2", "L3H1", "pos", "L3H0", "emb"]) == ["emb", "pos", "MLP2", "L3H0", "L3H1"]


@pytest.mark.parametrize("direction", [ADJ_INTO_VERB, VERB_INTO_ADJ])
def test_a_grid_that_is_not_reported_has_its_kept_count_and_no_number(direction, tmp_path):
    paths = blank_paths("C3", "det", direction, offset=0, n_pairs=8)
    rec = record(paths, 44)
    json.dumps(rec, allow_nan=False)
    assert not rec["reported"] and rec["kept_text"] == "0 of 8 pairs translated" and rec["n_kept"] == 0 and rec["m2"] is None
    assert rec["m1"] == {"reported": True, "not_reported_because": None, "exploration": None}
    assert rec["figures"] == dict.fromkeys(("m2", "m2_edges", "m1", "m1_edges")) and draw(rec, tmp_path) == [] and list(tmp_path.iterdir()) == []
    section = grid_section(rec)
    assert section.splitlines()[-1] == "Not reported: 0 of 8 pairs translated, fewer than 16." and len(section.splitlines()) == 3
    with np.load(save_arrays(paths, tmp_path / rec["arrays"])) as stored:
        assert not stored["keep"].any() and not [name for name in stored if name.startswith(("m2_", "m1_"))]
    assert check_rows([rec])[1] is None


def test_record_layout_and_pair(tiny_records):
    rec = tiny_records["C1", ADJ_INTO_VERB, 0]
    json.dumps(rec, allow_nan=False)
    assert (rec["name"], rec["seed"], rec["original"], rec["counterfactual"]) == ("C1_bare_adj_into_verb_offset0", 42, "verb sentence", "adjective sentence")
    assert rec["gloss"] == "adjective sentence copied into verb sentence" and (rec["partial"], rec["carries"], rec["max_depth"]) == (CUT, CARRIES, 2)
    assert rec["reported"] and rec["full"] and rec["n_kept"] == rec["n_pairs"] == rec["min_kept"] == 4
    at = rec["layout"]
    assert (at["swap"], at["verb"], at["sep"], at["sep_counterfactual"], at["read"], at["read_counterfactual"], at["read_m1"]) == (3, 5, 7, 7, 8, 9, 5)
    assert at["aligned"] == [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [7, 7], [8, 9]] and at["unaligned"] == [6]
    pair = rec["pair0"]
    assert pair["original"]["tokens"][8] == pair["counterfactual"]["tokens"][9] == pair["noun"] == "dog"
    assert (pair["gold_original"], pair["gold_counterfactual"]) == ("kicks", "touches")
    other = tiny_records["C4", VERB_INTO_ADJ, 0]
    assert (other["pair0"]["gold_original"], other["pair0"]["gold_counterfactual"]) == (other["pair0"]["shared_verb"], other["pair0"]["swapped_verb"])
    assert other["m1"]["exploration"] is None and not other["m1"]["reported"] and "verb follows" in other["m1"]["not_reported_because"]
    assert other["figures"]["m1"] is None and other["figures"]["m2"] == "paths_C4_bare_verb_into_adj_offset0_m2.png"


@pytest.mark.parametrize("key", ["m2", "m1"])
def test_exploration_record_holds_the_explorations_numbers_unrounded(tiny_paths, tiny_records, key):
    paths, rec = tiny_paths["C1", ADJ_INTO_VERB, 0], tiny_records["C1", ADJ_INTO_VERB, 0]
    ex = getattr(paths, key)
    found = rec["m2"] if key == "m2" else rec["m1"]["exploration"]
    assert found == exploration_record(ex, 5) or key == "m2"  # P-M2 has one more check, added by ``record``
    assert found["measurement"] == key and (found["scored"], found["scored_counterfactual"]) == ((8, 9) if key == "m2" else (5, 5))
    assert [source["position"] for source in found["sources"]] == ([3, 4, 5, 7, 8] if key == "m2" else [3, 4, 5])
    assert found["sources"][-1] == {"position": 8, "position_counterfactual": 9, "kind": "read"} or key == "m1"
    means, stds, rates = ex.mean(ex.node), ex.std(ex.node), ex.rates(ex.node)
    assert len(found["nodes"]) == len(ex.nodes)
    for index, (node, entry) in enumerate(zip(ex.nodes, found["nodes"])):
        r = node.receiver
        assert (entry["name"], entry["layer"], entry["kind"], entry["position"], entry["query"], entry["depth"]) == (r.name, r.layer, r.kind, r.position, r.query, node.depth)
        assert entry["head"] == (None if r.kind == "mlp" else r.head) and entry["position_counterfactual"] == ex.alignment[r.position]
        assert entry["mean"] == float(means[index]) and entry["std"] == float(stds[index])  # not rounded
        assert entry["verdict"] == ("carries" if means[index] >= CARRIES else "partial" if means[index] >= PARTIAL else "none")
        if key == "m2":
            assert list(entry["rates"]) == list(ROLES) and sum(entry["rates"].values()) == pytest.approx(1.0) and entry["rates"]["original"] == float(rates[0, index])
        else:
            assert entry["rates"] is None
        assert (entry["score"] is not None) == (r.kind == "k") and (entry["edges"] is not None) == (index in ex.edges)
        if entry["score"]:
            score = ex.scores[index]
            assert entry["score"]["original"] == float(score.original.astype(np.float64).mean()) and entry["score"]["node"] == float(score.node.astype(np.float64).mean())
            assert [one["sender"] for one in entry["score"]["senders"]] == list(score.senders)
        if entry["edges"]:
            senders, patched = ex.edges[index]
            assert [edge["sender"] for edge in entry["edges"]] == list(senders) and entry["edges"][0]["mean"] == float(ex.mean(patched)[0])
            assert means[index] >= CUT  # only receivers whose node patch reaches the cut-off are edge-patched
        else:
            assert not means[index] >= CUT
        assert (entry["reached_from"] is None) == (node.depth == 0)
    assert [one["name"] for one in found["joints"]] == list(ex.joint_names) and found["joints"][-1]["name"] == EVERYTHING
    assert found["joints"][-1]["receivers"] == [node.receiver.name for node in ex.nodes if node.depth == 0]
    assert found["joints"][-1]["mean"] == float(ex.mean(ex.joint)[-1])
    by_name = {entry["name"]: entry for entry in found["nodes"]}
    assert len(found["recursion"]) == sum(node.depth > 0 for node in ex.nodes) > 0 and max(node.depth for node in ex.nodes) <= 2
    for reached in found["recursion"]:
        parent = by_name[reached["parent"]]
        edge = next(edge for edge in parent["edges"] if edge["sender"] == reached["sender"])
        assert reached["edge_mean"] == edge["mean"] >= CUT and reached["depth"] == parent["depth"] + 1 and reached["mean"] == by_name[reached["receiver"]]["mean"]
    checks = found["checks"]
    assert checks["own_input"] < 1e-4 and checks["layer0_kv_at_verb"] < 1e-4 and len(checks["own_input_patches"]) == 5
    assert checks["everything"] == [float(ex.joint.values[:, -1].min()), float(ex.joint.values[:, -1].max())]
    if key == "m1":
        assert checks["everything"] == pytest.approx([1.0, 1.0], abs=1e-3) and "source_swapped" not in checks
    else:
        assert checks["source_swapped"] is None


def test_the_statistics_of_a_record_are_over_the_kept_pairs():
    """A made-up exploration of three pairs of which the last is not kept and has other numbers in every array."""
    scorer = Scorer("m2", 8, 9, lambda logits: logits[..., 0], np.array([1.0, 3.0, 50.0]), np.array([-1.0, -3.0, 70.0]), np.full(3, 1), np.full(3, 0))
    receiver = Receiver(2, 0, "k", 5, 8)
    ex = Exploration(
        scorer, {5: 5, 8: 9}, {5: "verb", 8: "read"}, np.array([True, True, False]), True, [Node(receiver, 5, 0)],
        Patched(np.array([[0.25], [0.75], [30.0]]), np.array([[1], [0], [2]])),
        joint_names=(EVERYTHING,), joint_receivers=((receiver.name,),), joint=Patched(np.array([[0.5], [1.0], [-40.0]]), np.array([[0], [0], [2]])),
        edges={0: (("emb", "MLP1"), Patched(np.array([[0.0, 0.25], [0.0, 0.75], [9.0, 9.0]]), np.array([[1, 1], [1, 0], [2, 2]])))},
        scores={0: KeyScore(np.array([2.0, 4.0, 100.0]), np.array([8.0, 6.0, -100.0]), ("emb", "MLP1"), np.array([[0.0, 5.0], [0.0, 3.0], [77.0, 77.0]]))},
        own_names=("x",), own=Patched(np.array([[0.0], [0.0], [5.0]]), np.zeros((3, 1), int)))
    rec = exploration_record(ex, 5)
    node = rec["nodes"][0]
    assert (node["mean"], node["std"], node["verdict"]) == (0.5, 0.25, "carries") and node["rates"] == {"original": 0.5, "counterfactual": 0.5, "other": 0.0}
    assert node["score"] == {"original": 3.0, "node": 7.0, "senders": [{"sender": "emb", "mean": 0.0, "std": 0.0}, {"sender": "MLP1", "mean": 4.0, "std": 1.0}]}
    assert [(edge["mean"], edge["std"]) for edge in node["edges"]] == [(0.0, 0.0), (0.5, 0.25)]
    assert node["edges"][1]["rates"] == {"original": 0.5, "counterfactual": 0.5, "other": 0.0} and node["edges"][0]["rates"]["original"] == 1.0
    assert (rec["joints"][0]["mean"], rec["joints"][0]["std"]) == (0.75, 0.25) and rec["joints"][0]["rates"]["counterfactual"] == 1.0
    assert rec["unpatched"] == {"original": {"mean": 2.0, "std": 1.0}, "counterfactual": {"mean": -2.0, "std": 1.0}}
    assert rec["checks"]["own_input"] == 0.0 and rec["checks"]["everything"] == [0.5, 1.0] and rec["checks"]["layer0_kv_at_verb"] is None


def test_the_prefix_check_is_set_beside_everything_together_at_offset_0_only(tiny_paths):
    prefix = {"n_pairs": 4, "m2": {"source_swapped": {"value": {"mean": 0.97, "std": 0.01}, "rates": dict(zip(ROLES, (0.0, 1.0, 0.0))), "tokens": [], "n_first": 8}}}
    expected = {"mean": 0.97, "std": 0.01, "rates": {"original": 0.0, "counterfactual": 1.0, "other": 0.0}}
    assert record(tiny_paths["C1", ADJ_INTO_VERB, 0], 42, prefix)["m2"]["checks"]["source_swapped"] == expected
    assert record(tiny_paths["C1", ADJ_INTO_VERB, 50], 42, prefix)["m2"]["checks"]["source_swapped"] is None  # the check is at offset 0
    assert record(tiny_paths["C1", ADJ_INTO_VERB, 0], 42, {**prefix, "n_pairs": 64})["m2"]["checks"]["source_swapped"] is None  # other pairs
    assert "0.97 ± 0.01" in grid_section(record(tiny_paths["C1", ADJ_INTO_VERB, 0], 42, prefix))
    assert "source swapped): not available" in grid_section(record(tiny_paths["C1", ADJ_INTO_VERB, 0], 42))


def test_another_offset_has_nodes_and_joint_sets_and_nothing_else(tiny_records):
    rec = tiny_records["C1", ADJ_INTO_VERB, 50]
    assert rec["reported"] and not rec["full"] and rec["offset"] == 50 and rec["figures"] == dict.fromkeys(("m2", "m2_edges", "m1", "m1_edges"))
    for ex in (rec["m2"], rec["m1"]["exploration"]):
        assert not ex["full"] and ex["recursion"] == [] and all(node["edges"] is None and node["depth"] == 0 for node in ex["nodes"]) and ex["joints"]
        assert all(node["score"]["senders"] is None for node in ex["nodes"] if node["kind"] == "k")


def test_save_arrays_round_trip(tiny_paths, tmp_path):
    paths = tiny_paths["C1", ADJ_INTO_VERB, 0]
    with np.load(save_arrays(paths, tmp_path / "deep" / "x.npz")) as stored:
        assert stored["keep"].all() and stored["tokens_original"].shape == (4, 14) and (int(stored["read"]), int(stored["read_counterfactual"])) == (8, 9)
        for key, ex in (("m2", paths.m2), ("m1", paths.m1)):
            assert stored[f"{key}_nodes"].dtype == np.float32 and stored[f"{key}_node_top"].dtype == np.int16
            np.testing.assert_allclose(stored[f"{key}_nodes"], ex.node.values, rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(stored[f"{key}_node_top"], ex.node.top)
            assert stored[f"{key}_node_names"].tolist() == [node.receiver.name for node in ex.nodes]
            assert stored[f"{key}_joint_names"].tolist() == list(ex.joint_names) and stored[f"{key}_joints"].shape == (4, len(ex.joint_names))
            n_edges = sum(len(senders) for senders, _ in ex.edges.values())
            assert stored[f"{key}_edges"].shape == stored[f"{key}_edge_top"].shape == (4, n_edges) == (4, len(stored[f"{key}_edge_names"]))
            assert all(" -> " in name for name in stored[f"{key}_edge_names"].tolist())
            assert stored[f"{key}_score_original"].shape == (4, len(ex.scores)) == stored[f"{key}_score_node"].shape
            assert stored[f"{key}_score_edges"].shape[1] == len(stored[f"{key}_score_edge_names"]) == sum(len(score.senders) for score in ex.scores.values())
            np.testing.assert_allclose(stored[f"{key}_original"], ex.scorer.original, rtol=1e-6)
            assert stored[f"{key}_own_names"].tolist() == list(ex.own_names)
        assert str(stored["vocab"][stored["m2_node_top"][0, 0]]) and stored["roles"].tolist() == list(ROLES)


def test_write_and_read_paths(tiny_records, tmp_path):
    records = list(tiny_records.values())
    path = write_paths(tmp_path / "seed42" / PATHS_FILE, 42, reversed(records))
    stored = json.loads(path.read_text())
    assert stored["what"] == "path patching" and (stored["seed"], stored["partial"], stored["carries"], stored["max_depth"]) == (42, PARTIAL, CARRIES, MAX_DEPTH)
    assert list(stored["grids"]) == ["C1_bare_adj_into_verb_offset0", "C1_bare_adj_into_verb_offset50", "C4_bare_verb_into_adj_offset0"]  # the README's order
    assert len(path.read_text().splitlines()) == 2 + len(records) and sorted(found.name for found in path.parent.iterdir()) == [PATHS_FILE]
    assert read_paths(path, 42) == stored["grids"] == {rec["name"]: rec for rec in records}  # nothing is lost in the file
    with pytest.raises(ValueError, match="seed 42, not of seed 43"):
        read_paths(path, 43)
    with pytest.raises(AssertionError):
        write_paths(tmp_path / "other.json", 43, records)
    assert read_paths(tmp_path / "none.json") == {}


def test_tables_of_the_page(tiny_records):
    rec = tiny_records["C1", ADJ_INTO_VERB, 0]
    ex = rec["m2"]
    ranked = ranked_table(ex, -np.inf).splitlines()
    assert len(ranked) == 2 + len(ex["nodes"])
    values = [float(line.split("|")[4].split("±")[0]) for line in ranked[2:]]
    assert values == sorted(values, reverse=True)
    assert ranked_table(ex, np.inf) == "No node patch reaches inf."
    table = key_value_table(ex, {"verb": 5, "swap": 3}).splitlines()
    assert len(table) == 2 + 2 * 2 and table[0].count("|") == 10  # two layers, two places; seven value columns
    single = {(node["layer"], node["head"], node["kind"], node["position"]): node for node in ex["nodes"] if node["depth"] == 0}
    joint = {one["name"]: one for one in ex["joints"]}
    row = [cell.strip() for cell in table[2 + 2].split("|")[1:-1]]  # layer 1 at the shared verb
    assert row[:2] == ["1", "the shared verb (position 5)"]
    two = lambda one: f"{abs(one['mean']) if abs(one['mean']) < 0.005 else one['mean']:.2f} ± {one['std']:.2f}"
    assert row[2:] == [two(single[1, 0, "k", 5]), two(single[1, 1, "k", 5]), two(joint[layer_joint(1, "k", "verb")]), two(single[1, 0, "v", 5]),
                       two(single[1, 1, "v", 5]), two(joint[layer_joint(1, "v", "verb")]), two(joint[layer_joint(1, "kv", "verb")])]
    assert len(joints_table(ex).splitlines()) == 2 + len(ex["joints"])
    assert len(joints_table(ex, [layer_joint(0, "k", "verb")]).splitlines()) == 1 + len(ex["joints"]) and "`<sep>`" in joints_table(ex)
    scores = score_table(ex, {"verb": 5, "swap": 3}).splitlines()
    assert len(scores) == 2 + 2 * 4 and scores[0].startswith("| K receiver | Node patch | Score, original | Score, counterfactual's key | Change | emb |")
    assert score_table(tiny_records["C1", ADJ_INTO_VERB, 50]["m2"], {"verb": 5}) == "The score decomposition was not run."
    edged = [node for node in ex["nodes"] if node["edges"]]
    tables = edge_tables(ex)
    assert sum(line.startswith("**") for line in tables) == len(edged) > 0
    keys = edge_tables(rec["m1"]["exploration"])  # P-M1 of this grid has K receivers among the edge-patched ones
    assert any(node["edges"] and node["kind"] == "k" for node in rec["m1"]["exploration"]["nodes"])
    assert any("Share of the node's change" in line for line in keys) and not any("Share of the node's change" in line for line in tables)
    tree = tree_lines(ex, rec["partial"])
    assert sum(line.startswith("- ") for line in tree) == sum(node["depth"] == 0 for node in edged)
    # every receiver the recursion reached that reaches the cut-off itself is in the tree, under the edge that led to it
    reaching = [one for one in ex["recursion"] if one["mean"] >= rec["partial"]]
    assert reaching and all(any(line.strip().startswith(f"- {one['receiver']}: ") for line in tree) for one in reaching)
    assert sum(line.strip().startswith("- edge from") for line in tree) == sum(edge["mean"] >= rec["partial"] for node in edged for edge in node["edges"])


def test_the_tree_also_names_the_receivers_that_were_already_in_the_exploration(tiny_bridge):
    """A head whose edge is followed becomes its Q, K and V at the receiver's position as the query; those among the
    initial receivers are not patched again, and the tree names and counts them all the same. P-M1 of C1 on the random
    model, with a cut-off that every patch reaches, so that every edge is followed one level down."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(closurepaths, "unpatched", all_kept)
        paths = closure_paths(tiny_bridge, "C1", "bare", ADJ_INTO_VERB, n_pairs=4, min_kept=4, max_depth=1, partial=-np.inf)
    ex = json.loads(json.dumps(exploration_record(paths.m1, 5)))
    by_name = {node["name"]: node for node in ex["nodes"]}
    for node in ex["nodes"]:
        if node["depth"]:
            continue  # the depth is at most 1: only the senders of the initial receivers were followed
        for edge in node["edges"]:
            became = stands_for(ex, node, edge["sender"])
            if edge["sender"] in ("emb", "pos"):
                assert became == []
            elif edge["sender"].startswith("MLP"):
                assert [one["name"] for one in became] == [f"{edge['sender']}@{node['position']}"]
            else:
                layer, head = int(edge["sender"][1]), int(edge["sender"][3])
                assert all((one["layer"], one["head"], one["query"]) == (layer, head, node["position"]) and one["kind"] in "qkv" for one in became)
                assert sum(one["kind"] == "q" for one in became) == 1 and len(became) == 1 + 2 * (node["position"] + 1)  # Q; K and V at 0 to there
    last = by_name["MLP1@5"]  # the shared verb is the query: both heads of layer 1 are below it, and their inputs read there are initial receivers
    became = stands_for(ex, last, "L1H0")
    new = [one for one in became if one["reached_from"] == {"sender": "L1H0", "receiver": "MLP1@5"}]
    assert (len(became), len(new), sum(one["depth"] == 0 for one in became)) == (13, 6, 7)  # Q; K and V at positions 0 to 5, of which 3 to 5 are sources
    tree = tree_lines(ex, -np.inf)
    start = tree.index(f"- MLP1@5: {last['mean']:.2f} ± {last['std']:.2f}".replace("-0.00", "0.00"))
    at = start + 1 + next(i for i, line in enumerate(tree[start + 1:]) if line.startswith("  - edge from L1H0: "))
    assert tree[at].endswith("; it becomes 13 receivers (6 new, 7 already in the exploration), 0 below -inf")
    below = []
    for line in tree[at + 1:]:
        if not line.startswith("    "):
            break
        below.append(line)
    named = [line for line in below if line.startswith("    - ")]  # the receivers directly under the edge
    assert [line.strip()[2:].split(": ")[0] for line in named] == [one["name"] for one in new] + [one["name"] for one in became if one not in new]
    assert sum(line.endswith("(already in the exploration: an initial receiver)") for line in named) == 7
    # an edge from an embedding ends a path; the counts of every other edge add up
    assert any(line.strip().startswith("- edge from emb: ") and line.endswith("; a path ends here") for line in tree)
    counted = [re.search(r"it becomes (\d+) receivers? \((\d+) new, (\d+) already in the exploration\), (\d+) below", line) for line in tree]
    counted = [tuple(int(n) for n in found.groups()) for found in counted if found]
    assert counted and all(both == fresh + there and low == 0 for both, fresh, there, low in counted)


def test_near_ties_are_the_means_within_the_margin_of_the_cut_off(tiny_records):
    edges = [{"sender": "L2H0", "mean": 0.1931}, {"sender": "L2H1", "mean": 0.291}, {"sender": "pos", "mean": None}]
    nodes = [{"name": "MLP3@8", "mean": 0.98, "edges": edges}, {"name": "K of L2H1@10 (query 16)", "mean": 0.2020, "edges": None},
             {"name": "K of L2H0@10 (query 16)", "mean": 0.188, "edges": None}, {"name": "MLP2@9", "mean": 0.2100, "edges": None}]
    assert NEAR == 0.01 and near_ties({"nodes": nodes}) == ["L2H0 → MLP3@8 0.193 (below)", "K of L2H1@10 (query 16) 0.202 (reaches it)", "MLP2@9 0.210 (reaches it)"]
    assert near_ties({"nodes": nodes}, 0.5) == [] and near_ties({"nodes": nodes}, 0.3, 0.01) == ["L2H1 → MLP3@8 0.291 (below)"]
    ex = tiny_records["C1", ADJ_INTO_VERB, 0]["m2"]
    n_cells = len(ex["nodes"]) + sum(len(node["edges"] or []) for node in ex["nodes"])
    assert len(near_ties(ex, CUT, np.inf)) == n_cells and len(near_ties(ex, CUT, 0.0)) <= len(near_ties(ex, CUT, 0.01)) <= n_cells


def test_the_page_says_what_the_rule_does_not_show(tiny_records):
    text = page(list(tiny_records.values()), 42)
    for sentence in ("Experiment 4's rule, with the one difference named below",
                     f"**Which receivers are edge-patched.** Experiment 4 edge-patches every initial receiver. Here an initial receiver is edge-patched "
                     f"only when its node patch reaches {PARTIAL}",
                     "**What the edge tables and the tree are.** The recursion follows one sender at a time.",
                     "are therefore the routes that one edge carries alone, not every route",
                     "**The MLP inputs at the reading position are not a route of their own.**",
                     "one that was already in the exploration is named and not expanded again"):
        assert sentence in text, sentence
    section = grid_section(tiny_records["C1", ADJ_INTO_VERB, 0])
    assert section.count(f"Node and edge patches whose mean is within {NEAR} of the cut-off {CUT} (which receivers are edge-patched and which "
                         "senders are followed turns on these): ") == 2  # P-M2 and P-M1
    assert f"within {NEAR} of the cut-off" not in grid_section(tiny_records["C1", ADJ_INTO_VERB, 50])  # no rule at another offset
    assert "not below the receiver" in EDGE_LEGEND and '"pos"' in EDGE_LEGEND and "same index in both runs" in EDGE_LEGEND


def test_stale_figures_of_a_grid_are_deleted_and_nothing_else(tiny_records, tmp_path):
    rec = json.loads(json.dumps(tiny_records["C1", ADJ_INTO_VERB, 0]))
    drawn = draw(rec, tmp_path)
    others = ["C1_bare_adj_into_verb_offset0.png", "paths_C1_bare_adj_into_verb_offset50_m2_edges.png", "paths_C1_bare_adj_into_verb_offset0.npz",
              "attention_C1_bare_adj_into_verb_offset0.png", "headfinal_C1_bare_adj_into_verb_offset0.png"]
    for name in others:
        (tmp_path / name).write_bytes(b"other")
    assert remove_stale_figures(rec, tmp_path) == [] and all(path.is_file() for path in drawn)  # every figure is named by the record
    again = {**rec, "figures": {**rec["figures"], "m2_edges": None, "m1": None, "m1_edges": None}}  # a later run without them
    removed = remove_stale_figures(again, tmp_path)
    assert sorted(path.name for path in removed) == sorted(name for key, name in rec["figures"].items() if key != "m2" and name)
    assert (tmp_path / rec["figures"]["m2"]).is_file() and all((tmp_path / name).read_bytes() == b"other" for name in others)
    assert len(list(tmp_path.iterdir())) == 1 + len(others)


def test_grid_section_and_page_are_made_from_the_json_alone(tiny_records):
    records = list(tiny_records.values())
    text = page(records, 42)
    assert text == page(json.loads(json.dumps(records)), 42)
    assert [line for line in text.splitlines() if line.startswith(("# ", "## ", "### "))] == [
        "# Experiment 5, seed 42: path patching", "## Grids at offset 0",
        "### C1, bare, adj_into_verb (adjective sentence copied into verb sentence)", "### C4, bare, verb_into_adj (verb sentence copied into adjective sentence)",
        "## Other offsets against offset 0", "## Construction checks"]
    assert "2 of 2 grids are reported." in text and "All reported grids pass within 0.001." in text
    assert f"Node patches that reach partial ({CUT}), largest first:" in text and "The recursion (depth at most 2) reached" in text
    section = grid_section(tiny_records["C1", ADJ_INTO_VERB, 0])
    assert section.count("#### P-M") == 2 and "#### P-M2: normalized M2" in section and "#### P-M1: normalized M1" in section
    assert "- Kept: 4 of 4 pairs translated." in section and "(original → counterfactual): 8 → 9." in section and "(no receiver there): 6 (`tiger`)." in section
    assert "read at the M2 reading position, position 8 of the original (after the noun `dog` in pair 0; the counterfactual's own is position 9)" in section
    assert "![paths_C1_bare_adj_into_verb_offset0_m2](paths_C1_bare_adj_into_verb_offset0_m2.png)" in section
    assert "P-M1 was not run: M1 is not reported for C4 (a verb follows the shared verb in both sentences)." in grid_section(tiny_records["C4", VERB_INTO_ADJ, 0])
    assert heading(tiny_records["C4", VERB_INTO_ADJ, 0]) == "C4, bare, verb_into_adj (verb sentence copied into adjective sentence)"
    for banned in ("readout", "sentence A", "sentence B", "adj_to_verb", "verb_to_adj"):
        assert banned not in text
    assert re.search(r"\bnan\b", text) is None


def test_offsets_table_and_checks(tiny_records):
    records = list(tiny_records.values())
    table = offsets_table(records)
    assert table.splitlines()[0] == "| Grid | Exploration | Patch | Offset 0 | Offset 50 |" and "| C1 bare adj_into_verb | P-M1 | Everything together | 1.00 | 1.00 |" in table
    assert "C4" not in table  # one offset only
    rows, passed = check_rows(records)
    assert passed is True and len(rows.splitlines()) == 2 + 3 and "| C4_bare_verb_into_adj_offset0 |" in rows and rows.splitlines()[-1].endswith("| – | – | – |")
    broken = json.loads(json.dumps(records[0]))
    broken["m1"]["exploration"]["checks"]["everything"] = [0.9, 1.0]
    assert check_rows([broken])[1] is False and "fails a check" in page([broken], 42)
    broken = json.loads(json.dumps(records[0]))
    broken["m2"]["checks"]["layer0_kv_at_verb"] = 0.01
    assert check_rows([broken])[1] is False


def test_map_arrays_put_every_initial_node_in_its_cell(tiny_records):
    ex = tiny_records["C1", ADJ_INTO_VERB, 0]["m2"]
    grids = map_arrays(ex)
    assert grids["heads"] == [[0, 0], [0, 1], [1, 0], [1, 1]] and grids["layers"] == [0, 1] and grids["positions"] == [3, 4, 5, 7, 8]
    assert grids["k"]["mean"].shape == grids["v"]["std"].shape == (4, 5) and grids["q"]["mean"].shape == (4, 1) and grids["mlp"]["mean"].shape == (2, 1)
    assert not any(np.isnan(grids[kind]["mean"]).any() for kind in ("k", "v", "q", "mlp"))
    node = next(node for node in ex["nodes"] if node["name"] == "V of L1H0@7 (query 8)")
    assert grids["v"]["mean"][2, 3] == node["mean"] and grids["v"]["std"][2, 3] == node["std"]
    assert grids["mlp"]["mean"][1, 0] == next(node for node in ex["nodes"] if node["name"] == "MLP1@8")["mean"]


def test_titles_say_what_is_measured_where(tiny_records):
    rec = tiny_records["C1", ADJ_INTO_VERB, 0]
    assert title_lines(rec, "m2", "node patches") == [
        "Path patching, node patches: seed 42, C1, bare, adj_into_verb (adjective sentence copied into verb sentence), offset 0; 4 of 4 pairs translated",
        'Cell: mean normalized M2 over the kept pairs, read at position 8 of the original (its M2 reading position, after the noun "dog"); '
        "0 = original, 1 = counterfactual"]
    assert title_lines(rec, "m1", "edge patches")[1] == "Cell: mean normalized M1 over the kept pairs, read at the shared verb (position 5); 0 = original, 1 = counterfactual"


def test_figures_are_drawn_from_the_record(tiny_records, tmp_path):
    from PIL import Image

    rec = json.loads(json.dumps(tiny_records["C1", ADJ_INTO_VERB, 0]))  # from the JSON alone
    drawn = draw(rec, tmp_path)
    assert sorted(path.name for path in drawn) == sorted(name for name in rec["figures"].values() if name) == sorted(path.name for path in tmp_path.iterdir())
    assert {"paths_C1_bare_adj_into_verb_offset0_m2.png", "paths_C1_bare_adj_into_verb_offset0_m1.png"} <= {path.name for path in drawn}
    for path in drawn:
        with Image.open(path) as image:
            assert image.width > 800 and image.height > 400
    for key in ("m2", "m1"):
        ex = rec["m2"] if key == "m2" else rec["m1"]["exploration"]
        assert (rec["figures"][f"{key}_edges"] is not None) == any(node["edges"] for node in ex["nodes"])
    none = json.loads(json.dumps(tiny_records["C1", ADJ_INTO_VERB, 50]))
    assert draw(none, tmp_path / "other") == [] and draw_edges({**none, "m2": {**none["m2"], "nodes": []}}, "m2", tmp_path / "no.png") is None
    assert draw_map(rec, "m2", tmp_path / "again" / "map.png").is_file()


# ----------------------------------------------------------------------------------------------------------------------
# the paper's checkpoint
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.checkpoint
def test_checkpoint_record_passes_the_construction_checks_and_draws(bridge, tmp_path):
    paths = closure_paths(bridge, "C1", "bare", VERB_INTO_ADJ, n_pairs=16)
    rec = record(paths, 42)
    json.dumps(rec, allow_nan=False)
    assert rec["reported"] and rec["kept_text"] == "16 of 16 pairs translated" and check_rows([rec])[1] is True
    assert rec["layout"]["aligned"][-1] == [9, 8] and rec["layout"]["unaligned"] == [6, 8]
    m2, m1 = rec["m2"], rec["m1"]["exploration"]
    assert len([node for node in m2["nodes"] if node["depth"] == 0]) == 92 and len([node for node in m1["nodes"] if node["depth"] == 0]) == 60
    last = next(node for node in m2["nodes"] if node["name"] == "MLP3@9")
    assert last["verdict"] == "carries" and [edge["sender"] for edge in last["edges"]][:2] == ["emb", "pos"] and len(last["edges"]) == 13
    assert m1["checks"]["everything"] == pytest.approx([1.0, 1.0], abs=1e-3)
    assert {path.name for path in draw(rec, tmp_path)} >= {rec["figures"]["m2"], rec["figures"]["m1"], rec["figures"]["m2_edges"]}
    assert page([rec], 42).count("#### P-M") == 2


@pytest.mark.checkpoint
def test_checkpoint_everything_together_stands_beside_the_saved_prefix_check(bridge):
    saved = RESULTS / "seed42" / "prefix_check.json"
    if not saved.is_file():
        pytest.skip(f"{saved} is not on disk")
    prefix = json.loads(saved.read_text())["checks"]["C1_bare_adj_into_verb"]
    rec = record(closure_paths(bridge, "C1", "bare", ADJ_INTO_VERB, n_pairs=prefix["n_pairs"], full=False), 42, prefix)
    swapped = rec["m2"]["checks"]["source_swapped"]
    assert swapped == {"mean": prefix["m2"]["source_swapped"]["value"]["mean"], "std": prefix["m2"]["source_swapped"]["value"]["std"],
                       "rates": prefix["m2"]["source_swapped"]["rates"]}
    assert rec["n_kept"] == prefix["n_kept"]  # the same kept pairs as the residual grid's check
    everything = next(one for one in rec["m2"]["joints"] if one["name"] == EVERYTHING)
    assert everything["mean"] is not None and f"source swapped): {swapped['mean']:.2f} ± {swapped['std']:.2f}" in grid_section(rec)
    assert aligned(closurepaths.sample_pairs("C1", n_pairs=1)[0].layout, ADJ_INTO_VERB)[8] == 9
